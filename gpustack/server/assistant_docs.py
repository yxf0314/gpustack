"""Search the bundled MkDocs Material index without network access."""

import html
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Optional
from urllib.parse import unquote

from starlette.concurrency import run_in_threadpool

_HELP_DIR = Path(__file__).resolve().parents[1] / "help"
_MISSING = "Offline documentation index is not installed in this server build."
_PREFIXES = {"en": "/help/", "zh": "/help/zh/"}
_CJK_CHARS = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_CJK = re.compile(f"[{_CJK_CHARS}]")
_TOKEN = re.compile(
    rf"(?P<cjk>[{_CJK_CHARS}]+)|"
    r"(?P<technical>(?<![a-z0-9])sm\s+\d+(?:\.\d+)?|"
    r"--[a-z0-9][a-z0-9_-]*|[a-z0-9]+(?:[-_.][a-z0-9]+)+)|"
    r"(?P<word>[a-z0-9]+)",
    re.I,
)
_TAGS = re.compile(r"<(?:/?[A-Za-z][^>]*|!--[\s\S]*?--)>")
_INVALID_LOCATION = re.compile(r"\.\.|[\\:?\x00-\x1f\x7f-\x9f]|^//")
_STOP_WORDS = frozenset(
    "a an and are can do for how in is it of on or set the to use what with".split()
)
_FIELD_WEIGHTS = (5.0, 2.5, 1.0)
_EXACT_WEIGHT = 6
_SYNONYM_WEIGHT = 0.45
_DOMAIN_SYNONYMS = {
    "显存": ("oom", "vram", "gpu-memory-utilization"),
    "显存溢出": ("oom", "vram", "gpu-memory-utilization"),
    "爆显存": ("oom", "vram", "gpu-memory-utilization"),
    "首字延迟": ("ttft",),
    "吞吐": ("throughput",),
    "分离部署": ("disaggregation", "prefill", "decode"),
    "pd分离": ("disaggregation", "prefill", "decode"),
    "环境变量": ("gpustack_", "environment"),
    "网关": ("gateway", "higress"),
    "追踪": ("tracing", "trace", "tempo"),
    "链路": ("tracing", "trace", "tempo"),
    "压测": ("benchmark",),
    "基准测试": ("benchmark",),
    "量化": ("quantization",),
    "调度": ("scheduling", "placement"),
}
_CACHE_LOCK = Lock()


def _clean(text: str) -> str:
    # Material can insert zero-width word boundaries into Han text.
    return " ".join(html.unescape(_TAGS.sub(" ", text)).replace("\u200b", "").split())


def _normalize(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    for suffix in ("ing", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _tokens(text: str):
    """Yield each indexed term and its span in the source text."""
    for match in _TOKEN.finditer(text):
        start, end = match.span()
        word = match[0].lower()
        if match.lastgroup == "cjk":
            for i, char in enumerate(word):
                yield char, start + i, start + i + 1
                if i + 1 < len(word):
                    yield word[i : i + 2], start + i, start + i + 2
        elif match.lastgroup == "technical":
            yield "=" + " ".join(word.split()), start, end
            for part in re.finditer(r"[a-z0-9]+", word):
                if part[0] not in _STOP_WORDS:
                    yield _normalize(part[0]), start + part.start(), start + part.end()
        elif word not in _STOP_WORDS:
            yield _normalize(word), start, end


@dataclass(frozen=True)
class _Section:
    location: str
    title: str
    category: str
    text: str
    lang: str

    def metadata(self) -> dict:
        return {
            "location": self.location,
            "title": self.title,
            "category": self.category,
            "url": _PREFIXES[self.lang] + self.location,
        }


@dataclass
class _Index:
    sections: dict[str, _Section]
    pages: dict[str, list[_Section]]
    postings: dict[str, dict[str, float]]
    idf: dict[str, float]
    categories: set[str]


_CACHE: dict[tuple[Path, str], tuple[int, int, _Index]] = {}


def _sections(rows: list, lang: str) -> dict[str, _Section]:
    titles = {row["location"]: _clean(row["title"]) for row in rows}
    sections = {}
    for row in rows:
        location = row["location"]
        page, anchor, _ = location.partition("#")
        title = titles[location]
        if anchor and titles.get(page):
            title = f"{titles[page]} > {title}"
        sections[location] = _Section(
            location, title, page.split("/", 1)[0], _clean(row["text"]), lang
        )
    return sections


def _build_index(sections: dict[str, _Section]) -> _Index:
    postings = defaultdict(dict)
    pages = defaultdict(list)
    fields = []
    for section in sections.values():
        page, anchor, _ = section.location.partition("#")
        if anchor:
            pages[page].append(section)
        fields.append(
            [
                Counter(token for token, _, _ in _tokens(value))
                for value in (section.title, section.location, section.text)
            ]
        )

    averages = [
        sum(sum(field.values()) for field in column) / len(sections) or 1
        for column in zip(*fields)
    ]
    for location, row in zip(sections, fields):
        for counts, average, weight in zip(row, averages, _FIELD_WEIGHTS):
            # BM25 with independent field-length normalization (k1=1.2, b=0.75).
            norm = 1.2 * (0.25 + 0.75 * sum(counts.values()) / average)
            for token, count in counts.items():
                scores = postings[token]
                scores[location] = scores.get(location, 0) + (
                    weight * count * 2.2 / (count + norm)
                )
    idf = {
        token: math.log1p((len(sections) - len(scores) + 0.5) / (len(scores) + 0.5))
        for token, scores in postings.items()
    }
    return _Index(
        sections, pages, postings, idf, {s.category for s in sections.values()} - {""}
    )


def _load_index(help_dir: Path, lang: str) -> Optional[_Index]:
    key = help_dir, lang
    root = help_dir / "zh" if lang == "zh" else help_dir
    path = root / "search" / "search_index.json"
    with _CACHE_LOCK:
        try:
            stat = path.stat()
            version = stat.st_mtime_ns, stat.st_size
            cached = _CACHE.get(key)
            if cached and cached[:2] == version:
                return cached[2]
            rows = json.loads(path.read_text(encoding="utf-8"))["docs"]
            index = _build_index(_sections(rows, lang))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            _CACHE.pop(key, None)
            return None
        _CACHE[key] = (*version, index)
        return index


def _synonym_terms(query: str, terms: set[str]) -> set[str]:
    query = "".join(query.lower().split())
    return {
        token
        for phrase, synonyms in _DOMAIN_SYNONYMS.items()
        if phrase in query
        for synonym in synonyms
        for token, _, _ in _tokens(synonym)
    } - terms


def _rank(
    index: _Index,
    terms: set[str],
    category: Optional[str],
    synonyms: set[str],
) -> list:
    scores = defaultdict(float)
    for token in sorted(terms | synonyms):
        weight = index.idf.get(token, 0)
        if token in synonyms:
            weight *= _SYNONYM_WEIGHT
        if token.startswith("="):
            weight *= _EXACT_WEIGHT
        elif len(token) == 1 and _CJK.fullmatch(token):
            weight *= 0.2
        for location, score in index.postings.get(token, {}).items():
            section = index.sections[location]
            if not category or section.category == category:
                scores[location] += score * weight
    return sorted(scores.items(), key=lambda item: -item[1])


def _rank_key(hit: tuple, terms: set[str], synonyms: set[str]) -> tuple:
    location, score, index = hit
    if not synonyms:
        return 0, -score
    # A shared Han character alone is weaker evidence than a domain synonym.
    informative = {term for term in terms if len(term) > 1 or not _CJK.fullmatch(term)}
    original_match = any(
        location in index.postings.get(term, {}) for term in informative
    )
    synonym_match = any(location in index.postings.get(term, {}) for term in synonyms)
    return (0 if original_match else 1 if synonym_match else 2), -score


def _low_relevance(index: _Index, hits: list, terms: set[str]) -> bool:
    if not hits or hits[0][1] < 2.5:
        return True
    location = hits[0][0]
    exact = {token for token in terms if token.startswith("=")}
    if any(location not in index.postings.get(token, {}) for token in exact):
        return True
    informative = {token for token in terms if len(token) > 1}
    matched = sum(location in index.postings.get(token, {}) for token in informative)
    return matched < len(informative) / 2


def _clip(text: str, max_bytes: int) -> str:
    return text.encode("utf-8")[: max(0, max_bytes)].decode("utf-8", errors="ignore")


def _snippet(section: _Section, index: _Index, terms: set[str], budget: int) -> str:
    text = section.text
    best = max(
        ((token, start, end) for token, start, end in _tokens(text) if token in terms),
        key=lambda match: index.idf[match[0]]
        * (_EXACT_WEIGHT if match[0].startswith("=") else 1),
        default=None,
    )
    if best is None:
        return _clip(text[:240], budget)
    _, start, end = best
    match = text[start:end]
    # Give the term priority when the response budget leaves little room for context.
    context = max(0, budget - len(match.encode("utf-8"))) // 2
    before = _clip(text[max(0, start - 120) : start][::-1], context)[::-1]
    after = text[end : end + 120]
    return _clip(before + match + after, budget).strip()


def _json_size(value: dict) -> int:
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))


def _search_payload(hits, terms, indexes, category, limit, budget):
    result = {"available": bool(indexes), "results": []}
    if not indexes:
        result["message"] = _MISSING
    elif category and not hits:
        categories = sorted(set().union(*(index.categories for index in indexes)))
        result["available_categories"] = categories
        while categories and _json_size(result) > budget:
            categories.pop()
    if _json_size(result) > budget:
        result.pop("message", None)
        result.pop("available_categories", None)
    if _json_size(result) > budget:
        return {}

    picked = []
    seen = set()
    for location, _, index in hits:
        if location in seen:
            continue
        section = index.sections[location]
        row = {**section.metadata(), "snippet": "", "lang": section.lang}
        result["results"].append(row)
        if _json_size(result) + 24 * len(result["results"]) > budget:
            result["results"].pop()
            continue
        seen.add(location)
        picked.append((section, index, row))
        if len(picked) == limit:
            break
    for i, (section, index, row) in enumerate(picked):
        remaining = budget - _json_size(result)
        snippet = _snippet(section, index, terms, remaining // (len(picked) - i))
        row["snippet"] = snippet
        while snippet and _json_size(result) > budget:
            snippet = snippet[:-1]
            row["snippet"] = snippet
    return result


def search_docs(
    query: str,
    *,
    category: Optional[str] = None,
    lang: Optional[str] = None,
    limit: int = 5,
    max_response_bytes: int = 1024,
    help_dir: Optional[Path] = None,
) -> dict:
    """Rank matching sections and return a bounded UTF-8 JSON result."""
    help_dir = (help_dir or _HELP_DIR).resolve()
    lang = lang or ("zh" if _CJK.search(query) else "en")
    category = category.strip().lower() if category else None
    terms = {token for token, _, _ in _tokens(query)}
    synonyms = _synonym_terms(query, terms)
    indexes = []
    hits = []
    index = _load_index(help_dir, lang) if lang in _PREFIXES else None
    if index is not None:
        indexes.append(index)
        hits.extend((*hit, index) for hit in _rank(index, terms, category, synonyms))
    if lang == "zh" and (index is None or _low_relevance(index, hits, terms)):
        if english := _load_index(help_dir, "en"):
            indexes.append(english)
            hits.extend(
                (*hit, english) for hit in _rank(english, terms, category, synonyms)
            )
    hits.sort(key=lambda hit: _rank_key(hit, terms, synonyms))
    return _search_payload(
        hits,
        terms | synonyms,
        indexes,
        category,
        min(5, max(1, limit)),
        max_response_bytes,
    )


def read_doc(
    location: str,
    *,
    lang: Optional[str] = None,
    max_bytes: int = 3072,
    help_dir: Optional[Path] = None,
) -> dict:
    """Read the indexed section for a relative location or a local help URL."""
    decoded = unquote(location)
    if _INVALID_LOCATION.search(decoded) or _INVALID_LOCATION.search(location):
        return {"available": False, "error": "Invalid documentation location."}
    for language, prefix in reversed(_PREFIXES.items()):
        if location.startswith(prefix):
            location = location[len(prefix) :]
            lang = language
            break
    location = location.lstrip("/")
    help_dir = (help_dir or _HELP_DIR).resolve()
    available = False
    for language in (lang,) if lang else ("en", "zh"):
        if (
            language not in _PREFIXES
            or (index := _load_index(help_dir, language)) is None
        ):
            continue
        available = True
        section = index.sections.get(location) or index.sections.get(unquote(location))
        if section is None:
            continue
        content = _clip(section.text, max_bytes)
        page = section.location.partition("#")[0]
        return {
            "available": True,
            **section.metadata(),
            "content": content,
            "truncated": content != section.text,
            "next_sections": [
                {"location": sibling.location, "title": sibling.title}
                for sibling in index.pages.get(page, [])
                if sibling != section
            ][:5],
        }
    return {
        "available": available,
        "error": "Documentation section not found." if available else _MISSING,
    }


async def search_docs_async(
    query: str,
    *,
    category: Optional[str] = None,
    lang: Optional[str] = None,
    limit: int = 5,
    max_response_bytes: int = 1024,
    help_dir: Optional[Path] = None,
) -> dict:
    """Search documentation with index I/O and ranking off the event loop."""
    return await run_in_threadpool(
        search_docs,
        query,
        category=category,
        lang=lang,
        limit=limit,
        max_response_bytes=max_response_bytes,
        help_dir=help_dir,
    )


async def read_doc_async(
    location: str,
    *,
    lang: Optional[str] = None,
    max_bytes: int = 3072,
    help_dir: Optional[Path] = None,
) -> dict:
    """Read documentation with path resolution and index I/O off the event loop."""
    return await run_in_threadpool(
        read_doc, location, lang=lang, max_bytes=max_bytes, help_dir=help_dir
    )
