import gzip
import hashlib
import io
import logging
import os
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Optional

import yaml
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

router = APIRouter()
logger = logging.getLogger(__name__)

_SKILL_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_AGENT_SKILLS_PREFIX = "/.well-known/agent-skills"
_LEGACY_SKILLS_PREFIX = "/.well-known/skills"
_CACHE_HEADERS = {"Cache-Control": "public, no-cache"}


@dataclass(frozen=True)
class _Skill:
    description: str
    files: Mapping[str, bytes]
    archive: bytes
    digest: str
    wrapped_archive: bytes


def _parse_description(content: bytes, name: str) -> Optional[str]:
    try:
        lines = content.decode("utf-8-sig").splitlines()
        if not lines or lines[0] != "---":
            return None
        metadata = yaml.safe_load("\n".join(lines[1 : lines.index("---", 1)]))
    except (ValueError, yaml.YAMLError):
        return None

    if not isinstance(metadata, dict) or metadata.get("name") != name:
        return None
    description = metadata.get("description")
    if (
        isinstance(description, str)
        and description.strip()
        and len(description) <= 1024
    ):
        return description
    return None


def _is_hidden(name: str) -> bool:
    return name.startswith(".") or name == "__pycache__"


def _collect_files(directory: Path, skill_md: bytes) -> Mapping[str, bytes]:
    files = {"SKILL.md": skill_md}
    for current, directories, filenames in os.walk(directory, followlinks=False):
        directories[:] = sorted(name for name in directories if not _is_hidden(name))
        for filename in sorted(filenames):
            if _is_hidden(filename):
                continue
            path = Path(current) / filename
            relative = path.relative_to(directory).as_posix()
            if relative != "SKILL.md" and not path.is_symlink() and path.is_file():
                files[relative] = path.read_bytes()
    return MappingProxyType(files)


def _build_archive(files: Mapping[str, bytes], prefix: str = "") -> bytes:
    buffer = io.BytesIO()
    # USTAR keeps the archive readable by clients without PAX support.
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for path, content in files.items():
            entry = tarfile.TarInfo(prefix + path)
            entry.size = len(content)
            entry.mtime = entry.uid = entry.gid = 0
            entry.mode = 0o644
            archive.addfile(entry, io.BytesIO(content))
    return gzip.compress(buffer.getvalue(), mtime=0)


def _load_skill(directory: Path) -> Optional[_Skill]:
    skill_md = directory / "SKILL.md"
    if skill_md.is_symlink() or not skill_md.is_file():
        return None
    content = skill_md.read_bytes()
    description = _parse_description(content, directory.name)
    if description is None:
        return None

    files = _collect_files(directory, content)
    archive = _build_archive(files)
    return _Skill(
        description=description,
        files=files,
        archive=archive,
        digest=f"sha256:{hashlib.sha256(archive).hexdigest()}",
        wrapped_archive=_build_archive(files, prefix=f"{directory.name}/"),
    )


def _load_catalog(package_dir: Path) -> Mapping[str, _Skill]:
    catalog = {}
    root = package_dir / "skills"
    if root.is_symlink() or not root.is_dir():
        checkout = package_dir.parent
        # The source fallback must stay out of sibling site-packages data.
        if not (checkout / "pyproject.toml").is_file():
            return MappingProxyType(catalog)
        root = checkout / "skills"
        if root.is_symlink() or not root.is_dir():
            return MappingProxyType(catalog)

    for directory in sorted(root.iterdir()):
        name = directory.name
        if len(name) > 64 or not _SKILL_NAME.fullmatch(name):
            continue
        if directory.is_symlink() or not directory.is_dir():
            continue
        try:
            skill = _load_skill(directory)
        except (OSError, ValueError) as error:
            logger.warning("Could not bundle skill %s: %s", name, error)
            continue
        if skill is not None:
            catalog[name] = skill
    return MappingProxyType(catalog)


# Snapshot the bundle once so request paths can only address indexed bytes.
_CATALOG = _load_catalog(Path(__file__).resolve().parents[1])


def _get_skill(name: str) -> _Skill:
    skill = _CATALOG.get(name)
    if skill is None:
        raise HTTPException(status_code=404)
    return skill


@router.get(f"{_AGENT_SKILLS_PREFIX}/index.json")
async def get_agent_skills_index() -> dict:
    return {
        "$schema": "https://schemas.agentskills.io/discovery/0.2.0/schema.json",
        "skills": [
            {
                "name": name,
                "type": "archive",
                "description": skill.description,
                "url": f"{_AGENT_SKILLS_PREFIX}/{name}.tar.gz",
                "digest": skill.digest,
            }
            for name, skill in _CATALOG.items()
        ],
    }


@router.get(f"{_AGENT_SKILLS_PREFIX}/{{name}}.tar.gz", response_class=Response)
async def get_agent_skill_archive(name: str) -> Response:
    return Response(
        _get_skill(name).archive, media_type="application/gzip", headers=_CACHE_HEADERS
    )


@router.get(f"{_LEGACY_SKILLS_PREFIX}/index.json")
async def get_skills_index() -> dict:
    return {
        "skills": [
            {"name": name, "description": skill.description, "files": list(skill.files)}
            for name, skill in _CATALOG.items()
        ]
    }


@router.get(
    f"{_LEGACY_SKILLS_PREFIX}/{{name}}/{{file_path:path}}", response_class=Response
)
async def get_skill_file(name: str, file_path: str) -> Response:
    content = _get_skill(name).files.get(file_path)
    if content is None:
        raise HTTPException(status_code=404)
    media_type = (
        "text/markdown" if file_path.endswith(".md") else "application/octet-stream"
    )
    return Response(content, media_type=media_type, headers=_CACHE_HEADERS)


@router.get("/skills/{name}.tar.gz", response_class=Response)
async def download_skill_archive(name: str) -> Response:
    return Response(
        _get_skill(name).wrapped_archive,
        media_type="application/gzip",
        headers={
            **_CACHE_HEADERS,
            "Content-Disposition": f'attachment; filename="{name}.tar.gz"',
        },
    )
