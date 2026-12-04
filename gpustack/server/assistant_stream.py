"""Decode provider SSE without forwarding reasoning or unfinished tool calls."""

import asyncio
import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable

import httpx

from gpustack.api.exceptions import ServiceUnavailableException

Emit = Callable[[str, object], Awaitable[None]]

TOOL_MARKUP = re.compile(
    r"<\s*(?:[|｜]+\s*/?\s*D(?:S(?:M(?:L)?)?)?|/?(?:tool_calls?|function_calls|invoke)\b)",
    re.IGNORECASE,
)
_THINK = re.compile(r"^<\s*/?\s*(?:think|thinking|reasoning)\s*>$", re.I)


class VisibleText:
    def __init__(self, emit: Emit):
        self.emit = emit
        self.pending = ""
        self.parts = []
        self.thinking = False
        self.markup = False

    async def add(self, text: str):
        if self.markup:
            return
        self.pending += text
        while self.pending:
            start = self.pending.find("<")
            if start < 0:
                await self._visible(self.pending)
                self.pending = ""
                return
            await self._visible(self.pending[:start])
            self.pending = self.pending[start:]
            if TOOL_MARKUP.match(self.pending):
                self.markup = True
                self.pending = ""
                return
            end = self.pending.find(">")
            if end < 0:
                if len(self.pending) > 256:
                    self.pending = ""
                return
            tag = self.pending[: end + 1]
            self.pending = self.pending[end + 1 :]
            if _THINK.fullmatch(tag):
                self.thinking = not tag.lstrip("< ").startswith("/")
            else:
                await self._visible(tag)

    async def finish(self):
        pending = self.pending.lstrip("< ").lstrip("/").lstrip().lower()
        if (
            pending
            and not any(
                name.startswith(pending)
                for name in (
                    "think",
                    "thinking",
                    "reasoning",
                    "tool_call",
                    "tool_calls",
                    "invoke",
                    "function_calls",
                )
            )
            and not self.markup
        ):
            await self._visible(self.pending)
        self.pending = ""

    async def _visible(self, text):
        if text and not self.thinking:
            self.parts.append(text)
            await self.emit("text", text)

    @property
    def content(self):
        return "".join(self.parts)


async def sse_data(response: httpx.Response) -> AsyncIterator[str]:
    if not response.headers.get("content-type", "").startswith("text/event-stream"):
        raise ValueError("Expected event stream")
    data = []
    async for line in response.aiter_lines():
        if not line and data:
            yield "\n".join(data)
            data.clear()
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
    if data:
        raise ValueError("Incomplete stream event")


def upstream_error(
    status: int | None, error: object = None
) -> ServiceUnavailableException:
    fields = error if isinstance(error, dict) else {}
    if (
        fields.get("param") == "input_tokens"
        or fields.get("code") == "context_length_exceeded"
    ):
        return ServiceUnavailableException(
            message="The request exceeded the model's context limit. Reduce the message history or shorten the request, then retry.",
            details={"code": "context_limit", "upstream_status": status},
        )
    if status is None:
        return ServiceUnavailableException(
            message="The model reported an error during streaming.",
            details={"code": "upstream_stream"},
        )
    return ServiceUnavailableException(
        message=f"The model request failed. Upstream HTTP {status}.",
        details={"code": "upstream_http", "upstream_status": status},
    )


async def read_openai(response, visible: VisibleText) -> tuple[dict, dict]:
    calls = {}
    replay = {"role": "assistant"}
    raw_text = []
    reason = None
    async for data in sse_data(response):
        if data == "[DONE]":
            break
        event = json.loads(data)
        if "error" in event:
            raise upstream_error(None, event.get("error"))
        choices = event.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        delta = choice.get("delta") or {}
        reason = choice.get("finish_reason") or reason
        if delta.get("content"):
            raw_text.append(delta["content"])
            await visible.add(delta["content"])
        for key in ("reasoning_content", "reasoning_details"):
            if delta.get(key):
                replay[key] = replay.get(key, type(delta[key])()) + delta[key]
        for fragment in delta.get("tool_calls") or []:
            call = calls.setdefault(
                fragment["index"],
                {
                    "type": "function",
                    "id": "",
                    "function": {"name": "", "arguments": ""},
                },
            )
            call["id"] += fragment.get("id") or ""
            function = fragment.get("function") or {}
            for key in ("name", "arguments"):
                call["function"][key] += function.get(key) or ""
    if not reason:
        raise ValueError("Missing finish reason")
    await visible.finish()
    replay["content"] = "".join(raw_text) or None
    if calls:
        replay["tool_calls"] = [calls[index] for index in sorted(calls)]
    return {
        "finish_reason": reason,
        "tool_calls": replay.get("tool_calls"),
        "content": visible.content,
        "tool_markup": visible.markup,
    }, replay


async def read_claude(response, visible: VisibleText) -> tuple[list, str]:
    blocks = {}
    fragments = {}
    closed = set()
    reason = None
    async for data in sse_data(response):
        event = json.loads(data)
        kind = event["type"]
        index = event.get("index")
        if kind == "error":
            raise upstream_error(None, event.get("error"))
        if kind == "content_block_start":
            blocks[index] = event["content_block"].copy()
            if blocks[index]["type"] == "text":
                await visible.add(blocks[index]["text"])
        elif kind == "content_block_delta":
            delta = event["delta"]
            key = {
                "text_delta": "text",
                "thinking_delta": "thinking",
                "signature_delta": "signature",
            }.get(delta["type"])
            if key:
                blocks[index][key] = blocks[index].get(key, "") + delta[key]
                if key == "text":
                    await visible.add(delta[key])
            elif delta["type"] == "input_json_delta":
                fragments.setdefault(index, []).append(delta["partial_json"])
        elif kind == "content_block_stop":
            if index in fragments:
                blocks[index]["input"] = json.loads("".join(fragments.pop(index)))
            closed.add(index)
        elif kind == "message_delta":
            reason = event["delta"].get("stop_reason") or reason
        elif kind == "message_stop":
            if reason and closed == set(blocks):
                await visible.finish()
                return [blocks[index] for index in sorted(blocks)], reason
            break
    raise ValueError("Incomplete Claude stream")


class _ASGIBody(httpx.AsyncByteStream):
    def __init__(self, task, queue):
        self.task = task
        self.queue = queue

    async def __aiter__(self):
        while True:
            chunk = await self.queue.get()
            if chunk is None:
                await self.task
                return
            yield chunk

    async def aclose(self):
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)


class StreamingASGITransport(httpx.ASGITransport):
    """Loopback to the authorized inference route, with bounded backpressure."""

    async def handle_async_request(self, request):
        url = request.url
        queue = asyncio.Queue(maxsize=1)
        started = asyncio.get_running_loop().create_future()
        body = await request.aread()
        received = False

        async def receive():
            nonlocal received
            if not received:
                received = True
                return {"type": "http.request", "body": body, "more_body": False}
            await asyncio.Future()

        async def send(message):
            if message["type"] == "http.response.start":
                started.set_result((message["status"], message.get("headers", [])))
            elif message["type"] == "http.response.body" and message.get("body"):
                await queue.put(message["body"])

        async def serve():
            try:
                await self.app(
                    {
                        "type": "http",
                        "asgi": {"version": "3.0", "spec_version": "2.4"},
                        "http_version": "1.1",
                        "method": request.method,
                        "headers": [
                            (key.lower(), value) for key, value in request.headers.raw
                        ],
                        "scheme": url.scheme,
                        "path": url.path,
                        "raw_path": url.raw_path.split(b"?", 1)[0],
                        "query_string": url.query,
                        "server": (url.host, url.port),
                        "client": self.client,
                        "root_path": self.root_path,
                    },
                    receive,
                    send,
                )
            except Exception as exc:
                if not started.done():
                    started.set_exception(exc)
                    return
                raise
            finally:
                if (
                    started.done()
                    and not started.cancelled()
                    and not asyncio.current_task().cancelling()
                ):
                    await queue.put(None)

        task = asyncio.create_task(serve())
        stream = _ASGIBody(task, queue)
        try:
            status, headers = await started
        except BaseException:
            await stream.aclose()
            raise
        return httpx.Response(status, headers=headers, stream=stream)
