"""Filter visible assistant text and stream through the authorized inference route."""

import asyncio
import re
from collections.abc import Awaitable, Callable

import httpx
import httpx2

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


def upstream_error(
    status: int | None, error: object = None
) -> ServiceUnavailableException:
    fields = error if isinstance(error, dict) else {}
    if (
        fields.get("param") == "input_tokens"
        or fields.get("code") == "context_length_exceeded"
    ):
        return ServiceUnavailableException(
            message=(
                "The request exceeded the model's context limit. "
                "Reduce the message history or shorten the request, then retry."
            ),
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


class _PlatformResponseBody(httpx2.AsyncByteStream):
    def __init__(self, response: httpx.Response):
        self.response = response

    async def __aiter__(self):
        try:
            async for chunk in self.response.aiter_raw():
                yield chunk
        except httpx.TransportError as exc:
            raise _platform_transport_error(exc) from None

    async def aclose(self):
        await self.response.aclose()


def _platform_transport_error(exc: httpx.TransportError) -> httpx2.TransportError:
    if isinstance(exc, httpx.TimeoutException):
        return httpx2.ReadTimeout("The authorized inference route timed out")
    return httpx2.ReadError("The authorized inference route connection failed")


class PlatformModelTransport(httpx2.AsyncBaseTransport):
    """Bridge the SDK to the existing ASGI client with its request auth intact."""

    def __init__(self, api: httpx.AsyncClient):
        self.api = api

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        # The platform client supplies its own cookie, bearer token and tenant.
        # SDK defaults must never override the platform client's headers.
        loopback = self.api.build_request(
            "POST",
            "/v1/chat/completions",
            headers={"content-type": "application/json"},
            content=await request.aread(),
        )
        try:
            response = await self.api.send(loopback, stream=True)
        except httpx.TransportError as exc:
            raise _platform_transport_error(exc) from None
        return httpx2.Response(
            response.status_code,
            headers=response.headers.raw,
            stream=_PlatformResponseBody(response),
        )
