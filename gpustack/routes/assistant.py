import asyncio
import json
import logging
from pathlib import Path
import traceback
from typing import Annotated, Optional

from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import StreamingResponse

from gpustack.api.exceptions import ForbiddenException, HTTPException
from gpustack.routes.model_provider import (
    _assert_provider_egress_allowed,
    _is_provider_default_endpoint,
)
from gpustack.schemas.assistant import (
    AssistantChatRequest,
    AssistantChatResponse,
    AssistantDeployment,
    AssistantMentions,
    AssistantModel,
    AssistantModels,
)
from gpustack.schemas.model_provider import ModelProvider
from gpustack.server.assistant import Assistant, get_selected_provider
from gpustack.server.deps import TenantContextDep

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/models", response_model=AssistantModels)
async def list_assistant_models(
    request: Request, ctx: TenantContextDep
) -> AssistantModels:
    return await Assistant(request, ctx).list_models(
        allow_direct_provider=_allows_direct_provider(request)
    )


@router.get("/mentions", response_model=AssistantMentions)
async def list_assistant_mentions(
    request: Request,
    ctx: TenantContextDep,
    q: Annotated[Optional[str], Query(max_length=80)] = None,
) -> AssistantMentions:
    return await Assistant(request, ctx).list_mentions(q)


async def _resolve_selection(
    request: Request, assistant: Assistant, selection: AssistantModel
):
    if isinstance(selection, AssistantDeployment):
        await assistant.validate_deployment(selection)
        return selection
    if not _allows_direct_provider(request):
        raise ForbiddenException(
            message="A model-restricted API key cannot use a provider directly"
        )
    provider = await get_selected_provider(assistant.ctx, selection)
    await _check_provider_egress(provider)
    return provider


def _allows_direct_provider(request: Request) -> bool:
    api_key = getattr(request.state, "api_key", None)
    return not (api_key and api_key.allowed_model_names)


async def _check_provider_egress(provider: ModelProvider) -> None:
    endpoint, _ = provider.config.get_chat_url()
    await _assert_provider_egress_allowed(
        None if _is_provider_default_endpoint(provider.config, endpoint) else endpoint,
        provider.proxy_url,
    )


@router.post("/test", status_code=204)
async def test_assistant_model(
    request: Request, ctx: TenantContextDep, selection: AssistantModel
) -> Response:
    assistant = Assistant(request, ctx)
    target = await _resolve_selection(request, assistant, selection)
    await assistant.test_model(target, selection.model)
    return Response(status_code=204)


@router.post(
    "/chat", response_model=AssistantChatResponse, response_model_exclude_unset=True
)
async def chat_with_assistant(
    request: Request, ctx: TenantContextDep, chat: AssistantChatRequest
) -> AssistantChatResponse:
    assistant = Assistant(request, ctx)
    target, model = await _chat_target(request, assistant, chat)
    task = asyncio.create_task(assistant.chat(target, model, chat))
    try:
        while not task.done():
            await asyncio.wait({task}, timeout=0.1)
            if not task.done() and await request.is_disconnected():
                return Response(status_code=499)
        return await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def _chat_target(request, assistant, chat):
    target = await _resolve_selection(request, assistant, chat.selection)
    return target, chat.selection.model


def _stream_failure_frames(exc: BaseException) -> list[str]:
    # Exception strings can contain upstream bodies, user input or SQL
    # parameters. Log exception types and frame locations without values.
    frames = traceback.extract_tb(exc.__traceback__)
    stack = [
        type(exc).__name__,
        *(
            f"{Path(frame.filename).name}:{frame.lineno}:{frame.name}"
            for frame in frames
        ),
    ]

    if isinstance(exc, BaseExceptionGroup):
        for cause in exc.exceptions[:3]:
            stack.extend(_stream_failure_frames(cause))
    return stack


@router.post("/chat/stream")
async def stream_assistant_chat(
    request: Request, ctx: TenantContextDep, chat: AssistantChatRequest
):
    assistant = Assistant(request, ctx)
    target, model = await _chat_target(request, assistant, chat)

    async def events():
        queue = asyncio.Queue(maxsize=8)

        async def emit(event, data):
            await queue.put({"type": event, "data": data})

        async def run():
            try:
                reply = await assistant.chat(target, model, chat, emit)
                await emit("done", reply.model_dump(mode="json", exclude_unset=True))
            except HTTPException as exc:
                details = exc.details or {}
                logger.info(
                    "Assistant stream failed status=%s category=%s upstream_status=%s stack=%s",
                    exc.status_code,
                    details.get("code"),
                    details.get("upstream_status"),
                    _stream_failure_frames(exc.__cause__ or exc),
                )
                await emit("error", exc.message)
            except Exception as exc:
                logger.error(
                    "Assistant stream internal error stack=%s",
                    _stream_failure_frames(exc),
                )
                await emit(
                    "error", "An internal error interrupted the assistant request."
                )

        task = asyncio.create_task(run())
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=1)
                except TimeoutError:
                    if await request.is_disconnected() or task.done():
                        return
                    yield ": keep-alive\n\n"
                    continue
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                if event["type"] in ("done", "error"):
                    return
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
