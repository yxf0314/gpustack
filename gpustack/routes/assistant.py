from fastapi import APIRouter, Request

from gpustack.api.exceptions import ServiceUnavailableException
from gpustack.schemas.assistant import (
    AssistantChatRequest,
    AssistantChatResponse,
    AssistantConfig,
)
from gpustack.server.assistant import Assistant, get_assistant_provider
from gpustack.server.deps import TenantContextDep

router = APIRouter()


@router.get("/config", response_model=AssistantConfig)
async def get_assistant_config(
    request: Request, ctx: TenantContextDep
) -> AssistantConfig:
    config = request.app.state.server_config
    provider = await get_assistant_provider(config, ctx)
    return AssistantConfig(
        enabled=provider is not None,
        model=config.assistant_model if provider is not None else None,
    )


@router.post(
    "/chat", response_model=AssistantChatResponse, response_model_exclude_unset=True
)
async def chat_with_assistant(
    request: Request, ctx: TenantContextDep, chat: AssistantChatRequest
) -> AssistantChatResponse:
    config = request.app.state.server_config
    provider = await get_assistant_provider(config, ctx)
    if provider is None:
        raise ServiceUnavailableException(message="Assistant is unavailable")
    return await Assistant(request, ctx).chat(provider, config.assistant_model, chat)
