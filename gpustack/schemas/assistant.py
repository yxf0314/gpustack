from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from gpustack.schemas.models import ModelCreate


class AssistantConfig(BaseModel):
    enabled: bool
    model: Optional[str]


class AssistantMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)


class AssistantContext(BaseModel):
    path: Optional[str] = Field(default=None, max_length=256)
    model_id: Optional[int] = Field(default=None, gt=0)


class AssistantChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    messages: List[AssistantMessage] = Field(min_length=1)
    context: Optional[AssistantContext] = None


class AssistantAction(BaseModel):
    type: Literal["deploy_model"] = "deploy_model"
    title: str
    description: str
    payload: ModelCreate


class AssistantSource(BaseModel):
    name: str
    summary: str


class AssistantChatResponse(BaseModel):
    message: str
    actions: List[AssistantAction]
    sources: List[AssistantSource]
