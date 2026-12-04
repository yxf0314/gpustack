from typing import Any, Annotated, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

from gpustack.schemas.models import ModelCreate

DEFAULT_CONTEXT_MESSAGES = 10
MAX_CONTEXT_MESSAGES = 100
DEFAULT_TOOL_ROUNDS = 8
MAX_TOOL_ROUNDS = 12
MAX_IMAGE_URL_LENGTH = 2_800_000


class AssistantConfig(BaseModel):
    enabled: bool
    model: Optional[str]


class AssistantDeployment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["deployment"]
    model_id: int = Field(gt=0)
    model: str = Field(min_length=1, max_length=256)


class AssistantProviderModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["provider"]
    provider_id: int = Field(gt=0)
    model: str = Field(min_length=1, max_length=256)


AssistantModel = Annotated[
    Union[AssistantDeployment, AssistantProviderModel], Field(discriminator="source")
]


class AssistantProviderOption(BaseModel):
    id: int
    name: str
    models: List[str]


class AssistantModels(BaseModel):
    deployments: List[AssistantDeployment]
    providers: List[AssistantProviderOption]


class AssistantContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: Optional[str] = Field(default=None, max_length=256)
    title: Optional[str] = Field(default=None, max_length=160)
    model_id: Optional[int] = Field(default=None, gt=0)
    resource: Optional[Literal["model", "instance", "worker"]] = None
    resource_id: Optional[int] = Field(default=None, gt=0)
    name: Optional[str] = Field(default=None, max_length=160)
    tab: Optional[str] = Field(default=None, max_length=80)
    selected: Optional[str] = Field(default=None, max_length=160)
    excerpt: Optional[str] = Field(default=None, max_length=2000)
    deployment_id: Optional[int] = Field(default=None, gt=0)


class AssistantLogEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instance_id: int = Field(gt=0)
    excerpt: str = Field(min_length=1, max_length=2000)
    captured_at: str = Field(max_length=40)
    container: Optional[str] = Field(default=None, max_length=160)
    restart: Optional[str] = Field(default=None, max_length=160)


class AssistantOperationReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: int = Field(gt=0)
    operation: str = Field(min_length=1, max_length=48)
    state: str = Field(min_length=1, max_length=48)


class AssistantMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(max_length=12000)
    evidence: Optional[AssistantLogEvidence] = None
    receipt: Optional[AssistantOperationReceipt] = None
    images: List[
        Annotated[
            str,
            Field(
                max_length=MAX_IMAGE_URL_LENGTH,
                pattern=r"^data:image/(png|jpeg|webp|gif);base64,[A-Za-z0-9+/]+={0,2}$",
            ),
        ]
    ] = Field(default_factory=list, max_length=4)

    @model_validator(mode="after")
    def validate_content(self):
        if self.role == "assistant" and (self.images or self.evidence):
            raise ValueError("Attachments must be attached to a user message")
        if self.role != "assistant" and self.receipt:
            raise ValueError("Operation receipts belong to assistant messages")
        if not self.content.strip() and not self.images:
            raise ValueError("A message needs text or an image")
        return self


class AssistantChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    messages: List[AssistantMessage] = Field(min_length=1)
    context: Optional[AssistantContext] = None
    selection: Optional[AssistantModel] = None
    max_tool_rounds: int = Field(default=DEFAULT_TOOL_ROUNDS, ge=1, le=MAX_TOOL_ROUNDS)

    context_messages: int = Field(
        default=DEFAULT_CONTEXT_MESSAGES, strict=True, ge=1, le=MAX_CONTEXT_MESSAGES
    )

    @property
    def message_window(self) -> List[AssistantMessage]:
        return self.messages[-self.context_messages :]

    @model_validator(mode="after")
    def validate_image_budget(self):
        if sum(
            len(image) for message in self.message_window for image in message.images
        ) > (4 * MAX_IMAGE_URL_LENGTH):
            raise ValueError("Images exceed the conversation attachment limit")
        return self


class AssistantAction(BaseModel):
    type: Literal["deploy_model"] = "deploy_model"
    title: str
    description: str
    payload: ModelCreate
    evaluation_error: Optional[str] = None


class AssistantParameterChange(BaseModel):
    role: Optional[str] = None
    flag: str
    before: List[str]
    after: List[str]


class AssistantModelAction(BaseModel):
    type: Literal[
        "update_model", "scale_model", "restart_model", "delete_model", "rollback_model"
    ]
    model_id: int
    model_name: str
    before: dict[str, Any]
    after: dict[str, Any]
    patch: Optional[dict[str, Any]] = None
    expected_updated_at: Optional[str] = None
    can_restart: bool = False
    resume_replicas: Optional[int] = None
    parameter_changes: Optional[List[AssistantParameterChange]] = None
    revision: Optional[int] = None
    current_revision: Optional[int] = None
    changed_fields: List[str] = Field(default_factory=list)


class AssistantSource(BaseModel):
    name: str
    summary: str


class AssistantChatResponse(BaseModel):
    message: str
    actions: List[Union[AssistantAction, AssistantModelAction]]
    sources: List[AssistantSource]
    notice: Optional[
        Literal["tool_budget", "truncated", "protocol_error", "upstream_error"]
    ] = None
