"""Authorized GPUStack operations and request state for assistant tools."""

import asyncio
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import partial
from typing import List, Literal, Optional, Union
from urllib.parse import urlsplit

import httpx
from fastapi import Request
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from sqlmodel import select

from gpustack.api.exceptions import BadRequestException
from gpustack.api.tenant import TenantContext
from gpustack.routes.benchmarks import _validate_load_config
from gpustack.schemas.assistant import (
    AssistantAction,
    AssistantBenchmarkAction,
    AssistantChatRequest,
    AssistantChoice,
    AssistantChoiceOption,
    AssistantContext,
    AssistantMention,
    AssistantMentionCatalog,
    AssistantMentionDeployment,
    AssistantMentionWorker,
    AssistantMentions,
    AssistantModelAction,
    AssistantDeployment,
    AssistantQuestion,
    AssistantQuestionOption,
    AssistantSource,
)
from gpustack.schemas.benchmark import BenchmarkCreate, DATASET_RANDOM
from gpustack.schemas.cache_services import CacheServiceStateEnum
from gpustack.schemas.inference_backend import canonical_builtin_backend_name
from gpustack.schemas.model_provider import BaseProviderConfig, OpenAIConfig
from gpustack.schemas.model_revisions import ModelRevision
from gpustack.schemas.models import (
    BackendEnum,
    GPUSelector,
    Model,
    ModelCreate,
    ModelInstanceStateEnum,
    ModelStateEnum,
    ModelUpdate,
    PDModeEnum,
    SourceEnum,
    is_audio_model,
    is_embedding_model,
    is_image_or_video_model,
    is_llm_model,
    is_reranker_model,
)
from gpustack.schemas.pd_modes import PDRouter, PDRouterProtocolEnum
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.server import (
    assistant_diagnosis,
    assistant_docs,
    assistant_optimization,
    assistant_router,
    assistant_source,
    assistant_system_diagnosis,
    assistant_tracing,
)
from gpustack.server.assistant_config import (
    PARAMETER_DESCRIPTION,
    DeploymentEdits,
    ParameterEdits,
    _patch_parameters,
    clear_switched_backend_fields,
    compose_model_edits,
    describe_parameter_changes,
    mask_model_env,
    merge_deployment_parameters,
)
from gpustack.server.assistant_guides import DEPLOYMENT_GUIDES, DeploymentGuideTopic
from gpustack.server.assistant_stream import StreamingASGITransport
from gpustack.server.db import async_session
from gpustack.server.model_revisions import REVISION_FIELDS
from gpustack.topology.tree import NODE_LAYER
from gpustack.utils.command import find_last_int_parameter
from gpustack.utils.gpu import make_gpu_id
from gpustack.utils.model_catalog import match_compute_capability
from gpustack.validation.pd.roles import validate_pd_cache_provider

_MEMORY_FRACTION_FLAGS = {
    "vllm": "--gpu-memory-utilization",
    "vllm-ascend": "--gpu-memory-utilization",
    "sglang": "--mem-fraction-static",
}
_ACTION_RECEIPT = re.compile(
    r"请求已受理|操作(?:已确认|已执行|成功)|"
    r"(?:删除模型|重启模型|更新模型配置|回滚模型|扩缩容).{0,40}已(?:确认|执行|完成)|"
    r"(?:压测|基准测试|跑分)(?:已经|已)(?:开始|启动|运行)|"
    r"\bbenchmark (?:has (?:been )?|was )?(?:started|launched)\b|"
    r"\b(?:request accepted|action completed|the change was already made|"
    r"successfully (?:deployed|deleted|restarted|rolled back|updated))\b",
    re.IGNORECASE,
)
_GIB = 1024**3
_CATALOG_CATEGORIES = {
    "llm",
    "embedding",
    "reranker",
    "image",
    "speech_to_text",
    "text_to_speech",
    "video",
}
_CATALOG_PAGE_SIZE = 12
_CATALOG_BROWSE_NEXT_ACTION = (
    "Only a partial page of the catalog is shown. Do not conclude that a model "
    "type is absent. Call search_catalog with a task or model keyword (for example "
    "'ocr', 'vision', or 'coder'), or request the next page."
)
_CATALOG_NEXT_ACTION = (
    "If the user has not chosen a specific model, call ask_user_questions with the "
    "top 3-4 options that fit the cluster's GPUs (allow_other=true)."
)


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _DeploymentStatus(_Arguments):
    model_id: Optional[int] = Field(default=None, gt=0)
    search: Optional[str] = Field(
        default=None, max_length=120, description="Optional model name search filter."
    )


class _CatalogSearch(_Arguments):
    search: Optional[str] = Field(default=None, max_length=80)
    categories: Optional[str] = Field(default=None, max_length=40)
    page: int = Field(default=1, ge=1, le=20)

    @field_validator("categories", mode="before")
    @classmethod
    def normalize_categories(cls, value):
        return (value.strip().lower() or None) if isinstance(value, str) else value

    @field_validator("search", mode="before")
    @classmethod
    def normalize_search(cls, value):
        return (value.strip() or None) if isinstance(value, str) else value


class _ClusterFilter(_Arguments):
    cluster_id: Optional[int] = Field(default=None, gt=0)


class _Resources(_ClusterFilter):
    deployable_only: bool = False


class _CatalogSpecs(_ClusterFilter):
    model_set_id: int = Field(gt=0)


class _ClusterTarget(_Arguments):
    cluster_id: int = Field(gt=0)


class _PDResolution(_ClusterTarget):
    backend: Optional[str] = None
    vendor: Optional[str] = None


class _BackendLookup(_ClusterFilter):
    backend_name: Optional[str] = None


class _ModelFiles(_Arguments):
    search: Optional[str] = None
    worker_id: Optional[int] = Field(default=None, gt=0)


class _DeploymentGuide(_Arguments):
    topic: DeploymentGuideTopic


class _DocsSearch(_Arguments):
    query: str = Field(min_length=1, max_length=512)
    category: Optional[str] = Field(default=None, max_length=80)
    lang: Optional[Literal["en", "zh"]] = None
    limit: int = 5


class _DocRead(_Arguments):
    location: str = Field(max_length=512)
    lang: Optional[Literal["en", "zh"]] = None


class _ClusterContext(_ClusterFilter):
    model_query: Optional[str] = Field(default=None, min_length=1, max_length=512)
    include_pd: bool = False


class _DeploymentPlan(_ClusterFilter):
    model_query: str = Field(
        min_length=1,
        max_length=512,
        description="Model name, exact repo ID or local path.",
    )
    mode: Literal["auto", "standalone", "pd"] = "standalone"
    name: Optional[str] = None
    source: Literal["auto", "huggingface", "model_scope", "local_path"] = "auto"
    filename: Optional[str] = None
    local_path: Optional[str] = None
    backend: Optional[str] = None
    backend_version: Optional[str] = None
    replicas: Optional[int] = Field(default=None, ge=1, le=100)
    prefill_replicas: Optional[int] = Field(default=None, ge=1, le=100)
    decode_replicas: Optional[int] = Field(default=None, ge=1, le=100)
    router_replicas: Optional[int] = Field(default=None, ge=1, le=100)
    pd_mode: Optional[str] = None
    vendor: Optional[str] = None
    readiness: Optional[Literal["any_per_role", "all"]] = None
    kv_load_failure_policy: Optional[Literal["fail", "recompute"]] = None
    gather_layer: Optional[str] = None
    gpu_ids: Optional[list[str]] = None
    prefill_gpu_ids: Optional[list[str]] = None
    decode_gpu_ids: Optional[list[str]] = None
    gpus_per_replica: Optional[int] = Field(
        default=None,
        gt=0,
        description="GPUs per replica, including both prefill and decode.",
    )
    parameters: ParameterEdits = Field(
        default_factory=dict, description=PARAMETER_DESCRIPTION
    )
    model_set_id: Optional[int] = Field(default=None, gt=0)
    spec_index: Optional[int] = Field(default=None, ge=0)


class _Deployment(_Arguments):
    cluster_id: int = Field(gt=0)
    name: Optional[str] = None
    source: Literal["huggingface", "model_scope", "local_path"] = "huggingface"
    repo_id: Optional[str] = Field(default=None, max_length=160)
    filename: Optional[str] = None
    local_path: Optional[str] = None
    replicas: Optional[int] = Field(default=None, ge=1, le=100)
    backend: Optional[str] = None
    backend_version: Optional[str] = None
    model_set_id: Optional[int] = Field(default=None, gt=0)
    spec_index: Optional[int] = Field(default=None, ge=0)
    spec_name: Optional[str] = Field(default=None, max_length=160)
    config: Optional[DeploymentEdits] = None


class _DeploymentProposal(_Deployment):
    cluster_id: Optional[int] = Field(default=None, gt=0)
    plan_id: Optional[str] = Field(
        default=None,
        min_length=1,
        description="ID returned by plan_deployment in this turn.",
    )

    @model_validator(mode="after")
    def require_plan_or_cluster(self):
        if self.plan_id is None and self.cluster_id is None:
            raise ValueError("Specify plan_id or cluster_id.")
        return self


class _ModelConfig(_Arguments):
    model_id: int = Field(gt=0)


class _ModelChange(_Arguments):
    model_id: int = Field(gt=0)
    operation: Literal["update", "scale", "restart", "delete", "rollback"]
    replicas: Optional[int] = Field(default=None, ge=0, le=100)
    start: bool = Field(
        default=False,
        description="Update only. Start or resume with confirmed replicas.",
    )
    description: Optional[str] = Field(
        default=None,
        max_length=400,
        validation_alias=AliasChoices("model_description", "description"),
        description="Saved model metadata.",
    )
    backend_version: Optional[str] = Field(default=None, min_length=1, max_length=64)
    revision: Optional[int] = Field(default=None, gt=0)
    config: Optional[DeploymentEdits] = None

    @model_validator(mode="before")
    @classmethod
    def move_backend_parameters(cls, data):
        if (
            isinstance(data, dict)
            and {"backend_parameters", "parameters"} & data.keys()
        ):
            config = data.get("config")
            if config is None or isinstance(config, dict):
                data = data.copy()
                legacy = data.pop("backend_parameters", None)
                parameters = data.pop("parameters", legacy)
                data["config"] = {"backend_parameters": parameters, **(config or {})}
        return data


class _AskUserQuestions(_Arguments):
    questions: List[AssistantQuestion] = Field(
        min_length=1,
        max_length=3,
        description="1 to 3 concise clarifying questions for genuine decision forks.",
    )

    @field_validator("questions")
    @classmethod
    def fill_question_ids(cls, questions: List[AssistantQuestion]):
        used_ids = {question.id for question in questions}
        available_ids = (f"q{i}" for i in range(1, 4) if f"q{i}" not in used_ids)
        for question in questions:
            if not question.id.strip():
                question.id = next(available_ids)
        return questions


class _LogRoundQuery(_Arguments):
    log_round: assistant_diagnosis.LogRound = Field(
        default="auto",
        description=(
            "Auto reads current logs and checks for the previous attempt. "
            "Select current or previous to read only that attempt."
        ),
    )


class _InstanceInspect(_LogRoundQuery):
    instance_id: int = Field(gt=0)


class _ModelDiagnosticsQuery(_LogRoundQuery):
    model_id: Optional[int] = Field(default=None, gt=0)
    instance_id: Optional[int] = Field(default=None, gt=0)
    include_logs: bool = True
    include_metrics: bool = True

    @model_validator(mode="after")
    def require_target(self):
        if self.model_id is None and self.instance_id is None:
            raise ValueError("Specify model_id or instance_id.")
        return self


class _RuntimeConfigLookup(_Arguments):
    query: str = Field(min_length=1, max_length=200)
    kind: Optional[Literal["all", "config", "env", "cli"]] = "all"
    limit: int = Field(default=8, ge=1, le=20)


class _SourceInspectQuery(_Arguments):
    mode: Literal["location", "error_text", "keyword"] = "error_text"
    location: Optional[str] = Field(default=None, max_length=260)
    error_text: Optional[str] = Field(default=None, max_length=500)
    keyword: Optional[str] = Field(default=None, max_length=200)
    limit: int = Field(default=3, ge=1, le=5)

    @model_validator(mode="after")
    def require_query(self):
        if not (getattr(self, self.mode) or "").strip():
            raise ValueError(f"Specify {self.mode} for mode={self.mode}.")
        return self


class _EnableCapabilities(_Arguments):
    domains: List[Literal["troubleshoot", "deploy", "optimize", "admin_ops"]] = Field(
        min_length=1, max_length=4
    )


class _InstanceLogs(_InstanceInspect):
    tail: Optional[int] = Field(default=None, ge=1, le=2000)
    container: Optional[str] = None
    keyword: Optional[str] = Field(default=None, max_length=120)


class _ResourceMetricsQuery(_Arguments):
    worker_id: Optional[int] = Field(default=None, gt=0)
    gpu_device_id: Optional[str] = None
    window: str = "1h"


class _RequestTraceInspect(_Arguments):
    model_id: Optional[int] = Field(default=None, gt=0)
    trace_id: Optional[str] = Field(default=None, max_length=64)
    entry_span_id: Optional[str] = Field(default=None, max_length=32)
    request_id: Optional[str] = Field(default=None, max_length=255)
    trace_url: Optional[str] = Field(
        default=None, max_length=512, validation_alias=AliasChoices("trace_url", "url")
    )


class _RequestTraceLookup(_Arguments):
    model_id: int = Field(gt=0)
    query: Optional[str] = Field(
        default=None, max_length=255, validation_alias=AliasChoices("query", "q")
    )
    outcome: Optional[Literal["success", "error", "cancelled", "unknown"]] = None
    instance_id: Optional[int] = Field(default=None, gt=0)
    window: str = "24h"
    start: Optional[int] = Field(default=None, ge=0)
    end: Optional[int] = Field(default=None, ge=0)
    limit: int = Field(default=10, ge=1, le=10)


class _ModelMetricsQuery(_Arguments):
    model_id: int = Field(gt=0)
    window: str = "1h"
    instance_ids: Optional[list[int]] = Field(default=None, max_length=50)
    role: Literal["all", "prefill", "decode", "router"] = "all"
    start: Optional[float] = Field(default=None, ge=0)
    end: Optional[float] = Field(default=None, ge=0)


class _SystemLogsQuery(_Arguments):
    service: Literal[
        "all", "gpustack.server", "gpustack.worker", "higress", "gpustack.engine"
    ] = "all"
    severity: Optional[Literal["ERROR", "WARNING", "INFO"]] = None
    request_id: Optional[str] = Field(default=None, max_length=128)
    trace_id: Optional[str] = Field(default=None, max_length=32)
    worker_id: Optional[int] = Field(default=None, gt=0)
    model_id: Optional[int] = Field(default=None, gt=0)
    model_instance_id: Optional[int] = Field(default=None, gt=0)
    keyword: Optional[str] = Field(default=None, max_length=120)
    window: str = "15m"
    start: Optional[int] = Field(default=None, ge=0)
    end: Optional[int] = Field(default=None, ge=0)
    limit: int = Field(default=80, ge=1, le=100)


class _BenchmarkQuery(_Arguments):
    model_id: Optional[int] = Field(default=None, gt=0)
    benchmark_id: Optional[int] = Field(default=None, gt=0)
    compare_with_benchmark_id: Optional[int] = Field(default=None, gt=0)
    limit: int = Field(default=10, ge=1, le=20)


class _BenchmarkOptions(_Arguments):
    dataset_name: Optional[Literal["Random", "ShareGPT"]] = None
    dataset_input_tokens: Optional[int] = Field(default=None, gt=0, le=131072)
    dataset_output_tokens: Optional[int] = Field(default=None, gt=0, le=65536)
    request_rate: Optional[int] = Field(default=None, ge=1, le=1000)
    total_requests: Optional[int] = Field(default=None, ge=1, le=10000)
    target_mode: Literal["model_instance", "route"] = "model_instance"
    name: Optional[str] = Field(default=None, max_length=120)
    description: Optional[str] = Field(default=None, max_length=400)


class _BenchmarkPlan(_BenchmarkOptions):
    model_id: Optional[int] = Field(
        default=None,
        gt=0,
        description="Target running LLM model ID; omit if the user did not specify one.",
    )
    goal: Literal["auto", "latency", "throughput", "custom"] = Field(
        default="auto",
        description=(
            "Set a goal and workload fields only as explicitly requested. "
            "Auto with no workload fields returns preference questions."
        ),
    )


class _BenchmarkProposal(_BenchmarkOptions):
    plan_id: Optional[str] = Field(
        default=None,
        min_length=1,
        description="ID returned by plan_benchmark in this turn.",
    )
    model_id: Optional[int] = Field(default=None, gt=0)
    profile: Optional[Literal["Latency", "Throughput", "Custom"]] = None

    @model_validator(mode="after")
    def require_target(self):
        if self.plan_id is None and self.model_id is None:
            raise ValueError("Provide a plan_id or model_id.")
        return self


_BENCHMARK_PROFILES = {
    # Output tokens, requests per second, and total requests.
    "Latency": (128, 1, 50),
    "Throughput": (256, 10, 200),
    "Custom": (128, 5, 50),
}

_BENCHMARK_LOAD_FIELDS = frozenset(
    {"request_rate", "total_requests", "dataset_input_tokens", "dataset_output_tokens"}
)


def _benchmark_preference_questions(zh: bool) -> list[AssistantQuestion]:
    goals = [
        AssistantQuestionOption(
            label=label, description=description, recommended=i == 0
        )
        for i, (label, description) in enumerate(
            [
                (
                    "延迟测试（Latency · TTFT/TPOT）",
                    "低并发（1 请求/秒，50 请求），重点测首字延迟与生成速度",
                ),
                (
                    "吞吐测试（Throughput）",
                    "高并发（10 请求/秒，200 请求），重点测最大吞吐与并发能力",
                ),
                ("自定义负载（Custom）", "自行指定请求速率、总请求数与输入/输出长度"),
            ]
            if zh
            else [
                (
                    "Latency (TTFT/TPOT)",
                    "Low concurrency (1 req/s, 50 requests) for responsiveness",
                ),
                (
                    "Throughput",
                    "Higher concurrency (10 req/s, 200 requests) for capacity",
                ),
                (
                    "Custom load",
                    "Specify your own request rate, total requests, and token lengths",
                ),
            ]
        )
    ]
    datasets = [
        AssistantQuestionOption(
            label=(
                "Random 合成数据（快速基线）"
                if zh
                else "Random synthetic (quick baseline)"
            ),
            description=(
                "512 输入 / 128 输出 token，适合快速横向对比"
                if zh
                else "512 input / 128 output tokens for repeatable comparisons"
            ),
            recommended=True,
        ),
        AssistantQuestionOption(
            label="ShareGPT 真实对话" if zh else "ShareGPT conversations",
            description=(
                "更贴近真实多轮对话长度分布"
                if zh
                else "Closer to real multi-turn prompt distributions"
            ),
        ),
    ]
    return [
        AssistantQuestion(
            id="benchmark_goal",
            question=(
                "您希望重点测试哪类性能？"
                if zh
                else "Which benchmark goal do you want to measure?"
            ),
            options=goals,
        ),
        AssistantQuestion(
            id="benchmark_dataset",
            question=(
                "选择压测数据集与规模：" if zh else "Choose the benchmark dataset:"
            ),
            options=datasets,
        ),
    ]


def _benchmark_model_error(row: dict) -> Optional[str]:
    model = Model.model_construct(
        categories=row.get("categories") or [], backend=row.get("backend")
    )
    if not is_llm_model(model) or any(
        check(model)
        for check in (
            is_image_or_video_model,
            is_audio_model,
            is_embedding_model,
            is_reranker_model,
        )
    ):
        return "Select an LLM. The target model does not support benchmarking."
    if (
        row.get("state", ModelStateEnum.RUNNING) != ModelStateEnum.RUNNING
        or (row.get("ready_replicas") or 0) <= 0
    ):
        return (
            "The target model is not ready yet. "
            "Wait until it is running with a ready replica, then retry."
        )
    return None


def _benchmark_load(args: _BenchmarkPlan, profile: str, fields: set[str]) -> dict:
    output_tokens, rate, requests = _BENCHMARK_PROFILES[profile]
    load = {"request_rate": rate, "total_requests": requests}
    if args.dataset_name in (None, DATASET_RANDOM):
        load.update(dataset_input_tokens=512, dataset_output_tokens=output_tokens)
    load.update(
        (key, getattr(args, key))
        for key in load
        if key in fields and getattr(args, key) is not None
    )
    return load


def _fit_benchmark_context(load: dict, model: dict, fields: set[str]) -> list[str]:
    input_key, output_key = "dataset_input_tokens", "dataset_output_tokens"
    if input_key not in load:
        return []
    limit = find_last_int_parameter(
        model.get("backend_parameters"),
        ["max-model-len", "context-length", "max-seq-len"],
    )
    if not limit or limit < 0 or load[input_key] + load[output_key] <= limit:
        return []
    # Reserve explicitly requested tokens and keep at least one token on each side.
    for key, other in ((input_key, output_key), (output_key, input_key)):
        if key not in fields:
            reserved = load[other] if other in fields else min(load[other], limit - 1)
            load[key] = min(load[key], max(1, limit - reserved))
    if load[input_key] + load[output_key] > limit:
        raise ValueError(
            f"The Random dataset token lengths cannot fit the model context of {limit} tokens."
        )
    return [
        f"Reduced Random dataset to {load[input_key]} input and {load[output_key]} "
        f"output tokens to fit the model context of {limit} tokens."
    ]


def _benchmark_name(model_name: str, model_id: int, profile: str) -> str:
    stem = re.sub(r"[^a-z0-9-]+", "-", model_name.lower()).strip("-")
    stem = stem or f"model-{model_id}"
    suffix = f"-{profile.lower()}-bench"
    return f"{stem[:120 - len(suffix)].rstrip('-')}{suffix}"


OWNER_ONLY_TOOLS = frozenset(
    {
        "plan_deployment",
        "evaluate_deployment",
        "propose_deployment",
        "get_model_config",
        "propose_model_change",
        "plan_benchmark",
        "propose_benchmark",
        "inspect_request_trace",
        "lookup_request_traces",
        "get_model_metrics",
    }
)
ADMIN_ONLY_TOOLS = frozenset(
    {"inspect_system_health", "query_system_logs", "inspect_gpustack_source"}
)
UI_ONLY_TOOLS = frozenset(
    {
        "ask_user_questions",
        "propose_deployment",
        "propose_benchmark",
        "enable_capabilities",
    }
)
DOC_TOOLS = ("search_docs", "read_doc")
SOURCE_TOOLS = ("inspect_gpustack_source",)

_TOOLS = {
    "search_docs": ("Search offline GPUStack documentation.", _DocsSearch),
    "read_doc": ("Read an offline section by location or /help/ URL.", _DocRead),
    "lookup_runtime_config": (
        "Look up static runtime config, environment variables, and CLI definitions.",
        _RuntimeConfigLookup,
    ),
    "inspect_gpustack_source": (
        "Inspect allowlisted GPUStack source by location, error or keyword. "
        "Platform admin only.",
        _SourceInspectQuery,
    ),
    "inspect_model_diagnostics": (
        "Inspect model failures with instance, placement, log and available metrics evidence.",
        _ModelDiagnosticsQuery,
    ),
    "enable_capabilities": (
        "Load extra tool domains only when the request needs tools not currently available.",
        _EnableCapabilities,
    ),
    "inspect_cluster_context": (
        "Read deployable clusters, GPUs, backend versions, and optional model or PD context.",
        _ClusterContext,
    ),
    "plan_deployment": (
        "Plan and evaluate a standalone or PD deployment.",
        _DeploymentPlan,
    ),
    "propose_deployment": (
        "Prepare a confirmation card using plan_id, or supply a full deployment.",
        _DeploymentProposal,
    ),
    "ask_user_questions": (
        "Ask questions with allow_other outside options.",
        _AskUserQuestions,
    ),
    "inspect_model_instance": (
        "Inspect an instance, its placement, related model, and recent logs.",
        _InstanceInspect,
    ),
    "get_model_instance_logs": (
        "Read a bounded log excerpt, optionally filtered by keyword.",
        _InstanceLogs,
    ),
    "get_resource_metrics": (
        "Summarize historical metrics for a worker or GPU device.",
        _ResourceMetricsQuery,
    ),
    "inspect_request_trace": (
        "Inspect one request trace by trace_id, request_id, or Request Tracing URL "
        "to break down gateway, proxy, router, queue, prefill, and decode latency.",
        _RequestTraceInspect,
    ),
    "lookup_request_traces": (
        "Look up a model's request traces by exact request_id/trace_id or inspect "
        "one bounded recent page (max 10) optionally filtered by outcome or instance_id.",
        _RequestTraceLookup,
    ),
    "get_model_metrics": (
        "Summarize historical inference runtime metrics (TTFT, TPOT, latency "
        "percentiles, queue depth, KV cache, preemptions, prefix cache) for a model.",
        _ModelMetricsQuery,
    ),
    "inspect_system_health": (
        "Inspect GPUStack control-plane health (database, event bus saturation, "
        "unhealthy workers/instances, and observability capabilities). Platform admin only.",
        _Arguments,
    ),
    "query_system_logs": (
        "Query exported GPUStack platform logs (server, worker, higress, engine) "
        "via structured filters when GPUSTACK_LOG_QUERY_URL is configured. "
        "Platform admin only.",
        _SystemLogsQuery,
    ),
    "get_benchmarks": (
        "List benchmarks, inspect a run, or compare it with a baseline run.",
        _BenchmarkQuery,
    ),
    "plan_benchmark": (
        "Clarify preferences or validate a benchmark plan for a ready LLM.",
        _BenchmarkPlan,
    ),
    "propose_benchmark": (
        "Prepare a benchmark confirmation card using plan_id.",
        _BenchmarkProposal,
    ),
    "get_resources": (
        "List clusters, workers and GPUs.",
        _Resources,
    ),
    "get_model_config": (
        "Read editable model configuration.",
        _ModelConfig,
    ),
    "get_deployments": ("Read deployed models and instance states.", _DeploymentStatus),
    "search_catalog": (
        "Search or browse the model catalog by model name, task or capability keyword "
        "(for example 'ocr', 'vision', 'coder', 'embedding', 'whisper'), or category "
        "(llm, embedding, reranker, image, speech_to_text, text_to_speech, video).",
        _CatalogSearch,
    ),
    "get_catalog_specs": ("Read specs of a catalog entry by ID.", _CatalogSpecs),
    "resolve_pd_modes": (
        "Resolve PD modes and routers.",
        _PDResolution,
    ),
    "get_inference_backends": ("List available backends and versions.", _BackendLookup),
    "get_cluster_topology": (
        "Read active topology layers and domains for gather.",
        _ClusterTarget,
    ),
    "get_cache_services": ("List shared KV cache services.", _ClusterFilter),
    "get_model_files": ("List cached model files.", _ModelFiles),
    "get_deployment_guide": ("Read a deployment playbook by topic.", _DeploymentGuide),
    "evaluate_deployment": (
        "Evaluate a deployment on a specific cluster.",
        _Deployment,
    ),
    "propose_model_change": (
        "Propose a model change. Update uses config, scale uses replicas, "
        "and rollback uses revision.",
        _ModelChange,
    ),
}


def _chat_mode(chat: AssistantChatRequest) -> str:
    if chat.mode and chat.mode != "auto":
        return chat.mode
    kinds = {mention.kind for mention in chat.mentions}
    if "catalog" in kinds and "deployment" not in kinds:
        return "deploy"
    if "deployment" in kinds and "catalog" not in kinds:
        return "deployment_ops"
    return "auto"


def _select_tools(chat: AssistantChatRequest) -> list[str]:
    domains = {
        "troubleshoot": ("troubleshoot", "admin_ops"),
        "deployment_ops": ("troubleshoot", "optimize", "admin_ops"),
        "optimize": ("optimize",),
        "deploy": ("deploy",),
    }.get(_chat_mode(chat), assistant_router.CANONICAL_DOMAINS)
    return assistant_router.select_domain_tools(domains, available_tools=_TOOLS)


_SOURCE_FIELDS = {
    "huggingface": ("huggingface_repo_id", "huggingface_filename"),
    "model_scope": ("model_scope_model_id", "model_scope_file_path"),
    "local_path": ("local_path",),
}
_PD_PLAN_FIELDS = (
    "pd_mode vendor readiness kv_load_failure_policy gather_layer "
    "prefill_replicas decode_replicas router_replicas prefill_gpu_ids decode_gpu_ids"
).split()


def _matches_catalog_model(query, entry, spec, model_set_id):
    if model_set_id is not None:
        return True
    fields = _SOURCE_FIELDS.get(spec.get("source"), ())
    identifier = spec.get(fields[0]) if fields else None
    if "/" in query:
        return bool(identifier and identifier.casefold() == query)
    names = [entry.get("name"), spec.get("name"), (identifier or "").rsplit("/", 1)[-1]]
    normalized = re.sub(r"[^a-z0-9]", "", query)
    return any(
        name and re.sub(r"[^a-z0-9]", "", name.casefold()) == normalized
        for name in names
    )


def _cached_model_source(query, source, files):
    for row in files:
        fields = _SOURCE_FIELDS.get(row.get("source"))
        if fields and row.get("state") == "ready":
            identifier = row.get(fields[0]) or ""
            if query.casefold() == identifier.casefold() and source in (
                "auto",
                row["source"],
            ):
                return row
    return {}


def _plan_source(args, catalog, files) -> dict:
    query = args.model_query
    local_path = args.local_path or (query if query.startswith("/") else None)
    if args.source == "local_path" or (args.source == "auto" and local_path):
        return {
            "source": "local_path",
            "local_path": local_path or catalog.get("local_path") or query,
        }
    metadata = catalog or _cached_model_source(query, args.source, files)
    source = (
        metadata.get("source", "huggingface") if args.source == "auto" else args.source
    )
    fields = _SOURCE_FIELDS[source]
    if source == "local_path":
        return {"source": source, "local_path": metadata.get("local_path")}
    repo = metadata.get(fields[0])
    if repo and "/" in query and query.casefold() != repo.casefold():
        raise ValueError(
            "The requested model ID differs from the catalog spec. "
            "Choose a matching spec_index."
        )
    if not repo or query.casefold() == repo.casefold():
        repo = query
    return {
        "source": source,
        "repo_id": repo,
        "filename": args.filename or metadata.get(fields[1]),
    }


def _plan_gpu_selector(ids, count) -> dict:
    return {
        key: value
        for key, value in {"gpu_ids": ids, "gpus_per_replica": count}.items()
        if value is not None
    }


def _plan_gather_layer(topology, gpu_count) -> str:
    capacity = {}
    for row in topology["domains"]:
        if row.get("unclassified"):
            continue
        layer = row["layer"]
        capacity[layer] = max(
            capacity.get(layer, 0), row.get("free_gpus", row.get("gpus", 0))
        )
    # The topology API orders the chain from the broadest rung to the node.
    layers = [
        layer["id"]
        for layer in reversed(topology["layers"])
        if layer["id"] != NODE_LAYER
    ]
    return next(
        (
            layer
            for layer in [NODE_LAYER, *layers]
            if capacity.get(layer, 0) >= gpu_count
        ),
        NODE_LAYER,
    )


_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_SPEC_MODE_LABELS = {
    False: {
        "standard": "Standard",
        "throughput": "Throughput",
        "latency": "Latency",
    },
    True: {
        "standard": "标准模式",
        "throughput": "高吞吐模式",
        "latency": "低延迟模式",
    },
}


_REPLY_LOCALES = {
    "en": ("en-US", "English"),
    "zh": ("zh-CN", "Simplified Chinese"),
    "ja": ("ja-JP", "Japanese"),
    "ru": ("ru-RU", "Russian"),
    "tr": ("tr-TR", "Turkish"),
}
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
_NON_PROSE_RE = re.compile(r"```[\s\S]*?```|`[^`\n]*`|https?://\S+")


def _resolve_reply_locale(chat: Optional[AssistantChatRequest]) -> tuple[str, str]:
    if chat is None:
        return _REPLY_LOCALES["en"]
    locale = (chat.locale or "").strip().lower().replace("_", "-").split("-")[0]
    latest = next(
        (
            m.content
            for m in reversed(chat.messages)
            if m.role == "user" and m.content.strip()
        ),
        "",
    )
    prose = _NON_PROSE_RE.sub(" ", latest)
    if _KANA_RE.search(prose):
        return _REPLY_LOCALES["ja"]
    if _CYRILLIC_RE.search(prose):
        return _REPLY_LOCALES["ru"]
    if _CJK_RE.search(prose):
        return _REPLY_LOCALES["ja" if locale == "ja" else "zh"]
    return _REPLY_LOCALES.get(locale, _REPLY_LOCALES["en"])


def _prefers_chinese(chat: Optional[AssistantChatRequest]) -> bool:
    return _resolve_reply_locale(chat)[0].startswith("zh")


def _catalog_match_rank(row: dict, query: str) -> Optional[int]:
    name = row.get("name", "").casefold()
    compact_name = "".join(char for char in name if char.isalnum())
    metadata = " ".join(
        [*(row.get("capabilities") or []), *(row.get("categories") or [])]
    ).casefold()
    description = (row.get("description") or "").casefold()
    token_ranks = []
    for token in query.casefold().split():
        compact_token = "".join(char for char in token if char.isalnum())
        if token in name or (compact_token and compact_token in compact_name):
            token_ranks.append(0)
        elif token in metadata:
            token_ranks.append(1)
        elif token in description:
            token_ranks.append(2)
        else:
            return None
    return max(token_ranks)


def _catalog_summary(row: dict) -> dict:
    item = _project(
        row, "id name size activated_size size_unit categories capabilities"
    )
    description = " ".join((row.get("description") or "").split())
    if description:
        item["description"] = description[:160]
    return item


def _deployment_mention_rank(row: dict) -> int:
    if row.get("state") in (ModelStateEnum.ERROR, ModelStateEnum.PARTIAL) or row.get(
        "degradations"
    ):
        return 0
    return 1 if row.get("state") == ModelStateEnum.RUNNING else 2


def _catalog_mentions(
    rows, query, max_worker_free_gib
) -> list[AssistantMentionCatalog]:
    ranked = []
    for row in rows:
        rank = _catalog_match_rank(row, query) if query else 0
        if rank is None or not row.get("id"):
            continue
        item = AssistantMentionCatalog.model_validate(_catalog_summary(row))
        size = row.get("activated_size") or item.size
        if max_worker_free_gib is not None and size and item.size_unit in (None, "B"):
            item.fits_cluster = size * 2.0 <= max_worker_free_gib
        suitable_llm = item.fits_cluster is True and (
            not item.categories or "llm" in item.categories
        )
        ranked.append(((rank, not suitable_llm if not query else False), item))
    return [item for _, item in sorted(ranked, key=lambda pair: pair[0])[:8]]


def _plan_choice_label(plan: dict, *, zh: bool) -> str:
    mode = (plan.get("spec_mode") or "").lower()
    mode_label = _SPEC_MODE_LABELS[zh].get(mode) or plan.get("spec_mode")
    parts = [
        part
        for part in (
            plan.get("spec_name") or mode_label,
            plan.get("backend"),
            plan.get("quantization")
            or (None if mode_label else plan["readable_source"]),
        )
        if part
    ]
    return " · ".join(parts) or plan["readable_source"]


def _plan_choice_description(plan: dict, shared_params: set[str], *, zh: bool) -> str:
    parts = [plan["readable_source"]]
    vram = (plan.get("resource_claim_gib") or {}).get("vram")
    if vram is not None:
        parts.append(f"约 {vram:.1f} GiB 显存" if zh else f"~{vram:.1f} GiB VRAM")
    extra = [
        param
        for param in plan.get("backend_parameters") or []
        if param not in shared_params
    ][:2]
    if extra:
        parts.append(" ".join(extra))
    return " · ".join(parts)


def _plan_choice_options(
    viable: list[dict], *, zh: bool
) -> list[AssistantChoiceOption]:
    param_sets = [set(plan.get("backend_parameters") or []) for plan in viable]
    shared_params = set.intersection(*param_sets) if param_sets else set()
    raw_labels = [_plan_choice_label(plan, zh=zh) for plan in viable]
    counts = Counter(raw_labels)
    options = []
    for index, (plan, label) in enumerate(zip(viable, raw_labels), start=1):
        if counts[label] > 1:
            suffix = f"方案 {index}" if zh else f"Option {index}"
            label = f"{label} · {suffix}"
        options.append(
            AssistantChoiceOption(
                label=label,
                description=_plan_choice_description(plan, shared_params, zh=zh),
                prompt=(
                    f"Plan my {plan['mode']} deployment with "
                    f"cluster_id={plan['cluster_id']}, model_set_id={plan['model_set_id']} "
                    f"and spec_index={plan['spec_index']}. Keep my other settings."
                ),
            )
        )
    return options


def _exact_user_spelling(value: str, chat: AssistantChatRequest) -> str:
    # A sentence-final period is also a valid character inside a repository ID.
    pattern = rf"(?<![\w./-]){re.escape(value)}(?![\w/-]|\.[\w./-])"
    for message in reversed(chat.message_window):
        if message.role == "user":
            match = re.search(pattern, message.content, re.IGNORECASE)
            if match:
                return match[0]
    return value


_DUPLICATE_TOOL = {
    "error": "Duplicate tool call already executed with the same arguments.",
    "hint": "Use the earlier result, change the parameters, call ask_user_questions "
    "if user input is needed, call plan_deployment/propose_deployment, "
    "or summarize what is verified for the user.",
}


def _can_use_provider(ctx: TenantContext) -> bool:
    return ctx.user.kind == PrincipalType.USER and (
        ctx.is_platform_admin or ctx.org_role == OrgRole.OWNER
    )


def _is_platform_admin(ctx: TenantContext) -> bool:
    return ctx.user.kind == PrincipalType.USER and ctx.is_platform_admin


def _tool_permission_error(ctx: TenantContext, name: str) -> Optional[str]:
    if name in OWNER_ONLY_TOOLS and not _can_use_provider(ctx):
        return "This tool requires organization owner permissions."
    if name in ADMIN_ONLY_TOOLS and not _is_platform_admin(ctx):
        return "This tool requires platform administrator permissions."
    return None


def _schema_references(node, counts):
    if isinstance(node, dict):
        if "$ref" in node:
            counts[node["$ref"].rsplit("/", 1)[-1]] += 1
        for item in node.values():
            _schema_references(item, counts)
    elif isinstance(node, list):
        for item in node:
            _schema_references(item, counts)


def _tool_schema(arguments: type[BaseModel]) -> dict:
    # Tool prompts carry the editable shape. The argument model and the model
    # write schema validate the complete request, including omitted defaults.
    schema = arguments.model_json_schema()
    references = Counter()
    _schema_references(schema, references)
    definitions = schema.pop("$defs", {})
    shared = {
        name: str(index)
        for index, name in enumerate(
            name for name, count in references.items() if count > 1
        )
    }

    def compact(node, field=None):
        if isinstance(node, list):
            return [compact(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            name = node["$ref"].rsplit("/", 1)[-1]
            return (
                {"$ref": f"#/$defs/{shared[name]}"}
                if name in shared
                else compact(definitions[name])
            )
        choices = node.get("anyOf", [])
        if len(choices) == 2 and choices[1] == {"type": "null"}:
            option = compact(choices[0])
            if field in (
                "backend_version",
                "model_description",
                "additionalProperties",
            ):
                # These fields distinguish an explicit null from omission.
                if "type" in option:
                    option["type"] = [option["type"], "null"]
                else:
                    option = {"anyOf": [option, choices[1]]}
            return {**option, **_project(node, "description")}
        return {
            key: (
                {name: compact(value, name) for name, value in item.items()}
                if key == "properties"
                else compact(item, key)
            )
            for key, item in node.items()
            if key not in {"title", "default"}
        }

    result = compact(schema)
    if shared:
        result["$defs"] = {
            alias: compact(definitions[name]) for name, alias in shared.items()
        }
    return result


def _project(row: dict, fields: str) -> dict:
    return {key: row[key] for key in fields.split() if row.get(key) is not None}


def _model_change_schema() -> dict:
    # Keep repair and tuning fields in the prompt while executing with _ModelChange.
    schema = _tool_schema(_ModelChange)
    config = schema["properties"]["config"]
    config["properties"] = _project(
        config["properties"],
        "backend backend_version gpu_selector placement_strategy "
        "distributed_inference_across_workers cpu_offloading restart_on_error "
        "parameters env roles",
    )
    role = config["properties"]["roles"]["additionalProperties"]
    role["properties"] = _project(
        role["properties"],
        "replicas backend backend_version gpu_selector parameters env",
    )
    definitions = schema.pop("$defs", {})
    references = Counter()
    _schema_references(schema, references)
    if references:
        schema["$defs"] = {name: definitions[name] for name in references}
    return schema


_SECRET_KEY = (
    r"[-\w]*(?:api[-_]?key|password|secret|credentials?|authorization|"
    r"cookie|progress-auth)[-\w]*|[-\w]*\btoken|[-\w]+[-_]token\b"
)
_SECRET_ASSIGNMENT = re.compile(
    rf"""(?ix)({_SECRET_KEY})["']?(?:\s*[:=]\s*|\s+)(?:bearer\s+)?
    (?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,;}}\]]+)"""
)
_ENV_OBJECT = re.compile(r"""(?is)\b(?:\w+_)?env["']?\s*[:=]\s*\{[^}]*\}""")
_SECRET_FLAG = re.compile(rf"(?i)--(?:{_SECRET_KEY})\Z")


def _redact_text(message: str, secrets: tuple[str, ...] = (), limit=400) -> str:
    for secret in secrets:
        if len(secret) < 4:
            message = re.sub(rf"(?<!\w){re.escape(secret)}(?!\w)", "••••••", message)
        else:
            message = message.replace(secret, "••••••")
    message = _ENV_OBJECT.sub("env=••••••", message)
    message = re.sub(r"(?i)\bBearer\s+[^\s,;]+", "Bearer ••••••", message)
    message = re.sub(r"(://)[^\s/@]+:[^\s/@]+@", r"\1••••••@", message)
    message = re.sub(r"\b(?:hf_|sk-)[A-Za-z0-9_-]{12,}", "••••••", message)
    return _SECRET_ASSIGNMENT.sub(r"\1=••••••", message)[:limit]


_ACTIVITY_ENTRIES = 3
_ACTIVITY_DEPLOYMENT_TOOLS = {
    "plan_deployment",
    "evaluate_deployment",
    "propose_deployment",
}


def _activity_text(value, secrets):
    if isinstance(value, str):
        return " ".join(_redact_text(value, secrets, limit=160).split())
    return ""


def _activity_entries(rows, fields, secrets):
    entries = []
    for row in rows[:_ACTIVITY_ENTRIES]:
        entry = " · ".join(
            text for key in fields if (text := _activity_text(row.get(key), secrets))
        )
        if entry:
            entries.append(entry)
    return entries


def _activity_count(value):
    return value if type(value) is int and value >= 0 else None


def _activity_resources(result, secrets):
    clusters = result.get("clusters")
    if isinstance(clusters, list):
        summary = {
            "kind": "resources",
            "clusters": len(clusters),
            "entries": _activity_entries(clusters, ("name",), secrets),
        }
        if all("gpu_inventory" in cluster for cluster in clusters):
            groups = [
                group for cluster in clusters for group in cluster["gpu_inventory"]
            ]
            summary["gpus"] = sum(group["count"] for group in groups)
            remaining = _ACTIVITY_ENTRIES - len(summary["entries"])
            summary["entries"].extend(
                _activity_entries(groups, ("name",), secrets)[:remaining]
            )
        if all(
            _activity_count(cluster.get("workers")) is not None for cluster in clusters
        ):
            summary["workers"] = sum(cluster["workers"] for cluster in clusters)
        return summary
    summary = {"kind": "resources"}
    for key in ("clusters", "workers", "gpus"):
        page = result.get(key) or {}
        if (total := _activity_count(page.get("total"))) is not None:
            summary[key] = total
    if len(summary) == 1:
        return None
    summary["entries"] = _activity_entries(
        (clusters or {}).get("items", []), ("name",), secrets
    )
    if result.get("truncated") is True:
        summary["truncated"] = True
    return summary


def _activity_catalog(name, result, secrets):
    total = _activity_count(result.get("total"))
    items = result.get("items")
    if total is None or not isinstance(items, list):
        return None
    summary = {
        "kind": "catalog" if name == "search_catalog" else "specs",
        "total": total,
        "entries": _activity_entries(
            items, ("name", "backend", "quantization"), secrets
        ),
    }
    if (page := _activity_count(result.get("page"))) is not None:
        summary.update(page=page, shown=len(items))
    if result.get("truncated") is True or len(items) < total:
        summary["truncated"] = True
    return summary


def _activity_placement(result, secrets):
    plans = result.get("plans")
    candidates = plans if isinstance(plans, list) else [result]
    summary = {
        "kind": "placement",
        "entries": _activity_entries(
            candidates, ("cluster_name", "backend", "quantization"), secrets
        ),
    }
    if isinstance(plans, list):
        summary["total"] = len(plans)
    selected = next(
        (candidate for candidate in candidates if candidate.get("compatible") is True),
        None,
    )
    if selected is not None and (claim := selected.get("resource_claim_gib")):
        vram = claim.get("vram")
        if type(vram) in (float, int) and 0 <= vram <= 1000000:
            summary["vram_gib"] = vram
    if result.get("status") == "needs_choice":
        summary["needs_choice"] = True
    return summary


def _activity_error(value, secrets):
    if isinstance(value, dict):
        details = value.get("details")
        if isinstance(details, list) and details and isinstance(details[0], dict):
            first = details[0]
            if first.get("field") and first.get("message"):
                return _activity_text(f'{first["field"]}: {first["message"]}', secrets)
        value = value.get("error")
    return _activity_text(value, secrets)


def _activity_reasons(result, secrets):
    for key in ("preflight_errors", "compatibility_messages", "scheduling_messages"):
        value = result.get(key)
        if isinstance(value, list):
            yield from filter(
                None,
                (_activity_error(item, secrets) for item in value[:_ACTIVITY_ENTRIES]),
            )


def _tool_step_result(name: str, result: dict, secrets: tuple[str, ...] = ()) -> dict:
    summary = None
    if name in ("inspect_cluster_context", "get_resources"):
        summary = _activity_resources(result, secrets)
    elif name in ("search_catalog", "get_catalog_specs"):
        summary = _activity_catalog(name, result, secrets)
    elif name in _ACTIVITY_DEPLOYMENT_TOOLS and (
        "plans" in result or "compatible" in result or "preflight_errors" in result
    ):
        summary = _activity_placement(result, secrets)

    failed_check = (
        result.get("status") == "incompatible"
        or bool(result.get("preflight_errors"))
        or result.get("compatible") is False
    )
    step = {"name": name, "ok": not ("error" in result or failed_check)}
    if summary is not None:
        step["summary"] = summary
    if step["ok"]:
        return step
    error = _activity_error(result, secrets)
    if failed_check and "error" not in result:
        step["warning"] = True
        reasons = list(_activity_reasons(result, secrets))
        for plan in (result.get("plans") or [])[:_ACTIVITY_ENTRIES]:
            reasons.extend(_activity_reasons(plan, secrets))
        if reasons:
            reasons = list(dict.fromkeys(reasons))[:_ACTIVITY_ENTRIES]
            step["summary"] = {**(summary or {"kind": "placement"}), "reasons": reasons}
            error = reasons[0]
    step["error"] = error or "Tool check failed."
    return step


def _mask_parameters(parameters, secrets=()):
    result = []
    separate_secret = False
    for row in parameters:
        result.append(
            "••••••" if separate_secret else _redact_text(row, secrets, limit=None)
        )
        separate_secret = bool(_SECRET_FLAG.fullmatch(row.strip()))
    return result


def _env_values(value):
    if isinstance(value, list):
        for item in value:
            yield from _env_values(item)
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "env" and isinstance(item, dict):
                yield from (v for v in item.values() if isinstance(v, str) and v)
            else:
                yield from _env_values(item)


def _validation_detail(loc, message, secrets):
    fields = list(map(str, loc))
    if "env" in fields:
        fields = fields[: fields.index("env") + 1]
        message = "Invalid environment configuration."
    return {
        "field": _redact_text(".".join(fields), secrets),
        "message": _redact_text(message, secrets),
    }


def _tool_error(exc, secrets=()) -> dict:
    if isinstance(exc, ValidationError):
        return {
            "error": "Invalid arguments or configuration.",
            "details": [
                _validation_detail(error["loc"], error["msg"], secrets)
                for error in exc.errors(include_input=False, include_context=False)[:5]
            ],
        }
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        try:
            body = exc.response.json()
        except ValueError:
            body = {}
        detail = (
            body.get("message") or body.get("detail")
            if isinstance(body, dict)
            else None
        )
        result = {"error": f"GPUStack API returned HTTP {status}."}
        if isinstance(detail, str) and detail:
            result["error"] = (
                f"GPUStack API returned HTTP {status}: {_redact_text(detail, secrets)}"
            )
        elif isinstance(detail, list):
            result["details"] = [
                _validation_detail(item.get("loc", []), item["msg"], secrets)
                for item in detail[:5]
                if isinstance(item, dict) and isinstance(item.get("msg"), str)
            ]
        return result
    return {"error": _redact_text(str(exc), secrets)}


def _memory_gib(memory: dict, prefix: str) -> dict:
    data = {
        f"{prefix}{field}_gib": round(memory[field] / _GIB, 1)
        for field in ("total", "used", "allocated")
        if isinstance(memory.get(field), (int, float))
    }
    free = _free_vram({"memory": memory})
    if free is not None:
        data[f"{prefix}free_gib"] = round(free / _GIB, 1)
    return data


def _gpu_summary(row: dict) -> dict:
    gpu = _project(
        row,
        "index name worker_id worker_name cluster_id vendor type "
        "compute_capability arch_family runtime_version",
    )
    worker, device, index = (row.get(key) for key in ("worker_name", "type", "index"))
    gpu["gpu_id"] = (
        make_gpu_id(worker, device, index)
        if worker and device and index is not None
        else row.get("id")
    )
    return {**gpu, **_memory_gib(row.get("memory") or {}, "")}


def _worker_summary(row: dict) -> dict:
    worker = _project(row, "id name cluster_id state labels")
    status = row.get("status") or {}
    cpu_total = (status.get("cpu") or {}).get("total")
    if cpu_total is not None:
        worker["cpu_total"] = cpu_total
    return {**worker, **_memory_gib(status.get("memory") or {}, "ram_")}


def _group_gpus(rows: list[dict]) -> list[dict]:
    groups = {}
    keys = "name vendor arch_family compute_capability"
    for row in rows:
        gpu = _gpu_summary(row)
        identity = tuple(gpu.get(key) for key in keys.split())
        group = groups.setdefault(identity, {**_project(gpu, keys), "gpus": []})
        group["gpus"].append(_project(gpu, "gpu_id used_gib free_gib total_gib"))
    for group in groups.values():
        gpus = group["gpus"]
        group["count"] = len(gpus)
        group["gpu_ids"] = [gpu["gpu_id"] for gpu in gpus]
        for field in ("total_gib", "used_gib", "free_gib"):
            values = [gpu.get(field) for gpu in gpus]
            if all(value is not None for value in values):
                group[field] = round(sum(values), 1)
        for gpu in gpus:
            gpu.pop("total_gib", None)
    return list(groups.values())


def _mention_gpu_summary(rows: list[dict]) -> Optional[str]:
    parts = []
    for group in _group_gpus(rows)[:3]:
        label = f'{group["count"]}x {group.get("name") or "GPU"}'
        if "free_gib" in group:
            label += f' · {group["free_gib"]:.1f} GiB free'
        parts.append(label)
    return ", ".join(parts) or None


def _max_worker_free_gib(workers, gpus_by_worker) -> Optional[float]:
    totals = []
    for worker in workers:
        if worker.get("state") not in ("ready", "online"):
            continue
        free = [_free_vram(gpu) for gpu in gpus_by_worker.get(worker["id"], [])]
        if free and None not in free:
            totals.append(sum(free) / _GIB)
    return max(totals, default=None)


def _has_pd_engine_parameters(roles) -> bool:
    return any(
        role.name in ("prefill", "decode") and role.backend_parameters is not None
        for role in roles or []
    )


def _use_local_qwen_template(model: str, config: Optional[BaseProviderConfig]) -> bool:
    if "qwen3" not in model.lower():
        return False
    if config is None:
        return True
    return (
        isinstance(config, OpenAIConfig)
        and bool(config.openaiCustomUrl)
        and urlsplit(config.openaiCustomUrl).hostname
        in ("127.0.0.1", "::1", "localhost")
    )


def _can_restart_model(row: dict) -> bool:
    return bool(
        row.get("replicas")
        and not row.get("deleted_at")
        and not row.get("restarting_since")
    )


def _model_update_patch(row: dict, args: _ModelChange) -> dict:
    patch = {
        key: getattr(args, key)
        for key in ("description", "backend_version")
        if key in args.model_fields_set and getattr(args, key) != row.get(key)
    }
    if args.config:
        patch.update(compose_model_edits(row, args.config))
    clear_switched_backend_fields(row, patch)
    return patch


def _free_vram(gpu: dict) -> Optional[int]:
    memory = gpu.get("memory") or {}
    if not memory.get("total") or memory.get("used") is None:
        return None
    return max(0, memory["total"] - max(memory["used"], memory.get("allocated") or 0))


@dataclass(frozen=True)
class _GPUHeadroom:
    gpu_id: str
    total_bytes: int
    free_bytes: int

    @property
    def free_ratio(self) -> float:
        return self.free_bytes / self.total_bytes

    def utilization(self, slots: int = 1, max_steps: int = 17) -> str:
        # Work in 5% steps to reserve a 5% margin without floating-point rounding.
        steps = (20 * self.free_bytes - self.total_bytes) // (slots * self.total_bytes)
        return f"{max(2, min(max_steps, steps)) / 20:.2f}".rstrip("0").rstrip(".")


def _failed_gpu_placement(evaluation: dict) -> bool:
    if evaluation.get("compatible") is True or evaluation.get("preflight_errors"):
        return False
    evidence = (
        (evaluation.get("compatibility_messages") or [])
        + (evaluation.get("scheduling_messages") or [])
        + [evaluation.get("error") or ""]
    )
    return any(
        marker in message.casefold()
        for message in evidence
        for marker in (
            "unable to find a schedulable worker",
            "resource overcommit",
            "allocatable vram",
        )
    )


def _gpu_selector_ids(selector: Optional[GPUSelector]) -> set[str]:
    return set(selector.gpu_ids or []) if selector else set()


def _vram_limit(payload, roles, gpus) -> tuple[Optional[_GPUHeadroom], int]:
    if roles:
        return _pd_vram_limit(payload, roles, gpus)
    selector = payload.gpu_selector
    count = (selector and selector.gpus_per_replica) or 1
    return (gpus[count - 1] if len(gpus) >= count else None), 1


def _pd_vram_limit(payload, roles, gpus) -> tuple[Optional[_GPUHeadroom], int]:
    selectors = [role.gpu_selector or payload.gpu_selector for role in roles]
    required = [
        role.replicas * ((selector and selector.gpus_per_replica) or 1)
        for role, selector in zip(roles, selectors)
    ]
    selected = [_gpu_selector_ids(selector) for selector in selectors]
    eligible = [
        [gpu for gpu in gpus if not ids or gpu.gpu_id in ids] for ids in selected
    ]
    eligible_gpus = {gpu for pool in eligible for gpu in pool}
    candidates = [gpu for gpu in gpus if gpu in eligible_gpus]
    slots = sum(required)
    if len(candidates) < slots:
        if any(role.replicas != count for role, count in zip(roles, required)):
            return None, 1
        shared = set.intersection(*(set(pool) for pool in eligible))
        gpu = max(shared, key=lambda gpu: (gpu.free_bytes, gpu.gpu_id), default=None)
        return gpu, slots
    if any(len(pool) < count for pool, count in zip(eligible, required)):
        return None, 1
    # Each role must have enough eligible GPUs, including when its selection
    # is tighter than the deployment-wide selection.
    role_limits = [pool[count - 1] for pool, count in zip(eligible, required)]
    limit = min(
        [candidates[slots - 1], *role_limits],
        key=lambda gpu: gpu.free_ratio,
    )
    return limit, 1


class AssistantTools:
    """Request-local state and authorized platform operations for the assistant."""

    def __init__(self, request: Request, ctx: TenantContext):
        self.app = request.app
        self.headers = {
            name: request.headers[name]
            for name in ("cookie", "authorization", "x-api-key", "x-organization-id")
            if name in request.headers
        }
        self.ctx = ctx
        self.actions: List[
            Union[AssistantAction, AssistantModelAction, AssistantBenchmarkAction]
        ] = []
        self.sources: dict[str, AssistantSource] = {}
        self.choices: List[AssistantChoice] = []
        self.questions: List[AssistantQuestion] = []
        self._planned_deployments: dict[str, tuple[ModelCreate, dict, dict]] = {}
        self._planned_benchmarks: dict[str, tuple[dict, dict, Optional[str]]] = {}

    def _platform_api(
        self, deployment: Optional[AssistantDeployment] = None, *, stream=False
    ):
        async def app(scope, receive, send):
            # Scope state is assigned by the server, never read from a client header.
            scope["state"] = {"assistant_deployment_id": deployment.model_id}
            await self.app(scope, receive, send)

        platform_app = app if deployment is not None else self.app
        return httpx.AsyncClient(
            base_url="http://assistant.internal",
            transport=(
                StreamingASGITransport(app=platform_app)
                if stream
                else httpx.ASGITransport(app=platform_app)
            ),
            headers=self.headers,
        )

    def _static_prompt(self, chat, domains, model, config):
        locale, language = _resolve_reply_locale(chat)
        return assistant_router.compose_system_prompt(
            domains,
            can_propose=_can_use_provider(self.ctx),
            is_org_member=self.ctx.org_role == OrgRole.MEMBER,
            is_local_qwen=_use_local_qwen_template(model, config),
            locale=locale,
            language=language,
        )

    async def _build_chat_context(self, api, chat):
        context = await self._page_context(api, chat.context) if chat.context else {}
        if chat.mentions:
            mentions = await self._hydrate_mentions(api, chat, context)
            if mentions:
                context["mentions"] = mentions
        if _chat_mode(chat) == "deploy":
            await self._add_deployable_cluster_hint(api, context)
        return context

    async def _add_deployable_cluster_hint(self, api, context):
        if _can_use_provider(self.ctx):
            try:
                clusters = await self._deployable_clusters(api)
                if len(clusters) == 1:
                    context["deployable_cluster"] = clusters[0]
            except httpx.HTTPError:
                pass

    async def list_mentions(self, query: Optional[str] = None) -> AssistantMentions:
        q = (query or "").strip()
        filters = {"search": q} if q else {}
        async with self._platform_api() as api:
            read = partial(self._mention_rows, api)
            requests = [
                read("/models", perPage=50, **filters),
                read("/workers", perPage=50, **filters),
                read("/gpu-devices", perPage=200),
                read("/model-sets", perPage=-1),
            ]
            if q:
                requests.append(read("/workers", perPage=50))
            deployments, workers, gpus, catalog, *inventory = await asyncio.gather(
                *requests
            )
        gpus_by_worker = defaultdict(list)
        for gpu in gpus:
            gpus_by_worker[gpu.get("worker_id")].append(gpu)
        max_free = _max_worker_free_gib(
            inventory[0] if inventory else workers, gpus_by_worker
        )
        deployments = sorted(deployments, key=_deployment_mention_rank)
        return AssistantMentions(
            deployments=[
                AssistantMentionDeployment.model_validate(row)
                for row in self._matching_mention_rows(deployments, q)
            ],
            workers=[
                AssistantMentionWorker(
                    **_project(row, "id name state cluster_id"),
                    gpu_summary=_mention_gpu_summary(gpus_by_worker.get(row["id"], [])),
                )
                for row in self._matching_mention_rows(workers, q)
            ],
            catalog=_catalog_mentions(catalog, q, max_free),
        )

    @staticmethod
    def _matching_mention_rows(rows, query) -> list[dict]:
        return [row for row in rows if query.casefold() in row["name"].casefold()][:6]

    async def _mention_rows(self, api, path, **params) -> list[dict]:
        try:
            return (await self._read(api, path, params=params))["items"]
        except Exception:
            # Each source is optional, including when an internal route fails.
            return []

    async def _hydrate_mentions(self, api, chat, context) -> list[dict]:
        seen = set()
        page = context.get("verified")
        if page and (resource_id := page.get("id")):
            resource = chat.context.resource
            if resource == "worker":
                seen.add(("worker", resource_id))
            elif resource in ("model", "playground") or (
                resource is None and chat.context.model_id
            ):
                seen.add(("deployment", resource_id))
        if context.get("last_deployment"):
            seen.add(("deployment", chat.context.deployment_id))

        hydrated = []
        catalog = None
        for mention in chat.mentions:
            key = (mention.kind, mention.id)
            if key in seen:
                continue
            seen.add(key)
            if mention.kind == "catalog":
                if catalog is None:
                    catalog = {
                        row.get("id"): row
                        for row in await self._mention_rows(
                            api, "/model-sets", perPage=-1
                        )
                    }
                row = catalog.get(mention.id)
                item = (
                    self._stateless_preview(_catalog_summary(row), row) if row else None
                )
            else:
                item = await self._hydrate_resource_mention(api, mention)
            if item:
                hydrated.append({"kind": mention.kind, **item})
        return hydrated

    async def _hydrate_resource_mention(
        self, api, mention: AssistantMention
    ) -> Optional[dict]:
        path = "models" if mention.kind == "deployment" else "workers"
        try:
            row = await self._read(api, f"/{path}/{mention.id}")
        except Exception:
            return None
        if mention.kind == "deployment":
            item = _project(
                row,
                "id name state backend backend_version replicas ready_replicas "
                "cluster_id state_message",
            )
            self._redact_state_message(item, self._secrets(row))
        else:
            item = _worker_summary(row)
            item.pop("labels", None)
            gpus = (row.get("status") or {}).get("gpu_devices") or []
            if summary := _mention_gpu_summary(gpus):
                item["gpu_summary"] = summary
        return self._stateless_preview(item, row)

    async def _page_context(
        self, api: httpx.AsyncClient, context: AssistantContext
    ) -> dict:
        if context.resource == "playground":
            return await self._playground_page_context(api, context)
        supplied = context.model_dump(exclude_none=True, exclude={"excerpt"})
        routes = {
            "model": "models",
            "instance": "model-instances",
            "worker": "workers",
            "benchmark": "benchmarks",
        }
        resource, resource_id = context.resource, context.resource_id
        if resource in (None, "model") and not resource_id and context.model_id:
            resource, resource_id = "model", context.model_id
        if resource in routes and resource_id:
            try:
                row = await self._read(api, f"/{routes[resource]}/{resource_id}")
                if resource == "instance" and context.excerpt:
                    supplied["excerpt"] = context.excerpt
                    supplied["excerpt_source"] = "User-attached historical log"
                if resource == "model":
                    supplied["verified"] = self._model_status(row)
                    supplied["verified_instances"] = await self._deployment_instances(
                        api, resource_id
                    )
                elif resource == "instance":
                    supplied["verified"] = assistant_diagnosis.summarize_page_instance(
                        row,
                        redact=partial(
                            _redact_text, secrets=self._secrets(row), limit=None
                        ),
                    )
                elif resource == "benchmark":
                    supplied["verified"] = self._benchmark_page_status(row)
                else:
                    supplied["verified"] = _project(
                        row,
                        "id name state model_id worker_id replicas ready_replicas backend "
                        "role state_message",
                    )
                    self._redact_state_message(supplied["verified"])
            except httpx.HTTPStatusError as exc:
                supplied["verification_error"] = f"HTTP {exc.response.status_code}"
        if context.deployment_id and (resource, resource_id) != (
            "model",
            context.deployment_id,
        ):
            try:
                supplied["last_deployment"] = await self._deployments(
                    api, context.deployment_id
                )
            except httpx.HTTPStatusError as exc:
                supplied["last_deployment_error"] = f"HTTP {exc.response.status_code}"
        return supplied

    def _benchmark_page_status(self, row: dict) -> dict:
        status = _project(
            row,
            "id name state state_message model_id model_name cluster_id dataset_name "
            "profile progress requests_per_second_mean request_latency_mean "
            "time_to_first_token_mean inter_token_latency_mean output_tokens_per_second_mean "
            "request_total request_successful request_errored",
        )
        self._redact_state_message(status, self._secrets(row))
        return {
            field: (
                value[:160]
                if isinstance(value, str) and field != "state_message"
                else value
            )
            for field, value in status.items()
        }

    async def _playground_page_context(
        self, api: httpx.AsyncClient, context: AssistantContext
    ) -> dict:
        supplied = context.model_dump(
            exclude_none=True,
            include={"path", "title", "resource", "tab", "name", "selected"},
        )
        if not context.name or context.selected or "," in context.name:
            return supplied
        try:
            data = await self._read(
                api, "/models", params={"search": context.name, "perPage": 50}
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in (403, 404):
                supplied["verification_error"] = f"HTTP {exc.response.status_code}"
        else:
            match = next(
                (row for row in data["items"] if row["name"] == context.name), None
            )
            if match is not None:
                supplied["verified"] = _project(
                    self._model_status(match),
                    "id name state state_message cluster_id replicas ready_replicas backend",
                )
        return supplied

    async def _execute_tool(
        self, api: httpx.AsyncClient, function: dict, chat: AssistantChatRequest
    ) -> dict:
        name = function["name"]
        if self.questions:
            return {
                "error": "Preference questions are ready. Wait for the user's answers."
            }
        if name not in _TOOLS:
            return {"error": "Unknown tool."}
        if error := _tool_permission_error(self.ctx, name):
            return {"error": error}
        args = None
        try:
            args = _TOOLS[name][1].model_validate_json(function["arguments"])
            if name in DOC_TOOLS:
                return await self._doc_tool(name, args)
            if name == "plan_deployment":
                args.model_query = _exact_user_spelling(args.model_query, chat)
                if args.local_path:
                    args.local_path = _exact_user_spelling(args.local_path, chat)
                return await self._plan_deployment(api, args, chat)
            if name == "inspect_cluster_context":
                return await self._inspect_cluster_context(api, args)
            if name in ("plan_benchmark", "propose_benchmark"):
                handler = (
                    self._plan_benchmark
                    if name == "plan_benchmark"
                    else self._propose_benchmark
                )
                return await handler(api, args, chat)
            if name not in (
                "evaluate_deployment",
                "propose_deployment",
                "propose_model_change",
            ):
                return await self._read_tool(api, name, args)
            if name == "propose_model_change":
                return await self._model_change(api, args)
            if args.repo_id:
                args.repo_id = _exact_user_spelling(args.repo_id, chat)
            return await self._deployment(api, name, args)
        except (httpx.HTTPStatusError, ValueError) as exc:
            return {
                **_tool_error(exc, self._secrets(args.model_dump() if args else {})),
                **(
                    {"status": "incompatible", "plans": []}
                    if name == "plan_deployment"
                    else {}
                ),
                "next_action": (
                    "Correct the invalid fields or use a visible resource ID, then retry."
                ),
            }

    async def call_stateless_tool(
        self,
        api: httpx.AsyncClient,
        name: str,
        arguments: dict,
        *,
        doc_max_bytes: int = 6144,
    ) -> dict:
        """Run an authorized tool and return its result without preparing UI cards."""
        if name not in _TOOLS:
            return {"error": "Unknown tool."}
        if name in UI_ONLY_TOOLS:
            return {"error": "This tool is only available in the Web UI assistant."}
        if error := _tool_permission_error(self.ctx, name):
            return {"error": error}
        try:
            args = _TOOLS[name][1].model_validate(arguments)
            if name in DOC_TOOLS:
                return await self._doc_tool(name, args, max_bytes=doc_max_bytes)
            if name == "plan_deployment":
                return await self._plan_deployment(api, args, stateless=True)
            if name == "plan_benchmark":
                return await self._plan_benchmark(api, args, None)
            if name == "propose_model_change":
                return await self._model_change(api, args, stateless=True)
            if name == "inspect_cluster_context":
                return await self._inspect_cluster_context(api, args)
            if name == "evaluate_deployment":
                return await self._deployment(api, name, args)
            return await self._read_tool(api, name, args)
        except (httpx.HTTPStatusError, ValueError) as exc:
            return _tool_error(exc, self._secrets(arguments))

    @staticmethod
    async def _doc_tool(name, args, *, max_bytes=3072):
        if name == "search_docs":
            return await assistant_docs.search_docs_async(**args.model_dump())
        return await assistant_docs.read_doc_async(
            max_bytes=max_bytes, **args.model_dump()
        )

    async def _read_tool(self, api, name, args):
        if name == "ask_user_questions":
            if self.actions:
                return {
                    "error": "A confirmation card is already prepared. "
                    "Present the proposal instead of asking more questions."
                }
            self.questions = args.questions
            self.choices.clear()
            return {
                "status": "questions_prepared",
                "next_action": "Introduce the questions with a short plain-language message.",
            }
        if name in (
            "lookup_runtime_config",
            "inspect_gpustack_source",
            "inspect_model_diagnostics",
            "inspect_model_instance",
            "get_model_instance_logs",
            "get_resource_metrics",
            "inspect_request_trace",
            "lookup_request_traces",
            "get_model_metrics",
            "inspect_system_health",
            "query_system_logs",
            "get_benchmarks",
        ):
            return await self._read_evidence(api, name, args)
        if name == "get_resources":
            return await self._resources(api, args)
        if name == "get_model_config":
            return await self._model_config(api, args.model_id)
        if name == "get_deployments":
            return await self._deployments(api, args.model_id, args.search)
        if name == "search_catalog":
            return await self._search_catalog(api, args)
        if name == "get_catalog_specs":
            return await self._catalog_specs(api, args)
        if name == "resolve_pd_modes":
            return await self._pd_modes(api, args)
        if name == "get_inference_backends":
            return await self._inference_backends(api, args)
        if name == "get_cluster_topology":
            return await self._cluster_topology(api, args.cluster_id)
        if name == "get_cache_services":
            return await self._cache_service_summaries(api, args)
        if name == "get_model_files":
            return await self._list(
                api,
                "/model-files",
                "id source huggingface_repo_id huggingface_filename model_scope_model_id "
                "model_scope_file_path local_path worker_id state size",
                {"perPage": 20, **args.model_dump(exclude_none=True)},
            )
        return {"topic": args.topic, "guide": DEPLOYMENT_GUIDES[args.topic]}

    def _record_source(self, path, summary):
        self.sources[path] = AssistantSource(name=f"/v2{path}", summary=summary)

    async def _model_diagnostics(self, api, args):
        async def metrics_fetcher(model_id):
            return await assistant_optimization.fetch_model_metrics(
                model_id=model_id,
                window="1h",
                role="all",
                read_json=partial(self._read_v2, api),
            )

        async with self._platform_api(stream=True) as log_api:
            return await assistant_diagnosis.inspect_model_diagnostics(
                api,
                **args.model_dump(),
                read_json=self._read,
                redact=partial(_redact_text, secrets=self._secrets({}), limit=None),
                mask_params=_mask_parameters,
                secrets_fn=self._secrets,
                gpu_summary=_gpu_summary,
                worker_summary=_worker_summary,
                record_source=self._record_source,
                log_api=log_api,
                metrics_fetcher=(
                    metrics_fetcher if _can_use_provider(self.ctx) else None
                ),
            )

    async def _model_config(self, api: httpx.AsyncClient, model_id: int) -> dict:
        if not _can_use_provider(self.ctx):
            return {
                "error": "Model configuration requires organization owner permissions."
            }
        row = await self._read(api, f"/models/{model_id}")
        result = mask_model_env(
            ModelUpdate.model_validate(row).model_dump(
                mode="json", exclude={"owner_principal_id", "run_command", "meta"}
            ),
            diagnostic=True,
        )
        secrets = self._secrets(row)
        for spec in [result, *(result.get("roles") or [])]:
            spec.pop("run_command", None)
            if spec.get("backend_parameters"):
                spec["backend_parameters"] = _mask_parameters(
                    spec["backend_parameters"], secrets
                )
        return result

    async def _read_v2(self, api, path, *, params=None):
        return await self._read(api, path.removeprefix("/v2"), params=params)

    async def _read_evidence(self, api, name, args):
        if name == "lookup_runtime_config":
            return await assistant_source.lookup_runtime_config(**args.model_dump())
        if name == "inspect_gpustack_source":
            return await assistant_source.inspect_gpustack_source(**args.model_dump())
        if name == "inspect_model_diagnostics":
            return await self._model_diagnostics(api, args)
        read_json = partial(self._read_v2, api)
        if name == "get_resource_metrics":
            return await assistant_optimization.fetch_resource_metrics(
                **args.model_dump(), read_json=read_json
            )
        if name == "get_benchmarks":
            return await assistant_optimization.fetch_benchmarks(
                **args.model_dump(),
                read_json=read_json,
                mask_params=_mask_parameters,
                secrets_fn=self._secrets,
            )
        if name == "inspect_request_trace":
            return await assistant_tracing.fetch_request_trace(
                **args.model_dump(), read_json=read_json
            )
        if name == "lookup_request_traces":
            return await assistant_tracing.lookup_request_traces(
                **args.model_dump(), read_json=read_json
            )
        if name == "get_model_metrics":
            return await assistant_optimization.fetch_model_metrics(
                **args.model_dump(), read_json=read_json
            )
        if name == "inspect_system_health":
            return await assistant_system_diagnosis.fetch_system_health(
                read_json=read_json
            )

        redact = partial(_redact_text, secrets=self._secrets({}), limit=None)
        if name == "query_system_logs":
            return await assistant_system_diagnosis.fetch_system_logs(
                **args.model_dump(), read_json=read_json, redact=redact
            )

        async with self._platform_api(stream=True) as log_api:
            if name == "get_model_instance_logs":
                return await assistant_diagnosis.fetch_model_instance_logs(
                    log_api,
                    **args.model_dump(),
                    redact=redact,
                    record_source=self._record_source,
                )
            return await assistant_diagnosis.inspect_model_instance(
                api,
                **args.model_dump(),
                log_api=log_api,
                read_json=self._read_v2,
                redact=redact,
                mask_params=_mask_parameters,
                secrets_fn=self._secrets,
                gpu_summary=_gpu_summary,
                worker_summary=_worker_summary,
                record_source=self._record_source,
            )

    async def _plan_benchmark(
        self, api, args: _BenchmarkPlan, chat: Optional[AssistantChatRequest]
    ) -> dict:
        if not _can_use_provider(self.ctx):
            return {
                "error": "Benchmark proposals require organization owner permissions."
            }
        model_id = args.model_id
        if model_id is None:
            models = await self._pages(
                api, "/models", 50, {"state": "ready"}, all_pages=True
            )
            ready = [
                row for row in models["items"] if _benchmark_model_error(row) is None
            ]
            if not ready:
                return {
                    "status": "incompatible",
                    "error": "No running LLM is ready to benchmark.",
                    "next_action": "Deploy or start an LLM first.",
                }
            if len(ready) > 1:
                zh = _prefers_chinese(chat)
                question = AssistantQuestion(
                    id="benchmark_model",
                    question=(
                        "您想压测哪个模型？"
                        if zh
                        else "Which running model do you want to benchmark?"
                    ),
                    allow_other=True,
                    options=[
                        AssistantQuestionOption(label=row["name"][:120])
                        for row in ready[:4]
                    ],
                )
                return self._benchmark_questions(
                    [question],
                    "Multiple running LLMs available.",
                    stateless=chat is None,
                )
            model_id = ready[0]["id"]

        row = await self._read(api, f"/models/{model_id}")
        if error := _benchmark_model_error(row):
            return {"status": "incompatible", "error": error}

        explicit_fields = args.model_fields_set & _BENCHMARK_LOAD_FIELDS
        intent = "Custom" if explicit_fields else None
        if args.goal != "auto":
            intent = args.goal.title()
        if intent is None:
            return self._benchmark_questions(
                _benchmark_preference_questions(_prefers_chinese(chat)),
                "Benchmark goal is not specified by the user.",
                stateless=chat is None,
            )
        return await self._prepare_benchmark_plan(
            api, args, model_id, row, intent, explicit_fields, stateless=chat is None
        )

    def _benchmark_questions(
        self,
        questions: list[AssistantQuestion],
        reason: str,
        *,
        stateless: bool = False,
    ) -> dict:
        if not stateless:
            self.questions = questions
            self.choices.clear()
        return {
            "status": "needs_choice",
            "reason": reason,
            "questions": [
                question.model_dump(mode="json", exclude_unset=True)
                for question in questions
            ],
        }

    async def _prepare_benchmark_plan(
        self,
        api,
        args: _BenchmarkPlan,
        model_id: int,
        row: dict,
        profile: str,
        explicit_fields: set[str],
        *,
        stateless: bool = False,
    ) -> dict:
        instance_name = None
        if not row.get("roles"):
            running = await self._list(
                api,
                "/model-instances",
                "name state",
                {
                    "model_id": model_id,
                    "perPage": 100,
                    "state": ModelInstanceStateEnum.RUNNING.value,
                },
            )
            instance_name = next(
                (
                    item["name"]
                    for item in running["items"]
                    if item["state"] == ModelInstanceStateEnum.RUNNING
                ),
                None,
            )
            if not instance_name:
                return {
                    "status": "incompatible",
                    "error": "The target model has no running instance. "
                    "Wait for an instance to be ready, then retry.",
                }

        model_name = row["name"]
        explicit_name = (args.name or "").strip()
        name = explicit_name or _benchmark_name(model_name, model_id, profile)
        unused = await self._unused_benchmark_name(api, name)
        if explicit_name and unused != explicit_name:
            return {
                "error": "A benchmark with that name already exists.",
                "next_action": f"Retry plan_benchmark with name {unused!r}.",
            }

        description = (
            _redact_text(args.description, self._secrets(row))
            if args.description
            else None
        )
        load = _benchmark_load(args, profile, explicit_fields)
        fixed_fields = {
            key for key in explicit_fields if getattr(args, key) is not None
        }
        fixes = _fit_benchmark_context(load, row, fixed_fields)
        benchmark = BenchmarkCreate.model_validate(
            {
                "name": unused,
                "model_id": model_id,
                "model_name": model_name,
                "model_instance_name": instance_name,
                "profile": profile,
                "dataset_name": args.dataset_name or DATASET_RANDOM,
                "target_mode": args.target_mode,
                "description": description,
                **load,
            }
        )
        try:
            _validate_load_config(benchmark)
        except BadRequestException as exc:
            return {"error": exc.message}
        payload = benchmark.model_dump(
            mode="json", exclude_none=True, exclude_unset=True
        )
        if stateless:
            return {"status": "ready", "payload": payload, "auto_fixes": fixes}
        plan_id = f"benchmark_plan_{len(self._planned_benchmarks) + 1}"
        self._planned_benchmarks[plan_id] = (payload, row, description)
        return {
            "status": "ready",
            "plan_id": plan_id,
            "summary": _project(
                payload,
                "name model_id model_name model_instance_name profile dataset_name "
                "dataset_input_tokens dataset_output_tokens request_rate total_requests "
                "target_mode",
            ),
            "auto_fixes": fixes,
            "next_action": (
                f"Call propose_benchmark(plan_id={plan_id!r}) to prepare "
                "the benchmark confirmation card."
            ),
        }

    async def _propose_benchmark(
        self, api, args: _BenchmarkProposal, chat: AssistantChatRequest
    ) -> dict:
        if not _can_use_provider(self.ctx):
            return {
                "error": "Benchmark proposals require organization owner permissions."
            }
        plan_id = args.plan_id
        if plan_id is None:
            fields = args.model_dump(exclude={"plan_id", "profile"}, exclude_unset=True)
            plan = await self._plan_benchmark(
                api,
                _BenchmarkPlan(**fields, goal=(args.profile or "auto").lower()),
                chat,
            )
            if plan.get("status") != "ready":
                return plan
            plan_id = plan["plan_id"]

        planned = self._planned_benchmarks.get(plan_id)
        if planned is None:
            return {
                "error": "Unknown benchmark plan ID for this turn.",
                "next_action": "Call plan_benchmark and use the returned plan_id.",
            }
        payload, row, description = planned
        model_name = row["name"]
        self.actions.append(
            AssistantBenchmarkAction(
                type="create_benchmark",
                title=f"Benchmark {model_name}",
                description=description
                or f"Run the {payload['profile']} benchmark on {model_name}.",
                model_id=payload["model_id"],
                model_name=model_name,
                payload=payload,
            )
        )
        self.choices.clear()
        self.questions.clear()
        return {
            "proposed": "create_benchmark",
            "name": payload["name"],
            "model": model_name,
            "requires_confirmation": True,
        }

    async def _unused_benchmark_name(self, api, name: str) -> str:
        candidate = name
        index = 2
        while True:
            matches = await self._pages(
                api, "/benchmarks", 50, {"search": candidate}, all_pages=True
            )
            if all(
                row["name"].casefold() != candidate.casefold()
                for row in matches["items"]
            ):
                return candidate
            suffix = f"-{index}"
            candidate = f"{name[:120 - len(suffix)]}{suffix}"
            index += 1

    def _secrets(self, payload) -> tuple[str, ...]:
        values = set(_env_values(payload))
        if authorization := self.headers.get("authorization"):
            values.add(authorization.split(" ", 1)[-1])
        if api_key := self.headers.get("x-api-key"):
            values.add(api_key)
        for cookie in self.headers.get("cookie", "").split(";"):
            if value := cookie.partition("=")[2].strip():
                values.add(value)
        return tuple(sorted(values - {""}, key=len, reverse=True))

    def _stateless_preview(self, payload: dict, source: Optional[dict] = None) -> dict:
        secrets = self._secrets([payload, source])

        def redact(value):
            if isinstance(value, list):
                return [redact(item) for item in value]
            if isinstance(value, dict):
                return {
                    key: (
                        _mask_parameters(item, secrets)
                        if key == "backend_parameters" and isinstance(item, list)
                        else redact(item)
                    )
                    for key, item in value.items()
                }
            return (
                _redact_text(value, secrets, limit=None)
                if isinstance(value, str)
                else value
            )

        return redact(mask_model_env(payload))

    async def _read(
        self,
        api: httpx.AsyncClient,
        path: str,
        *,
        params: Optional[dict] = None,
        evaluation: Optional[dict] = None,
    ) -> dict:
        if evaluation is None:
            response = await api.get(f"/v2{path}", params=params)
        else:
            response = await api.post("/v2/model-evaluations", json=evaluation)
        response.raise_for_status()
        data = response.json()
        summary = (
            f'{data["pagination"]["total"]} total'
            if "pagination" in data
            else "Query succeeded"
        )
        self.sources[path] = AssistantSource(name=f"/v2{path}", summary=summary)
        return data

    async def _search_catalog(self, api, args: _CatalogSearch) -> dict:
        data = await self._read(api, "/model-sets", params={"perPage": -1})
        rows = data["items"]
        query = args.search or ""
        if args.categories in _CATALOG_CATEGORIES:
            rows = [
                row for row in rows if args.categories in (row.get("categories") or [])
            ]
        elif args.categories:
            query = f"{query} {args.categories}".strip()

        if query:
            ranked = []
            for row in rows:
                rank = _catalog_match_rank(row, query)
                if rank is not None:
                    ranked.append((rank, row))
            rows = [row for _, row in sorted(ranked, key=lambda match: match[0])]

        total = len(rows)
        start = (args.page - 1) * _CATALOG_PAGE_SIZE
        items = [
            _catalog_summary(row) for row in rows[start : start + _CATALOG_PAGE_SIZE]
        ]

        total_pages = (total + _CATALOG_PAGE_SIZE - 1) // _CATALOG_PAGE_SIZE
        result = {
            "items": items,
            "total": total,
            "page": args.page,
            "total_pages": total_pages,
            "truncated": len(items) < total,
        }
        if result["truncated"] and not query:
            result["next_action"] = _CATALOG_BROWSE_NEXT_ACTION
        elif total > 1:
            result["next_action"] = _CATALOG_NEXT_ACTION
        return result

    async def _list(
        self,
        api: httpx.AsyncClient,
        path: str,
        fields: str,
        filters: Optional[dict] = None,
    ) -> dict:
        data = await self._read(api, path, params={"perPage": 5, **(filters or {})})
        return {
            "total": data["pagination"]["total"],
            "items": [_project(row, fields) for row in data["items"]],
        }

    async def _pages(
        self, api, path, page_size, filters=None, *, all_pages=False
    ) -> dict:
        params = {"perPage": page_size, **(filters or {})}
        data = await self._read(api, path, params=params)
        items = data["items"]
        total = data["pagination"]["total"]
        if all_pages and len(items) < total:
            for page in range(2, data["pagination"]["totalPage"] + 1):
                next_page = await self._read(api, path, params={**params, "page": page})
                items.extend(next_page["items"])
        return {"items": items, "total": total}

    async def _deployable_clusters(self, api) -> list[dict]:
        data = await self._pages(
            api,
            "/clusters",
            50,
            {"mine": "true", "gpu_instance_enabled": "false"},
            all_pages=True,
        )
        return [
            _project(row, "id name state provider workers ready_workers gpus")
            for row in data["items"]
        ]

    async def _deployable_cluster_ids(self, api) -> set[int]:
        return {row["id"] for row in await self._deployable_clusters(api)}

    async def _resources(self, api: httpx.AsyncClient, args: _Resources) -> dict:
        if args.cluster_id is not None:
            cluster = await self._read(api, f"/clusters/{args.cluster_id}")
            clusters = {"items": [{**cluster, "id": args.cluster_id}], "total": 1}
        else:
            filters = (
                {"mine": "true", "gpu_instance_enabled": "false"}
                if args.deployable_only
                else {}
            )
            clusters = await self._pages(api, "/clusters", 50, filters)
        if args.deployable_only and args.cluster_id is None:
            deployable = {item["id"] for item in clusters["items"]}
        else:
            deployable = await self._deployable_cluster_ids(api)
        clusters["items"] = [
            {
                **_project(row, "id name state provider workers ready_workers gpus"),
                "deployable": row["id"] in deployable,
            }
            for row in clusters["items"]
            if not args.deployable_only or row["id"] in deployable
        ]
        scoped = args.cluster_id is not None
        filters = {"cluster_id": args.cluster_id} if scoped else {}
        if scoped and args.deployable_only and not clusters["items"]:
            empty = {"total": 0, "items": []}
            return {"clusters": empty, "workers": empty, "gpus": empty}
        workers = await self._pages(
            api, "/workers", 100 if scoped else 50, filters, all_pages=scoped
        )
        gpus = await self._pages(
            api, "/gpu-devices", 200 if scoped else 100, filters, all_pages=scoped
        )
        truncated = any(
            len(page["items"]) < page["total"] for page in (clusters, workers, gpus)
        )
        if args.deployable_only:
            for page in (workers, gpus):
                page["items"] = [
                    row for row in page["items"] if row.get("cluster_id") in deployable
                ]
                page["total"] = len(page["items"])
        workers["items"] = [_worker_summary(row) for row in workers["items"]]
        gpus["items"] = [_gpu_summary(row) for row in gpus["items"]]
        result = {"clusters": clusters, "workers": workers, "gpus": gpus}
        if truncated:
            result.update(
                truncated=True,
                hint="Specify cluster_id to read the full worker and GPU inventory.",
            )
        return result

    async def _catalog_rows(self, api, model_set_id, cluster_id):
        return await self._pages(
            api,
            f"/model-sets/{model_set_id}/specs",
            50,
            {"cluster_id": cluster_id} if cluster_id is not None else {},
            all_pages=True,
        )

    async def _find_model_sources(self, api, query, model_set_id=None):
        if model_set_id is not None:
            catalog = {"items": [{"id": model_set_id}], "total": 1}
        elif query.startswith("/"):
            catalog = {"items": [], "total": 0}
        else:
            search = query.rstrip("/").rsplit("/", 1)[-1][:80]
            catalog = await self._pages(api, "/model-sets", 5, {"search": search})
            catalog["items"] = [
                _project(row, "id name") for row in catalog["items"] if row.get("id")
            ]
        files = await self._read_tool(api, "get_model_files", _ModelFiles(search=query))
        return catalog, files

    async def _inspect_cluster_context(self, api, args: _ClusterContext) -> dict:
        clusters = await self._deployable_clusters(api)
        target = args.cluster_id
        if target is None and len(clusters) == 1:
            target = clusters[0]["id"]
        if target is not None:
            await self._read(api, f"/clusters/{target}")
            clusters = [cluster for cluster in clusters if cluster["id"] == target]
        for cluster in clusters:
            rows = await self._pages(
                api, "/gpu-devices", 200, {"cluster_id": cluster["id"]}, all_pages=True
            )
            cluster["gpu_inventory"] = _group_gpus(rows["items"])
        result = {"clusters": clusters, "target_cluster_id": target}
        if target is not None:
            result["backends"] = (
                await self._inference_backends(
                    api, _BackendLookup(cluster_id=target), recent=5
                )
            )["items"]
        if args.model_query:
            catalog, files = await self._find_model_sources(api, args.model_query)
            if target is not None:
                for entry in catalog["items"]:
                    specs = await self._catalog_specs(
                        api, _CatalogSpecs(cluster_id=target, model_set_id=entry["id"])
                    )
                    entry["specs"] = specs["items"][:5]
                    entry["specs_total"] = specs["total"]
            result.update(catalog=catalog["items"], model_files=files)
            if catalog["total"] > 1:
                result["next_action"] = _CATALOG_NEXT_ACTION
        if args.include_pd and target is not None:
            result["pd"] = await self._inspect_pd_context(
                api, target, result["backends"]
            )
        return result

    async def _inspect_pd_context(self, api, cluster_id, backends):
        resolutions = {}
        for backend in backends:
            name = canonical_builtin_backend_name(backend["backend_name"])
            if name not in (BackendEnum.VLLM, BackendEnum.SGLANG, BackendEnum.CUSTOM):
                continue
            resolved = await self._resolve_pd(api, cluster_id, name)
            resolutions[name] = {
                **_project(resolved, "mode vendor candidate_vendors unresolved_reason"),
                "compatible_modes": [
                    option["name"]
                    for option in resolved["options"]
                    if option["eligible"]
                ],
            }
        topology = await self._cluster_topology(api, cluster_id)
        return {
            "resolutions": resolutions,
            "gather_layers": topology["layers"],
            "node_layer": NODE_LAYER,
        }

    async def _catalog_specs(self, api, args):
        data = await self._catalog_rows(api, args.model_set_id, args.cluster_id)
        if args.cluster_id is None:
            data["hint"] = (
                "Query again with the target cluster_id before using spec_index."
            )
        data["items"] = [
            {
                **_project(
                    row,
                    "name mode backend backend_version source huggingface_repo_id "
                    "model_scope_model_id huggingface_filename model_scope_file_path "
                    "quantization gpu_filters categories",
                ),
                "spec_index": index,
                "name": row.get("name"),
                "backend_parameters": _mask_parameters(
                    row.get("backend_parameters") or [], self._secrets(row)
                ),
                "env_keys": sorted(row.get("env") or {}),
            }
            for index, row in enumerate(data["items"])
        ]
        return data

    async def _pd_modes(self, api, args):
        resolution = await self._read(
            api, "/pd-modes/resolve", params=args.model_dump(exclude_none=True)
        )
        catalog = await self._read(api, "/pd-modes", params={"perPage": -1})
        resolved_mode = resolution.get("mode")
        related = {
            option["name"]
            for option in resolution.get("options") or []
            if (
                option.get("ineligible_code") != "backend_mismatch"
                if args.backend
                else option["eligible"]
            )
        }
        modes = []
        for row in catalog["items"]:
            backends = {name.casefold() for name in row.get("backends") or []}
            if (
                (args.backend or resolved_mode)
                and row["name"] not in related
                and row["name"] != resolved_mode
                and row["name"] != PDModeEnum.CUSTOM
                and (not args.backend or args.backend.casefold() not in backends)
            ):
                continue
            mode = _project(row, "name backends")
            router = (
                PDRouter.model_validate(row["router"]) if row.get("router") else None
            )
            mode["has_managed_router"] = (
                router is not None
                and router.protocol != PDRouterProtocolEnum.USER_PROVIDED
            )
            if router is not None:
                mode.update(
                    router_protocol=router.protocol.value,
                    membership_update=router.membership_update.value,
                    tunable_args=[
                        _project(
                            arg.model_dump(), "flag default options value_type min max"
                        )
                        for arg in router.tunable_args
                    ],
                    platform_owned_flags=router.platform_owned_flags,
                )
            modes.append(mode)
        if (args.backend or resolved_mode) and "options" in resolution:
            names = {mode["name"] for mode in modes}
            resolution["options"] = [
                option for option in resolution["options"] if option["name"] in names
            ]
        return {**resolution, "modes": modes}

    async def _resolve_pd(self, api, cluster_id, backend, vendor=None):
        args = _PDResolution(cluster_id=cluster_id, backend=backend, vendor=vendor)
        return await self._read(
            api, "/pd-modes/resolve", params=args.model_dump(exclude_none=True)
        )

    async def _inference_backends(self, api, args, *, recent=None):
        data = await self._read(
            api,
            "/inference-backends/list",
            params=args.model_dump(include={"cluster_id"}, exclude_none=True),
        )
        items = []
        for row in data["items"]:
            if (
                args.backend_name
                and row["backend_name"].casefold() != args.backend_name.casefold()
            ):
                continue
            backend = _project(
                row, "backend_name is_built_in backend_source default_version enabled"
            )
            versions = [
                v["version"]
                for v in row.get("versions") or []
                if not v.get("is_deprecated")
            ]
            default = backend.get("default_version")
            limit = (15 if args.backend_name else 8) if recent is None else recent
            backend["versions"] = (
                [
                    default,
                    *[version for version in versions if version != default][
                        : limit - (recent is None)
                    ],
                ]
                if default
                else versions[:limit]
            )
            items.append(backend)
        return {"items": items}

    async def _cluster_topology(self, api, cluster_id):
        data = await self._read(api, f"/clusters/{cluster_id}/topology")
        layers = [
            _project(layer, "id name active domains classified unclassified")
            for layer in data["layers"]
            if layer["active"] and not layer.get("disabled")
        ]
        domains = []
        pending = list((data.get("tree") or {}).get("children", []))
        while pending and len(domains) < 100:
            domain = pending.pop()
            domains.append(
                _project(domain, "layer name workers gpus free_gpus unclassified")
            )
            pending.extend(domain.get("children", []))
        return {
            "layers": layers,
            "domains": domains,
            "truncated": bool(pending),
            "hint": "The built-in node layer is always available.",
        }

    async def _cache_service_summaries(self, api, args):
        services = await self._list(
            api,
            "/cache-services",
            "id name cluster_id provider_name state ready_instances",
            {"perPage": 20, **args.model_dump(exclude_none=True)},
        )
        for service in services["items"]:
            if "ready_instances" in service:
                continue
            instances = await self._read(
                api, f'/cache-services/{service["id"]}/instances'
            )
            service["ready_instances"] = sum(
                row["state"] == CacheServiceStateEnum.RUNNING
                for row in instances["items"]
            )
        return services

    async def _deployments(
        self,
        api: httpx.AsyncClient,
        model_id: Optional[int],
        search: Optional[str] = None,
    ) -> dict:
        model_ids = None
        if model_id is None:
            models = await self._pages(
                api, "/models", 50, {"search": search} if search else None
            )
            if len(models["items"]) < models["total"]:
                models["truncated"] = True
            if search:
                model_ids = [row["id"] for row in models["items"]]
            models["items"] = [self._model_status(row) for row in models["items"]]
        else:
            models = self._model_status(await self._read(api, f"/models/{model_id}"))
        return {
            "models": models,
            "instances": await self._deployment_instances(
                api, model_id, model_ids=model_ids
            ),
        }

    def _model_status(self, row: dict) -> dict:
        result = _project(
            row,
            "id name cluster_id state state_message replicas ready_replicas backend "
            "huggingface_repo_id role_status degradations roles disaggregation",
        )
        if result.get("roles"):
            result["roles"] = [
                _project(role, "name replicas backend backend_version")
                for role in result["roles"]
            ]
        self._redact_state_message(result, self._secrets(row))
        return result

    def _redact_state_message(self, row: dict, secrets=()) -> None:
        if row.get("state_message"):
            row["state_message"] = _redact_text(
                row["state_message"], secrets or self._secrets(row), limit=500
            )

    async def _deployment_instances(
        self,
        api: httpx.AsyncClient,
        model_id: Optional[int],
        *,
        model_ids: Optional[list[int]] = None,
    ) -> dict:
        page_size = 100
        instances = {"items": [], "total": 0}
        for target in [model_id] if model_ids is None else model_ids:
            params = {"perPage": page_size}
            if target is not None:
                params["model_id"] = target
            data = await self._list(
                api,
                "/model-instances",
                "id name model_id role state worker_id state_message download_progress",
                params,
            )
            remaining = page_size - len(instances["items"])
            instances["items"].extend(data["items"][:remaining])
            instances["total"] += data["total"]
        if len(instances["items"]) < instances["total"]:
            instances["truncated"] = True
        status = []
        for item in instances["items"]:
            self._redact_state_message(item)
            if not item.get("state"):
                continue
            role = f', {item["role"]}' if item.get("role") else ""
            detail = f'{item["name"]} (#{item["id"]}{role}): {item["state"]}'
            if item.get("state_message"):
                detail += f' · {item["state_message"]}'
            status.append(detail)
        if status:
            self.sources["/model-instances"].summary = "\n".join(status)[:1200]
        return instances

    @staticmethod
    def _proposal_update(row: dict, args: _ModelChange):
        patch = _model_update_patch(row, args)
        resume = None
        replicas = row.get("replicas", 0)
        requested = args.replicas if args.replicas is not None else (replicas or 1)
        if args.start and requested != replicas:
            if (row.get("scaling_schedule") or {}).get("enabled") or (
                patch.get("scaling_schedule") or {}
            ).get("enabled"):
                raise ValueError(
                    "Scheduled scaling owns replicas. Resume or disable the schedule "
                    "in the deployment's scaling controls."
                )
            if not requested:
                raise ValueError(
                    "Starting a deployment requires a positive replica count."
                )
            if (patch.get("roles", row.get("roles")) or []) and requested != 1:
                raise ValueError(
                    "For PD deployments, enable the group with replicas=1 and set the "
                    "counts on individual roles."
                )
            if replicas == 0:
                resume = requested
            else:
                patch["replicas"] = requested
        if not patch and resume is None:
            raise ValueError("Provide a deployment configuration change.")
        merged = ModelUpdate.model_validate(
            {**row, **patch, **({"replicas": resume} if resume is not None else {})}
        )
        patch = merged.model_dump(mode="json", include=set(patch))
        return patch, merged, resume

    async def _propose_model_update(self, api, row, args, *, stateless=False):
        try:
            patch, merged, resume = self._proposal_update(row, args)
        except ValueError as exc:
            return {
                **_tool_error(exc, self._secrets([row, args.model_dump()])),
                "next_action": (
                    'Correct the reported error. For flag edits, use config.parameters '
                    'such as {"--max-model-len": "8192"}. Call ask_user_questions '
                    "if the user needs to choose a repair."
                ),
            }
        evaluation = None
        if set(patch) - {"description"} or resume is not None:
            evaluation = await self._evaluate_configuration(api, merged, args.model_id)
            evaluation.pop("default_spec", None)
            if evaluation.get("compatible") is not True:
                evaluation["next_action"] = await self._update_evaluation_hint(
                    api, merged, evaluation
                )
                return evaluation

        before = _project(row, "replicas ready_replicas")
        before.update(mask_model_env({key: row.get(key) for key in patch}))
        after = mask_model_env(patch)
        if resume is not None:
            after["replicas"] = resume
        return self._model_change_result(
            AssistantModelAction(
                type="update_model",
                model_id=row["id"],
                model_name=row["name"],
                patch=patch,
                before=before,
                after=after,
                expected_updated_at=row.get("updated_at"),
                can_restart=bool(patch) and _can_restart_model(row),
                resume_replicas=resume,
                parameter_changes=describe_parameter_changes(row, patch),
                changed_fields=list(after),
            ),
            args.operation,
            evaluation,
            row,
            stateless=stateless,
        )

    def _model_change_result(self, action, operation, evaluation, row, *, stateless):
        if stateless:
            return self._stateless_preview(
                {
                    **action.model_dump(mode="json"),
                    "evaluation": evaluation,
                    "requires_confirmation": True,
                },
                row,
            )
        self.actions.append(action)
        return {
            "proposed": operation,
            "model": action.model_name,
            "requires_confirmation": True,
        }

    async def _update_evaluation_hint(self, api, model, evaluation: dict) -> str:
        hint = (
            "Address the evaluation findings before retrying. "
            "Call ask_user_questions if the user needs to choose between repairs "
            "such as lowering --max-model-len or adjusting the GPU memory fraction."
        )
        if not _failed_gpu_placement(evaluation):
            return hint
        roles = [
            role for role in model.roles or [] if role.name in {"prefill", "decode"}
        ]
        vendor = model.disaggregation and model.disaggregation.vendor
        try:
            gpus = await self._deployment_gpu_headroom(api, model, vendor)
        except httpx.HTTPError:
            return "Could not read eligible GPU headroom. " + hint
        limit, slots = _vram_limit(model, roles, gpus)
        if limit is None:
            return "No eligible GPU placement reported sufficient headroom. " + hint
        headroom = (
            f"The limiting eligible GPU reports {limit.free_ratio:.0%} free VRAM."
        )
        flag = _MEMORY_FRACTION_FLAGS.get((model.backend or "").casefold())
        if flag and limit.free_ratio >= (2 * slots + 1) / 20:
            fraction = limit.utilization(slots, max_steps=9 if slots > 1 else 17)
            headroom += (
                f" Use {flag}={fraction} as a headroom-based upper estimate "
                "and re-evaluate placement."
            )
        return f"{headroom} {hint}"

    async def _model_change(
        self, api: httpx.AsyncClient, args: _ModelChange, *, stateless: bool = False
    ) -> dict:
        if not _can_use_provider(self.ctx):
            return {"error": "Model changes require organization owner permissions."}
        row = await self._read(api, f"/models/{args.model_id}")
        if args.operation == "update":
            return await self._propose_model_update(api, row, args, stateless=stateless)
        if args.operation == "restart" and row.get("replicas") == 0:
            return {
                "error": "This deployment is paused. Propose an update with "
                "start=true to confirm a positive target replica count."
            }
        before = _project(row, "replicas ready_replicas description backend_version")
        after = {}
        changed = []
        current_revision = None
        evaluated_model = None
        replacement_id = args.model_id
        if args.operation == "scale":
            if row.get("roles") or (row.get("scaling_schedule") or {}).get("enabled"):
                return {"error": "Use the deployment scaling form for this model."}
            if args.replicas is None:
                return {"error": "Provide the desired replica count."}
            after = {"replicas": args.replicas}
            if args.replicas > row.get("replicas", 0):
                evaluated_model = ModelUpdate.model_validate({**row, **after})
                replacement_id = None
        if args.operation == "rollback":
            if not args.revision:
                return {"error": "Provide an existing revision number."}
            revision, current_revision = await self._model_revision(
                args.model_id, args.revision
            )
            if revision is None:
                return {"error": "Model revision not found."}
            changed = [
                field
                for field in REVISION_FIELDS
                if field in revision.spec and revision.spec[field] != row.get(field)
            ]
            if changed:
                evaluated_model = ModelUpdate.model_validate({**row, **revision.spec})
            before.update(mask_model_env({key: row.get(key) for key in changed}))
            after = mask_model_env({key: revision.spec[key] for key in changed})
        evaluation = None
        if evaluated_model is not None:
            evaluation = await self._evaluate_configuration(
                api, evaluated_model, replacement_id
            )
            evaluation.pop("default_spec", None)
            if evaluation.get("compatible") is not True:
                return evaluation
        return self._model_change_result(
            AssistantModelAction(
                type=f"{args.operation}_model",
                model_id=row["id"],
                model_name=row["name"],
                before=before,
                after=after,
                revision=args.revision if args.operation == "rollback" else None,
                current_revision=current_revision,
                changed_fields=changed,
            ),
            args.operation,
            evaluation,
            row,
            stateless=stateless,
        )

    @staticmethod
    async def _model_revision(model_id: int, revision_number: int):
        async with async_session() as session:
            revision = (
                await session.exec(
                    select(ModelRevision).where(
                        ModelRevision.model_id == model_id,
                        ModelRevision.revision == revision_number,
                    )
                )
            ).one_or_none()
            current_revision = (
                await session.exec(
                    select(ModelRevision.revision)
                    .where(ModelRevision.model_id == model_id)
                    .order_by(ModelRevision.revision.desc())
                    .limit(1)
                )
            ).first()
        return revision, current_revision

    def _record_choice(self, title, options, *, stateless=False) -> list[dict]:
        choice = AssistantChoice(title=title, options=options)
        if not stateless:
            self.choices[:] = [choice]
        return [option.model_dump(exclude_none=True) for option in choice.options]

    async def _plan_catalog(self, api, args, cluster_id, entries):
        if args.spec_index is not None and args.model_set_id is None:
            raise ValueError(
                "Specify model_set_id with spec_index from get_catalog_specs."
            )
        candidates = []
        query = args.model_query.casefold()
        for entry in entries:
            rows = await self._catalog_rows(api, entry["id"], cluster_id)
            if args.spec_index is not None:
                spec = self._select_catalog_spec(args, rows["items"])
                return [(entry["id"], args.spec_index, spec)]
            for index, spec in enumerate(rows["items"]):
                if args.source != "auto" and spec.get("source") != args.source:
                    continue
                if (
                    args.backend
                    and (spec.get("backend") or args.backend).casefold()
                    != args.backend.casefold()
                ):
                    continue
                if _matches_catalog_model(query, entry, spec, args.model_set_id):
                    candidates.append((entry["id"], index, spec))
        if args.model_set_id is not None and not candidates:
            raise ValueError(
                "No matching catalog specs for this cluster and settings. "
                "Check get_catalog_specs."
            )
        return candidates[:3]

    async def _plan_pd_config(
        self, api, args, cluster_id, backend
    ) -> tuple[dict, list[str]]:
        resolved = await self._resolve_pd(api, cluster_id, backend, args.vendor)
        mode = args.pd_mode or resolved.get("mode")
        options = {option["name"]: option for option in resolved["options"]}
        if not mode or resolved.get("unresolved_code") == "vendor_not_in_cluster":
            raise ValueError(
                resolved.get("unresolved_reason")
                or "Choose a compatible PD mode and vendor."
            )
        if mode not in options or not options[mode]["eligible"]:
            raise ValueError(
                (options.get(mode) or {}).get("ineligible_reason")
                or "Choose a compatible PD mode from resolve_pd_modes."
            )
        vendor = resolved.get("vendor") or args.vendor
        topology = await self._cluster_topology(api, cluster_id)
        roles = {}
        gpu_count = 0
        for name in ("prefill", "decode"):
            replicas = getattr(args, f"{name}_replicas") or 1
            ids = getattr(args, f"{name}_gpu_ids")
            role = {"replicas": replicas}
            if selector := _plan_gpu_selector(ids, args.gpus_per_replica):
                role["gpu_selector"] = selector
            roles[name] = role
            gpu_count += max(len(ids or []), replicas * (args.gpus_per_replica or 1))
        if mode != PDModeEnum.CUSTOM or args.router_replicas is not None:
            roles["router"] = {"replicas": args.router_replicas or 1}
        layer = args.gather_layer or _plan_gather_layer(topology, gpu_count)
        if layer == "node":
            layer = NODE_LAYER
        active = {NODE_LAYER, *(item["id"] for item in topology["layers"])}
        if layer not in active:
            raise ValueError(
                f"Choose an active gather_layer: {', '.join(sorted(active))}."
            )
        disaggregation = {
            key: value
            for key, value in {
                "mode": mode,
                "vendor": vendor,
                "readiness": args.readiness,
                "kv_load_failure_policy": args.kv_load_failure_policy,
            }.items()
            if value is not None
        }
        fixes = ["PD uses top-level replicas=1 and role counts."]
        if not args.pd_mode:
            fixes.append(f"Selected PD mode {mode} for {vendor or backend}.")
        if not args.gather_layer:
            fixes.append(f"Selected PreferGather layer {layer}.")
        if "router" in roles and args.router_replicas is None:
            fixes.append("Added one router using the managed recipe.")
        return {
            "disaggregation": disaggregation,
            "gather": {"strategy": "PreferGather", "layer": layer},
            "roles": roles,
        }, fixes

    async def _build_plan(self, api, args, cluster, catalog, files, pd):
        source = _plan_source(args, catalog, files)
        backend = (
            canonical_builtin_backend_name(args.backend or catalog.get("backend"))
            or BackendEnum.VLLM
        )
        config = {"parameters": args.parameters}
        if selector := _plan_gpu_selector(
            args.gpu_ids, None if pd else args.gpus_per_replica
        ):
            config["gpu_selector"] = selector
        if len(args.gpu_ids or []) == 1 and not pd:
            config["distributed_inference_across_workers"] = False
        fixes = []
        if pd:
            pd_config, fixes = await self._plan_pd_config(
                api, args, cluster["id"], backend
            )
            config.update(pd_config)
        flat = _Deployment(
            cluster_id=cluster["id"],
            name=args.name,
            backend=backend,
            replicas=1 if pd else args.replicas,
            **source,
            config=DeploymentEdits.model_validate(config),
        )
        if "backend_version" in args.model_fields_set:
            flat.backend_version = args.backend_version
        payload = self._deployment_payload(flat, catalog)
        if args.name is None and await self._name_conflicts(api, payload, cluster):
            previous = payload.name
            payload.name = await self._unused_deployment_name(api, payload, cluster)
            fixes.append(
                f"Selected unused name {payload.name} because {previous} is taken."
            )
        payload, evaluation = await self._evaluate_payload(api, flat, catalog, payload)
        errors, warnings = await self._deployment_preflight(
            api, payload, cluster, catalog, evaluation, True
        )
        evaluation.update(preflight_errors=errors, preflight_warnings=warnings)
        flag = _MEMORY_FRACTION_FLAGS.get(payload.backend.casefold())
        if flag and flag not in args.parameters and _failed_gpu_placement(evaluation):
            return await self._retry_plan_with_vram(
                api,
                args.vendor,
                flat,
                cluster,
                catalog,
                payload,
                evaluation,
                flag,
                fixes,
            )
        return payload, evaluation, fixes

    async def _deployment_gpu_headroom(self, api, payload, vendor):
        inventory = await self._pages(
            api, "/gpu-devices", 200, {"cluster_id": payload.cluster_id}, all_pages=True
        )
        selected = _gpu_selector_ids(payload.gpu_selector)
        gpus = []
        for row in inventory["items"]:
            if vendor and (row.get("vendor") or "").casefold() != vendor.casefold():
                continue
            total = (row.get("memory") or {}).get("total") or 0
            free = _free_vram(row)
            if total <= 0 or not free:
                continue
            gpu_id = _gpu_summary(row)["gpu_id"]
            if gpu_id and (not selected or gpu_id in selected):
                gpus.append(_GPUHeadroom(gpu_id, total, free))
        return sorted(gpus, key=lambda gpu: (-gpu.free_ratio, gpu.gpu_id))

    @staticmethod
    def _vram_retry_payload(payload, roles, gpus, flag):
        limit, slots = _vram_limit(payload, roles, gpus)
        shared = slots > 1
        if limit is None or (not shared and limit.free_ratio >= 0.9):
            return None

        utilization = limit.utilization(slots, max_steps=9 if shared else 17)
        setting = f"{flag}={utilization}"
        edits = {flag: [utilization]}
        if roles:
            adapted = {}
            for role in roles:
                parameters = role.backend_parameters
                if parameters is None:
                    parameters = payload.backend_parameters
                updates = {
                    "backend_parameters": _patch_parameters(parameters or [], edits)
                }
                if shared and not _gpu_selector_ids(role.gpu_selector):
                    updates["gpu_selector"] = GPUSelector(
                        gpu_ids=[limit.gpu_id], gpus_per_replica=1
                    )
                adapted[role.name] = role.model_copy(update=updates)
            retry = payload.model_copy(
                update={
                    "roles": [adapted.get(role.name, role) for role in payload.roles]
                }
            )
        else:
            retry = payload.model_copy(
                update={
                    "backend_parameters": _patch_parameters(
                        payload.backend_parameters or [], edits
                    )
                }
            )
        return retry, setting, limit, shared

    async def _retry_plan_with_vram(
        self, api, vendor, flat, cluster, catalog, payload, evaluation, flag, fixes
    ):
        roles = [
            role for role in payload.roles or [] if role.name in {"prefill", "decode"}
        ]
        vendor = vendor or (payload.disaggregation and payload.disaggregation.vendor)
        try:
            gpus = await self._deployment_gpu_headroom(api, payload, vendor)
        except httpx.HTTPError:
            gpus = []
            availability = "Could not read eligible GPU headroom."
        else:
            role_ids = [_gpu_selector_ids(role.gpu_selector) for role in roles]
            if role_ids and all(role_ids):
                selected = set.union(*role_ids)
                gpus = [gpu for gpu in gpus if gpu.gpu_id in selected]
            availability = "No eligible GPU reported positive free VRAM."
            if best := max(gpus, key=lambda gpu: gpu.free_bytes, default=None):
                availability = (
                    f"The eligible GPU with the most free VRAM reports "
                    f"{best.free_bytes / _GIB:.1f} GiB ({best.free_ratio:.0%}) free."
                )

        if adaptation := self._vram_retry_payload(payload, roles, gpus, flag):
            retry, setting, limit, shared = adaptation
            target = " per PD role" if roles else ""
            retry, checked = await self._evaluate_payload(api, flat, catalog, retry)
            errors, warnings = await self._deployment_preflight(
                api, retry, cluster, catalog, checked, True
            )
            if checked.get("compatible") is True and not errors:
                if shared:
                    target += f" to allow co-location on GPU {limit.gpu_id}"
                    warnings.append(
                        f"Prefill and decode can share GPU {limit.gpu_id} with lowered VRAM "
                        "utilization for functional testing or shared-GPU measurements. "
                        "Measure isolated production throughput on separate GPUs."
                    )
                fixes.append(
                    f"Set {setting}{target} to fit GPU headroom "
                    f"({limit.free_ratio:.0%} free VRAM reported alongside existing workloads)."
                )
                checked.update(preflight_errors=errors, preflight_warnings=warnings)
                return retry, checked, fixes
            availability += (
                f" The retry with {setting}{target} also failed deployment checks."
            )
        evaluation["next_action"] = (
            f"{availability} Re-plan with an appropriate {flag}, free VRAM by "
            "stopping an existing deployment, or choose a smaller or quantized model."
        )
        return payload, evaluation, fixes

    async def _plan_deployment(
        self,
        api,
        args: _DeploymentPlan,
        chat: Optional[AssistantChatRequest] = None,
        *,
        stateless: bool = False,
    ) -> dict:
        zh = _prefers_chinese(chat)
        if not _can_use_provider(self.ctx):
            return {
                "status": "incompatible",
                "error": "Deployment tools require organization owner permissions.",
                "next_action": "Ask an organization owner to plan the deployment.",
            }
        clusters = await self._deployable_clusters(api)
        if args.cluster_id is None and len(clusters) > 1:
            reason = "选择部署集群" if zh else "Multiple deployable clusters available."
            return {
                "status": "needs_choice",
                "reason": reason,
                "choices": self._record_choice(
                    reason,
                    [
                        AssistantChoiceOption(
                            label=cluster["name"],
                            description=(
                                f'集群 #{cluster["id"]}'
                                if zh
                                else f'Cluster #{cluster["id"]}'
                            ),
                            prompt=(
                                "Plan the requested deployment using "
                                f'cluster_id={cluster["id"]}. Keep my other settings.'
                            ),
                        )
                        for cluster in clusters
                    ],
                    stateless=stateless,
                ),
                "next_action": "Ask the user to select a cluster.",
            }
        cluster_id = (
            args.cluster_id
            if args.cluster_id is not None
            else (clusters[0]["id"] if clusters else None)
        )
        if not any(cluster["id"] == cluster_id for cluster in clusters):
            return {
                "status": "incompatible",
                "plans": [],
                "error": "No matching deployable cluster in this organization.",
                "next_action": "Use inspect_cluster_context to find a deployable cluster.",
            }
        cluster = {**await self._read(api, f"/clusters/{cluster_id}"), "id": cluster_id}
        catalog, files = await self._find_model_sources(
            api, args.local_path or args.model_query, args.model_set_id
        )
        candidates = await self._plan_catalog(api, args, cluster_id, catalog["items"])
        pd_fields = any(getattr(args, key) is not None for key in _PD_PLAN_FIELDS)
        pd = args.mode == "pd" or (args.mode == "auto" and pd_fields)
        if pd_fields and not pd:
            raise ValueError("Set mode=pd to use PD-specific fields.")
        return await self._evaluate_plans(
            api,
            args,
            cluster,
            candidates,
            files["items"],
            pd,
            zh=zh,
            stateless=stateless,
        )

    async def _evaluate_plans(
        self, api, args, cluster, candidates, files, pd, *, zh=False, stateless=False
    ):
        plans, viable, seen = [], [], set()
        for model_set_id, index, catalog in candidates or [(None, None, {})]:
            try:
                payload, evaluation, fixes = await self._build_plan(
                    api, args, cluster, catalog, files, pd
                )
            except (ValueError, httpx.HTTPStatusError) as exc:
                plans.append(
                    {
                        "compatible": False,
                        "preflight_errors": [
                            _tool_error(
                                exc, self._secrets([catalog, args.model_dump()])
                            )
                        ],
                        "model_set_id": model_set_id,
                        "spec_index": index,
                    }
                )
                continue
            signature = payload.model_dump_json()
            if signature in seen:
                continue
            seen.add(signature)
            summary = self._plan_summary(payload, cluster, evaluation, fixes, catalog)
            summary.update(model_set_id=model_set_id, spec_index=index)
            if stateless:
                summary["payload"] = self._stateless_preview(
                    payload.model_dump(mode="json", exclude_unset=True)
                )
            plans.append(summary)
            if summary["compatible"] and not summary["preflight_errors"]:
                if not stateless:
                    plan_id = f"plan_{len(self._planned_deployments) + 1}"
                    self._planned_deployments[plan_id] = (payload, cluster, evaluation)
                    summary["plan_id"] = plan_id
                viable.append(summary)
            elif any(
                "already exists" in error for error in evaluation["preflight_errors"]
            ):
                name = await self._unused_deployment_name(api, payload, cluster)
                summary["next_action"] = f"Ask whether to use the unused name {name!r}."
        return self._plan_result(plans, viable, zh=zh, stateless=stateless)

    def _plan_summary(self, payload, cluster, evaluation, fixes, catalog):
        errors = list(evaluation["preflight_errors"])
        if evaluation.get("compatible") is not True:
            errors.extend(evaluation.get("compatibility_messages") or [])
            errors.extend(evaluation.get("scheduling_messages") or [])
            if evaluation.get("error"):
                errors.append(evaluation["error"])
            if not errors:
                errors.append("Evaluation did not find a compatible placement.")
        return {
            "name": payload.name,
            "cluster_id": payload.cluster_id,
            "cluster_name": cluster["name"],
            "mode": "pd" if payload.roles else "standalone",
            "pd_mode": payload.disaggregation.mode if payload.disaggregation else None,
            "backend": payload.backend,
            "backend_version": payload.backend_version,
            "source": payload.source,
            "readable_source": payload.readable_source,
            "replicas": payload.replicas,
            "roles_summary": {role.name: role.replicas for role in payload.roles or []},
            "spec_mode": catalog.get("mode") or None,
            "spec_name": catalog.get("name") or None,
            "quantization": catalog.get("quantization"),
            "backend_parameters": _mask_parameters(
                payload.backend_parameters or [],
                self._secrets(payload.model_dump()),
            ),
            "compatible": evaluation.get("compatible") is True,
            "resource_claim_gib": evaluation.get("resource_claim_gib"),
            "preflight_errors": errors,
            "preflight_warnings": evaluation["preflight_warnings"],
            "auto_fixes": fixes,
            **_project(evaluation, "next_action"),
        }

    def _plan_result(self, plans, viable, *, zh: bool = False, stateless: bool = False):
        if not viable:
            next_action = next(
                (plan["next_action"] for plan in plans if "next_action" in plan), None
            )
            if not next_action and "fp8" in json.dumps(plans).casefold():
                next_action = "Ask whether to use a compatible BF16, AWQ or GPTQ spec."
            return {
                "status": "incompatible",
                "plans": plans,
                "next_action": next_action
                or (
                    "Review the preflight errors and call plan_deployment "
                    "with corrected settings."
                ),
            }
        if len(viable) == 1:
            if stateless:
                return {"status": "ready", "plans": plans}
            return {
                "status": "ready",
                "plans": plans,
                "next_action": (
                    f"Call propose_deployment(plan_id='{viable[0]['plan_id']}') "
                    "to prepare the confirmation card."
                ),
            }
        title = "选择部署方案" if zh else "Choose a deployment configuration."
        return {
            "status": "needs_choice",
            "plans": plans,
            "choices": self._record_choice(
                title,
                _plan_choice_options(viable, zh=zh),
                stateless=stateless,
            ),
            "next_action": (
                "Ask the user to select a configuration unless their request identifies one."
            ),
        }

    async def _deployment(
        self, api: httpx.AsyncClient, tool: str, args: _Deployment
    ) -> dict:
        if not _can_use_provider(self.ctx):
            return {"error": "Deployment tools require organization owner permissions."}
        if tool == "propose_deployment" and args.plan_id is not None:
            plan = self._planned_deployments.get(args.plan_id)
            if plan is None:
                return {
                    "error": "Unknown plan_id in this turn.",
                    "next_action": "Call plan_deployment and use a returned plan_id.",
                }
            return self._deployment_confirmation(*plan)
        cluster = await self._read(api, f"/clusters/{args.cluster_id}")
        catalog = {}
        if args.model_set_id is not None:
            rows = await self._catalog_rows(api, args.model_set_id, args.cluster_id)
            catalog = self._select_catalog_spec(args, rows["items"])
        payload = self._deployment_payload(args, catalog)
        payload, evaluation = await self._evaluate_payload(api, args, catalog, payload)
        proposal = tool == "propose_deployment"
        errors, warnings = await self._deployment_preflight(
            api, payload, cluster, catalog, evaluation, proposal
        )
        evaluation.update(preflight_errors=errors, preflight_warnings=warnings)
        if any("already exists" in error for error in errors):
            name = await self._unused_deployment_name(api, payload, cluster)
            evaluation["next_action"] = f"Ask whether to use the unused name {name!r}."
        return (
            self._deployment_confirmation(payload, cluster, evaluation)
            if proposal
            else evaluation
        )

    async def _evaluate_payload(self, api, args, catalog, payload):
        edits = args.config.parameters if args.config else {}
        evaluation = await self._evaluate_configuration(
            api,
            payload,
            discover_parameters=bool(edits and not catalog and not payload.roles),
        )
        defaults = evaluation.pop("default_spec", None)
        if defaults:
            suggested = self._deployment_defaults(payload, defaults, edits)
            if suggested:
                payload = ModelCreate.model_validate(
                    {
                        **payload.model_dump(mode="json", exclude_unset=True),
                        **suggested,
                    }
                )
                evaluation = await self._evaluate_configuration(api, payload)
                evaluation.pop("default_spec", None)
        return payload, evaluation

    def _deployment_confirmation(self, payload, cluster, evaluation):
        if evaluation["preflight_errors"] or evaluation.get("compatible") is not True:
            return evaluation
        self.actions.append(
            AssistantAction(
                type="deploy_model",
                title=f"Deploy {payload.name}",
                description=(
                    f'{payload.readable_source} on {cluster["name"]}. '
                    "Static placement evaluated."
                ),
                payload=payload,
            )
        )
        self.choices.clear()
        return {
            **evaluation,
            "proposed": payload.name,
            "cluster_id": payload.cluster_id,
            "requires_confirmation": True,
        }

    @staticmethod
    def _select_catalog_spec(args, specs):
        if args.spec_index is not None and args.spec_index < len(specs):
            return specs[args.spec_index]
        if args.spec_index is None and args.spec_name:
            matches = [
                spec
                for spec in specs
                if spec.get("name") and spec["name"] == args.spec_name
            ]
            if len(matches) == 1:
                return matches[0]
        available = [
            {"spec_index": index, **_project(spec, "mode backend quantization")}
            for index, spec in enumerate(specs)
        ]
        raise ValueError(
            f"Choose an available spec_index for this target cluster: {available}"
        )

    @staticmethod
    def _deployment_defaults(payload, defaults, edits):
        suggested = {
            key: defaults[key]
            for key in ("env", "meta", "categories", "gpu_type_selector")
            if key not in payload.model_fields_set and defaults.get(key) is not None
        }
        if defaults.get("backend_parameters") is None:
            return suggested
        if payload.roles:
            if (
                not _has_pd_engine_parameters(payload.roles)
                and "backend_parameters" not in payload.model_fields_set
            ):
                suggested["backend_parameters"] = defaults["backend_parameters"]
        else:
            merged = merge_deployment_parameters(
                defaults["backend_parameters"], payload.backend_parameters, edits
            )
            if merged != payload.backend_parameters:
                suggested["backend_parameters"] = merged
        return suggested

    async def _deployment_preflight(
        self, api, model, cluster, catalog, evaluation, proposal
    ):
        errors = []
        warnings = []
        if (
            not self.ctx.is_platform_admin or self.ctx.current_principal_id is not None
        ) and model.cluster_id not in await self._deployable_cluster_ids(api):
            errors.append(
                "The selected cluster is read-only or unavailable for deployment in "
                "this organization. Choose a deployable cluster."
            )
        if proposal:
            errors.extend(await self._name_conflicts(api, model, cluster))
        if model.disaggregation and not any(
            role.name == "router" for role in model.roles or []
        ):
            if model.disaggregation.mode == PDModeEnum.CUSTOM:
                warnings.append(
                    "Custom PD has no router role. GPUStack will not register a "
                    "serving endpoint."
                )
            else:
                target = errors if proposal else warnings
                target.append(
                    "Managed PD without a router role does not register a serving endpoint. "
                    "Declare config.roles.router with replicas: 1. Omit backend to use the "
                    "mode router, or specify a registered independent router backend "
                    "and its desired settings."
                )
        errors.extend(await self._shared_cache_errors(api, model, cluster))
        warnings.extend(await self._hardware_warnings(api, model, catalog, evaluation))
        return errors, warnings

    async def _name_conflicts(self, api, model, cluster):
        matches = await self._deployment_names(api, model, cluster)
        return [
            f"{label} {model.name!r} already exists. Choose an unused name."
            for label, names in matches.items()
            if model.name in names
        ]

    async def _deployment_names(self, api, model, cluster):
        owner_id = self.ctx.current_principal_id or cluster.get("owner_principal_id")
        endpoints = [("/models", "Model")]
        if model.enable_model_route:
            endpoints.append(("/model-routes", "Model route"))
        matches = {}
        for path, label in endpoints:
            data = await self._pages(
                api, path, 50, {"search": model.name}, all_pages=True
            )
            matches[label] = {
                row["name"]
                for row in data["items"]
                if row.get("owner_principal_id", owner_id) == owner_id
            }
        return matches

    async def _unused_deployment_name(self, api, model, cluster):
        matches = await self._deployment_names(api, model, cluster)
        occupied = set().union(*matches.values())
        base = model.name
        if model.roles and f"{base}-pd" not in occupied:
            return f"{base}-pd"
        index = 2
        while f"{base}-{index}" in occupied:
            index += 1
        return f"{base}-{index}"

    async def _shared_cache_errors(self, api, model, cluster):
        roles = model.roles or []
        declarations = [(None, model.extended_kv_cache)]
        for role in roles:
            cache = role.extended_kv_cache
            if cache is None and role.name != "router":
                cache = model.extended_kv_cache
            declarations.append((role.name, cache))
        shared = [
            (name, cache) for name, cache in declarations if cache and cache.is_shared()
        ]
        owner_id = self.ctx.current_principal_id or cluster.get("owner_principal_id")
        services = {}
        errors = []
        for role, cache in shared:
            service_id = cache.cache_service_id
            if not service_id:
                errors.append("Shared KV cache requires a cache_service_id.")
                continue
            if service_id not in services:
                data = await self._read(
                    api, "/cache-services", params={"id": service_id}
                )
                services[service_id] = next(
                    (row for row in data["items"] if row["id"] == service_id), None
                )
            service = services[service_id]
            if (
                not service
                or service.get("cluster_id") != model.cluster_id
                or service.get("owner_principal_id", owner_id) != owner_id
            ):
                errors.append(
                    f"Shared KV cache service {service_id} must be visible in the "
                    "target cluster and organization."
                )
                continue
            try:
                # A model-level declaration on a group is a default for its engines.
                if role or not roles:
                    validate_pd_cache_provider(
                        model.disaggregation, service["provider_name"], role=role
                    )
            except BadRequestException as exc:
                errors.append(_redact_text(exc.message))
        return list(dict.fromkeys(errors))

    async def _hardware_warnings(self, api, model, catalog, evaluation):
        parameters = list(model.backend_parameters or [])
        for role in model.roles or []:
            parameters.extend(role.backend_parameters or [])
        fp8 = (
            "fp8"
            in " ".join(
                [model.readable_source, catalog.get("quantization") or "", *parameters]
            ).casefold()
        )
        vram = (evaluation.get("resource_claim") or {}).get("vram")
        check_replicas = not model.roles and model.replicas > 1 and vram is not None
        if not fp8 and not check_replicas:
            return []
        try:
            gpus = await self._pages(
                api,
                "/gpu-devices",
                200,
                {"cluster_id": model.cluster_id},
                all_pages=True,
            )
        except httpx.HTTPStatusError:
            return [
                "Could not read GPU inventory to check FP8 or multi-replica memory."
            ]
        gpus = gpus["items"]
        warnings = []
        if (
            fp8
            and gpus
            and all(
                (gpu.get("vendor") or "").casefold() == "nvidia"
                and match_compute_capability("<8.9", gpu.get("compute_capability"))
                for gpu in gpus
            )
        ):
            warnings.append(
                "The configuration requests FP8, but all GPUs report NVIDIA compute "
                "capability below SM 8.9. Verify engine and kernel support or consider a "
                "compatible BF16, AWQ or GPTQ checkpoint."
            )
        if check_replicas and gpus:
            free = [_free_vram(gpu) for gpu in gpus]
            if all(value is not None for value in free) and model.replicas * vram > sum(
                free
            ):
                warnings.append(
                    f"{model.replicas} replicas estimate "
                    f"{model.replicas * vram / _GIB:.1f} GiB "
                    f"VRAM against {sum(free) / _GIB:.1f} GiB reported free. "
                    "Model evaluation checks one standalone replica."
                )
        return warnings

    async def _evaluate_configuration(
        self, api, model, replacement_model_id=None, *, discover_parameters=False
    ):
        spec = model.model_dump(
            mode="json",
            exclude={"cluster_id", "enable_model_route", "owner_principal_id"},
            exclude_unset=True,
        )
        specs = [spec]
        if discover_parameters:
            # The evaluator fills catalog flags only when the request omits its flag list.
            specs.append(
                {
                    key: value
                    for key, value in spec.items()
                    if key != "backend_parameters"
                }
            )
        try:
            data = await self._read(
                api,
                "/model-evaluations",
                evaluation={
                    "cluster_id": model.cluster_id,
                    **(
                        {"replacement_model_id": replacement_model_id}
                        if replacement_model_id is not None
                        else {}
                    ),
                    "model_specs": specs,
                },
            )
            row = data["results"][0]
        except httpx.HTTPStatusError as exc:
            return {"compatible": None, **_tool_error(exc, self._secrets(spec))}
        except (httpx.HTTPError, ValueError, IndexError, KeyError, TypeError):
            return {
                "compatible": None,
                "error": "Deployment evaluation could not verify this configuration. "
                "Check model metadata access, backend version and configuration.",
            }
        return self._evaluation_result(
            row, spec, data["results"][1:2] if discover_parameters else []
        )

    def _evaluation_result(self, row, spec, baseline):
        result = mask_model_env(
            _project(
                row,
                "compatible compatibility_messages scheduling_messages resource_claim "
                "role_resource_claims role_resource_claims_by_cluster_id "
                "role_resource_demands_by_cluster_id",
            )
        )
        defaults = row.get("default_spec")
        secrets = self._secrets([spec, defaults])
        if baseline and (baseline_spec := baseline[0].get("default_spec")):
            defaults = {
                **(defaults or {}),
                "backend_parameters": baseline_spec.get("backend_parameters"),
            }

        for field in ("compatibility_messages", "scheduling_messages"):
            if field in result:
                result[field] = [
                    _redact_text(message, secrets) for message in result[field]
                ]
        if row.get("error") or not isinstance(row.get("compatible"), bool):
            result["compatible"] = None
            result["error"] = _redact_text(
                row.get("error_message")
                or "Deployment evaluation could not verify this configuration.",
                secrets,
            )
        if claim := result.get("resource_claim"):
            result["resource_claim_gib"] = {
                field: round(claim[field] / _GIB, 2)
                for field in ("ram", "vram")
                if field in claim
            }
        if result.get("compatible") is not True:
            reasons = (result.get("compatibility_messages") or []) + (
                result.get("scheduling_messages") or []
            )
            self.sources["/model-evaluations"].summary = (
                result.get("error")
                or "; ".join(reasons)[:1000]
                or "No compatible placement was found."
            )
        if defaults:
            result["default_spec"] = defaults
        return result

    @staticmethod
    def _deployment_payload(args: _Deployment, catalog: dict) -> ModelCreate:
        source, source_fields, source_name = AssistantTools._deployment_source(
            args, catalog
        )
        base_name = source_name.rstrip("/").rsplit("/", 1)[-1].lower()
        base_name = re.sub(r"[^a-z0-9_.-]+", "-", base_name).strip("._-")
        if not base_name or not base_name[0].isalpha():
            base_name = f"model-{base_name}" if base_name else "model"
        values = {
            **{
                key: value
                for key, value in catalog.items()
                if key in ModelCreate.model_fields
                and key
                not in {
                    "owner_principal_id",
                    "source",
                    "huggingface_repo_id",
                    "huggingface_filename",
                    "model_scope_model_id",
                    "model_scope_file_path",
                    "local_path",
                }
                and value is not None
            },
            **source_fields,
            "source": source,
            "name": args.name if args.name is not None else base_name,
            "cluster_id": args.cluster_id,
            "backend": canonical_builtin_backend_name(catalog.get("backend"))
            or BackendEnum.VLLM,
            "enable_model_route": True,
        }
        if args.replicas is not None:
            values["replicas"] = args.replicas
        if args.backend and not (args.config and args.config.backend):
            patch = {"backend": canonical_builtin_backend_name(args.backend)}
            clear_switched_backend_fields(values, patch)
            values.update(patch)
        if args.config:
            patch = compose_model_edits(values, args.config)
            clear_switched_backend_fields(values, patch)
            values.update(patch)
        if "backend_version" in args.model_fields_set and not (
            args.config and "backend_version" in args.config.model_fields_set
        ):
            values["backend_version"] = args.backend_version
        if values.get("roles") and (values.get("replicas") or 1) > 1:
            raise ValueError(
                "PD requires top-level replicas=1. Set replica counts in "
                "roles.prefill.replicas and roles.decode.replicas."
            )
        payload = ModelCreate.model_validate(values)
        if payload.backend_parameters is None and _has_pd_engine_parameters(
            payload.roles
        ):
            # Keep the evaluator from filling an inherited catalog parameter list
            # on only the engine role that leaves its own list unset.
            payload.backend_parameters = []
        return payload

    @staticmethod
    def _deployment_source(args, catalog):
        source = catalog.get("source") or args.source
        if "source" in args.model_fields_set and source != args.source:
            raise ValueError(
                "The requested source differs from the catalog spec. Choose a matching spec."
            )
        if source == SourceEnum.LOCAL_PATH:
            path = args.local_path or catalog.get("local_path")
            if not path:
                raise ValueError("Set local_path when source is local_path.")
            return source, {"local_path": path}, path
        repo_field, filename_field = (
            ("huggingface_repo_id", "huggingface_filename")
            if source == SourceEnum.HUGGING_FACE
            else ("model_scope_model_id", "model_scope_file_path")
        )
        catalog_repo = catalog.get(repo_field)
        if (
            args.repo_id
            and catalog_repo
            and args.repo_id.casefold() != catalog_repo.casefold()
        ):
            raise ValueError(
                "The requested repo_id differs from the catalog spec. Choose a matching spec."
            )
        repo = args.repo_id or catalog_repo
        if not repo or not re.fullmatch(
            r"[A-Za-z0-9_][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)?", repo
        ):
            raise ValueError("Set a valid repo_id for the selected source.")
        fields = {repo_field: repo}
        if filename := args.filename or catalog.get(filename_field):
            fields[filename_field] = filename
        return source, fields, repo
