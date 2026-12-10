"""Compose assistant proposals using the existing model write schemas."""

from itertools import groupby
import re
import shlex
from typing import Annotated, Literal, Optional

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    WithJsonSchema,
    create_model,
    model_validator,
)

from gpustack.schemas.inference_backend import canonical_builtin_backend_name
from gpustack.schemas.models import (
    GatherStrategyEnum,
    KVCacheModeEnum,
    ModelUpdate,
    PDModeEnum,
    RoleNameEnum,
    SourceEnum,
    SpeculativeAlgorithmEnum,
)
from gpustack.utils.command import flatten_to_argv, is_parameter_key, safe_split

# Runtime command and image overrides belong in the deployment form.
_CONFIG_FIELDS = (
    "backend backend_version placement_strategy gpu_selector gpu_type_selector "
    "worker_selector distributed_inference_across_workers cpu_offloading "
    "restart_on_error native_anthropic_api extended_kv_cache speculative_config "
    "categories"
).split()


class _Edit(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GPUSelectorEdit(_Edit):
    gpu_ids: Optional[list[str]] = None
    gpus_per_replica: Optional[int] = None


class GPUTypeSelectorEdit(_Edit):
    type: Optional[str] = None
    accelerator_sliced_memory_percentage: Optional[int] = None
    accelerator_sliced_cores_percentage: Optional[int] = None
    accelerator_partitioned_profile: Optional[str] = None


class CacheEdit(_Edit):
    enabled: Optional[bool] = None
    mode: Optional[KVCacheModeEnum] = None
    cache_service_id: Optional[int] = None
    ram_ratio: Optional[float] = None
    ram_size: Optional[int] = None
    chunk_size: Optional[int] = None


class SpeculativeEdit(_Edit):
    enabled: Optional[bool] = None
    algorithm: Optional[SpeculativeAlgorithmEnum] = None
    draft_model: Optional[str] = None
    num_draft_tokens: Optional[int] = None
    ngram_min_match_length: Optional[int] = None
    ngram_max_match_length: Optional[int] = None


class ScalingRuleEdit(_Edit):
    start_cron: Optional[str] = None
    duration_seconds: Optional[int] = None
    replicas: int = Field(ge=0)
    name: Optional[str] = None


class ScalingScheduleEdit(_Edit):
    enabled: Optional[bool] = None
    paused: Optional[bool] = None
    baseline_replicas: Optional[int] = None
    rules: Optional[list[ScalingRuleEdit]] = None


class DisaggregationEdit(_Edit):
    mode: Optional[PDModeEnum] = None
    vendor: Optional[str] = None
    readiness: Optional[Literal["any_per_role", "all"]] = None
    kv_load_failure_policy: Optional[Literal["fail", "recompute"]] = None


class GatherEdit(_Edit):
    strategy: Optional[GatherStrategyEnum] = None
    layer: Optional[str] = None


class LoraEdit(_Edit):
    lora_name: str
    lora_repo_name: Optional[str] = None
    source: Optional[SourceEnum] = None
    huggingface_filename: Optional[str] = None
    model_scope_file_path: Optional[str] = None
    local_path: Optional[str] = None


class RoleResourcesEdit(_Edit):
    cpu: Optional[float] = None
    memory: Optional[int] = Field(default=None, description="Bytes")


def _normalize_parameters(value):
    if value is None:
        return {}
    if isinstance(value, dict):
        parameters = {}
        for flag, values in value.items():
            if values is True:
                values = []
            elif values is False:
                values = None
            elif isinstance(values, (str, int, float)):
                values = [str(values)]
            elif isinstance(values, list):
                values = [
                    (
                        str(item)
                        if isinstance(item, (int, float)) and not isinstance(item, bool)
                        else item
                    )
                    for item in values
                ]
            parameters[flag] = values
        return parameters
    if isinstance(value, list) and all(isinstance(row, str) for row in value):
        argv = flatten_to_argv(value)
        if argv and (not is_parameter_key(argv[0]) or "--" in argv):
            raise ValueError("Supply backend flags with their values.")
        return {flag: values for flag, values, _, _ in _parameter_spans(argv)}
    return value


_ParameterValue = Annotated[
    Optional[list[str]],
    WithJsonSchema(
        {
            "type": ["string", "number", "array", "boolean", "null"],
            "items": {"type": ["string", "number"]},
        }
    ),
]
ParameterEdits = Annotated[
    dict[str, _ParameterValue], BeforeValidator(_normalize_parameters)
]
PARAMETER_DESCRIPTION = (
    "Flag map with string, numeric or argv values. True or [] sets a switch; null "
    "or false removes it. Also accepts a list of flag strings."
)


class ConfigEdits(_Edit):
    gpu_selector: Optional[GPUSelectorEdit] = None
    gpu_type_selector: Optional[GPUTypeSelectorEdit] = None
    extended_kv_cache: Optional[CacheEdit] = None
    speculative_config: Optional[SpeculativeEdit] = None
    parameters: ParameterEdits = Field(
        default_factory=dict,
        description=PARAMETER_DESCRIPTION,
    )
    env: dict[str, Optional[str]] = Field(
        default_factory=dict,
        description="Set environment keys individually; null removes a key.",
    )

    @model_validator(mode="before")
    @classmethod
    def accept_backend_parameters(cls, data):
        if isinstance(data, dict) and "backend_parameters" in data:
            data = data.copy()
            data.setdefault("parameters", data.pop("backend_parameters"))
        return data


class RoleEdits(ConfigEdits):
    replicas: Optional[int] = Field(default=None, ge=1)
    backend: Optional[str] = None
    backend_version: Optional[str] = None
    worker_selector: Optional[dict[str, str]] = None
    env_mode: Optional[Literal["merge", "replace"]] = None
    dependencies: Optional[list[str]] = None
    resources: Optional[RoleResourcesEdit] = None


class _DeploymentEdits(ConfigEdits):
    scaling_schedule: Optional[ScalingScheduleEdit] = None
    disaggregation: Optional[DisaggregationEdit] = None
    gather: Optional[GatherEdit] = None
    lora_list: Optional[list[LoraEdit]] = None
    roles: Optional[dict[RoleNameEnum, Optional[RoleEdits]]] = Field(
        default=None,
        description="prefill, decode, router. Null value removes a role.",
    )


DeploymentEdits = create_model(
    "DeploymentEdits",
    __base__=_DeploymentEdits,
    **{
        key: (Optional[ModelUpdate.model_fields[key].annotation], None)
        for key in _CONFIG_FIELDS
        if key not in ConfigEdits.model_fields
    },
)


def clear_switched_backend_fields(current: dict, patch: dict) -> None:
    if patch.get("backend") is None or not current.get("backend"):
        return
    if canonical_builtin_backend_name(current["backend"]) == patch["backend"]:
        return
    for field in ("run_command", "image_name", "backend_version"):
        if current.get(field) is not None:
            patch.setdefault(field, None)


def _parameter_spans(argv: list[str]):
    # Use the same option boundaries as the platform argument readers.
    end = argv.index("--") if "--" in argv else len(argv)
    starts = [index for index in range(end) if is_parameter_key(argv[index])]
    for start, stop in zip(starts, [*starts[1:], end]):
        flag, eq, value = argv[start].partition("=")
        values = ([value] if eq else []) + argv[start + 1 : stop]
        yield flag, values, start, stop


def _format_parameter(flag: str, values: list[str]) -> str:
    if len(values) == 1:
        return f"{flag}={shlex.quote(values[0])}"
    return " ".join([flag, *map(shlex.quote, values)])


def _unchanged_rows(entries, tokens, start, stop):
    for index, cells in groupby(tokens[start:stop], key=lambda cell: cell[0]):
        retained = [token for _, token in cells]
        original = entries[index]
        if retained == flatten_to_argv([original]):
            yield original
        else:
            # A pasted command can contain both retained and edited flags.
            first, *rest = retained
            if not is_parameter_key(first):
                yield from retained
                continue
            flag, eq, value = first.partition("=")
            head = f"{flag}={shlex.quote(value)}" if eq else flag
            yield " ".join([head, *map(shlex.quote, rest)])


def _patch_parameters(parameters: list[str], edits: dict) -> list[str]:
    for flag, values in edits.items():
        if not is_parameter_key(flag) or safe_split(flag) != [flag] or "=" in flag:
            raise ValueError("Invalid backend parameter name.")
        if (
            values is not None
            and len(values) > 1
            and any(value == "--" or is_parameter_key(value) for value in values)
        ):
            raise ValueError("Provide each backend flag separately.")

    tokens = [
        (idx, token)
        for idx, entry in enumerate(parameters)
        for token in flatten_to_argv([entry])
    ]
    argv = [token for _, token in tokens]
    spans = list(_parameter_spans(argv))
    occurrences = {}
    for flag, _, _, _ in spans:
        occurrences[flag] = occurrences.get(flag, 0) + 1
    remaining = edits.copy()
    result = []
    cursor = 0
    for flag, values, start, stop in spans:
        if flag not in edits:
            continue
        replacement = remaining.pop(flag, None)
        if (
            values == replacement
            and occurrences[flag] == 1
            and tokens[start][0] == tokens[stop - 1][0]
        ):
            continue
        result.extend(_unchanged_rows(parameters, tokens, cursor, start))
        if replacement is not None:
            result.append(_format_parameter(flag, replacement))
        cursor = stop
    end = argv.index("--") if "--" in argv else len(argv)
    additions = [
        _format_parameter(flag, values)
        for flag, values in remaining.items()
        if values is not None
    ]
    if cursor == 0 and not additions:
        return parameters
    result.extend(_unchanged_rows(parameters, tokens, cursor, end))
    result.extend(additions)
    result.extend(_unchanged_rows(parameters, tokens, end, len(tokens)))
    return result


def _parameters_by_flag(parameters):
    result = {}
    for flag, values, _, _ in _parameter_spans(flatten_to_argv(parameters)):
        result.setdefault(flag, []).append(_format_parameter(flag, values))
    return result


def merge_deployment_parameters(defaults, parameters, edits):
    """Keep catalog flags the deployment did not replace or remove."""
    overrides = dict.fromkeys(_parameters_by_flag(parameters))
    overrides.update(dict.fromkeys(edits))
    return _patch_parameters(defaults, overrides) + (parameters or [])


def role_user_parameters(role: dict, model: dict) -> Optional[list[str]]:
    """Resolve user flags before backend and recipe defaults are injected."""
    parameters = role.get("backend_parameters")
    if parameters is not None or role["name"] in ("router", "kv-conductor"):
        return parameters
    return model.get("backend_parameters")


def describe_parameter_changes(current: dict, patch: dict) -> list[dict]:
    def compare(previous, next_value, role=None):
        before = _parameters_by_flag(previous)
        after = _parameters_by_flag(next_value)
        return [
            {
                "role": role,
                "flag": flag,
                "before": before.get(flag, []),
                "after": after.get(flag, []),
            }
            for flag in before.keys() | after.keys()
            if before.get(flag) != after.get(flag)
        ]

    changes = []
    if "backend_parameters" in patch:
        changes = compare(
            current.get("backend_parameters"), patch["backend_parameters"]
        )
    if "roles" in patch:
        old_roles = {role["name"]: role for role in current.get("roles") or []}
        updated = {**current, **patch}
        for role in patch["roles"] or []:
            old = old_roles.get(role["name"])
            if old and old.get("backend_parameters") == role.get("backend_parameters"):
                continue
            changes.extend(
                compare(
                    role_user_parameters(old, current) if old else None,
                    role_user_parameters(role, updated),
                    role["name"],
                )
            )
    return sorted(changes, key=lambda change: (change["role"] or "", change["flag"]))


def _merge_object(original: dict, patch: dict) -> dict:
    result = original.copy()
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            value = _merge_object(result[key], value)
        result[key] = value
    return result


def _apply_edits(current: dict, edits: dict) -> dict:
    parameters = edits.pop("parameters", {})
    env = edits.pop("env", {})
    patch = {
        key: (
            _merge_object(current[key], value)
            if isinstance(value, dict) and isinstance(current.get(key), dict)
            else value
        )
        for key, value in edits.items()
    }
    if "backend" in patch:
        patch["backend"] = canonical_builtin_backend_name(patch["backend"])
        if patch["backend"] == current.get("backend"):
            del patch["backend"]
    if parameters:
        previous = current.get("backend_parameters") or []
        updated = _patch_parameters(previous, parameters)
        if updated != previous:
            patch["backend_parameters"] = updated
    if env:
        updated = {**(current.get("env") or {}), **env}
        patch["env"] = {
            key: value for key, value in updated.items() if value is not None
        }
    return patch


def _edit_role(original: dict, changes: dict, model: dict) -> dict:
    # The first role override replaces the whole inherited argument list.
    base = {**original, "backend_parameters": role_user_parameters(original, model)}
    env = changes.get("env")
    if (
        env
        and original.get("env") is None
        and changes.get("env_mode", original.get("env_mode")) is None
        and original["name"] != "kv-conductor"
    ):
        # Merge preserves inheritance unless the user removes an inherited key.
        inherited = model.get("env") or {}
        if any(value is None and key in inherited for key, value in env.items()):
            base["env"] = inherited
        else:
            changes["env_mode"] = "merge"
    role_patch = _apply_edits(base, changes)
    clear_switched_backend_fields(original, role_patch)
    return {**original, **role_patch}


def compose_model_edits(current: dict, config: DeploymentEdits) -> dict:
    edits = config.model_dump(exclude_unset=True, mode="json")
    role_edits = edits.pop("roles", None)
    patch = _apply_edits(current, edits)
    if role_edits is not None:
        roles = {role["name"]: role for role in current.get("roles") or []}
        model = {**current, **patch}
        for name, changes in role_edits.items():
            if changes is None:
                roles.pop(name, None)
            else:
                original = roles.get(name, {"name": name})
                roles[name] = _edit_role(original, changes, model)
        patch["roles"] = list(roles.values()) or None
    return {key: value for key, value in patch.items() if current.get(key) != value}


_DIAGNOSTIC_ENV_PREFIXES = (
    "CUDA_",
    "NVIDIA_",
    "ASCEND_",
    "HIP_",
    "ROCR_",
    "VLLM_",
    "SGLANG_",
    "NCCL_",
    "HCCL_",
    "GLOO_",
    "OMP_",
    "MKL_",
    "TORCH_",
    "PYTORCH_",
    "TRANSFORMERS_",
    "GGML_",
    "LLAMA_",
    "MINDIE_",
)
_DIAGNOSTIC_ENV_NAMES = {
    "HF_ENDPOINT",
    "HF_HUB_OFFLINE",
    "TOKENIZERS_PARALLELISM",
    "LOG_LEVEL",
    "TZ",
    "LANG",
}
_SECRET_ENV_KEY = re.compile(
    r"TOKEN|KEY|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH|COOKIE|BEARER",
    re.IGNORECASE,
)
_SECRET_ENV_VALUE = re.compile(
    r"(?:hf_|sk-|gh[pousr]_|github_pat_|xox[baprs]-|bearer\s+|basic\s+)"
    r"|://[^\s/?#]*@"
    r"|(?:token|key|secret|password|passwd|credential|auth|cookie)\s*['\"]?\s*[:=]",
    re.IGNORECASE,
)


def mask_diagnostic_env(env: dict) -> dict:
    return {
        key: (
            val
            if (
                key in _DIAGNOSTIC_ENV_NAMES or key.startswith(_DIAGNOSTIC_ENV_PREFIXES)
            )
            and (key == "TOKENIZERS_PARALLELISM" or not _SECRET_ENV_KEY.search(key))
            and isinstance(val, str)
            and len(val) <= 200
            and (not val or val.isprintable())
            and not _SECRET_ENV_VALUE.search(val)
            else "••••••"
        )
        for key, val in env.items()
    }


def mask_model_env(value, *, diagnostic: bool = False):
    if isinstance(value, list):
        return [mask_model_env(item, diagnostic=diagnostic) for item in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key == "env" and isinstance(item, dict):
                result[key] = (
                    mask_diagnostic_env(item)
                    if diagnostic
                    else dict.fromkeys(item, "••••••")
                )
            else:
                result[key] = mask_model_env(item, diagnostic=diagnostic)
        return result
    return value
