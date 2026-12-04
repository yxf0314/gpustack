"""Compose assistant proposals using the existing model write schemas."""

from itertools import groupby
import shlex
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

from gpustack.schemas.inference_backend import canonical_builtin_backend_name
from gpustack.schemas.models import ModelUpdate, RoleSpec
from gpustack.utils.command import flatten_to_argv, is_parameter_key, safe_split

# Runtime command and image overrides belong in the deployment form.
_CONFIG_FIELDS = (
    "backend backend_version placement_strategy gpu_selector gpu_type_selector "
    "worker_selector distributed_inference_across_workers cpu_offloading "
    "restart_on_error native_anthropic_api extended_kv_cache speculative_config "
    "scaling_schedule disaggregation gather categories lora_list"
).split()
_ROLE_FIELDS = (
    "replicas backend backend_version gpu_selector gpu_type_selector "
    "worker_selector extended_kv_cache speculative_config env_mode "
    "dependencies resources"
).split()


def _fields(schema, keys):
    return {
        key: (Optional[schema.model_fields[key].annotation], None)
        for key in keys
        if key in schema.model_fields
    }


class ConfigEdits(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parameters: dict[str, Optional[list[str]]] = Field(
        default_factory=dict,
        description="Flag name including dashes to argv values. [] sets a switch; null removes the flag.",
    )
    env: dict[str, Optional[str]] = Field(
        default_factory=dict,
        description="Set environment keys individually; null removes a key.",
    )


RoleEdits = create_model(
    "RoleEdits", __base__=ConfigEdits, **_fields(RoleSpec, _ROLE_FIELDS)
)
DeploymentEdits = create_model(
    "DeploymentEdits",
    __base__=ConfigEdits,
    **_fields(ModelUpdate, _CONFIG_FIELDS),
    roles=(
        Optional[dict[str, Optional[RoleEdits]]],
        Field(
            default=None,
            description="Role name to partial role settings. Null removes that role.",
        ),
    ),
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


def describe_parameter_changes(current: dict, patch: dict) -> list[dict]:
    def compare(previous, next_value, role=None):
        before = _parameters_by_flag(previous.get("backend_parameters"))
        after = _parameters_by_flag(next_value.get("backend_parameters"))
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

    changes = compare(current, patch) if "backend_parameters" in patch else []
    if "roles" in patch:
        old_roles = {role["name"]: role for role in current.get("roles") or []}
        for role in patch["roles"] or []:
            changes.extend(compare(old_roles.get(role["name"], {}), role, role["name"]))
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


def compose_model_edits(current: dict, config: DeploymentEdits) -> dict:
    edits = config.model_dump(exclude_unset=True, mode="json")
    role_edits = edits.pop("roles", None)
    patch = _apply_edits(current, edits)
    if role_edits is not None:
        roles = {role["name"]: role for role in current.get("roles") or []}
        for name, changes in role_edits.items():
            if changes is None:
                roles.pop(name, None)
            else:
                original = roles.get(name, {"name": name})
                role_patch = _apply_edits(original, changes)
                clear_switched_backend_fields(original, role_patch)
                roles[name] = {**original, **role_patch}
        patch["roles"] = list(roles.values()) or None
    return {key: value for key, value in patch.items() if current.get(key) != value}


def mask_model_env(value):
    if isinstance(value, list):
        return [mask_model_env(item) for item in value]
    if isinstance(value, dict):
        return {
            key: (
                dict.fromkeys(item, "••••••")
                if key == "env" and isinstance(item, dict)
                else mask_model_env(item)
            )
            for key, item in value.items()
        }
    return value


def redact_evaluation_messages(result, model):
    values = {
        value
        for env in [model.env, *(role.env for role in model.roles or [])]
        for value in (env or {}).values()
        if value
    }
    for field in ("compatibility_messages", "scheduling_messages"):
        for index, message in enumerate(result.get(field) or []):
            for value in sorted(values, key=len, reverse=True):
                message = message.replace(value, "••••••")
            result[field][index] = message
