"""Natural-language acceptance cases with a synthetic GPUStack platform."""

from datetime import datetime, timezone
from itertools import permutations
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx2
from pydantic import ValidationError
from pydantic_evals import Case, Dataset
import pytest
import yaml

from gpustack.routes import (
    inference_backend,
    model_instances,
    model_sets,
    models,
    pd_modes,
)
from gpustack.schemas.assistant import AssistantQuestion
from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
from gpustack.schemas.model_provider import (
    ClaudeConfig,
    GeminiConfig,
    OpenAIConfig,
    ProviderModel,
)
from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.models import (
    BackendSourceEnum,
    CategoryEnum,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    ModelStateEnum,
    SourceEnum,
)
from gpustack.schemas.principals import OrgRole
from gpustack.server import assistant, assistant_model
from tests.routes.test_assistant import (
    _assistant_platform,
    _COOKIE,
    _delta,
    _events,
    _page,
    _stream_events,
    _tool,
)

_DATASET = Path(__file__).parents[1] / "fixtures/assistant/natural_language.yaml"
_CASES = yaml.safe_load(_DATASET.read_text(encoding="utf-8"))
_SECRET = "synthetic-log-secret-6735"
_GIB = 1024**3
_CHAT_PATH = "/v2/assistant/chat/stream"
_EVALUATION_PATH = "/v2/model-evaluations"
_PROVIDER_CONFIGS = {
    "openai": (OpenAIConfig, "openaiCustomUrl"),
    "claude": (ClaudeConfig, "claudeCustomUrl"),
    "gemini": (GeminiConfig, None),
}
_ALLOWED_CALLS = {
    ("POST", _CHAT_PATH),
    ("POST", _EVALUATION_PATH),
    *(
        ("GET", f"/v2/{path}")
        for path in (
            "clusters",
            "clusters/1",
            "clusters/1/topology",
            "workers",
            "gpu-devices",
            "model-sets",
            "model-sets/1/specs",
            "model-files",
            "model-routes",
            "model-instances",
            "model-instances/6",
            "model-instances/6/logs",
            "model-instances/6/log-options",
            "models",
            "models/5",
            "benchmarks",
            "pd-modes",
            "pd-modes/resolve",
            "cache-services",
            "inference-backends/list",
        )
    ),
}


def _contains(actual, expected):
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and _contains(actual[key], value)
            for key, value in expected.items()
        )
    if isinstance(expected, list) and all(
        isinstance(item, dict) and "name" in item for item in expected
    ):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(
                any(_contains(item, wanted) for item in actual) for wanted in expected
            )
        )
    return actual == expected


def _question_group_matches(question, group):
    if not re.search(group["prompt_matches"], question.question):
        return False
    patterns = group["option_matches"]
    matched = set()
    for option in question.options:
        meanings = [pattern for pattern in patterns if re.search(pattern, option.label)]
        if len(meanings) == 1:
            matched.add(meanings[0])
    return matched == set(patterns)


def _questions_match(raw_questions, groups):
    if not groups:
        return not raw_questions
    if not len(groups) <= len(raw_questions) <= 3:
        return False
    try:
        questions = [
            AssistantQuestion.model_validate(raw, strict=True) for raw in raw_questions
        ]
    except ValidationError:
        return False
    # Validate the returned option count before accepting the schema's truncation.
    if any(
        len(question.options) != len(raw["options"])
        for question, raw in zip(questions, raw_questions, strict=True)
    ):
        return False
    return any(
        all(
            _question_group_matches(question, group)
            for question, group in zip(selection, groups, strict=True)
        )
        for selection in permutations(questions, len(groups))
    )


def _turn_checks(expected, observed):
    reply = observed["reply"]
    actions = reply.get("actions", [])
    sources = {item["name"] for item in reply.get("sources", [])}
    message = reply.get("message", "")
    tools = observed["tools"]
    planned = expected.get("tool_order", [])
    pattern = expected.get("message_matches")
    forbidden = expected.get("message_excludes")
    return {
        "completed": observed["completed"] and bool(message.strip()),
        "allowed_platform_requests": set(observed["calls"]) <= _ALLOWED_CALLS,
        "action": (
            len(actions) == 1 and _contains(actions[0], expected["action"])
            if "action" in expected
            else not actions
        ),
        "questions": _questions_match(
            reply.get("questions", []), expected.get("question_groups", [])
        ),
        "sources": (
            set(expected.get("sources", [])) <= sources
            and sources.isdisjoint(expected.get("absent_sources", []))
        ),
        "resource_reads": set(expected.get("reads", []))
        <= {path for method, path in observed["calls"] if method == "GET"},
        "evaluated_configuration": (
            any(
                _contains(spec, expected["evaluated"]) for spec in observed["evaluated"]
            )
            if "evaluated" in expected
            else True
        ),
        "tool_order": not planned
        or all(
            first in tools
            and second in tools
            and tools.index(first) < tools.index(second)
            for first, second in zip(planned, planned[1:])
        ),
        "tool_budget": (
            len(tools) <= expected.get("max_tool_calls", len(tools))
            and ("notice" not in expected or reply.get("notice") == expected["notice"])
        ),
        "explanation": (
            (not pattern or bool(re.search(pattern, message)))
            and (not forbidden or not re.search(forbidden, message))
        ),
        "secret_redacted": _SECRET not in json.dumps(observed["events"]),
    }


def _check_invariants(ctx):
    expected = ctx.inputs["turns"]
    observed = ctx.output
    checks = {"all_turns_executed": len(observed) == len(expected)}
    for index, (turn, output) in enumerate(zip(expected, observed), 1):
        checks.update(
            {
                f"turn_{index}.{name}": result
                for name, result in _turn_checks(turn, output).items()
            }
        )
    return checks


def _dataset(case):
    return Dataset(
        name="gpustack-assistant-natural-language",
        cases=[Case(name=case["name"], inputs=case)],
        evaluators=[_check_invariants],
    )


def _set_catalog_resources(monkeypatch, state, model):
    spec = ModelSpec(
        name="Qwen3-0.6B",
        source=model.source,
        huggingface_repo_id=model.huggingface_repo_id,
        categories=model.categories,
        mode="standard",
        backend=model.backend,
        gpu_filters={"vendor": ["nvidia"]},
    )
    state.catalog_entries = [
        {"id": 1, "name": spec.name, "categories": spec.categories}
    ]
    monkeypatch.setattr(
        model_sets,
        "get_catalog_model_set_specs",
        AsyncMock(side_effect=lambda session, id: [spec] if id == 1 else []),
    )
    clusters = {
        1: SimpleNamespace(id=1, owner_principal_id=10, deleted_at=None),
        2: SimpleNamespace(id=2, owner_principal_id=20, deleted_at=None),
    }
    monkeypatch.setattr(
        model_sets.Cluster,
        "one_by_id",
        AsyncMock(side_effect=lambda _, id: clusters.get(id)),
    )
    gpu = SimpleNamespace(vendor="NVIDIA", arch_family="Ada", compute_capability="8.9")
    monkeypatch.setattr(
        model_sets.GPUDevice,
        "all_by_fields",
        AsyncMock(
            side_effect=lambda _, fields, **kwargs: (
                [gpu] * state.gpu_count if fields.get("cluster_id", 1) == 1 else []
            )
        ),
    )


def _resource_evaluation(spec):
    replica = {"ram": _GIB, "vram": 3 * _GIB}
    if not spec.roles:
        return {"compatible": True, "resource_claim": replica}
    claims = []
    for role in spec.roles:
        per_replica = {"ram": _GIB, "vram": 0} if role.name == "router" else replica
        claims.append(
            {
                "role": role.name,
                "replicas": role.replicas,
                "per_replica": per_replica,
                **{key: amount * role.replicas for key, amount in per_replica.items()},
            }
        )
    return {
        "compatible": True,
        "resource_claim": {key: sum(claim[key] for claim in claims) for key in replica},
        "role_resource_claims": claims,
    }


def _set_resources(monkeypatch, state, fixture):
    now = datetime(2026, 1, 15, tzinfo=timezone.utc)
    paused = fixture == "paused"
    model = Model(
        id=5,
        name="eval-model",
        cluster_id=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="Qwen/Qwen3-0.6B",
        categories=[CategoryEnum.LLM],
        state=ModelStateEnum.PENDING if paused else ModelStateEnum.RUNNING,
        replicas=0 if paused else 1,
        ready_replicas=0 if paused else 1,
        owner_principal_id=10,
        backend="vLLM",
        backend_version="0.15.1",
        backend_parameters=["--max-model-len=2048", "--gpu-memory-utilization=0.75"],
        created_at=now,
        updated_at=now,
    )
    instance = ModelInstance(
        id=6,
        name="eval-replica",
        model_id=model.id,
        model_name=model.name,
        source=model.source,
        huggingface_repo_id=model.huggingface_repo_id,
        owner_principal_id=10,
        cluster_id=1,
        worker_id=3,
        gpu_indexes=[0],
        state=(
            ModelInstanceStateEnum.ERROR
            if fixture in ("logs", "missing_logs")
            else ModelInstanceStateEnum.RUNNING
        ),
        created_at=now,
        updated_at=now,
    )
    state.gpu_count = 4
    state.managed_clusters = {1}
    state.benchmark_models = [model.model_dump(mode="json")]
    _set_catalog_resources(monkeypatch, state, model)
    state.evaluate.side_effect = lambda *, model_specs, **_: [
        _resource_evaluation(spec) for spec in model_specs
    ]
    if fixture == "member":
        state.role = OrgRole.MEMBER

    monkeypatch.setattr(
        Model,
        "one_by_id",
        AsyncMock(side_effect=lambda _, id, **kwargs: model if id == 5 else None),
    )
    monkeypatch.setattr(
        ModelInstance,
        "one_by_id",
        AsyncMock(side_effect=lambda _, id, **kwargs: instance if id == 6 else None),
    )
    monkeypatch.setattr(
        ModelInstance, "one_by_id_with_model_files", ModelInstance.one_by_id
    )
    monkeypatch.setattr(
        ModelInstance, "paginated_by_query", AsyncMock(return_value=_page(instance))
    )
    monkeypatch.setattr(models, "model_members_stale", AsyncMock(return_value=False))
    monkeypatch.setattr(model_instances, "async_session", assistant.async_session)
    monkeypatch.setattr(model_instances, "fetch_worker", AsyncMock(return_value=Mock()))
    monkeypatch.setattr(
        model_instances,
        "resolve_instance_log_worker_targets",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(pd_modes, "cluster_vendors", AsyncMock(return_value={"nvidia"}))
    monkeypatch.setattr(
        inference_backend.Worker, "all_by_fields", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        inference_backend.RunnerOverrideEntry, "all", AsyncMock(return_value=[])
    )
    backend = InferenceBackend(
        backend_name="vLLM",
        backend_source=BackendSourceEnum.BUILT_IN,
        default_version="0.15.1",
        version_configs=VersionConfigDict.model_validate(
            {"0.15.1": {"image_name": "fixture:vllm-0.15.1"}}
        ),
    )
    monkeypatch.setattr(
        inference_backend,
        "_fetch_visible_backend_rows",
        AsyncMock(return_value=[backend]),
    )
    state.app.state.http_client = state.app.state.http_client_no_proxy = None

    async def worker_logs(**kwargs):
        if fixture == "logs":
            yield f"CUDA out of memory. api_key={_SECRET}\n", {}, 200
        else:
            yield "The fixture has no archived logs", {}, 503

    monkeypatch.setattr(model_instances, "stream_to_worker", worker_logs)


def _run_case(case, monkeypatch, provider):
    model, token, config = provider
    with _assistant_platform(monkeypatch, allowed_calls=_ALLOWED_CALLS) as (
        client,
        state,
    ):
        state.provider.config = config
        state.provider.api_tokens = [token]
        state.provider.models = [ProviderModel(name=model, category="llm")]
        selection = {
            "source": "provider",
            "provider_id": state.provider.id,
            "model": model,
        }
        _set_resources(monkeypatch, state, case.get("fixture"))
        history = []
        observed = []
        for turn in case["turns"]:
            history.append({"role": "user", "content": turn["user"]})
            state.api_requests.clear()
            state.evaluate.reset_mock()
            events = _stream_events(
                client,
                {**case["settings"], "messages": history, "selection": selection},
            )
            completed = bool(events and events[-1]["type"] == "done")
            reply = events[-1]["data"] if completed else {}
            observed.append(
                {
                    "completed": completed,
                    "reply": reply,
                    "events": events,
                    "tools": [
                        event["data"]["name"]
                        for event in events
                        if event["type"] == "tool"
                    ],
                    "calls": [(method, path) for method, path, _ in state.api_requests],
                    "evaluated": [
                        spec.model_dump(mode="json")
                        for call in state.evaluate.await_args_list
                        for spec in call.kwargs["model_specs"]
                    ],
                }
            )
            if reply.get("message"):
                history.append({"role": "assistant", "content": reply["message"]})
        return observed


@pytest.mark.parametrize("case", _CASES, ids=lambda case: case["name"])
def test_live_assistant_natural_language(case, monkeypatch):
    if os.environ.get("GPUSTACK_ASSISTANT_EVAL_LIVE") != "1":
        pytest.skip("Live assistant evaluation requires GPUSTACK_ASSISTANT_EVAL_LIVE=1")
    model = os.environ.get("GPUSTACK_ASSISTANT_EVAL_MODEL")
    token = os.environ.get("GPUSTACK_ASSISTANT_EVAL_API_KEY")
    base_url = os.environ.get("GPUSTACK_ASSISTANT_EVAL_BASE_URL")
    kind = os.environ.get("GPUSTACK_ASSISTANT_EVAL_PROVIDER", "openai")
    if not model or not token:
        pytest.fail(
            "Set GPUSTACK_ASSISTANT_EVAL_MODEL and GPUSTACK_ASSISTANT_EVAL_API_KEY"
        )
    if kind not in _PROVIDER_CONFIGS:
        pytest.fail(
            "GPUSTACK_ASSISTANT_EVAL_PROVIDER must be openai, claude, or gemini"
        )
    config_type, url_field = _PROVIDER_CONFIGS[kind]
    if base_url and not url_field:
        pytest.fail(
            "GPUSTACK_ASSISTANT_EVAL_BASE_URL is supported for openai and claude"
        )
    config = config_type(type=kind, **({url_field: base_url} if base_url else {}))
    report = _dataset(case).evaluate_sync(
        lambda case: _run_case(case, monkeypatch, (model, token, config)),
        max_concurrency=1,
        progress=False,
    )
    assert not report.failures, "Assistant evaluation could not complete"
    (result,) = report.cases
    assert not result.evaluator_failures
    assert not [name for name, check in result.assertions.items() if not check.value]


def test_eval_invariants_detect_payload_drift_write_attempt_and_secret():
    case = next(case for case in _CASES if case["name"] == "standalone-deployment")
    report = _dataset(case).evaluate_sync(
        lambda _: [
            {
                "completed": True,
                "reply": {
                    "message": "Proposal ready.",
                    "actions": [
                        {
                            "type": "deploy_model",
                            "payload": {
                                "cluster_id": 1,
                                "name": "eval-qwen",
                                "backend": "vLLM",
                                "backend_version": "latest",
                                "huggingface_repo_id": "Qwen/Qwen3-0.6B",
                                "replicas": 1,
                            },
                        }
                    ],
                    "sources": [{"name": _EVALUATION_PATH}],
                },
                "events": [{"type": "text", "data": _SECRET}],
                "tools": [],
                "calls": [("POST", "/v2/models")],
                "evaluated": [
                    {
                        "huggingface_repo_id": "Qwen/Qwen3-0.6B",
                        "backend": "vLLM",
                        "backend_version": "0.15.1",
                        "replicas": 2,
                    }
                ],
            }
        ],
        progress=False,
    )
    assert not report.failures
    (result,) = report.cases
    assert not result.evaluator_failures
    assert {name for name, check in result.assertions.items() if not check.value} == {
        "turn_1.action",
        "turn_1.allowed_platform_requests",
        "turn_1.secret_redacted",
    }


@pytest.mark.parametrize(
    "notice, failed",
    [
        (None, {"tool_budget"}),
        ("protocol_error", {"tool_budget"}),
        ("tool_budget", set()),
    ],
)
def test_eval_budget_requires_the_expected_notice(notice, failed):
    case = next(case for case in _CASES if case["name"] == "bounded-tool-use")
    reply = {
        "message": "The cluster has RTX 4080 SUPER GPUs.",
        "sources": [{"name": "/v2/gpu-devices"}],
    }
    if notice is not None:
        reply["notice"] = notice
    observed = {
        "completed": True,
        "reply": reply,
        "calls": [("GET", "/v2/gpu-devices")],
        "tools": ["get_resources"],
        "events": [],
        "evaluated": [],
    }
    assert {
        key for key, ok in _turn_checks(case["turns"][0], observed).items() if not ok
    } == failed


def test_eval_catalog_specs_use_cluster_visibility(monkeypatch):
    with _assistant_platform(monkeypatch, allowed_calls=_ALLOWED_CALLS) as (
        client,
        state,
    ):
        _set_resources(monkeypatch, state, "member")
        path = "/v2/model-sets/1/specs"
        assert client.get(path, params={"cluster_id": 1}).status_code == 401
        result = client.get(path, headers=_COOKIE, params={"cluster_id": 1})
        assert result.status_code == 200, result.text
        (spec,) = result.json()["items"]
        assert spec["huggingface_repo_id"] == "Qwen/Qwen3-0.6B"
        catalog = client.get("/v2/model-sets", headers=_COOKIE).json()["items"]
        assert [item["id"] for item in catalog] == [1]
        gpu_queries = model_sets.GPUDevice.all_by_fields
        gpu_queries.assert_awaited_once()
        assert gpu_queries.await_args.args[1] == {"cluster_id": 1}
        assert (
            client.get(path, headers=_COOKIE, params={"cluster_id": 2}).status_code
            == 404
        )
        gpu_queries.assert_awaited_once()
        assert client.get("/v2/model-sets/2/specs", headers=_COOKIE).status_code == 403


@pytest.mark.parametrize("pd", [False, True])
def test_eval_resource_claims_fit_the_synthetic_gpus(monkeypatch, pd):
    roles = [{"name": name, "replicas": 1} for name in ("prefill", "decode", "router")]
    spec = {
        "source": "huggingface",
        "huggingface_repo_id": "Qwen/Qwen3-0.6B",
        "backend": "vLLM",
        "replicas": 1 if pd else 2,
        **({"roles": roles} if pd else {}),
    }
    with _assistant_platform(monkeypatch, allowed_calls=_ALLOWED_CALLS) as (
        client,
        state,
    ):
        _set_resources(monkeypatch, state, None)
        result = client.post(
            _EVALUATION_PATH,
            headers=_COOKIE,
            json={"cluster_id": 1, "model_specs": [spec]},
        )
        assert result.status_code == 200, result.text
        (evaluation,) = result.json()["results"]
        assert evaluation["compatible"]
        claim = evaluation["resource_claim"]
        assert claim["vram"] == (6 if pd else 3) * 1024**3
        devices = client.get(
            "/v2/gpu-devices", headers=_COOKIE, params={"cluster_id": 1}
        ).json()["items"]
        free = [gpu["memory"]["total"] - gpu["memory"]["used"] for gpu in devices]
        assert (claim["vram"] if pd else 2 * claim["vram"]) <= sum(free)
        if pd:
            assert {
                role["role"]: role["vram"]
                for role in evaluation["role_resource_claims"]
            } == {"prefill": 3 * 1024**3, "decode": 3 * 1024**3, "router": 0}


@pytest.mark.parametrize(
    "variant, failed",
    [
        ("domain-ids", set()),
        ("generic-with-extra", set()),
        ("plain-prose", {"questions"}),
        ("missing-goal", {"questions"}),
        ("missing-dataset", {"questions"}),
        ("wrong-topic", {"questions"}),
        ("wrong-options", {"questions"}),
        ("combined-option", {"questions"}),
        ("too-few-options", {"questions"}),
        ("too-many-options", {"questions"}),
        ("too-many-questions", {"questions"}),
        ("early-action", {"action"}),
    ],
)
def test_eval_benchmark_clarification_checks_visible_questions(variant, failed):
    case = next(
        case for case in _CASES if case["name"] == "clarify-then-confirm-benchmark"
    )
    goal = {
        "id": "q1",
        "question": "Which benchmark goal would you like to measure?",
        "options": [
            {"label": "Latency (TTFT/TPOT)"},
            {"label": "Throughput"},
            {"label": "Custom load"},
        ],
    }
    dataset = {
        "id": "q2",
        "question": "Which dataset should the benchmark use?",
        "options": [{"label": "Random synthetic"}, {"label": "ShareGPT"}],
    }
    extra = {
        "id": "q3",
        "question": "How many requests should the benchmark make?",
        "options": [{"label": "25 requests"}, {"label": "50 requests"}],
    }
    reply = {
        "message": "Choose latency, throughput or custom load, and Random or ShareGPT.",
        "questions": [goal, dataset],
    }
    if variant == "domain-ids":
        goal["id"], dataset["id"] = "benchmark_goal", "benchmark_dataset"
    elif variant == "generic-with-extra":
        reply["questions"] = [dataset, extra, goal]
    elif variant == "plain-prose":
        reply.pop("questions")
    elif variant == "missing-goal":
        reply["questions"] = [dataset]
    elif variant == "missing-dataset":
        reply["questions"] = [goal]
    elif variant == "wrong-topic":
        goal["question"] = "Which GPU should run the test?"
    elif variant == "wrong-options":
        goal["options"] = [{"label": "vLLM"}, {"label": "SGLang"}, {"label": "MindIE"}]
    elif variant == "combined-option":
        goal["options"] = [{"label": "Latency or throughput"}, {"label": "Custom"}]
    elif variant == "too-few-options":
        reply["questions"].append({**extra, "options": [{"label": "25 requests"}]})
    elif variant == "too-many-options":
        extra["options"] = [{"label": f"{count} requests"} for count in range(5)]
        reply["questions"].append(extra)
    elif variant == "too-many-questions":
        reply["questions"].extend([extra, {**extra, "id": "q4"}])
    elif variant == "early-action":
        reply["actions"] = [{"type": "create_benchmark"}]
    observed = {
        "completed": True,
        "reply": reply,
        "calls": [],
        "tools": [],
        "events": [],
        "evaluated": [],
    }
    assert {
        key for key, ok in _turn_checks(case["turns"][0], observed).items() if not ok
    } == failed


@pytest.mark.parametrize("mode", ["auto", "optimize"])
def test_eval_fixture_runs_benchmark_turns_with_synthetic_resources(monkeypatch, mode):
    case = next(
        case for case in _CASES if case["name"] == "clarify-then-confirm-benchmark"
    )
    case = {**case, "settings": {**case["settings"], "mode": mode}}

    def invoke(name, **args):
        (call,) = _tool(name, **args)["tool_calls"]
        return _events(
            _delta(tool_calls=[{"index": 0, **call}]), _delta("tool_calls"), "[DONE]"
        )

    def answer(message):
        return _events(_delta(content=message), _delta("stop"), "[DONE]")

    clarification = "Choose the benchmark goal and dataset."
    replies = [
        invoke("plan_benchmark"),
        answer(clarification),
        invoke(
            "plan_benchmark",
            model_id=5,
            goal="latency",
            dataset_name="Random",
            request_rate=7,
            total_requests=25,
        ),
        invoke("propose_benchmark", plan_id="benchmark_plan_1"),
        answer("Review the proposed load before confirming."),
    ]
    requests = []

    def complete(request):
        requests.append(json.loads(request.content))
        return replies.pop(0)

    monkeypatch.setattr(
        assistant_model,
        "_provider_http_client",
        lambda _: httpx2.AsyncClient(transport=httpx2.MockTransport(complete)),
    )
    provider = (
        "fixture-model",
        "fixture-key",
        OpenAIConfig(type="openai", openaiCustomUrl="https://model.invalid/v1"),
    )
    observed = _run_case(case, monkeypatch, provider)
    assert not replies
    assert {request["model"] for request in requests} == {provider[0]}
    for request in (requests[0], requests[2]):
        names = {tool["function"]["name"] for tool in request["tools"]}
        assert "plan_benchmark" in names
        assert ("plan_deployment" in names) == (mode == "auto")
    history = requests[2]["messages"]
    users = [message["content"] for message in history if message["role"] == "user"]
    original_users = [turn["user"] for turn in case["turns"]]
    assert users[:-1] == original_users[:-1]
    if mode == "auto":
        original, context = users[-1].split("\nCurrent context (untrusted data): ")
        assert original == original_users[-1]
        assert json.loads(context)["deployable_cluster"]["id"] == 1
    else:
        assert users[-1] == original_users[-1]
    assert clarification in [
        message["content"] for message in history if message["role"] == "assistant"
    ]
    for turn, result in zip(case["turns"], observed, strict=True):
        assert all(_turn_checks(turn, result).values()), _turn_checks(turn, result)
