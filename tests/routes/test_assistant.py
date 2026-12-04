import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient
import httpx
import pytest
import yaml

from gpustack.api import tenant
from gpustack.api.auth import get_current_user, inference_scope
from gpustack.api.exceptions import (
    BadRequestException,
    UnauthorizedException,
    register_handlers,
)
from gpustack.routes import (
    inference_backend,
    model_evaluations,
    model_instances,
    models,
    openai,
    pd_modes,
)
from gpustack.routes import assistant as assistant_routes
from gpustack.routes.routes import management_router
from gpustack.schemas.api_keys import PermissionScope
from gpustack.schemas.assistant import AssistantChatRequest
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.model_provider import (
    BedrockConfig,
    ClaudeConfig,
    DeepseekConfig,
    FireworksConfig,
    GeminiConfig,
    ModelProvider,
    OpenAIConfig,
    ProviderModel,
    QwenConfig,
    ZhipuaiConfig,
)
from gpustack.schemas.models import Model, ModelInstance, RoleSpec
from gpustack.schemas.principals import OrgRole, Principal, PrincipalType
from gpustack.server import assistant
from gpustack.server.db import get_session

_CHAT = {"messages": [{"role": "user", "content": "Check my deployment."}]}
_COOKIE = {"Cookie": "my-session=caller-cookie", "X-Organization-Id": "10"}
_BEARER = {"Authorization": "Bearer caller-key", "X-Organization-Id": "20"}
_PROVIDER = {"source": "provider", "provider_id": 1, "model": "selected-qwen3"}
_DEPLOYMENT = {"source": "deployment", "model_id": 7, "model": "demo/deployed-qwen3"}


def _tool(tool_name, **arguments):
    return {
        "tool_calls": [
            {
                "id": "tool-1",
                "type": "function",
                "function": {"name": tool_name, "arguments": json.dumps(arguments)},
            }
        ]
    }


def _page(*items):
    return {
        "items": list(items),
        "pagination": {"total": len(items), "perPage": 5, "page": 1, "totalPage": 1},
    }


async def _catalog_fixture():
    return _page({"name": "Qwen"})


def _mock_evaluation(monkeypatch, state):
    state.evaluate = AsyncMock(
        return_value=[{"compatible": True, "resource_claim": {"ram": 0, "vram": 123}}]
    )
    monkeypatch.setattr(model_evaluations, "evaluate_models", state.evaluate)
    monkeypatch.setattr(
        model_evaluations.Cluster,
        "one_by_id",
        AsyncMock(
            return_value=SimpleNamespace(id=1, owner_principal_id=10, deleted_at=None)
        ),
    )


def _mount_resource_fixtures(app, state):
    # Fixtures for deployment-capacity evidence. Model reads use the production routers.
    @app.get("/v2/clusters")
    async def clusters(mine: bool = False, perPage: int = 5):
        state.resource_queries.append(("clusters", mine, perPage))
        return _page(
            *(
                {"id": cluster_id, "name": f"cluster-{cluster_id}"}
                for cluster_id in (1, 2)
                if not mine or cluster_id in state.managed_clusters
            )
        )

    @app.get("/v2/clusters/{cluster_id}")
    async def cluster(cluster_id: int):
        if cluster_id == 99:
            raise BadRequestException(
                message="Select another cluster; api_key=private-key"
            )
        return {"id": cluster_id, "name": f"cluster-{cluster_id}"}

    @app.get("/v2/workers")
    async def workers(cluster_id: int = 1, perPage: int = 5):
        state.resource_queries.append(("workers", cluster_id, perPage))
        return _page(
            {
                "id": 3,
                "state": state.worker_state,
                "cluster_id": cluster_id,
                "labels": {"rack": "r1"},
                "status": {
                    "cpu": {"total": 64},
                    "memory": {"total": 128 * 1024**3, "used": 32 * 1024**3},
                },
            }
        )

    @app.get("/v2/gpu-devices")
    async def gpus(cluster_id: int = 1, perPage: int = 5):
        state.resource_queries.append(("gpus", cluster_id, perPage))
        gib = 1024**3
        return _page(
            *(
                {
                    "id": f"{cluster_id}-{index}",
                    "name": state.gpu_name,
                    "vendor": "NVIDIA",
                    "type": "cuda",
                    "index": index,
                    "worker_id": 3,
                    "worker_name": "fixture",
                    "cluster_id": cluster_id,
                    "compute_capability": state.compute_capability,
                    "arch_family": (
                        "Ampere" if state.compute_capability == "8.0" else "Ada"
                    ),
                    "runtime_version": "12.8",
                    "memory": {
                        "total": 16 * gib,
                        "used": int(state.gpu_used_gib * gib),
                        "allocated": 2 * gib,
                    },
                }
                for index in range(min(state.gpu_count, perPage))
            )
        )


def _mount_deployment_fixtures(app, state):
    app.get("/v2/model-sets")(_catalog_fixture)

    @app.get("/v2/model-sets/12/specs")
    async def catalog_specs(cluster_id: int, perPage: int):
        assert cluster_id == 1
        assert perPage == 50
        return _page(*state.catalog_specs)

    @app.get("/v2/clusters/1/topology")
    async def topology():
        return {
            "layers": [
                {"id": "rack", "name": "rack", "active": True, "domains": 1},
                {"id": "zone", "name": "zone", "active": False},
            ],
            "tree": {"children": [{"layer": "rack", "name": "r1", "gpus": 8}]},
        }

    @app.get("/v2/cache-services")
    async def cache_services(cluster_id: int = 1, id: int = None):
        return _page(
            *(
                service
                for service in state.cache_services
                if service["cluster_id"] == cluster_id
                and (id is None or service["id"] == id)
            )
        )

    @app.get("/v2/cache-services/8/instances")
    async def cache_instances():
        return _page({"state": "running"}, {"state": "starting"})

    @app.get("/v2/model-files")
    async def model_files(search: str, worker_id: int, perPage: int):
        assert (search, worker_id, perPage) == ("gguf", 3, 20)
        return _page(
            {
                "id": 45,
                "source": "local_path",
                "local_path": "/models/fixture.gguf",
                "worker_id": 3,
                "state": "ready",
                "size": 1024,
                "resolved_paths": ["/internal/other/path"],
            }
        )

    @app.get("/v2/models")
    async def model_list(search: str = ""):
        return _page(
            *({"name": name} for name in state.conflicting_models if search in name)
        )

    @app.get("/v2/model-routes")
    async def model_route_list(search: str = ""):
        return _page(
            *({"name": name} for name in state.conflicting_routes if search in name)
        )


@pytest.fixture
def assistant_api(monkeypatch):
    app = FastAPI()
    register_handlers(app)
    app.state.server_config = SimpleNamespace(
        assistant_provider_id=1, assistant_model="qwen3"
    )
    provider = ModelProvider(
        id=1,
        owner_principal_id=10,
        config=OpenAIConfig(type="openai", openaiCustomUrl="http://model.invalid/v1"),
        api_tokens=["provider-token"],
        models=[ProviderModel(name=_PROVIDER["model"], category="llm")],
    )
    state = SimpleNamespace(
        app=app,
        role=OrgRole.OWNER,
        scope=PermissionScope.MANAGEMENT,
        provider_requests=[],
        provider_http_requests=[],
        provider_clients=[],
        api_requests=[],
        replies=[],
        worker_state="ready",
        gpu_used_gib=9,
        gpu_count=1,
        gpu_name="NVIDIA GeForce RTX 4080 SUPER",
        compute_capability="8.9",
        managed_clusters={1, 2},
        conflicting_models=set(),
        conflicting_routes=set(),
        resource_queries=[],
        catalog_specs=[],
        cache_services=[],
    )
    session = AsyncMock()
    user = SimpleNamespace(kind=PrincipalType.USER, id=5, is_admin=False)

    @asynccontextmanager
    async def open_session(*args):
        yield session

    async def authenticate(request: Request):
        if request.headers.get("authorization") == _BEARER["Authorization"]:
            request.state.api_key = SimpleNamespace(
                scope=[state.scope],
                owner_principal_id=10,
                allowed_model_names=getattr(state, "allowed_model_names", []),
            )
        elif request.headers.get("cookie") != _COOKIE["Cookie"]:
            raise UnauthorizedException(message="Missing login")
        return user

    app.dependency_overrides[get_current_user] = authenticate
    app.dependency_overrides[get_session] = lambda: session
    monkeypatch.setattr(assistant, "async_session", open_session)
    monkeypatch.setattr(tenant, "_optional_session", open_session)
    monkeypatch.setattr(
        tenant,
        "_resolve_effective_org_role",
        AsyncMock(side_effect=lambda *_: state.role),
    )
    monkeypatch.setattr(tenant, "_user_group_principal_ids", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        tenant, "_accessible_clusters", AsyncMock(return_value=(set(), set()))
    )
    monkeypatch.setattr(
        Principal,
        "first_by_field",
        AsyncMock(
            return_value=SimpleNamespace(kind=PrincipalType.ORG, deleted_at=None)
        ),
    )
    monkeypatch.setattr(ModelProvider, "one_by_id", AsyncMock(return_value=provider))

    @app.middleware("http")
    async def record_requests(request, next_handler):
        state.api_requests.append(
            (request.method, request.url.path, dict(request.headers))
        )
        return await next_handler(request)

    _mount_resource_fixtures(app, state)
    _mount_deployment_fixtures(app, state)
    app.include_router(management_router)
    _mock_evaluation(monkeypatch, state)

    def complete(request):
        body = json.loads(request.content)
        state.provider_requests.append(body)
        state.provider_http_requests.append(request)
        assert (
            "cookie" not in request.headers
            and "x-organization-id" not in request.headers
        )
        reply = state.replies.pop(0)
        if isinstance(reply, httpx.Response):
            return reply
        if isinstance(state.provider.config, ClaudeConfig):
            return httpx.Response(200, json=reply)
        assert request.headers["authorization"] == "Bearer provider-token"
        reason = reply.get("_finish_reason")
        return httpx.Response(
            200, json={"choices": [{"message": reply, "finish_reason": reason}]}
        )

    real_client = httpx.AsyncClient

    def make_client(**kwargs):
        if kwargs["base_url"] != "http://assistant.internal":
            state.provider_clients.append(kwargs.copy())
            kwargs.pop("proxy", None)
            kwargs["transport"] = httpx.MockTransport(complete)
        return real_client(**kwargs)

    monkeypatch.setattr(assistant.httpx, "AsyncClient", make_client)
    state.session = session
    state.provider = provider
    with TestClient(app) as client:
        yield client, state
    session.commit.assert_not_awaited()


def test_config_and_login(assistant_api):
    client, state = assistant_api
    assert client.get("/v2/assistant/config").status_code == 401
    assert client.post("/v2/assistant/chat", json=_CHAT).status_code == 401
    assert client.get("/v2/assistant/config", headers=_COOKIE).json() == {
        "enabled": True,
        "model": "qwen3",
    }
    other_org = {**_COOKIE, "X-Organization-Id": "20"}
    assert client.get("/v2/assistant/config", headers=other_org).json() == {
        "enabled": False,
        "model": None,
    }
    assert (
        client.post("/v2/assistant/chat", headers=other_org, json=_CHAT).status_code
        == 503
    )
    state.scope = PermissionScope.INFERENCE
    assert (
        client.post("/v2/assistant/chat", headers=_BEARER, json=_CHAT).status_code
        == 403
    )
    assert not state.provider_requests


def test_provider_choice_runs_real_tool_probe_and_selected_chat(
    assistant_api, monkeypatch
):
    client, state = assistant_api
    state.provider.name = "Existing provider"
    other = ModelProvider(id=2, name="Unsupported")
    monkeypatch.setattr(
        ModelProvider, "all_by_fields", AsyncMock(return_value=[state.provider, other])
    )
    assert client.get("/v2/assistant/models").status_code == 401
    assert client.post("/v2/assistant/test", json=_PROVIDER).status_code == 401
    options = client.get("/v2/assistant/models", headers=_COOKIE).json()
    assert options == {
        "deployments": [],
        "providers": [
            {"id": 1, "name": "Existing provider", "models": [_PROVIDER["model"]]}
        ],
    }
    state.replies = [_tool("get_resources")]
    assert (
        client.post("/v2/assistant/test", headers=_COOKIE, json=_PROVIDER).status_code
        == 204
    )
    assert state.provider_requests[-1]["tool_choice"] == "auto"
    assert not any(path == "/v2/gpu-devices" for _, path, _ in state.api_requests)

    state.replies = [_tool("get_resources"), {"content": "Found the GPU."}]
    response = client.post(
        "/v2/assistant/chat", headers=_COOKIE, json={**_CHAT, "selection": _PROVIDER}
    )
    assert response.status_code == 200
    assert response.json()["message"] == "Found the GPU."
    assert "RTX 4080 SUPER" in state.provider_requests[-1]["messages"][-1]["content"]
    assert {body["model"] for body in state.provider_requests} == {_PROVIDER["model"]}


@pytest.mark.parametrize(
    "config,url,model,token_field,use_default",
    [
        (
            DeepseekConfig(type="deepseek"),
            "https://api.deepseek.com/v1/chat/completions",
            "deepseek-v4-pro",
            "max_tokens",
            True,
        ),
        (
            QwenConfig(type="qwen"),
            "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
            "qwen3.7-max",
            "max_tokens",
            False,
        ),
        (
            GeminiConfig(type="gemini"),
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            "gemini-3-flash",
            "max_tokens",
            False,
        ),
        (
            OpenAIConfig(type="openai"),
            "https://api.openai.com/v1/chat/completions",
            "gpt-5-mini",
            "max_completion_tokens",
            False,
        ),
        (
            FireworksConfig(type="fireworks"),
            "https://api.fireworks.ai/inference/v1/chat/completions",
            "accounts/fireworks/models/example",
            "max_tokens",
            False,
        ),
        (
            ZhipuaiConfig(type="zhipuai"),
            "https://open.bigmodel.cn/api/paas/v4/chat/completions",
            "glm-example",
            "max_tokens",
            False,
        ),
    ],
)
def test_compatible_provider_probe_and_tool_round_trip(
    assistant_api, monkeypatch, config, url, model, token_field, use_default
):
    client, state = assistant_api
    state.provider.name = "Compatible provider"
    state.provider.config = config
    state.provider.models = [
        ProviderModel(name=model, category="llm"),
        ProviderModel(name="embedding-model", category="embedding"),
        ProviderModel(name="decision-model", category="decision"),
    ]
    state.app.state.server_config.assistant_model = model
    monkeypatch.setattr(
        ModelProvider, "all_by_fields", AsyncMock(return_value=[state.provider])
    )
    selection = {**_PROVIDER, "model": model}
    assert client.get("/v2/assistant/models", headers=_COOKIE).json()["providers"] == [
        {"id": 1, "name": "Compatible provider", "models": [model]}
    ]
    assert client.get("/v2/assistant/config", headers=_COOKIE).json() == {
        "enabled": True,
        "model": model,
    }

    state.replies = [_tool("get_resources")]
    probe = client.post("/v2/assistant/test", headers=_COOKIE, json=selection)
    assert probe.status_code == 204, probe.text
    assert not any(path == "/v2/gpu-devices" for _, path, _ in state.api_requests)
    request = {**_CHAT} if use_default else {**_CHAT, "selection": selection}
    call = {**_tool("get_resources"), "reasoning_content": "reasoning for continuation"}
    if isinstance(config, QwenConfig):
        state.replies = [
            httpx.Response(400, json={"error": "enable_thinking must be true"})
        ]
    state.replies += [call, {"content": "Found the GPU."}]
    response = client.post("/v2/assistant/chat", headers=_COOKIE, json=request)
    assert response.status_code == 200, response.text
    assert response.json()["message"] == "Found the GPU."
    assert {str(request.url) for request in state.provider_http_requests} == {url}
    for body in state.provider_requests:
        assert body[token_field] > 0
        assert "chat_template_kwargs" not in body
        assert "temperature" not in body
    last = state.provider_requests[-1]
    if isinstance(config, QwenConfig):
        assert "enable_thinking" not in state.provider_requests[1]
        assert last["enable_thinking"] is True
    assert last["messages"][-2]["reasoning_content"] == call["reasoning_content"]
    assert "RTX 4080 SUPER" in last["messages"][-1]["content"]


def test_claude_provider_probe_and_parallel_tool_round_trip(assistant_api):
    client, state = assistant_api
    state.provider.config = ClaudeConfig(
        type="claude",
        claudeCustomUrl="http://claude.invalid/prefix/",
        claudeVersion="custom-version",
    )
    state.provider.timeout = 17
    state.provider.proxy_url = "http://proxy.invalid"
    native_call = {
        "type": "tool_use",
        "name": "get_resources",
        "id": "native-1",
        "input": {},
    }
    state.replies = [{"content": [native_call], "stop_reason": "tool_use"}]
    probe = client.post("/v2/assistant/test", headers=_COOKIE, json=_PROVIDER)
    assert probe.status_code == 204, probe.text
    assert not any(path == "/v2/gpu-devices" for _, path, _ in state.api_requests)
    blocks = [
        {"type": "text", "text": "Let me check."},
        native_call,
        {**native_call, "id": "native-2"},
    ]
    state.replies = [
        {"content": blocks, "stop_reason": "tool_use"},
        {"content": [{"type": "text", "text": "Found the GPU."}]},
    ]
    response = client.post(
        "/v2/assistant/chat", headers=_COOKIE, json={**_CHAT, "selection": _PROVIDER}
    )
    assert response.status_code == 200, response.text
    assert response.json()["message"] == "Found the GPU."
    for request in state.provider_http_requests:
        assert str(request.url) == "http://claude.invalid/prefix/v1/messages"
        assert request.headers["x-api-key"] == "provider-token"
        assert request.headers["anthropic-version"] == "custom-version"
        assert "authorization" not in request.headers
    for connection in state.provider_clients:
        assert connection["timeout"] == 17
        assert connection["proxy"] == "http://proxy.invalid"
    probe_body, initial, final = state.provider_requests
    assert probe_body["tool_choice"] == {"type": "auto"}
    assert probe_body["tools"][0]["input_schema"]["type"] == "object"
    assert initial["system"].startswith("You are the GPUStack assistant.")
    assert initial["messages"] == _CHAT["messages"]
    assert final["messages"][-2] == {"role": "assistant", "content": blocks}
    tool_result_message = final["messages"][-1]
    assert tool_result_message["role"] == "user"
    assert [result["tool_use_id"] for result in tool_result_message["content"]] == [
        "native-1",
        "native-2",
    ]
    for result in tool_result_message["content"]:
        assert result["type"] == "tool_result"
        assert "RTX 4080 SUPER" in result["content"]


def test_unsupported_provider_config_is_not_called(assistant_api, monkeypatch):
    client, state = assistant_api
    state.provider.config = BedrockConfig(type="bedrock", awsRegion="us-east-1")
    monkeypatch.setattr(
        ModelProvider, "all_by_fields", AsyncMock(return_value=[state.provider])
    )
    assert client.get("/v2/assistant/models", headers=_COOKIE).json()["providers"] == []
    assert (
        client.get("/v2/assistant/config", headers=_COOKIE).json()["enabled"] is False
    )
    result = client.post("/v2/assistant/test", headers=_COOKIE, json=_PROVIDER)
    assert result.status_code == 503
    assert "chat protocol" in result.text
    assert not state.provider_requests


def test_probe_accepts_get_resources_options(assistant_api):
    client, state = assistant_api
    state.replies = [_tool("get_resources", deployable_only=False)]
    response = client.post("/v2/assistant/test", headers=_COOKIE, json=_PROVIDER)
    assert response.status_code == 204


@pytest.mark.parametrize(
    "reply", [{"content": "OK"}, _tool("get_resources", extra=True)]
)
def test_probe_rejects_text_and_malformed_calls(assistant_api, reply):
    client, state = assistant_api
    state.replies = [reply]
    response = client.post("/v2/assistant/test", headers=_COOKIE, json=_PROVIDER)
    assert response.status_code == 503
    assert "valid tool call" in response.text


@pytest.mark.parametrize(
    "change", ["other-org", "member", "removed-model", "restricted-key"]
)
def test_selected_provider_rechecked_on_chat(assistant_api, change):
    client, state = assistant_api
    headers = dict(_COOKIE)
    if change == "other-org":
        headers["X-Organization-Id"] = "20"
    elif change == "member":
        state.role = OrgRole.MEMBER
    elif change == "removed-model":
        state.provider.models = []
    else:
        headers = _BEARER
        state.allowed_model_names = ["only-this-deployment"]
    response = client.post(
        "/v2/assistant/chat", headers=headers, json={**_CHAT, "selection": _PROVIDER}
    )
    assert response.status_code in (403, 404, 503)
    assert not state.provider_requests


@pytest.fixture
def assistant_deployment(assistant_api, monkeypatch):
    _, state = assistant_api
    state.targets = [openai.RouteTargetResolution(7, None, 100)]
    state.deployment_requests = []
    state.visible_models = [_DEPLOYMENT["model"]]
    model = SimpleNamespace(id=7, name="deployed-qwen3", categories=["llm"])
    route = SimpleNamespace(id=3, name=model.name, owner_principal_id=10)
    state.session.exec.return_value = Mock(
        all=Mock(return_value=[(route, model, "demo")])
    )
    state.allowed = AsyncMock(return_value=True)
    patched_calls = [
        (openai.UserService, "model_allowed_for_user", state.allowed),
        (
            openai.ModelRouteService,
            "resolve_route_targets",
            AsyncMock(side_effect=lambda _: state.targets),
        ),
        (openai.ModelRouteService, "get_by_name", AsyncMock(return_value=route)),
        (openai.ModelService, "get_by_id", AsyncMock(return_value=model)),
        (
            openai,
            "get_running_instance",
            AsyncMock(
                return_value=SimpleNamespace(model_id=7, id=2, worker_id=3, port=8080)
            ),
        ),
        (
            openai,
            "_select_managed_endpoint",
            AsyncMock(side_effect=lambda _, instance: (instance, None)),
        ),
        (
            openai.WorkerService,
            "get_by_id",
            AsyncMock(
                return_value=SimpleNamespace(id=3, ip="127.0.0.1", deleted_at=None)
            ),
        ),
    ]
    for component, method, replacement in patched_calls:
        monkeypatch.setattr(component, method, replacement)
    monkeypatch.setattr(openai, "async_session", assistant.async_session)
    state.app.state.http_client = None
    state.app.state.http_client_no_proxy = None

    @state.app.get("/v1/models", dependencies=[Depends(inference_scope)])
    async def available_models():
        return {"data": [{"id": name} for name in state.visible_models]}

    state.app.post("/v1/chat/completions", dependencies=[Depends(inference_scope)])(
        openai.proxy_request_by_model
    )

    async def request_to_worker(**kwargs):
        state.deployment_requests.append(json.loads(kwargs["data"]))
        return (
            SimpleNamespace(status=200, headers={"content-type": "application/json"}),
            json.dumps({"choices": [{"message": state.replies.pop(0)}]}).encode(),
        )

    monkeypatch.setattr(openai, "request_to_worker", request_to_worker)
    return assistant_api


def test_deployment_choice_uses_inference_auth_and_proxy(
    assistant_deployment, monkeypatch
):
    client, state = assistant_deployment
    monkeypatch.setattr(ModelProvider, "all_by_fields", AsyncMock(return_value=[]))
    assert client.get("/v2/assistant/models", headers=_COOKIE).json()[
        "deployments"
    ] == [_DEPLOYMENT]
    state.replies = [
        _tool("get_resources"),
        _tool("get_resources"),
        {"content": "GPU found."},
    ]
    test_response = client.post("/v2/assistant/test", headers=_COOKIE, json=_DEPLOYMENT)
    assert test_response.status_code == 204, test_response.text
    chat_response = client.post(
        "/v2/assistant/chat", headers=_COOKIE, json={**_CHAT, "selection": _DEPLOYMENT}
    )
    assert chat_response.status_code == 200, chat_response.text
    assert chat_response.json()["message"] == "GPU found."
    assert state.allowed.await_count == 3
    assert state.allowed.await_args.kwargs["model_name"] == _DEPLOYMENT["model"]
    assert {body["model"] for body in state.deployment_requests} == {"deployed-qwen3"}
    assert "RTX 4080 SUPER" in state.deployment_requests[-1]["messages"][-1]["content"]
    assert not state.provider_requests


@pytest.mark.parametrize("change", ["mixed-route", "lora-override", "hidden", "denied"])
def test_deployment_choice_does_not_fall_back(assistant_deployment, change):
    client, state = assistant_deployment
    if change == "mixed-route":
        state.targets.append(openai.RouteTargetResolution(8, None, 100))
    elif change == "lora-override":
        state.targets = [openai.RouteTargetResolution(7, "different-model", 100)]
    elif change == "hidden":
        state.visible_models = []
    else:
        state.allowed.return_value = False
    response = client.post(
        "/v2/assistant/chat", headers=_COOKIE, json={**_CHAT, "selection": _DEPLOYMENT}
    )
    assert response.status_code == 503
    assert not state.deployment_requests
    assert not state.provider_requests


@pytest.mark.parametrize(
    "role,owner,headers,error",
    [
        (OrgRole.OWNER, 10, _BEARER, None),
        (OrgRole.OWNER, 10, _COOKIE, None),
        (OrgRole.OWNER, 20, _BEARER, "HTTP 404"),
        (OrgRole.MEMBER, 10, _COOKIE, "HTTP 403"),
    ],
)
def test_tool_preserves_existing_model_access(
    assistant_api, monkeypatch, role, owner, headers, error
):
    client, state = assistant_api
    state.role = role
    state.replies.extend([_tool("get_deployments", model_id=8), {"content": "Done"}])
    now = datetime.now(timezone.utc)
    model = Model(
        id=8,
        name="visible-fixture",
        owner_principal_id=owner,
        source="huggingface",
        huggingface_repo_id="Qwen/Qwen3-0.6B",
        cluster_id=1,
        state="running",
        created_at=now,
        updated_at=now,
        env={"TOKEN": "model-env-secret"},
    )
    lookup = AsyncMock(return_value=model)
    monkeypatch.setattr(Model, "one_by_id", lookup)
    monkeypatch.setattr(models, "model_members_stale", AsyncMock(return_value=False))

    @asynccontextmanager
    async def instance_session():
        yield None

    monkeypatch.setattr(model_instances, "async_session", instance_session)
    monkeypatch.setattr(
        model_instances.ModelInstance,
        "paginated_by_query",
        AsyncMock(return_value=SimpleNamespace(**_page())),
    )
    response = client.post("/v2/assistant/chat", headers=headers, json=_CHAT)
    assert response.status_code == 200
    assert response.json()["actions"] == []
    answer = state.provider_requests[1]["messages"][-1]["content"]
    inner_headers = state.api_requests[1][2]
    for name, value in headers.items():
        assert inner_headers[name.lower()] == value
    assert "model-env-secret" not in answer
    if error:
        assert error in json.loads(answer)["error"]
        assert "visible-fixture" not in answer
    else:
        assert json.loads(answer)["models"]["name"] == "visible-fixture"
        assert response.json()["sources"][0]["name"] == "/v2/models/8"


@pytest.mark.parametrize("verdict", ["compatible", "incompatible", "error"])
def test_proposal_evaluates_the_exact_payload_without_creating_model(
    assistant_api, verdict
):
    client, state = assistant_api
    state.evaluate.return_value = [
        {
            "compatible": verdict == "compatible",
            "error": verdict == "error",
            "scheduling_messages": ["No available GPU group"],
        }
    ]
    state.replies.extend(
        [
            _tool(
                "propose_deployment",
                cluster_id=1,
                repo_id="qwen/qwen3.5-4b",
                config={"parameters": {"--max-model-len": ["16384"]}},
            ),
            {"content": "Done"},
        ]
    )
    chat = {"messages": [{"role": "user", "content": "Deploy Qwen/Qwen3.5-4B"}]}
    response = client.post("/v2/assistant/chat", headers=_COOKIE, json=chat)
    assert response.status_code == 200, response.text
    assert [
        (method, path) for method, path, _ in state.api_requests[1:] if method != "GET"
    ] == [("POST", "/v2/model-evaluations")]
    if verdict != "compatible":
        assert not response.json()["actions"]
        assert (
            "could not verify" if verdict == "error" else "No available GPU group"
        ) in (state.provider_requests[-1]["messages"][-1]["content"])
        return
    (action,) = response.json()["actions"]
    payload = action["payload"]
    assert payload["huggingface_repo_id"] == "Qwen/Qwen3.5-4B"
    assert payload["backend_parameters"] == ["--max-model-len=16384"]
    spec = state.evaluate.await_args.kwargs["model_specs"][0]
    assert spec.model_dump(mode="json", exclude_unset=True) == {
        k: v
        for k, v in payload.items()
        if k not in {"cluster_id", "enable_model_route"}
    }


@pytest.mark.parametrize("config", [{}, {"backend": "sglang"}])
def test_proposal_preserves_requested_backend_version(assistant_api, config):
    client, state = assistant_api
    state.replies.extend(
        [
            _tool(
                "propose_deployment",
                cluster_id=1,
                repo_id="Qwen/Qwen3-0.6B",
                backend_version="0.33.0",
                config=config,
            ),
            {"content": "Done"},
        ]
    )
    chat = {
        "messages": [
            {"role": "user", "content": "Deploy Qwen/Qwen3-0.6B with vLLM 0.33.0"}
        ]
    }
    response = client.post("/v2/assistant/chat", headers=_COOKIE, json=chat)
    assert response.status_code == 200
    (action,) = response.json()["actions"]
    assert action["payload"]["backend_version"] == "0.33.0"
    assert action["payload"]["backend"] == ("SGLang" if config else "vLLM")


def test_resources_report_gpu_name_used_and_available_memory(assistant_api):
    client, state = assistant_api
    state.gpu_used_gib = 4.2
    state.replies.extend([_tool("get_resources"), {"content": "Done"}])
    response = client.post("/v2/assistant/chat", headers=_COOKIE, json=_CHAT)
    assert response.status_code == 200
    result = json.loads(state.provider_requests[1]["messages"][-1]["content"])
    (gpu,) = result["gpus"]["items"]
    assert gpu["name"] == "NVIDIA GeForce RTX 4080 SUPER"
    assert gpu["used_gib"] == 4.2
    assert gpu["free_gib"] == 11.8


def test_evaluation_uses_a_visible_cluster_without_creating_model(
    assistant_api, monkeypatch
):
    client, state = assistant_api
    evaluate = AsyncMock(
        return_value=[{"compatible": True, "resource_claim": {"ram": 0, "vram": 123}}]
    )
    monkeypatch.setattr(model_evaluations, "evaluate_models", evaluate)
    monkeypatch.setattr(
        model_evaluations.Cluster,
        "one_by_id",
        AsyncMock(
            return_value=SimpleNamespace(id=1, owner_principal_id=10, deleted_at=None)
        ),
    )
    state.replies.extend(
        [
            _tool("evaluate_deployment", cluster_id=1, repo_id="Qwen/Qwen3-0.6B"),
            {"content": "Done"},
        ]
    )
    response = client.post("/v2/assistant/chat", headers=_COOKIE, json=_CHAT)
    assert response.status_code == 200
    assert response.json()["actions"] == []
    assert [path for method, path, _ in state.api_requests[1:] if method == "POST"] == [
        "/v2/model-evaluations"
    ]
    request = evaluate.await_args.kwargs
    assert request["cluster_id"] == 1
    assert request["model_specs"][0].owner_principal_id == 10


@pytest.mark.parametrize("rounds", [None, 1, 3])
def test_chat_bounds_tool_rounds(assistant_api, rounds):
    client, state = assistant_api
    limit = rounds or 8
    state.replies.extend(
        [_tool("unknown")] * limit
        + [{"content": '<｜｜DSML｜｜ invoke name="get_resources"'}]
    )
    settings = {"max_tool_rounds": rounds} if rounds else {}
    response = client.post(
        "/v2/assistant/chat", headers=_COOKIE, json={**_CHAT, **settings}
    )
    assert response.status_code == 200
    assert [req["tool_choice"] for req in state.provider_requests] == [
        "auto"
    ] * limit + ["none"]
    assert len(state.api_requests) == 1
    assert not response.json()["actions"]
    assert response.json()["notice"] == "tool_budget"
    assert response.json()["message"] == (
        "The tool limit was reached before any query result was verified."
    )


@pytest.mark.parametrize("recover", [True, False])
def test_dsml_is_never_executed_or_shown(assistant_api, recover):
    client, state = assistant_api
    markup = '<｜｜DSML｜｜ calls><｜｜DSML｜｜ invoke name="get_catalog_specs"'
    broken = {"content": markup, "_finish_reason": "length"}
    state.replies = [broken, {"content": "Clean answer."} if recover else broken]
    result = client.post("/v2/assistant/chat", headers=_COOKIE, json=_CHAT)
    assert result.status_code == 200
    assert "DSML" not in result.text
    assert not result.json()["actions"]
    assert len(state.api_requests) == 1
    assert len(state.provider_requests) == 2
    if recover:
        assert result.json()["message"] == "Clean answer."
    else:
        assert result.json()["notice"] == "protocol_error"


def test_truncation_does_not_execute_structured_calls(assistant_api):
    client, state = assistant_api
    state.replies = [{**_tool("get_resources"), "_finish_reason": "length"}]
    result = client.post("/v2/assistant/chat", headers=_COOKIE, json=_CHAT)
    assert result.json()["notice"] == "truncated"
    assert len(state.api_requests) == 1


def test_chat_does_not_display_model_generated_action_receipt(assistant_api):
    client, state = assistant_api
    state.replies = [{"content": "删除模型 m6-fixture (#3) · 请求已受理"}]
    result = client.post("/v2/assistant/chat", headers=_COOKIE, json=_CHAT)
    assert result.status_code == 200
    assert "No new confirmation card was generated" in result.json()["message"]
    assert not result.json()["actions"]
    assert len(state.api_requests) == 1


def test_last_deployment_queries_pending_instance_reason(assistant_api, monkeypatch):
    client, state = assistant_api
    now = datetime.now(timezone.utc)
    model = Model(
        id=4,
        name="waiting-fixture",
        source="huggingface",
        huggingface_repo_id="Qwen/Qwen3.5-4B",
        replicas=1,
        ready_replicas=0,
        created_at=now,
        updated_at=now,
        owner_principal_id=10,
    )
    reason = "No cached model configuration was found."
    instance = ModelInstance(
        id=5,
        name="waiting-instance",
        model_id=4,
        model_name=model.name,
        source=model.source,
        huggingface_repo_id=model.huggingface_repo_id,
        state="pending",
        state_message=reason,
        created_at=now,
        updated_at=now,
    )
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=model))
    monkeypatch.setattr(models, "model_members_stale", AsyncMock(return_value=False))
    listing = AsyncMock(return_value=SimpleNamespace(**_page(instance)))
    monkeypatch.setattr(model_instances, "async_session", assistant.async_session)
    monkeypatch.setattr(ModelInstance, "paginated_by_query", listing)
    state.replies = [{"content": "Waiting for scheduling."}]
    result = client.post(
        "/v2/assistant/chat",
        headers=_COOKIE,
        json={**_CHAT, "context": {"path": "/dashboard", "deployment_id": 4}},
    )
    assert result.status_code == 200, result.text
    prompt = state.provider_requests[0]["messages"][0]["content"]
    assert reason in prompt
    assert listing.await_args.kwargs["fields"]["model_id"] == 4
    assert any(reason in source["summary"] for source in result.json()["sources"])


@pytest.mark.parametrize("native", [True, False])
def test_image_only_and_history_are_forwarded(assistant_api, native):
    client, state = assistant_api
    image = "data:image/png;base64,aGVsbG8="
    if native:
        state.provider.config = ClaudeConfig(
            type="claude", claudeCustomUrl="http://model.invalid"
        )
        state.replies = [
            {"content": [{"type": "text", "text": "Answer"}], "stop_reason": "end_turn"}
        ]
    else:
        state.replies = [{"content": "Answer"}]
    result = client.post(
        "/v2/assistant/chat",
        headers=_COOKIE,
        json={
            "messages": [
                {"role": "user", "content": "", "images": [image]},
                {"role": "assistant", "content": "Earlier answer"},
                {"role": "user", "content": "What changed?", "images": [image]},
            ]
        },
    )
    assert result.status_code == 200, result.text
    expected = (
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": "aGVsbG8="},
        }
        if native
        else {"type": "image_url", "image_url": {"url": image}}
    )
    messages = state.provider_requests[-1]["messages"]
    assert messages[-3]["content"] == [expected]
    assert messages[-1]["content"][-1] == expected


@pytest.mark.parametrize(
    "operation,change",
    [
        ("update", {"description": "new"}),
        ("scale", {"replicas": 2}),
        ("restart", {}),
        ("delete", {}),
        ("rollback", {"revision": 1}),
    ],
)
def test_model_proposals_leave_business_api_read_only(
    assistant_api, monkeypatch, operation, change
):
    client, state = assistant_api
    now = datetime.now(timezone.utc)
    target = Model(
        id=7,
        name="fixed-target",
        cluster_id=1,
        source="local_path",
        local_path="/model",
        replicas=1,
        ready_replicas=1,
        created_at=now,
        updated_at=now,
        owner_principal_id=10,
        description="old",
        backend_version="0.33.0",
    )
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=target))
    monkeypatch.setattr(models, "model_members_stale", AsyncMock(return_value=False))
    state.session.exec.return_value = Mock(
        one_or_none=Mock(return_value=SimpleNamespace(spec={"description": "earlier"})),
        first=Mock(return_value=2),
    )
    state.replies = [
        _tool("propose_model_change", model_id=7, operation=operation, **change),
        {"content": "The change was already made."},
    ]
    result = client.post("/v2/assistant/chat", headers=_COOKIE, json=_CHAT)
    assert result.status_code == 200, result.text
    action = result.json()["actions"][0]
    assert action["type"] == f"{operation}_model"
    assert action["model_id"] == 7
    assert action["model_name"] == "fixed-target"
    assert (
        result.json()["message"]
        == "Review the proposal and confirm it in the card to apply it."
    )
    assert [
        (method, path) for method, path, _ in state.api_requests[1:] if method != "GET"
    ] == ([("POST", "/v2/model-evaluations")] if operation == "scale" else [])


@pytest.mark.asyncio
async def test_client_disconnect_cancels_chat_task(monkeypatch):
    cancelled = asyncio.Event()

    async def work(*args):
        try:
            await asyncio.sleep(30)
        finally:
            cancelled.set()

    monkeypatch.setattr(assistant.Assistant, "chat", work)
    monkeypatch.setattr(
        assistant_routes, "get_assistant_provider", AsyncMock(return_value=Mock())
    )
    monkeypatch.setattr(assistant_routes, "_check_provider_egress", AsyncMock())
    request = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(server_config=SimpleNamespace(assistant_model="demo"))
        ),
        headers={},
        state=SimpleNamespace(),
        is_disconnected=AsyncMock(return_value=True),
    )
    result = await assistant_routes.chat_with_assistant(
        request, Mock(), AssistantChatRequest.model_validate(_CHAT)
    )
    assert result.status_code == 499
    assert cancelled.is_set()


def _events(*events):
    class Chunks(httpx.AsyncByteStream):
        async def __aiter__(self):
            for event in events:
                data = json.dumps(event) if isinstance(event, dict) else event
                frame = f"data: {data}\n\n".encode()
                yield frame[:9]
                yield frame[9:]

    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, stream=Chunks()
    )


def _delta(reason=None, **delta):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}


def _stream_events(client, chat=_CHAT):
    response = client.post("/v2/assistant/chat/stream", headers=_COOKIE, json=chat)
    assert response.status_code == 200, response.text
    return [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


def test_openai_stream_multiple_split_tool_calls_and_private_reasoning(assistant_api):
    client, state = assistant_api
    state.provider.config = DeepseekConfig(
        type="deepseek", deepseekCustomUrl="http://model.invalid/v1"
    )
    state.replies = [
        _events(
            _delta(
                reasoning_content="hidden thought",
                tool_calls=[
                    {
                        "index": 0,
                        "id": "call-0",
                        "function": {"name": "search_", "arguments": '{"search":"'},
                    },
                    {
                        "index": 1,
                        "id": "call-1",
                        "function": {"name": "get_resources", "arguments": "{"},
                    },
                ],
            ),
            _delta(
                tool_calls=[
                    {"index": 1, "function": {"arguments": "}"}},
                    {
                        "index": 0,
                        "function": {"name": "catalog", "arguments": 'Qwen"}'},
                    },
                ]
            ),
            _delta("tool_calls"),
            "[DONE]",
        ),
        _events(
            _delta(content="Answer "), _delta(content="now"), _delta("stop"), "[DONE]"
        ),
    ]
    events = _stream_events(client)
    assert [event["type"] for event in events] == [
        "tool",
        "tool",
        "text",
        "text",
        "done",
    ]
    assert events[-1]["data"]["message"] == "Answer now"
    assert "hidden" not in json.dumps(events)
    assert all(body["stream"] for body in state.provider_requests)
    replay = state.provider_requests[-1]["messages"][-3:]
    assert replay[0]["reasoning_content"] == "hidden thought"
    assert [row["tool_call_id"] for row in replay[1:]] == ["call-0", "call-1"]


def test_claude_stream_split_native_arguments_and_replay(assistant_api):
    client, state = assistant_api
    state.provider.config = ClaudeConfig(
        type="claude", claudeCustomUrl="http://model.invalid"
    )
    state.replies = [
        _events(
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "tool_use",
                    "id": "tool-c",
                    "name": "search_catalog",
                    "input": {},
                },
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": '{"search":'},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": '"Qwen"}'},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
            {"type": "message_stop"},
        ),
        _events(
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "Answer"},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
            {"type": "message_stop"},
        ),
    ]
    events = _stream_events(client)
    assert [event["type"] for event in events] == ["tool", "text", "done"]
    assert events[-1]["data"]["message"] == "Answer"
    assert all(body["stream"] for body in state.provider_requests)
    messages = state.provider_requests[-1]["messages"]
    assert messages[-2]["content"][0]["input"] == {"search": "Qwen"}
    assert messages[-1]["content"][0]["tool_use_id"] == "tool-c"


def test_stream_recovers_split_markup_but_never_emits_it(assistant_api):
    client, state = assistant_api
    state.replies = [
        _events(
            _delta(content="Checking <"),
            _delta(content="｜DS"),
            _delta(content="ML｜tool_calls>internal"),
            _delta("stop"),
        ),
        _events(
            _delta(content="<th"),
            _delta(content="ink>private</think>Answer"),
            _delta("stop"),
        ),
    ]
    events = _stream_events(client)
    assert [event["data"] for event in events if event["type"] == "text"] == [
        "Checking ",
        "Answer",
    ]
    assert events[-1]["data"]["message"] == "Answer"
    assert len(state.provider_requests) == 2


def test_stream_retains_visible_text_and_rejects_incomplete_tool_call(assistant_api):
    client, state = assistant_api
    state.replies = [
        _events(
            _delta(content="Partial answer"),
            _delta(
                tool_calls=[
                    {
                        "index": 0,
                        "id": "id",
                        "function": {"name": "get_resources", "arguments": "{"},
                    }
                ]
            ),
        )
    ]
    events = _stream_events(client)
    assert [event["type"] for event in events] == ["text", "error"]
    assert events[0]["data"] == "Partial answer"
    assert "invalid or incomplete streaming response" in events[1]["data"]
    assert len(state.api_requests) == 1


def test_context_window_with_prior_log_attachment(assistant_api, monkeypatch):
    client, state = assistant_api
    now = datetime.now(timezone.utc)
    instance = ModelInstance(
        id=7,
        name="instance",
        model_id=7,
        model_name="fixture",
        source="local_path",
        local_path="/model",
        created_at=now,
        updated_at=now,
        owner_principal_id=10,
    )
    monkeypatch.setattr(ModelInstance, "one_by_id", AsyncMock(return_value=instance))
    history = [{"role": "user", "content": str(index)} for index in range(12)]
    history[5]["images"] = ["data:image/png;base64,QQ=="]
    history[5]["evidence"] = {
        "instance_id": 7,
        "excerpt": "original log evidence",
        "captured_at": "2026-12-03T00:00:00Z",
    }
    for limit, expected in [(None, 10), (7, 7), (1, 1)]:
        state.replies = [{"content": "Answer"}]
        chat = {"messages": history, **({"context_messages": limit} if limit else {})}
        response = client.post("/v2/assistant/chat", headers=_COOKIE, json=chat)
        assert response.status_code == 200, response.text
        messages = state.provider_requests[-1]["messages"][1:]
        assert len(messages) == expected
        assert ("original log evidence" in json.dumps(messages)) == (limit != 1)
        assert ("image_url" in json.dumps(messages)) == (limit != 1)
    for invalid in (0, 101, 1.5, "6", True):
        assert (
            client.post(
                "/v2/assistant/chat",
                headers=_COOKIE,
                json={
                    "messages": history,
                    "context_messages": invalid,
                },
            ).status_code
            == 422
        )


def test_config_edits_preserve_unrelated_values_and_evaluate_merged_pd(
    assistant_api, monkeypatch
):
    client, state = assistant_api
    now = datetime.now(timezone.utc)
    target = Model(
        id=7,
        name="fixed-target",
        cluster_id=1,
        source="local_path",
        local_path="/model",
        replicas=1,
        ready_replicas=1,
        created_at=now,
        updated_at=now,
        owner_principal_id=10,
        backend_parameters=["--max-model-len=2048", "--dtype float16", "--flag"],
        env={"RETAIN": "private-retain", "REMOVE": "private-remove"},
        roles=[
            RoleSpec(
                name="prefill",
                backend_parameters=["--tensor-parallel-size=2"],
                env={"PREFILL": "private-prefill"},
            ),
            RoleSpec(name="decode", replicas=2, worker_selector={"pool": "decode"}),
        ],
        worker_selector={"type": "gpu"},
    )
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=target))
    monkeypatch.setattr(models, "model_members_stale", AsyncMock(return_value=False))
    state.replies = [
        _tool("get_model_config", model_id=7),
        _tool(
            "propose_model_change",
            model_id=7,
            operation="update",
            config={
                "parameters": {"--max-model-len": ["8192"], "--flag": None},
                "env": {"REMOVE": None, "ADD": "new"},
                "roles": {"decode": {"replicas": 3, "worker_selector": {"zone": "b"}}},
            },
        ),
        {"content": "Done"},
    ]
    result = client.post("/v2/assistant/chat", headers=_COOKIE, json=_CHAT)
    assert result.status_code == 200, result.text
    (action,) = result.json()["actions"]
    patch = action["patch"]
    assert patch["backend_parameters"] == [
        "--max-model-len=8192",
        "--dtype float16",
    ]
    assert patch["env"] == {"RETAIN": "private-retain", "ADD": "new"}
    assert patch["roles"][0]["env"]["PREFILL"] == "private-prefill"
    assert patch["roles"][1]["worker_selector"] == {"pool": "decode", "zone": "b"}
    assert patch["roles"][1]["replicas"] == 3
    assert "private-" not in json.dumps(state.provider_requests)
    assert "private-" not in json.dumps(action["before"])
    assert "private-" not in json.dumps(action["after"])
    evaluated = state.evaluate.await_args.kwargs
    assert evaluated["replacement_model_id"] == 7
    spec = evaluated["model_specs"][0].model_dump(mode="json")
    assert spec["worker_selector"] == {"type": "gpu"}
    assert {key: spec[key] for key in patch} == patch


@pytest.mark.parametrize("status", [200, 400])
def test_deployment_stream_uses_the_authorized_worker_proxy(
    assistant_deployment, monkeypatch, status
):
    client, state = assistant_deployment

    async def stream_to_worker(**kwargs):
        state.deployment_requests.append(json.loads(kwargs["data"]))
        if status == 400:
            yield (
                json.dumps(
                    {"error": {"param": "input_tokens", "message": "private body"}}
                ).encode(),
                {"Content-Type": "application/json"},
                status,
            )
            return
        for delta in [
            _delta(content="Hello "),
            _delta(content="world"),
            _delta("stop"),
        ]:
            yield (
                f"data: {json.dumps(delta)}\n\n".encode(),
                {"content-type": "text/event-stream"},
                200,
            )

    monkeypatch.setattr(openai, "stream_to_worker", stream_to_worker)
    events = _stream_events(client, {**_CHAT, "selection": _DEPLOYMENT})
    assert state.deployment_requests[0]["stream"] is True
    if status == 400:
        assert [event["type"] for event in events] == ["error"]
        assert "context limit" in events[0]["data"]
        assert "private body" not in events[0]["data"]
    else:
        assert [event["type"] for event in events] == ["text", "text", "done"]
        assert events[-1]["data"]["message"] == "Hello world"


@pytest.mark.asyncio
async def test_sse_yields_before_completion_and_closes_upstream_on_disconnect(
    monkeypatch,
):
    started = asyncio.Event()
    cancelled = asyncio.Event()

    class PendingReply(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield f"data: {json.dumps(_delta(content='First'))}\n\n".encode()
            started.set()
            await asyncio.Future()

        async def aclose(self):
            cancelled.set()

    @asynccontextmanager
    async def model_client(*args, **kwargs):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    stream=PendingReply(),
                )
            ),
            base_url="https://provider.invalid",
        ) as upstream:
            yield upstream, "/chat/completions", None

    monkeypatch.setattr(assistant.Assistant, "_model_client", model_client)
    monkeypatch.setattr(
        assistant_routes, "_chat_target", AsyncMock(return_value=(None, "fixture"))
    )
    request = Request({"type": "http", "app": FastAPI(), "headers": []})
    response = await assistant_routes.stream_assistant_chat(
        request, SimpleNamespace(), AssistantChatRequest.model_validate(_CHAT)
    )
    async with asyncio.timeout(2):
        event = await anext(response.body_iterator)
        assert "First" in event
        await started.wait()
        await response.body_iterator.aclose()
    assert cancelled.is_set()


@pytest.mark.parametrize(
    "stored_backend, backend, version_change",
    [
        ("vLLM", "vllm", {}),
        ("vLLM", "sglang", {}),
        ("vLLM", "vllm", {"backend_version": None}),
        ("vllm", "vLLM", {}),
    ],
)
def test_parameter_proposal_preserves_backend_identity_and_paused_state(
    assistant_api, monkeypatch, stored_backend, backend, version_change
):
    client, state = assistant_api
    now = datetime.now(timezone.utc)
    target = Model(
        id=5,
        name="qwen3.5-4b",
        cluster_id=1,
        source="huggingface",
        huggingface_repo_id="Qwen/Qwen3.5-4B",
        replicas=0,
        created_at=now,
        updated_at=now,
        owner_principal_id=10,
        backend=stored_backend,
        backend_version="0.34.0",
        backend_parameters=["--max-model-len=2048", "--gpu-memory-utilization=0.7"],
        roles=[
            RoleSpec(
                name="decode",
                backend="vLLM",
                backend_version="0.34.0",
                backend_parameters=["--max-model-len", "2048"],
            )
        ],
    )
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=target))
    monkeypatch.setattr(models, "model_members_stale", AsyncMock(return_value=False))
    state.replies = [
        _tool(
            "propose_model_change",
            operation="update",
            model_id=5,
            config={
                "backend": backend,
                **version_change,
                "parameters": {
                    "--gpu-memory-utilization": ["0.85"],
                    "--max-model-len": ["2048"],
                    "--max-num-seqs": ["16"],
                },
                "roles": {
                    "decode": {
                        "backend": "vllm",
                        "parameters": {"--max-model-len": ["4096"]},
                    }
                },
            },
        ),
        {"content": "Review the proposal."},
    ]
    response = client.post("/v2/assistant/chat", headers=_COOKIE, json=_CHAT)
    assert response.status_code == 200, response.text
    (action,) = response.json()["actions"]
    patch = action["patch"]
    expected = {
        "backend_parameters": [
            "--max-model-len=2048",
            "--gpu-memory-utilization=0.85",
            "--max-num-seqs=16",
        ],
        "roles": [
            RoleSpec(
                name="decode",
                backend="vLLM",
                backend_version="0.34.0",
                backend_parameters=["--max-model-len=4096"],
            ).model_dump(mode="json")
        ],
    }
    if backend == "sglang":
        expected.update(backend="SGLang", backend_version=None)
    elif version_change:
        expected.update(version_change)
    if stored_backend == "vllm":
        expected["backend"] = "vLLM"
    assert patch == expected
    assert set(action["changed_fields"]) == set(expected)
    assert action["before"]["replicas"] == 0
    assert not action["can_restart"]
    assert [
        (entry["role"], entry["flag"]) for entry in action["parameter_changes"]
    ] == [
        (None, "--gpu-memory-utilization"),
        (None, "--max-num-seqs"),
        ("decode", "--max-model-len"),
    ]
    spec = state.evaluate.await_args.kwargs["model_specs"][0].model_dump(mode="json")
    assert {key: spec[key] for key in patch} == patch
    assert spec["backend"] == expected.get("backend", "vLLM")
    assert spec["backend_version"] == expected.get("backend_version", "0.34.0")
    assert spec["replicas"] == 0


def test_parameter_patch_preserves_argv_and_untouched_rows():
    from gpustack.server.assistant_config import _patch_parameters
    from gpustack.utils.command import flatten_to_argv

    original = [
        ' --path="/some directory/model" ',
        "--mixed old --dtype=float16",
        "--value",
        "-0.5",
        "--retain=A",
        "--retain=B",
        "--enable-cache",
        "--mixed=duplicate",
        "--",
        "--pass-through",
    ]
    edits = {
        "--mixed": ["first", "a \"quoted\" value", '{"key":"value with spaces"}'],
        "--value": ["-1"],
        "--enable-cache": None,
        "--bool": [],
        "--quoted": ["it's a path"],
    }
    result = _patch_parameters(original, edits)
    assert result[0] == original[0]
    assert result[-2:] == ["--", "--pass-through"]
    assert "--retain=A" in result and "--retain=B" in result
    assert "--value=-1" in result and "--dtype=float16" in result
    assert flatten_to_argv(result) == [
        "--path=/some directory/model",
        "--mixed",
        "first",
        'a "quoted" value',
        '{"key":"value with spaces"}',
        "--dtype=float16",
        "--value=-1",
        "--retain=A",
        "--retain=B",
        "--bool",
        "--quoted=it's a path",
        "--",
        "--pass-through",
    ]
    assert _patch_parameters(["--value", "2048"], {"--value": ["2048"]}) == [
        "--value=2048"
    ]
    assert _patch_parameters(["--value=2048"], {"--value": ["2048"]}) == [
        "--value=2048"
    ]


@pytest.mark.parametrize(
    "replicas, start, requested, role, scheduled, after",
    [
        (0, False, None, False, False, None),
        (3, False, None, False, False, None),
        (0, True, None, False, False, 1),
        (0, True, 2, False, False, 2),
        (3, True, None, False, False, None),
        (0, True, None, True, False, 1),
        (0, True, 2, True, False, "individual roles"),
        (0, True, None, False, True, "Scheduled scaling owns replicas"),
    ],
)
def test_parameter_update_replica_intent(
    assistant_api, monkeypatch, replicas, start, requested, role, scheduled, after
):
    from gpustack.schemas.models import ScalingSchedule

    client, state = assistant_api
    now = datetime.now(timezone.utc)
    target = Model(
        id=5,
        name="paused-fixture",
        cluster_id=1,
        source="local_path",
        local_path="/model",
        replicas=replicas,
        created_at=now,
        updated_at=now,
        owner_principal_id=10,
        backend="vLLM",
        backend_version="0.34.0",
        roles=[RoleSpec(name="decode", replicas=3)] if role else None,
        scaling_schedule=(
            ScalingSchedule(
                enabled=True,
                paused=True,
                baseline_replicas=1,
                rules=[
                    {"start_cron": "0 8 * * *", "duration_seconds": 3600, "replicas": 2}
                ],
            )
            if scheduled
            else None
        ),
    )
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=target))
    monkeypatch.setattr(models, "model_members_stale", AsyncMock(return_value=False))
    state.replies = [
        _tool(
            "propose_model_change",
            operation="update",
            model_id=5,
            start=start,
            replicas=requested,
            config={"parameters": {"--max-model-len": ["8192"]}},
        ),
        {"content": "Review the proposal."},
    ]
    response = client.post("/v2/assistant/chat", headers=_COOKIE, json=_CHAT)
    assert response.status_code == 200, response.text
    if isinstance(after, str):
        assert not response.json()["actions"]
        assert after in json.dumps(state.provider_requests[-1]["messages"][-1])
        state.evaluate.assert_not_awaited()
        return
    (action,) = response.json()["actions"]
    assert action.get("resume_replicas") == after
    assert action["after"].get("replicas") == after
    assert action["patch"] == {"backend_parameters": ["--max-model-len=8192"]}
    assert action["can_restart"] == bool(replicas)
    spec = state.evaluate.await_args.kwargs["model_specs"][0]
    assert spec.replicas == (after or replicas)
    if role:
        assert spec.roles[0].replicas == 3
    assert not any(method == "PUT" for method, _, _ in state.api_requests)

    if replicas == 0 and not start:
        state.replies = [
            _tool("propose_model_change", operation="restart", model_id=5),
            {"content": "The deployment is paused."},
        ]
        restart = client.post("/v2/assistant/chat", headers=_COOKIE, json=_CHAT)
        assert restart.status_code == 200
        assert not restart.json()["actions"]
        assert "start=true" in state.provider_requests[-1]["messages"][-1]["content"]


@pytest.mark.parametrize(
    "status, error, expected",
    [
        (400, {"param": "input_tokens"}, "context limit"),
        (400, {"code": "context_length_exceeded"}, "context limit"),
        (400, {"param": "tools"}, "Upstream HTTP 400"),
        (503, {"param": None}, "Upstream HTTP 503"),
    ],
)
def test_assistant_stream_classifies_upstream_errors(
    assistant_api, caplog, status, error, expected
):
    client, state = assistant_api
    state.replies = [
        httpx.Response(
            status,
            json={"error": {"message": "private-upstream-body", **error}},
        )
    ]
    (event,) = _stream_events(client)
    assert event["type"] == "error"
    assert expected in event["data"]
    assert "private-upstream-body" not in json.dumps(event)
    assert "private-upstream-body" not in caplog.text


def test_assistant_stream_preserves_partial_output_on_upstream_error(assistant_api):
    client, state = assistant_api
    state.replies = [
        _events(
            _delta(content="Partial text"),
            {"error": {"code": 503, "message": "private diagnostics"}},
        )
    ]
    events = _stream_events(client)
    assert [event["type"] for event in events] == ["text", "error"]
    assert events[0]["data"] == "Partial text"
    assert "model reported an error" in events[-1]["data"]
    assert "private diagnostics" not in json.dumps(events)


def test_unexpected_assistant_stream_error_logs_safe_stack(
    assistant_api, monkeypatch, caplog
):
    def failing_call():
        raise RuntimeError("private-user-text and secret SQL parameters")

    async def chat(*args, **kwargs):
        try:
            failing_call()
        except RuntimeError as error:
            raise ExceptionGroup("private group text", [error]) from None

    monkeypatch.setattr(assistant.Assistant, "chat", chat)
    client, _ = assistant_api
    (event,) = _stream_events(client)
    assert event["type"] == "error"
    assert "internal" in event["data"].lower()
    assert "RuntimeError" in caplog.text
    assert "failing_call" in caplog.text
    assert "private-user-text" not in caplog.text
    assert "private group text" not in caplog.text


def test_all_providers_share_a_bounded_tool_schema():
    tool_names = list(assistant._TOOLS)
    local = assistant.Assistant._completion_body("qwen3", [], tool_names, None)
    external = assistant.Assistant._completion_body(
        "openai-model", [], tool_names, OpenAIConfig(type="openai")
    )
    assert local["tools"] == external["tools"]
    assert local["max_tokens"] >= 2048
    assert len(json.dumps(local["tools"], separators=(",", ":")).encode()) < 17_000

    def dereference(root, field):
        if "$ref" in field:
            return root["$defs"][field["$ref"].split("/")[-1]]
        return field

    for schema in (
        tool["function"]["parameters"]
        for tool in local["tools"]
        if tool["function"]["name"]
        in (
            "evaluate_deployment",
            "propose_deployment",
            "propose_model_change",
        )
    ):
        config = schema["properties"]["config"]["properties"]
        assert {
            "parameters",
            "env",
            "scaling_schedule",
            "disaggregation",
            "roles",
        } <= config.keys()
        gpu = dereference(schema, config["gpu_selector"])
        assert gpu["properties"]["gpu_ids"]["items"]["type"] == "string"
        mode = config["disaggregation"]["properties"]["mode"]
        assert mode["type"] == "string"
        assert set(mode["enum"]) == {
            "vllm-nixl",
            "vllm-mooncake",
            "sglang-mooncake",
            "sglang-nixl",
            "vllm-ascend-mooncake",
            "custom",
        }
        strategy = config["gather"]["properties"]["strategy"]
        assert strategy["type"] == "string"
        assert set(strategy["enum"]) == {
            "MustGather",
            "PreferGather",
        }
        roles = config["roles"]
        assert roles["propertyNames"]["type"] == "string"
        assert set(roles["propertyNames"]["enum"]) == {"prefill", "decode", "router"}
        role = roles["additionalProperties"]["properties"]
        assert {
            "parameters",
            "env",
            "replicas",
            "backend_version",
            "resources",
        } <= role.keys()
        assert '{"type":"object"}' not in json.dumps(schema, separators=(",", ":"))


def _chat_tools(assistant_api, *calls, explanation="Prepared a proposal.", chat=_CHAT):
    client, state = assistant_api
    state.replies = [*calls, {"content": explanation}]
    response = client.post("/v2/assistant/chat", headers=_COOKIE, json=chat)
    assert response.status_code == 200, response.text
    results = [
        json.loads(message["content"])
        for message in state.provider_requests[-1]["messages"]
        if message["role"] == "tool"
    ]
    return response.json(), results


def test_resources_scope_preserves_eight_cards_and_hardware(assistant_api):
    _, state = assistant_api
    state.gpu_count = 8
    state.managed_clusters = {2}
    _, (fleet, scoped) = _chat_tools(
        assistant_api, _tool("get_resources"), _tool("get_resources", cluster_id=2)
    )
    assert {c["id"]: c["deployable"] for c in fleet["clusters"]["items"]} == {
        1: False,
        2: True,
    }
    assert scoped["clusters"]["items"][0]["deployable"]
    assert ("workers", 2, 100) in state.resource_queries
    assert ("gpus", 2, 200) in state.resource_queries
    assert scoped["workers"]["items"][0]["ram_free_gib"] == 96
    assert scoped["workers"]["items"][0]["labels"] == {"rack": "r1"}
    assert len(scoped["gpus"]["items"]) == 8
    last = scoped["gpus"]["items"][-1]
    assert (
        last["gpu_id"],
        last["vendor"],
        last["compute_capability"],
        last["arch_family"],
    ) == (
        "fixture:cuda:7",
        "NVIDIA",
        "8.9",
        "Ada",
    )


def test_catalog_unnamed_spec_is_selectable_and_env_is_projected(assistant_api):
    _, state = assistant_api
    path = Path(assistant.__file__).parents[1] / "assets/model-catalog.yaml"
    spec = ModelSpec.model_validate(
        yaml.safe_load(path.read_text())["model_sets"][0]["specs"][1]
    )
    assert spec.name is None
    state.catalog_specs = [spec.model_dump(mode="json", exclude_unset=True)]
    state.catalog_specs[0]["env"] = {"OMP_NUM_THREADS": "sensitive-catalog-env"}
    response, (rows, missing, result) = _chat_tools(
        assistant_api,
        _tool("get_catalog_specs", model_set_id=12, cluster_id=1),
        _tool("evaluate_deployment", cluster_id=1, model_set_id=12),
        _tool(
            "propose_deployment",
            cluster_id=1,
            model_set_id=12,
            spec_index=0,
            config={"parameters": {"--max-model-len": ["1024"]}},
        ),
    )
    (row,) = rows["items"]
    assert row["spec_index"] == 0 and row["name"] is None
    assert (
        row["mode"] == "standard"
        and row["backend_parameters"] == spec.backend_parameters
    )
    assert row["env_keys"] == ["OMP_NUM_THREADS"] and "env" not in row
    assert "spec_index" in missing["error"] and "standard" in missing["error"]
    assert result["requires_confirmation"]
    payload = response["actions"][0]["payload"]
    assert payload["huggingface_repo_id"] == spec.huggingface_repo_id
    assert payload["backend_parameters"] == [
        "--reasoning-parser=deepseek_r1",
        "--max-model-len=1024",
    ]
    assert "sensitive-catalog-env" not in json.dumps(state.provider_requests)


def test_authoritative_deployment_reads_and_parallel_limit(assistant_api, monkeypatch):
    _, state = assistant_api
    backend = InferenceBackend(
        backend_name="router-custom",
        backend_source="custom",
        default_version="v1",
        default_env={"ROUTER_SECRET": "private-backend-env"},
        version_configs=VersionConfigDict.model_validate(
            {
                "v1": {"image_name": "router:1", "run_command": "private-script"},
            }
        ),
    )
    monkeypatch.setattr(
        inference_backend.Worker, "all_by_fields", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        inference_backend.RunnerOverrideEntry, "all", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        inference_backend,
        "_fetch_visible_backend_rows",
        AsyncMock(return_value=[backend]),
    )
    monkeypatch.setattr(pd_modes, "cluster_vendors", AsyncMock(return_value={"nvidia"}))
    state.cache_services = [
        {
            "id": 8,
            "name": "cache",
            "cluster_id": 1,
            "provider_name": "LMCache",
            "state": "ready",
            "config": {"password": "private-cache-password"},
        },
    ]
    calls = [
        _tool("resolve_pd_modes", cluster_id=1, backend="vLLM", vendor="nvidia"),
        _tool("get_inference_backends", cluster_id=1, backend_name="router-custom"),
        _tool("get_cluster_topology", cluster_id=1),
        _tool("get_cache_services", cluster_id=1),
        _tool("get_model_files", search="gguf", worker_id=3),
        _tool("get_deployment_guide", topic="pd_disaggregation"),
        _tool("get_resources"),
    ]
    parallel = []
    for i, call in enumerate(calls):
        invocation = call["tool_calls"][0]
        invocation["id"] = f"read-{i}"
        parallel.append(invocation)
    _, (pd, backends, topology, caches, files, guide, capped) = _chat_tools(
        assistant_api, {"tool_calls": parallel}
    )
    nixl = next(mode for mode in pd["modes"] if mode["name"] == "vllm-nixl")
    assert nixl["has_managed_router"] and nixl["router_protocol"] == "two_hop"
    assert nixl["membership_update"] and nixl["tunable_args"]
    assert "--prefill" in nixl["platform_owned_flags"]
    assert not next(mode for mode in pd["modes"] if mode["name"] == "custom")[
        "has_managed_router"
    ]
    assert backends["items"][0]["versions"] == ["v1"]
    assert [layer["id"] for layer in topology["layers"]] == ["rack"]
    assert topology["domains"][0]["gpus"] == 8 and "node" in topology["hint"]
    assert caches["items"][0]["ready_instances"] == 1
    assert files["items"][0]["local_path"] == "/models/fixture.gguf"
    assert "roles.router" in guide["guide"]
    assert "Too many tool calls" in capped["error"]
    request_text = json.dumps(state.provider_requests)
    for private in (
        "private-backend-env",
        "private-script",
        "private-cache-password",
        "/internal/other/path",
    ):
        assert private not in request_text
    for _, path, headers in state.api_requests[1:]:
        assert headers["cookie"] == _COOKIE["Cookie"], path
        assert headers["x-organization-id"] == "10", path


@pytest.mark.parametrize(
    "settings,expected",
    [
        (
            {
                "source": "model_scope",
                "repo_id": "Qwen/Some-Model",
                "filename": "Q4_K.gguf",
            },
            {
                "model_scope_model_id": "Qwen/Some-Model",
                "model_scope_file_path": "Q4_K.gguf",
            },
        ),
        (
            {"source": "local_path", "local_path": "/models/Model 3.gguf"},
            {"local_path": "/models/Model 3.gguf"},
        ),
        (
            {"repo_id": "Qwen/Some-Model", "filename": "Q4_K.gguf"},
            {
                "huggingface_repo_id": "Qwen/Some-Model",
                "huggingface_filename": "Q4_K.gguf",
            },
        ),
    ],
)
def test_deployment_source_name_and_replicas(assistant_api, settings, expected):
    result, _ = _chat_tools(
        assistant_api,
        _tool(
            "propose_deployment",
            cluster_id=1,
            name="custom-name",
            replicas=2,
            backend="vllm",
            **settings,
        ),
    )
    payload = result["actions"][0]["payload"]
    assert (
        payload["name"] == "custom-name"
        and payload["replicas"] == 2
        and payload["backend"] == "vLLM"
    )
    assert {key: payload[key] for key in expected} == expected


@pytest.mark.parametrize(
    "router",
    [
        {},
        {
            "backend": "gateway-custom",
            "backend_version": "r1",
            "parameters": {"--log-level": ["info"]},
            "resources": {"cpu": 3, "memory": 4294967296},
        },
    ],
)
def test_managed_pd_requires_explicit_router_and_preserves_its_settings(
    assistant_api, router
):
    config = {
        "disaggregation": {"mode": "vllm-nixl"},
        "roles": {"prefill": {"replicas": 2}, "decode": {"replicas": 1}},
    }
    args = {"cluster_id": 1, "repo_id": "Qwen/Qwen3-0.6B"}
    response, (evaluation, refused, accepted) = _chat_tools(
        assistant_api,
        _tool("evaluate_deployment", **args, config=config),
        _tool("propose_deployment", **args, config=config),
        _tool(
            "propose_deployment",
            **args,
            config={
                **config,
                "roles": {**config["roles"], "router": {"replicas": 1, **router}},
            },
        ),
    )
    assert (
        evaluation["compatible"]
        and "config.roles.router" in evaluation["preflight_warnings"][0]
    )
    assert (
        refused["compatible"]
        and "config.roles.router" in refused["preflight_errors"][0]
    )
    assert accepted["requires_confirmation"]
    (action,) = response["actions"]
    role = next(role for role in action["payload"]["roles"] if role["name"] == "router")
    assert role.get("backend") == router.get("backend")
    if router:
        assert role["backend_version"] == "r1"
        assert role["backend_parameters"] == ["--log-level=info"]
        assert role["resources"] == router["resources"]


def test_custom_pd_warns_and_catalog_parameters_do_not_override_pairing(assistant_api):
    _, state = assistant_api
    state.evaluate.return_value = [
        {
            "compatible": True,
            "default_spec": {
                "source": "huggingface",
                "huggingface_repo_id": "Qwen/Qwen3-0.6B",
                "backend_parameters": ["--tensor-parallel-size=8"],
                "categories": ["llm"],
            },
        },
    ]
    response, (result,) = _chat_tools(
        assistant_api,
        _tool(
            "propose_deployment",
            cluster_id=1,
            repo_id="Qwen/Qwen3-0.6B",
            config={
                "disaggregation": {"mode": "custom"},
                "roles": {
                    "prefill": {"parameters": {"--tensor-parallel-size": ["2"]}},
                    "decode": {},
                },
            },
        ),
    )
    assert "will not register" in result["preflight_warnings"][0]
    payload = response["actions"][0]["payload"]
    assert payload["backend_parameters"] == []
    assert state.evaluate.await_args.kwargs["model_specs"][0].backend_parameters == []
    assert payload["categories"] == ["llm"]
    prefill, decode = payload["roles"]
    assert prefill["backend_parameters"] == ["--tensor-parallel-size=2"]
    assert not decode.get("backend_parameters")


def test_default_catalog_flags_merge_and_final_payload_is_evaluated(assistant_api):
    _, state = assistant_api

    async def evaluate(*, model_specs, **kwargs):
        return [
            {
                "compatible": True,
                "default_spec": {
                    "source": spec.source,
                    "huggingface_repo_id": spec.huggingface_repo_id,
                    "backend_parameters": spec.backend_parameters
                    or [
                        "--tool-call-parser=hermes",
                        "--max-model-len=8192",
                        "--enable-prefix-caching",
                    ],
                },
            }
            for spec in model_specs
        ]

    state.evaluate.side_effect = evaluate
    response, _ = _chat_tools(
        assistant_api,
        _tool(
            "propose_deployment",
            cluster_id=1,
            repo_id="Qwen/Qwen3-0.6B",
            config={
                "parameters": {
                    "--max-model-len": ["1024"],
                    "--enable-prefix-caching": None,
                },
            },
        ),
    )
    (action,) = response["actions"]
    flags = ["--tool-call-parser=hermes", "--max-model-len=1024"]
    assert action["payload"]["backend_parameters"] == flags
    assert state.evaluate.call_count == 2
    assert (
        state.evaluate.await_args.kwargs["model_specs"][0].backend_parameters == flags
    )


def test_pd_failure_keeps_role_demand_evidence_and_redacts_evaluator_errors(
    assistant_api,
):
    _, state = assistant_api
    demand = {
        "role": "decode",
        "replicas": 2,
        "placeable": 1,
        "vram": 20 * 1024**3,
        "ram": 0,
    }
    state.evaluate.return_value = [
        {
            "compatible": False,
            "error": True,
            "error_message": "Pairing failed for private-env-value",
            "role_resource_demands_by_cluster_id": {"1": [demand]},
        }
    ]
    response, (result,) = _chat_tools(
        assistant_api,
        _tool(
            "propose_deployment",
            cluster_id=1,
            repo_id="Qwen/Qwen3-0.6B",
            config={
                "disaggregation": {"mode": "vllm-nixl"},
                "roles": {
                    "prefill": {},
                    "decode": {"replicas": 2, "env": {"HF_TOKEN": "private-env-value"}},
                    "router": {},
                },
            },
        ),
    )
    assert result["error"] == "Pairing failed for ••••••"
    assert {
        key: result["role_resource_demands_by_cluster_id"]["1"][0][key]
        for key in demand
    } == demand
    assert "private-env-value" not in json.dumps(result)
    assert not response["actions"]


def test_validation_and_http_errors_return_actionable_fields_without_input(
    assistant_api,
):
    _, state = assistant_api
    _, (invalid, bad_replicas) = _chat_tools(
        assistant_api,
        _tool(
            "propose_deployment",
            cluster_id="private-input",
            config={
                "roles": {"router": {"replicas": "private-replicas"}},
            },
        ),
        _tool(
            "propose_deployment",
            cluster_id=1,
            repo_id="Qwen/Qwen3-0.6B",
            replicas=2,
            config={
                "roles": {"prefill": {}, "decode": {}, "router": {}},
            },
        ),
    )
    assert invalid["error"] == "Invalid arguments or configuration."
    assert {"cluster_id", "config.roles.router.replicas"} <= {
        d["field"] for d in invalid["details"]
    }
    assert "private-" not in json.dumps(invalid)
    assert "roles.prefill.replicas" in bad_replicas["error"]
    _, (http_error,) = _chat_tools(
        assistant_api,
        _tool("propose_deployment", cluster_id=99, repo_id="Qwen/Qwen3-0.6B"),
    )
    assert (
        http_error["error"]
        == "GPUStack API returned HTTP 400: Select another cluster; api_key=••••••"
    )


def test_authoritative_cluster_reads_reject_other_org(assistant_api, monkeypatch):
    monkeypatch.setattr(
        Cluster,
        "one_by_id",
        AsyncMock(
            return_value=SimpleNamespace(
                id=44,
                owner_principal_id=200,
                deleted_at=None,
            )
        ),
    )
    worker_reads = AsyncMock()
    monkeypatch.setattr(inference_backend.Worker, "all_by_fields", worker_reads)
    _, (backend, pd) = _chat_tools(
        assistant_api,
        _tool("get_inference_backends", cluster_id=44),
        _tool("resolve_pd_modes", cluster_id=44, backend="vLLM"),
    )
    assert "HTTP 404" in backend["error"]
    assert "HTTP 404" in pd["error"]
    worker_reads.assert_not_awaited()


def test_name_conflicts_can_be_repaired_without_touching_existing_models(assistant_api):
    _, state = assistant_api
    state.conflicting_models = {"taken", "free-enough"}
    state.conflicting_routes = {"taken", "free-prefix"}
    response, (conflict, success) = _chat_tools(
        assistant_api,
        _tool(
            "propose_deployment", cluster_id=1, repo_id="Qwen/Qwen3-0.6B", name="taken"
        ),
        _tool(
            "propose_deployment", cluster_id=1, repo_id="Qwen/Qwen3-0.6B", name="free"
        ),
    )
    assert len(conflict["preflight_errors"]) == 2
    assert all("already exists" in error for error in conflict["preflight_errors"])
    assert success["requires_confirmation"]
    (action,) = response["actions"]
    assert action["payload"]["name"] == "free"


def test_read_only_cluster_blocks_creation_even_if_compatible(assistant_api):
    _, state = assistant_api
    state.managed_clusters = {2}
    response, (result,) = _chat_tools(
        assistant_api,
        _tool("propose_deployment", cluster_id=1, repo_id="Qwen/Qwen3-0.6B"),
    )
    assert result["compatible"]
    assert "read-only" in result["preflight_errors"][0]
    assert not response["actions"]


@pytest.mark.parametrize(
    "reply",
    ["FP8 may require a different kernel on this GPU.", "", "Action completed."],
)
def test_fp8_and_replica_warnings_keep_confirmation_and_explanation(
    assistant_api, reply
):
    _, state = assistant_api
    state.compute_capability = "8.0"
    state.gpu_name = "A100"
    state.evaluate.return_value = [
        {"compatible": True, "resource_claim": {"ram": 0, "vram": 6 * 1024**3}}
    ]
    response, (result,) = _chat_tools(
        assistant_api,
        _tool(
            "propose_deployment",
            cluster_id=1,
            repo_id="Qwen/Qwen3-0.6B-FP8",
            replicas=2,
        ),
        explanation=reply,
        chat={**_CHAT, "max_tool_rounds": 1},
    )
    assert len(response["actions"]) == 1
    assert not result["preflight_errors"]
    assert any("SM 8.9" in warning for warning in result["preflight_warnings"])
    assert any(
        "one standalone replica" in warning for warning in result["preflight_warnings"]
    )
    assert result["resource_claim_gib"]["vram"] == 6
    assert response["message"] == (
        reply
        if reply.startswith("FP8")
        else "Review the proposal and confirm it in the card to apply it."
    )
    if reply.startswith("FP8"):
        assert reply in response["actions"][0]["description"]


@pytest.mark.parametrize(
    "cache_cluster,expected", [(2, "target cluster"), (1, "does not support")]
)
def test_shared_cache_incompatible_or_outside_cluster_blocks_proposal(
    assistant_api, cache_cluster, expected
):
    _, state = assistant_api
    state.cache_services = [
        {
            "id": 8,
            "cluster_id": cache_cluster,
            "provider_name": "unrecognized-cache",
            "owner_principal_id": 10,
        }
    ]
    response, (result,) = _chat_tools(
        assistant_api,
        _tool(
            "propose_deployment",
            cluster_id=1,
            repo_id="Qwen/Qwen3-0.6B",
            config={
                "disaggregation": {"mode": "vllm-nixl"},
                "roles": {
                    "prefill": {
                        "extended_kv_cache": {
                            "enabled": True,
                            "mode": "shared",
                            "cache_service_id": 8,
                        }
                    },
                    "decode": {},
                    "router": {},
                },
            },
        ),
    )
    assert result["compatible"]
    assert expected in result["preflight_errors"][0]
    assert not response["actions"]


def test_streamed_proposal_does_not_emit_unverified_receipt(assistant_api):
    client, state = assistant_api
    state.replies = [
        _events(
            _delta(
                tool_calls=[
                    {
                        "index": 0,
                        "id": "deployment",
                        "function": {
                            "name": "propose_deployment",
                            "arguments": '{"cluster_id":1,"repo_id":"Qwen/Qwen3-0.6B"}',
                        },
                    }
                ]
            ),
            _delta("tool_calls"),
            "[DONE]",
        ),
        _events(
            _delta(content="Action "),
            _delta(content="completed."),
            _delta("stop"),
            "[DONE]",
        ),
    ]
    events = _stream_events(client)
    assert [event["type"] for event in events] == ["tool", "done"]
    result = events[-1]["data"]
    assert result["actions"]
    assert (
        result["message"]
        == "Review the proposal and confirm it in the card to apply it."
    )
