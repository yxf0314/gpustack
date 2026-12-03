import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
import httpx
import pytest

from gpustack.api import tenant
from gpustack.api.auth import get_current_user
from gpustack.api.exceptions import UnauthorizedException, register_handlers
from gpustack.routes import model_evaluations, model_instances, models
from gpustack.routes.routes import management_router
from gpustack.schemas.api_keys import PermissionScope
from gpustack.schemas.model_provider import ModelProvider, OpenAIConfig
from gpustack.schemas.models import Model
from gpustack.schemas.principals import OrgRole, Principal, PrincipalType
from gpustack.server import assistant
from gpustack.server.db import get_session

_CHAT = {"messages": [{"role": "user", "content": "Check my deployment."}]}
_COOKIE = {"Cookie": "my-session=caller-cookie", "X-Organization-Id": "10"}
_BEARER = {"Authorization": "Bearer caller-key", "X-Organization-Id": "20"}


def _tool(name, **arguments):
    return {
        "tool_calls": [
            {
                "id": "tool-1",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ]
    }


def _page(*items):
    return {
        "items": list(items),
        "pagination": {"total": len(items), "perPage": 5, "page": 1, "totalPage": 1},
    }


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
    )
    state = SimpleNamespace(
        app=app,
        role=OrgRole.OWNER,
        scope=PermissionScope.MANAGEMENT,
        provider_requests=[],
        api_requests=[],
        replies=[],
        worker_state="ready",
        gpu_used_gib=9,
    )
    session = AsyncMock()
    user = SimpleNamespace(kind=PrincipalType.USER, id=5, is_admin=False)

    @asynccontextmanager
    async def open_session(*args):
        yield session

    async def authenticate(request: Request):
        if request.headers.get("authorization") == _BEARER["Authorization"]:
            request.state.api_key = SimpleNamespace(
                scope=[state.scope], owner_principal_id=10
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

    # Fixtures for deployment-capacity evidence. Model reads use the production routers.
    @app.get("/v2/clusters")
    async def clusters():
        return _page({"id": 1, "name": "demo-cluster"})

    @app.get("/v2/clusters/1")
    async def cluster():
        return {"name": "demo-cluster"}

    @app.get("/v2/workers")
    async def workers(cluster_id: int = 1):
        assert cluster_id == 1
        return _page({"id": 3, "state": state.worker_state})

    @app.get("/v2/gpu-devices")
    async def gpus(cluster_id: int = 1):
        assert cluster_id == 1
        gib = 1024**3
        return _page(
            {
                "id": "fixture:cuda:0",
                "name": "NVIDIA GeForce RTX 4080 SUPER",
                "type": "cuda",
                "worker_id": 3,
                "memory": {
                    "total": 16 * gib,
                    "used": int(state.gpu_used_gib * gib),
                    "allocated": 2 * gib,
                },
            }
        )

    app.include_router(management_router)

    def complete(request):
        body = json.loads(request.content)
        state.provider_requests.append(body)
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer provider-token"
        assert (
            "cookie" not in request.headers
            and "x-organization-id" not in request.headers
        )
        return httpx.Response(
            200, json={"choices": [{"message": state.replies.pop(0)}]}
        )

    real_client = httpx.AsyncClient

    def make_client(**kwargs):
        if kwargs["base_url"] == "http://model.invalid":
            kwargs["transport"] = httpx.MockTransport(complete)
        return real_client(**kwargs)

    monkeypatch.setattr(assistant.httpx, "AsyncClient", make_client)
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


@pytest.mark.parametrize("worker_state", ["ready", "not_ready"])
def test_proposal_uses_current_gpu_capacity_without_creating_model(
    assistant_api, worker_state
):
    client, state = assistant_api
    state.worker_state = worker_state
    state.replies.extend(
        [
            _tool("propose_deployment", cluster_id=1, repo_id="qwen/qwen3-0.6b"),
            {"content": "Done"},
        ]
    )
    chat = {"messages": [{"role": "user", "content": "Deploy Qwen/Qwen3-0.6B"}]}
    response = client.post("/v2/assistant/chat", headers=_COOKIE, json=chat)
    assert response.status_code == 200
    assert all(method == "GET" for method, _, _ in state.api_requests[1:])
    if worker_state == "not_ready":
        assert not response.json()["actions"]
        assert (
            "No ready CUDA worker"
            in state.provider_requests[1]["messages"][-1]["content"]
        )
        return
    (action,) = response.json()["actions"]
    assert action["type"] == "deploy_model"
    assert action["payload"] == {
        "name": "qwen3-0.6b",
        "source": "huggingface",
        "huggingface_repo_id": "Qwen/Qwen3-0.6B",
        "cluster_id": 1,
        "backend": "vLLM",
        "distributed_inference_across_workers": False,
        "backend_parameters": ["--max-model-len=2048", "--gpu-memory-utilization=0.37"],
        "gpu_selector": {"gpu_ids": ["fixture:cuda:0"]},
        "enable_model_route": True,
    }


def test_proposal_preserves_requested_backend_version(assistant_api):
    client, state = assistant_api
    state.replies.extend(
        [
            _tool(
                "propose_deployment",
                cluster_id=1,
                repo_id="Qwen/Qwen3-0.6B",
                backend_version="0.33.0",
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
        AsyncMock(return_value=SimpleNamespace(id=1, owner_principal_id=10)),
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


def test_chat_bounds_tool_rounds(assistant_api):
    client, state = assistant_api
    state.replies.extend([_tool("unknown")] * 4)
    response = client.post("/v2/assistant/chat", headers=_COOKIE, json=_CHAT)
    assert response.status_code == 200
    assert [req["tool_choice"] for req in state.provider_requests] == ["auto"] * 3 + [
        "none"
    ]
    assert len(state.api_requests) == 1
    assert not response.json()["actions"]
