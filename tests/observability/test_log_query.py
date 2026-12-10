import argparse
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import SecretStr, ValidationError

from gpustack.cmd.start import set_server_options, setup_start_cmd
from gpustack.config.config import Config
from gpustack.observability.log_query import (
    SystemLogQuery,
    build_logql,
    query_system_logs,
)


def test_logql_treats_punctuation_as_literal():
    value = 'x" |~ ".*\\[]\ny☃'
    filters = SystemLogQuery(
        request_id=value,
        keyword=value,
        trace_id="aB01",
        worker_id=4,
        model_id=9,
        model_instance_id=12,
        severity="WARNING",
    )
    escaped = r'"x\" |~ \".*\\[]\ny☃"'
    assert build_logql(filters) == (
        '{service_name=~"higress|gpustack[.](server|worker|engine)"}'
        f" |= {escaped}"
        ' | severity_text=~"(?i)WARNING|WARN|ERROR|CRITICAL|FATAL"'
        f" | request_id={escaped}"
        ' | trace_id="ab01" | worker_id="4" | model_id="9" | model_instance_id="12"'
    )


def test_logql_selects_exact_service_and_severity():
    assert build_logql(SystemLogQuery(service="gpustack.worker", severity="ERROR")) == (
        '{service_name="gpustack.worker"} | severity_text=~"(?i)ERROR|CRITICAL|FATAL"'
    )


@pytest.mark.parametrize(
    "params",
    [
        {"query": '{service_name=~".+"}'},
        {"service": 'x"} |= "x'},
        {"severity": "DEBUG"},
        {"keyword": "x" * 121},
        {"request_id": "x" * 129},
        {"trace_id": "xyz"},
        {"trace_id": "a" * 33},
        {"worker_id": 0},
        {"model_id": -1},
        {"model_instance_id": 0},
        {"start": float("nan")},
    ],
)
def test_query_rejects_invalid_filters(params):
    with pytest.raises(ValidationError):
        SystemLogQuery(**params)


@pytest.mark.parametrize(
    "params",
    [
        {"window": "25h"},
        {"window": "4m"},
        {"window": "abc"},
        {"start": 1},
        {"start": 2, "end": 1},
        {"start": 1, "end": 86402},
    ],
)
def test_query_rejects_invalid_time_ranges(params):
    with pytest.raises(ValueError):
        SystemLogQuery(**params).time_range()


def test_query_accepts_exact_24_hour_span_and_subsecond_range(monkeypatch):
    monkeypatch.setattr(
        "gpustack.observability.log_query.time.time_ns", lambda: 86401_000_000_000
    )
    assert SystemLogQuery(window="24h").time_range() == (
        1_000_000_000,
        86401_000_000_000,
    )
    assert SystemLogQuery(start=1.25, end=1.75).time_range() == (
        1_250_000_000,
        1_750_000_000,
    )
    assert SystemLogQuery(start=1700000000.001, end=1700086400.001).time_range() == (
        1700000000_001_000_000,
        1700086400_001_000_000,
    )


@pytest.mark.parametrize(
    "params",
    [
        {"log_query_url": "ftp://loki"},
        {"log_query_url": "http:///loki"},
        {"log_query_url": "http://name:obscure-secret@loki"},
        {"log_query_url": "http://loki?tenant=x"},
        {"log_query_url": "http://loki#"},
        {"log_query_url": "http://loki", "log_query_authorization": "obscure-secret"},
        {"log_query_url": "http://loki", "log_query_ca_file": "ca.pem"},
        {"log_query_authorization": "obscure-secret"},
        {
            "log_query_url": "https://loki",
            "log_query_authorization": "obscure-secret\n",
        },
    ],
)
def test_config_rejects_invalid_queries_without_echoing_credentials(params):
    with pytest.raises(ValidationError) as exc_info:
        Config(**params)
    assert "obscure-secret" not in str(exc_info.value)


def test_config_reads_env_and_cli_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("GPUSTACK_LOG_QUERY_URL", "https://loki/env/")
    monkeypatch.setenv("GPUSTACK_LOG_QUERY_AUTHORIZATION", "Bearer query-credential")
    monkeypatch.setenv("GPUSTACK_LOG_QUERY_CA_FILE", "/env/ca.pem")
    parser = argparse.ArgumentParser()
    setup_start_cmd(parser.add_subparsers())
    options = {}
    args = parser.parse_args(["start", "--log-query-url", "https://loki/cli/"])
    set_server_options(args, options)
    cfg = Config(data_dir=str(tmp_path), **options)
    assert cfg.get_log_query_url() == "https://loki/cli"
    assert cfg.log_query_ca_file == "/env/ca.pem"
    assert cfg.log_query_authorization == SecretStr("Bearer query-credential")
    assert "query-credential" not in repr(cfg)
    assert Config(data_dir=str(tmp_path)).get_log_query_url() == "https://loki/env"


@pytest.fixture
def client(monkeypatch):
    constructor = MagicMock()
    monkeypatch.setattr(
        "gpustack.observability.log_query.aiohttp.ClientSession", constructor
    )
    session = constructor.return_value.__aenter__.return_value
    session.get = MagicMock()
    response = session.get.return_value.__aenter__.return_value
    response.status = 200
    response.content.iter_chunked = MagicMock()
    return SimpleNamespace(constructor=constructor, get=session.get, response=response)


async def _chunks(*chunks):
    for chunk in chunks:
        yield chunk


def _response(*streams):
    return json.dumps(
        {"status": "success", "data": {"resultType": "streams", "result": streams}}
    ).encode()


@pytest.mark.asyncio
async def test_query_parses_metadata_and_enforces_http_bounds(
    client, config, monkeypatch
):
    client.response.content.iter_chunked.return_value = _chunks(
        _response(
            {
                "stream": {"service_name": "gpustack.server", "severity_text": "INFO"},
                "values": [["1000000000", "older"]],
            },
            {
                "stream": {
                    "service_name": "gpustack.worker",
                    "logger": "gpustack.worker.worker",
                    "authorization": "must-not-appear",
                },
                "values": [
                    ["2000000001", "latest", {"severity_text": "ERROR", "worker_id": 7}]
                ],
            },
        )
    )
    tls = object()
    ssl_context = MagicMock(return_value=tls)
    monkeypatch.setattr(
        "gpustack.observability.log_query.ssl.create_default_context", ssl_context
    )
    cfg = config.model_copy(
        update={
            "log_query_url": "https://loki/base",
            "log_query_authorization": SecretStr("Bearer query-secret"),
            "log_query_ca_file": "/query-ca.pem",
        }
    )
    result = await query_system_logs(cfg, SystemLogQuery(limit=1000))
    assert result.available and not result.truncated
    assert result.window == "15m"
    assert [entry.message for entry in result.entries] == ["latest", "older"]
    assert result.entries[0].timestamp_ns == 2000000001
    assert result.entries[0].timestamp.isoformat() == "1970-01-01T00:00:02+00:00"
    assert result.entries[0].severity == "ERROR"
    assert result.entries[0].attributes == {
        "logger": "gpustack.worker.worker",
        "worker_id": "7",
    }
    assert client.constructor.call_args.kwargs["timeout"].total == 5
    assert client.get.call_args.args == ("https://loki/base/loki/api/v1/query_range",)
    options = client.get.call_args.kwargs
    assert options["params"]["limit"] == 100
    assert options["params"]["direction"] == "backward"
    assert options["allow_redirects"] is False
    assert options["ssl"] is tls
    assert options["headers"]["Authorization"] == "Bearer query-secret"
    ssl_context.assert_called_once_with(cafile="/query-ca.pem")


@pytest.mark.asyncio
async def test_query_redacts_credentials_in_log_entries(client, config):
    client.response.content.iter_chunked.return_value = _chunks(
        _response(
            {
                "stream": {"service_name": "gpustack.server", "request_id": "req-42"},
                "values": [
                    [
                        "1000000000",
                        'Login failed password="private value" Authorization: Bearer private-key',
                        {"logger": "client token=private-token"},
                    ]
                ],
            }
        )
    )
    cfg = config.model_copy(update={"log_query_url": "http://loki"})
    result = await query_system_logs(cfg, SystemLogQuery())
    (entry,) = result.entries
    assert "private" not in result.model_dump_json()
    assert entry.message == "Login failed [redacted] [redacted]"
    assert entry.attributes == {"request_id": "req-42", "logger": "client [redacted]"}


@pytest.mark.asyncio
async def test_query_clamps_limit_and_indicates_limit_reached(client, config):
    client.response.content.iter_chunked.return_value = _chunks(
        _response(
            {
                "stream": {"service_name": "gpustack.server"},
                "values": [["1000000000", "hit"]],
            }
        )
    )
    cfg = config.model_copy(update={"log_query_url": "http://loki"})
    result = await query_system_logs(cfg, SystemLogQuery(start=1, end=2, limit=0))
    assert result.available and result.truncated
    assert result.window is None
    assert len(result.entries) == 1
    assert client.get.call_args.kwargs["params"]["limit"] == 1


@pytest.mark.parametrize("mode", ["timeout", "oversize", "redirect", "invalid"])
@pytest.mark.asyncio
async def test_query_failures_return_generic_unavailable(client, config, mode):
    cfg = config.model_copy(update={"log_query_url": "http://loki"})
    if mode == "timeout":
        client.get.return_value.__aenter__ = AsyncMock(
            side_effect=TimeoutError("do not echo Loki errors")
        )
    elif mode == "oversize":
        client.response.content.iter_chunked.return_value = _chunks(
            b"x" * (2 * 1024 * 1024), b"y"
        )
    elif mode == "redirect":
        client.response.status = 302
    else:
        client.response.content.iter_chunked.return_value = _chunks(b"not Loki data")

    result = await query_system_logs(cfg, SystemLogQuery())
    assert not result.available
    assert result.reason == "log_query_unavailable"
    assert result.entries == []
