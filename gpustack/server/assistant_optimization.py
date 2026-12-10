"""Compact read-only monitoring and benchmark results for the assistant."""

from decimal import Decimal
from math import isfinite
from statistics import mean
from typing import (
    Any,
    Awaitable,
    Callable,
    Iterable,
    Optional,
    Protocol,
    Sequence,
    TypeGuard,
)
from urllib.parse import quote

import httpx

from gpustack.monitoring.prometheus import parse_window
from gpustack.schemas.benchmark import BenchmarkMetricsLite


class ReadJSON(Protocol):
    def __call__(
        self, path: str, *, params: Optional[dict] = None
    ) -> Awaitable[dict]: ...


MaskParams = Callable[[list[str], tuple[str, ...]], list[str]]
SecretsFn = Callable[[Any], tuple[str, ...]]

_BENCHMARK_FIELDS = (
    'id name model_id model_name cluster_id profile dataset_name request_rate '
    'total_requests state state_message created_at'
).split()
_WORKLOAD_FIELDS = (
    'target_mode load_type request_rate total_requests max_seconds auto_tune '
    'lower_bound upper_bound max_points max_total_seconds dataset_name '
    'dataset_input_tokens dataset_output_tokens dataset_seed dataset_seed_increment '
    'dataset_input_stdev dataset_input_min dataset_input_max dataset_output_stdev '
    'dataset_output_min dataset_output_max turns warmup cooldown max_errors '
    'max_error_rate stop_on_saturation slo_met_rate recommended_rate peak_rate'
).split()
_CONFIG_FIELDS = ('backend', 'backend_version', 'backend_parameters')


def _is_number(value: Any) -> TypeGuard[int | float]:
    return type(value) in (int, float) and isfinite(value)


def summarize_series_points(
    points: Optional[Iterable[Sequence[Optional[float]]]],
) -> dict[str, Optional[float] | int]:
    """Summarize API timestamp/value pairs using linear interpolation for p95."""
    samples = [
        (timestamp, value)
        for timestamp, value in points or ()
        if _is_number(timestamp) and _is_number(value)
    ]
    if not samples:
        return dict(latest=None, avg=None, p95=None, max=None, min=None, samples=0)
    values = sorted(value for _, value in samples)
    position = (len(values) - 1) * 0.95
    index = int(position)
    fraction = position - index
    p95 = (
        values[index] * (1 - fraction)
        + values[min(index + 1, len(values) - 1)] * fraction
    )
    return {
        'latest': round(float(max(samples, key=lambda point: point[0])[1]), 3),
        'avg': round(float(mean(values)), 3),
        'p95': round(float(p95), 3),
        'max': round(float(values[-1]), 3),
        'min': round(float(values[0]), 3),
        'samples': len(values),
    }


def _project(row: dict, fields: Iterable[str]) -> dict:
    return {field: row[field] for field in fields if row.get(field) is not None}


def _monitoring_summary(data: dict) -> dict:
    metrics = {}
    for key, metric in (data.get('metrics') or {}).items():
        stats = []
        for series in metric.get('series') or []:
            summary = summarize_series_points(series.get('points'))
            if summary['samples']:
                stats.append(
                    {**_project(series, ('name', 'statistic', 'dimensions')), **summary}
                )
        # Preserve range summaries, including censored quantile lower bounds.
        ranges = [
            entry
            for entry in metric.get('summaries') or []
            if entry.get('value') is not None or entry.get('lower_bound') is not None
        ]
        if stats or ranges:
            metrics[key] = {
                **_project(metric, ('unit', 'status', 'measurement_scope')),
                'series': stats,
                'range_summaries': ranges,
            }
    available = bool(metrics) and data.get('available', True)
    return {
        'available': available,
        'warnings': [] if available else [data.get('reason') or 'no_samples'],
        'metrics': metrics,
    }


async def fetch_resource_metrics(
    *,
    worker_id: Optional[int] = None,
    gpu_device_id: Optional[str] = None,
    window: str = '1h',
    read_json: ReadJSON,
) -> dict:
    """Read GPU or worker history for a validated resource monitoring window."""
    if worker_id is None and gpu_device_id is None:
        raise ValueError('Specify worker_id or gpu_device_id.')
    parse_window(window)

    if gpu_device_id is not None:
        path = f'/v2/gpu-devices/{quote(gpu_device_id, safe="")}/metrics'
        target = {'gpu_device_id': gpu_device_id}
    else:
        path = f'/v2/workers/{worker_id}/metrics'
        target = {'worker_id': worker_id}
    try:
        data = await read_json(path, params={'window': window})
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code not in (502, 503, 504):
            raise
        data = {'reason': 'monitoring_unavailable'}
    except httpx.RequestError:
        data = {'reason': 'monitoring_unavailable'}

    target.update(_project(data, ('worker_id', 'selected_device_id')))
    devices = [_project(device, ('id', 'name')) for device in data.get('devices') or []]
    result = {'target': target, 'window': window, **_monitoring_summary(data)}
    if devices:
        result['devices'] = devices
    return result


async def fetch_model_metrics(
    *,
    model_id: int,
    window: str = '1h',
    instance_ids: Optional[list[int]] = None,
    role: str = 'all',
    start: Optional[float] = None,
    end: Optional[float] = None,
    read_json: ReadJSON,
) -> dict:
    """Summarize engine metrics for an authorized model and time range.

    Args:
        model_id: Deployment to read.
        window: Relative lookback when no absolute range is specified.
        instance_ids: Optional subset of the deployment's instances.
        role: Instance role to include.
        start: Optional Unix timestamp for the beginning of the range.
        end: Optional Unix timestamp for the end of the range.
        read_json: Authorized platform API reader.

    Returns:
        Monitoring summary and model, filter, and time range context.
    """
    if type(model_id) is not int or model_id <= 0:
        raise ValueError('model_id must be a positive integer.')
    if start is None and end is None:
        parse_window(window)

    params = {'window': window, 'role': role}
    if instance_ids is not None:
        params['instance_ids'] = ','.join(map(str, instance_ids))
    params.update(_project({'start': start, 'end': end}, ('start', 'end')))
    try:
        data = await read_json(f'/v2/models/{model_id}/metrics', params=params)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code not in (502, 503, 504):
            raise
        data = {'reason': 'monitoring_unavailable'}
    except httpx.RequestError:
        data = {'reason': 'monitoring_unavailable'}

    return {
        'model_id': model_id,
        'window': window,
        'role': role,
        **_project({'instance_ids': instance_ids}, ('instance_ids',)),
        **_project(data, ('start', 'end', 'history_scope')),
        **_monitoring_summary(data),
    }


def _headline_metrics(row: dict) -> dict:
    metrics = {
        field: row[field]
        for field in BenchmarkMetricsLite.model_fields
        if _is_number(row.get(field))
    }
    if total := metrics.get('request_total'):
        for count, rate in (
            ('request_successful', 'success_rate'),
            ('request_errored', 'error_rate'),
        ):
            if count in metrics:
                metrics[rate] = metrics[count] / total
    return metrics


def _benchmark_summary(
    row: dict, mask_params: MaskParams, secrets: tuple[str, ...]
) -> dict:
    return {
        **_masked_fields(row, _BENCHMARK_FIELDS, mask_params, secrets),
        'metrics': _headline_metrics(row),
    }


def _masked_fields(
    row: dict, fields: Iterable[str], mask_params: MaskParams, secrets: tuple[str, ...]
) -> dict:
    return {
        field: mask_params([value], secrets)[0] if isinstance(value, str) else value
        for field, value in _project(row, fields).items()
    }


async def _list_benchmarks(
    model_id: Optional[int],
    limit: int,
    read_json: ReadJSON,
    mask_params: MaskParams,
    secrets_fn: SecretsFn,
) -> dict:
    items = []
    params = {'perPage': min(max(limit, 1), 20)}
    page = 1
    while len(items) < params['perPage']:
        data = await read_json('/v2/benchmarks', params=params.copy())
        items.extend(
            _benchmark_summary(row, mask_params, secrets_fn(row))
            for row in data['items']
            if model_id is None or row.get('model_id') == model_id
        )
        if model_id is None or page >= (data.get('pagination') or {}).get(
            'totalPage', 1
        ):
            break
        page += 1
        params['page'] = page
    result = {'items': items[: params['perPage']]}
    if not items:
        result['next_action'] = (
            "No benchmark records exist yet. Call plan_benchmark(model_id=...) "
            "to check missing preferences or prepare a validated benchmark plan."
        )
    return result


def _distinct(values: Iterable[Any]) -> list:
    distinct = []
    for value in values:
        if value not in distinct:
            distinct.append(value)
    return sorted(distinct, key=repr)


def _model_snapshot(
    row: dict, mask_params: MaskParams, secrets: tuple[str, ...]
) -> Optional[dict]:
    instances = (row.get('snapshot') or {}).get('instances') or {}
    if not instances:
        return None
    configs = []
    for instance in instances.values():
        config = _masked_fields(
            instance, ('role', 'backend', 'backend_version'), mask_params, secrets
        )
        if instance.get('backend_parameters') is not None:
            config['backend_parameters'] = mask_params(
                instance['backend_parameters'], secrets
            )
        configs.append(config)

    # An instance-target run can capture only one replica of the deployment.
    snapshot = {'captured_instances': len(configs)}
    for field in _CONFIG_FIELDS:
        values = _distinct(config.get(field) for config in configs)
        snapshot[field] = values[0] if len(values) == 1 else values
    if any('role' in config for config in configs):
        snapshot['roles'] = [
            {**config, 'captured_instances': configs.count(config)}
            for config in _distinct(configs)
        ]
    return snapshot


def _benchmark_detail(
    row: dict, mask_params: MaskParams, secrets: tuple[str, ...]
) -> dict:
    workload = _masked_fields(row, _WORKLOAD_FIELDS, mask_params, secrets)
    if row.get('stages'):
        workload['stages'] = [
            _project(stage, ('rate', 'max_requests', 'max_seconds'))
            for stage in row['stages']
        ]
    return {
        **_benchmark_summary(row, mask_params, secrets),
        'workload': workload,
        'model_snapshot': _model_snapshot(row, mask_params, secrets),
    }


async def _benchmark_monitoring(path: str, read_json: ReadJSON) -> dict:
    try:
        data = await read_json(path)
    except httpx.HTTPStatusError as exc:
        data = {'reason': f'monitoring_http_{exc.response.status_code}'}
    except httpx.RequestError:
        data = {'reason': 'monitoring_unavailable'}
    return _monitoring_summary(data)


def _metric_deltas(baseline: dict, candidate: dict) -> dict:
    deltas = {}
    for key in sorted(baseline.keys() & candidate.keys()):
        before, after = baseline[key], candidate[key]
        delta = Decimal(str(after)) - Decimal(str(before))
        pct = float(delta * 100 / Decimal(str(before))) if before else None
        deltas[key] = {
            'baseline': before,
            'candidate': after,
            'delta': float(delta),
            'delta_pct': round(pct, 6) if pct is not None else None,
        }
    return deltas


async def fetch_benchmarks(
    *,
    model_id: Optional[int] = None,
    benchmark_id: Optional[int] = None,
    compare_with_benchmark_id: Optional[int] = None,
    limit: int = 10,
    read_json: ReadJSON,
    mask_params: MaskParams,
    secrets_fn: SecretsFn,
) -> dict:
    """List benchmark headlines, inspect one run, or compare two captured runs."""
    if benchmark_id is None:
        return await _list_benchmarks(
            model_id, limit, read_json, mask_params, secrets_fn
        )

    path = f'/v2/benchmarks/{benchmark_id}'
    row = await read_json(path)
    if compare_with_benchmark_id is None:
        detail = _benchmark_detail(row, mask_params, secrets_fn(row))
        detail['engine_metrics'] = await _benchmark_monitoring(
            f'{path}/metrics', read_json
        )
        detail['resource_metrics'] = await _benchmark_monitoring(
            f'{path}/resource-metrics', read_json
        )
        return detail

    baseline_row = await read_json(f'/v2/benchmarks/{compare_with_benchmark_id}')
    secrets = secrets_fn([baseline_row, row])
    baseline = _benchmark_detail(baseline_row, mask_params, secrets)
    candidate = _benchmark_detail(row, mask_params, secrets)
    before = baseline['model_snapshot']
    after = candidate['model_snapshot']
    config_diff = None
    if before is not None and after is not None:
        config_diff = {
            key: {'baseline': before.get(key), 'candidate': after.get(key)}
            for key in sorted(before.keys() | after.keys())
            if before.get(key) != after.get(key)
        }
    return {
        'baseline_id': compare_with_benchmark_id,
        'candidate_id': benchmark_id,
        'baseline': baseline,
        'candidate': candidate,
        'metric_deltas': _metric_deltas(baseline['metrics'], candidate['metrics']),
        'config_diff': config_diff,
    }
