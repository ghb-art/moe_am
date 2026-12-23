"""Short GPU profiler probe for the *real* device-resident local index.

Invoke only as a GPU stage through ``moe_am.local_single_pipeline`` and its
platform-priority guard. The data are recorded native decode trajectories,
not a fresh model forward. Probe instrumentation and synchronization make the
results unsuitable as formal latency or throughput measurements.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from .common import BusinessBusy, atomic_json, check_lease, now, read_json
from .five_core_prepare import TIMING_IDS
from .local_single_benchmark import _inputs, _stage_receipt
from .local_single_pipeline import budget

LAYERS = tuple(range(2, 27))
SCOPES = ('query_and_selection', 'native_gate_submission', 'cpu_id_delivery')


def _scope(event):
    """Best-effort CPU parentage; detached CUDA activities are unattributed."""
    obj, seen = event, set()
    while obj is not None and id(obj) not in seen:
        seen.add(id(obj))
        name = str(getattr(obj, 'name', getattr(obj, 'key', '')))
        if name in SCOPES:
            return name
        obj = getattr(obj, 'cpu_parent', None)
    return 'unattributed'


def _category(name):
    low = str(name).lower().replace(' ', '').replace('_', '')
    if 'localscalardense' in low:
        return 'local_scalar_dense'
    if any(x in low for x in ('dtoh', 'devicetohost', 'd2h')):
        return 'device_to_host'
    if any(x in low for x in ('htod', 'hosttodevice', 'h2d')):
        return 'host_to_device'
    if 'memcpy' in low or 'copy' in low:
        return 'copy_unspecified'
    if any(x in low for x in ('synchronize', 'streamwaitevent', 'devicewait')):
        return 'synchronization'
    return None


def _profiled_event(runtime, layer, z, gate):
    import torch
    if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        raise RuntimeError('GPU profiler activity is unavailable; no GPU probe may be claimed')
    # Isolate this diagnostic event. The enclosing profiler and explicit wait
    # change scheduling, so none of these wall times are formal benchmark data.
    torch.cuda.synchronize()
    start_gpu = torch.cuda.Event(enable_timing=True)
    end_query_gpu = torch.cuda.Event(enable_timing=True)
    end_gate_gpu = torch.cuda.Event(enable_timing=True)
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True, profile_memory=True) as prof:
        with torch.profiler.record_function('query_and_selection'):
            start_gpu.record()
            t0 = time.perf_counter_ns()
            query = torch.stack([runtime.current[('a', layer-1)], runtime.current[('ffn', layer-2)]])
            projected = gate.project(layer, query)
            result = runtime.inner.first(layer, z, projected)
            end_query_gpu.record()
            t1 = time.perf_counter_ns()
        with torch.profiler.record_function('native_gate_submission'):
            ids = gate.native_details(layer, result.state)[2].detach().reshape(-1)
            end_gate_gpu.record()
            t2 = time.perf_counter_ns()
        with torch.profiler.record_function('cpu_id_delivery'):
            cpu_ids = ids.cpu().tolist()
            t3 = time.perf_counter_ns()
    if len(cpu_ids) != runtime.bank.top_k or len(set(cpu_ids)) != runtime.bank.top_k:
        raise RuntimeError('Native CPU ID consumer did not receive the expected unique experts')
    counts = Counter()
    for event in prof.events():
        name = str(getattr(event, 'name', getattr(event, 'key', '')))
        category = _category(name)
        if category:
            counts[(_scope(event), category, name, str(getattr(event, 'device_type', 'unknown')))] += 1
    rows = [{'scope': scope, 'category': category, 'operator': name, 'device_type': dev, 'count': count}
            for (scope, category, name, dev), count in sorted(counts.items())]
    return {
        'target_layer': layer,
        'query_selection_submit_wall_ms': (t1-t0)/1e6,
        'native_gate_submit_wall_ms': (t2-t1)/1e6,
        'cpu_id_delivery_wall_ms': (t3-t2)/1e6,
        'cpu_ready_total_wall_ms': (t3-t0)/1e6,
        'query_selection_gpu_event_ms': start_gpu.elapsed_time(end_query_gpu),
        'native_gate_gpu_event_ms': end_query_gpu.elapsed_time(end_gate_gpu),
        'expert_ids': cpu_ids,
        'operation_counts': rows,
        'local_scalar_dense_query_count': sum(row['count'] for row in rows
            if row['scope'] == 'query_and_selection' and row['category'] == 'local_scalar_dense'),
        'query_device_to_host_activity_count': sum(row['count'] for row in rows
            if row['scope'] == 'query_and_selection' and row['category'] == 'device_to_host'),
    }


def probe(job):
    import torch
    from .five_core_evaluation import load_request_record, stage_token
    from .local_single_adapter import DeviceHistory
    if job.get('stage') != 'gpu_probe' or job.get('gpu') is not True:
        raise ValueError('This worker only accepts a guarded GPU probe stage')
    check_lease(job.get('lease_path'))
    budget(32 << 20)
    # _inputs verifies model revision, all trace/sidecar/source identities,
    # precision and pinned runtime. It permits existing mode names, so supply a
    # local copy solely for its validation; the worker receipt stays gpu_probe.
    records, gate, manifest, _, _, binding, precision, settings = _inputs(dict(job, stage='smoke'))
    rid = str(job.get('probe_request_id', TIMING_IDS[0]))
    descriptor = next((x for x in records if str(x['id']) == rid), None)
    if descriptor is None or int(descriptor['n_decode']) < 3:
        raise ValueError('Probe request must be an existing trace with at least three decode tokens')
    record = load_request_record(descriptor)
    initial_alloc, initial_reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    history = DeviceHistory(records, gate, layers=LAYERS, capacity=64, lease_path=job['lease_path'])
    torch.cuda.synchronize()
    after_history_alloc, after_history_reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    runtime = history.for_request(record, audit=False)
    torch.cuda.synchronize()
    after_request_alloc, after_request_reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    selected_layers = (2, 14, 26)
    samples = []
    with torch.inference_mode():
        for step in range(3):
            check_lease(job['lease_path'])
            values = stage_token(record, step, gate.device)
            runtime.begin_token(step)
            runtime.reveal('m', 0, values['ffn'][0])
            for layer in LAYERS:
                check_lease(job['lease_path'])
                runtime.reveal('a', layer-1, values['a'][layer-1])
                z = values['router_residual'][layer-2]
                if step in (1, 2) and layer in selected_layers:
                    sample = _profiled_event(runtime, layer, z, gate)
                    sample['decode_step'] = step
                    samples.append(sample)
                else:
                    runtime.first(layer, z)
                runtime.reveal('m', layer-1, values['ffn'][layer-1])
            runtime.reveal('a', LAYERS[-1], values['a'][LAYERS[-1]])
            runtime.finish_token()
    torch.cuda.synchronize()
    if len(samples) != 6:
        raise RuntimeError('Probe did not cover all requested real-token/layer coordinates')
    root = Path(job['output_dir']) / 'gpu_probe'
    root.mkdir(parents=True, exist_ok=True)
    summary = {
        'passed': True,
        'request_id': rid,
        'source_trace_sha256': descriptor['trace_sha256'],
        'sample_coordinates': [[s['decode_step'], s['target_layer']] for s in samples],
        'source': 'real decode trace replay; no native full-model forward',
        'gate': 'pinned checkpoint native RMSNorm and Gate',
        'diagnostic_only': True,
        'timing_warning': 'profiler and pre-sample synchronization perturb timing; do not treat as formal latency',
        'scope_warning': ('CPU operator ancestry is best-effort; detached CUDA activities may be unattributed. '
                          'Generic copy operators have unspecified direction; missing direction does not prove no copy.'),
        'cpu_consumer': 'six native expert IDs copied to CPU and converted to Python integers',
        'history_manifest': history.memory_manifest(),
        'memory_bytes': {
            'before_history_allocated': initial_alloc, 'before_history_reserved': initial_reserved,
            'after_history_allocated': after_history_alloc, 'after_history_reserved': after_history_reserved,
            'after_request_allocated': after_request_alloc, 'after_request_reserved': after_request_reserved,
            'probe_peak_allocated': torch.cuda.max_memory_allocated(),
            'probe_peak_reserved': torch.cuda.max_memory_reserved(),
        },
        'precision': precision, 'precision_settings': settings,
        'samples': samples,
    }
    path = root / 'gpu_probe.json'
    check_lease(job['lease_path']); budget(8 << 20)
    atomic_json(path, summary)
    return _stage_receipt(job, [path], samples=len(samples), request_id=rid,
        query_local_scalar_dense_count=sum(x['local_scalar_dense_query_count'] for x in samples),
        interpretation='diagnostic replay, not formal latency')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    args = parser.parse_args()
    job = read_json(args.job)
    try:
        result = probe(job)
        print(json.dumps({'stage': 'gpu_probe', 'passed': result['passed']}, ensure_ascii=False), flush=True)
    except BusinessBusy:
        raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir']) / 'gpu_probe_error.json', {
            'stage': job.get('stage'), 'identity': job.get('identity'),
            'error_type': type(exc).__name__, 'error': str(exc), 'time': now()})
        raise


if __name__ == '__main__':
    main()
