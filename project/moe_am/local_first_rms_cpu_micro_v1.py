"""CPU-only paired timing of native RMSNorm versus BF16 gamma multiply.

This is a short operator microbenchmark, not a GPU/model or predictor timing.
Each pair uses one SHA-verified saved LocalFirst prediction state. Loading,
reconstructing and checking the state is outside the measured interval.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
import math
import random
import statistics
import time
from pathlib import Path

from .common import atomic_json, check_lease, read_json, sha_file

SOURCE = Path('/opt/moe/data/results/deepseek_five_core_comparison_v1')
PREVIOUS = Path('/opt/moe/data/results/local_first_rms_ab_v1')
ACCEPTED = Path('/opt/moe/data/execution/local_first_rms_ab_v1/accepted.json')
STEPS = (1, 10, 19, 28, 37, 46, 55, 63)
LAYERS = tuple(range(2, 27))
ROUNDS = 3


def order_for(step, layer, round_index):
    if step not in STEPS or layer not in LAYERS or round_index not in range(ROUNDS):
        raise ValueError('Invalid frozen timing coordinate')
    index = STEPS.index(step)*len(LAYERS)+(layer-LAYERS[0])
    return ('native', 'gamma') if (index + round_index) % 2 == 0 else ('gamma', 'native')


def percentile(values, probability):
    if not values or not 0 <= probability <= 1:
        raise ValueError('Invalid percentile')
    values = sorted(values)
    pos = (len(values)-1)*probability
    low, high = math.floor(pos), math.ceil(pos)
    return values[low]+(values[high]-values[low])*(pos-low)


def summarize(rows, request_ids):
    if len(request_ids) != 5 or len(set(request_ids)) != 5:
        raise ValueError('The original five timing requests are required')
    expected = {(rid, step, layer, turn) for rid in request_ids for step in STEPS
                for layer in LAYERS for turn in range(ROUNDS)}
    actual = [(r['request_id'], r['decode_step'], r['target_layer'], r['round']) for r in rows]
    if len(rows) != len(expected) or len(set(actual)) != len(expected) or set(actual) != expected:
        raise ValueError('Missing or duplicate paired CPU timing event')
    for row in rows:
        if (tuple(row['order']) != order_for(row['decode_step'], row['target_layer'], row['round'])
                or any(type(row[x]) is not int or row[x] <= 0 for x in ('native_ns', 'gamma_ns'))):
            raise ValueError('Invalid timing or arm order')
    req = {}
    for rid in request_ids:
        subset = [r for r in rows if r['request_id'] == rid]
        req[rid] = {key: statistics.mean(r[key] for r in subset) for key in ('native_ns', 'gamma_ns')}
        req[rid]['delta_ns'] = req[rid]['gamma_ns']-req[rid]['native_ns']
    summary = {}
    for key in ('native_ns', 'gamma_ns'):
        values = [r[key] for r in rows]
        summary[key] = {'request_equal_mean': statistics.mean(req[r][key] for r in request_ids),
                        'event_p50': percentile(values, .5), 'event_p95': percentile(values, .95)}
    delta = [req[r]['delta_ns'] for r in request_ids]
    rng = random.Random(17)
    boot = [statistics.mean(rng.choice(delta) for _ in request_ids) for _ in range(2000)]
    summary['paired_delta_gamma_minus_native_ns'] = {
        'request_equal_mean': statistics.mean(delta),
        'bootstrap_95': [percentile(boot, .025), percentile(boot, .975)],
        'unit': 'request', 'draws': 2000, 'seed': 17}
    by_order = {}
    for first in ('native', 'gamma'):
        subset = [r for r in rows if r['order'][0] == first]
        by_order[first+'_first'] = {'events': len(subset),
            'mean_delta_ns': statistics.mean(r['gamma_ns']-r['native_ns'] for r in subset)}
    return {'requests': len(request_ids), 'events': len(rows), 'request_ids': request_ids,
            'by_request': req, 'operators': summary, 'order_strata': by_order}


def validate_previous():
    accepted, summary = read_json(ACCEPTED), read_json(PREVIOUS/'summary.json')
    if (accepted.get('passed') is not True or accepted.get('gpu') is not False
            or accepted.get('summary_sha256') != sha_file(PREVIOUS/'summary.json')
            or accepted.get('events_sha256') != sha_file(PREVIOUS/'events.jsonl.gz')
            or summary.get('passed') is not True or summary.get('device') != 'cpu'
            or summary.get('a_validated_events') != 80000):
        raise ValueError('Prior paired replay is not sealed')
    manifest_path = SOURCE/'source_manifest.json'
    if sha_file(manifest_path) != summary.get('source_manifest_sha256'):
        raise ValueError('Source manifest changed')
    manifest = read_json(manifest_path)
    ids = manifest.get('timing_request_ids')
    if len(ids or []) != 5 or len(set(ids)) != 5:
        raise ValueError('Original timing request identities are missing')
    if len(manifest.get('traces', [])) != 50:
        raise ValueError('Original 50 request traces are missing')
    return manifest, summary, list(ids)


def sample_events(request_ids):
    selected = defaultdict(list)
    with gzip.open(PREVIOUS/'events.jsonl.gz', 'rt', encoding='utf-8') as source:
        for line in source:
            row = json.loads(line)
            if (row['request_id'] in request_ids and row['scope'] == 'main'
                    and row['decode_step'] in STEPS and row['target_layer'] in LAYERS):
                selected[row['request_id']].append(row)
    for rid in request_ids:
        pairs = [(r['decode_step'], r['target_layer']) for r in selected[rid]]
        if len(pairs) != len(STEPS)*len(LAYERS) or len(set(pairs)) != len(pairs):
            raise ValueError('Frozen event subset incomplete')
        selected[rid].sort(key=lambda x: (x['decode_step'], x['target_layer']))
    return selected


def verify_trace(item):
    path, metadata = Path(item['trace_path']), Path(item['metadata_path'])
    if (path.is_symlink() or metadata.is_symlink() or not path.is_file() or not metadata.is_file()
            or sha_file(metadata) != item['metadata_sha256']
            or sha_file(path) != item['trace_sha256']):
        raise ValueError('Missing or modified trace or metadata')
    return path


def reconstruct(row, records):
    from .five_core_gate_boundary import _state_sha
    rid, t, layer = row['request_id'], row['decode_step'], row['target_layer']
    current = records[rid]
    state = current['router_residual'][t, layer-2]
    candidate = row['candidate']
    if candidate is not None:
        source_id, u = candidate['request_id'], candidate['decode_step']
        if (source_id not in records or type(u) is not int or u < 1
                or u >= records[source_id]['n_decode'] or row.get('fallback_reason') is not None
                or (source_id == rid and u >= t)
                or (source_id != rid and records[source_id]['document_group'] == current['document_group'])):
            raise ValueError('Candidate failed original causal rule')
        source = records[source_id]
        state = (state + source['ffn'][u, layer-1]) + source['a'][u, layer]
    if _state_sha(state) != row['state_sha256']:
        raise ValueError('Reconstructed BF16 prediction state differs')
    return state


def worker(output, lease):
    import os
    import torch
    from safetensors.torch import load_file
    from .history_capture_v2 import GateBank, runtime_precision
    from .local_first_rms_ab_v1 import _ids, route_pair
    from .joint_collector import verify_official_assets

    check_lease(lease)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_available():
        raise RuntimeError('CPU-only timing requires an empty CUDA device list')
    torch.set_num_threads(2)
    if torch.get_num_threads() != 2:
        raise RuntimeError('CPU timing requires two Torch threads')
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a fresh output directory')
    output.mkdir(parents=True)
    manifest, prior, ids = validate_previous()
    if runtime_precision() != prior['reference_precision']:
        raise ValueError('Runtime precision differs from prior paired replay')
    proof = verify_official_assets({'model_path': manifest['model_path'], 'model_key': 'deepseek',
                                     'revision': manifest['model_revision']})
    if proof != prior['model_proof']:
        raise ValueError('Checkpoint identity differs')
    records = {}
    for item in manifest['traces']:
        check_lease(lease)
        path = verify_trace(item)
        records[item['id']] = dict(item, **load_file(str(path), device='cpu'))
    if len(records) != 50:
        raise ValueError('Trace identity duplication')
    events = sample_events(set(ids))
    bank = GateBank.from_checkpoint(manifest['model_path'], device='cpu')
    with torch.inference_mode():
        # Warm every sampled state; verify both sealed A/B IDs before timing.
        for rid in ids:
            for row in events[rid]:
                check_lease(lease)
                state = reconstruct(row, records)
                a, b = route_pair(bank, row['target_layer'], state)
                if set(_ids(a)) != set(row['a_ids']) or set(_ids(b)) != set(row['b_ids']):
                    raise ValueError('Prior paired CPU router outputs differ')
                norm, _ = bank.layers[row['target_layer']]
                x = state.reshape(1, 1, -1)
                norm(x); norm.weight*x
        rows = []
        for turn in range(ROUNDS):
            for rid in ids[turn:]+ids[:turn]:
                check_lease(lease)
                for item in events[rid]:
                    state = reconstruct(item, records)
                    layer, step = item['target_layer'], item['decode_step']
                    norm, _ = bank.layers[layer]
                    x = state.reshape(1, 1, -1)
                    times = {}
                    order = order_for(step, layer, turn)
                    for mode in order:
                        start = time.perf_counter_ns()
                        result = norm(x) if mode == 'native' else norm.weight*x
                        elapsed = time.perf_counter_ns()-start
                        if result.dtype != torch.bfloat16:
                            raise ValueError('Norm output dtype changed')
                        times[mode+'_ns'] = elapsed
                        del result
                    rows.append({'request_id':rid, 'decode_step':step, 'target_layer':layer,
                                 'round':turn, 'order':list(order), **times})
    summary = summarize(rows, ids)
    raw = output/'timing_events.jsonl.gz'
    with gzip.open(raw, 'wt', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
    atomic_json(output/'summary.json', dict(summary, passed=True, device='cpu', gpu_used=False,
        events_sha256=sha_file(raw), prior_summary_sha256=sha_file(PREVIOUS/'summary.json'),
        source_manifest_sha256=sha_file(SOURCE/'source_manifest.json'), cpu_threads=torch.get_num_threads(),
        torch_version=str(torch.__version__), precision=runtime_precision(),
        warmup='8 sampled decode tokens per request, 25 target layers, both operators',
        boundary='CPU perf_counter_ns around one synchronous BF16 operator; excludes lookup and Gate',
        limitations=['CPU only; no inference, CUDA timing, GPU overhead, or full-request timing',
                     'five previously used requests; three rounds do not create new independent requests',
                     'sequential arm order may affect measurements; order strata are reported']))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--lease', required=True)
    args = parser.parse_args()
    worker(args.output, args.lease)


if __name__ == '__main__':
    main()
