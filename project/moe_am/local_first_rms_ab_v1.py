"""Paired local-first RMS ablation against sealed prediction states.

This module does not run or patch the model.  Replay uses the historical
candidate selected in the original event, reconstructs one BF16 state and
checks its saved SHA.  A is validated over the entire event set before B is
scored.  CPU-only replay is a diagnostic unless it reproduces every A set.
The caller is responsible for the existing admission and GPU memory guards;
this entry point intentionally accepts CPU only.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import random
from pathlib import Path

from .common import atomic_json, check_lease, sha_file
from .five_core_gate_boundary import _events, _state_sha, event_key, reconstruct_state

ROOT = Path('/opt/moe/data/results/deepseek_five_core_comparison_v1')
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
LAYERS = tuple(range(2, 27))


def route_one(gatebank, layer, state, variant):
    """Route one state with selectable native or BF16 gamma-only input."""
    import torch
    if variant not in ('native', 'gamma_only'):
        raise ValueError('Unknown routing variant')
    norm, gate = gatebank.layers[layer]
    if state.dtype != torch.bfloat16 or state.numel() != norm.weight.numel():
        raise ValueError('Expected the original BF16 one-event residual')
    if norm.weight.dtype != torch.bfloat16 or norm.weight.device != state.device:
        raise ValueError('Native norm gamma dtype/device differs')
    x = state.reshape(1, 1, -1)
    with torch.inference_mode():
        gate_input = norm(x) if variant == 'native' else norm.weight * x
        if gate_input.dtype != x.dtype:
            raise ValueError('Normalization output changed native input dtype')
        return gate(gate_input)


def route_pair(gatebank, layer, state):
    """Native norm/Gate and BF16 gamma-only/same native Gate, one state.

    The historical FP32 simplified-project helper is intentionally not used.
    No TF32, precision or Gate configuration is modified by this function.
    """
    return (route_one(gatebank, layer, state, 'native'),
            route_one(gatebank, layer, state, 'gamma_only'))


def measures(a, b, truth):
    a, b, truth = set(a), set(b), set(truth)
    if any(len(s) != 6 or any(type(i) is not int or not 0 <= i < 64 for i in s)
           for s in (a, b, truth)):
        raise ValueError('Each selection must contain six unique expert IDs')
    ah, bh = len(a & truth), len(b & truth)
    return {'a_recall': ah/6, 'b_recall': bh/6,
            'a_exact': float(a == truth), 'b_exact': float(b == truth),
            'sets_differ': float(a != b), 'recall_improved': float(bh > ah),
            'recall_equal': float(bh == ah), 'recall_worse': float(bh < ah),
            'set_diff_recall_equal': float(a != b and ah == bh)}


def summarize(rows, draws=2000, seed=17):
    """Request-level paired bootstrap; each request and target layer equal."""
    if type(draws) is not int or draws <= 0:
        raise ValueError('A positive bootstrap count is required')
    names = ('a_recall', 'b_recall', 'a_exact', 'b_exact', 'sets_differ',
             'recall_improved', 'recall_equal', 'recall_worse', 'set_diff_recall_equal')
    buckets = {}
    for row in rows:
        if row['scope'] != 'main':
            continue
        rid, layer = row['request_id'], row['target_layer']
        if layer not in LAYERS:
            raise ValueError('Unexpected layer')
        bucket = buckets.setdefault((rid, layer), [])
        bucket.append(measures(row['a_ids'], row['b_ids'], row['truth_ids']))
    request_ids = sorted({rid for rid, _ in buckets})
    if not request_ids or any((rid, layer) not in buckets for rid in request_ids for layer in LAYERS):
        raise ValueError('Main results must contain every target layer per request')
    req = {}
    for rid in request_ids:
        req[rid] = {}
        for name in names:
            layer_means = [sum(v[name] for v in buckets[(rid, layer)]) / len(buckets[(rid, layer)])
                           for layer in LAYERS]
            req[rid][name] = sum(layer_means) / len(layer_means)
        req[rid]['delta_recall'] = req[rid]['b_recall'] - req[rid]['a_recall']
        req[rid]['delta_exact'] = req[rid]['b_exact'] - req[rid]['a_exact']
    mean = lambda values: sum(values)/len(values)
    overall = {name: mean([req[rid][name] for rid in request_ids]) for name in names}
    flat = [value for values in buckets.values() for value in values]
    event_weighted = {name: mean([value[name] for value in flat]) for name in names}
    rng = random.Random(seed)
    intervals = {}
    for metric in ('delta_recall', 'delta_exact'):
        values = sorted(mean([req[rng.choice(request_ids)][metric] for _ in request_ids])
                        for _ in range(draws))
        def quantile(q):
            pos = (len(values)-1)*q; lo = math.floor(pos); hi = math.ceil(pos)
            return values[lo] + (values[hi]-values[lo])*(pos-lo)
        intervals[metric] = {'mean': mean([req[rid][metric] for rid in request_ids]),
                             'bootstrap_95': [quantile(.025), quantile(.975)]}
    return {'request_count': len(request_ids), 'scope': 'main; excludes first decode',
            'main_event_count': len(flat), 'event_weighted': event_weighted,
            'request_equal_layer_equal': overall, 'paired': intervals,
            'bootstrap_seed': seed, 'bootstrap_draws': draws, 'requests': req}


def _validate_event(e, record, records):
    t, layer, stage = event_key(e)
    if e['method'] != 'local_first' or stage != 'first':
        raise ValueError('Only the saved single-prediction event is eligible')
    if (e.get('dataset') != 'gsm8k'
            or e.get('scope') != ('cold_start' if t == 0 else 'main')
            or e['input_token_id'] != int(record['input_token_ids'][t])
            or e['absolute_position'] != int(record['absolute_positions'][t])
            or set(e['native_selected_experts']) != set(record['expert_ids'][t, layer-1].tolist())):
        raise ValueError('Event and native trace do not match')
    return reconstruct_state(e, record, records, 'cpu')


def _ids(output):
    return [int(x) for x in output[2].detach().reshape(-1).cpu().tolist()]


def replay(output, lease_path):
    """Run guarded CPU diagnostic; never silently fall back from mismatch."""
    import torch
    from safetensors.torch import load_file
    from .history_capture_v2 import GateBank, runtime_precision
    from .joint_collector import verify_official_assets

    check_lease(lease_path)
    torch.set_num_threads(2)
    if torch.get_num_threads() != 2:
        raise RuntimeError('CPU replay requires exactly two Torch threads')
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new result directory')
    output.mkdir(parents=True, exist_ok=False)
    config_path, manifest_path = ROOT/'run_config.json', ROOT/'source_manifest.json'
    accuracy_path, eval_path = ROOT/'accuracy.complete.json', ROOT/'evaluation/complete.json'
    manifest = json.loads(manifest_path.read_text())
    accuracy, evaluation = json.loads(accuracy_path.read_text()), json.loads(eval_path.read_text())
    if (manifest.get('passed') is not True or manifest.get('model_revision') != REVISION
            or accuracy.get('passed') is not True or evaluation.get('passed') is not True
            or accuracy.get('evaluation_sha256') != sha_file(eval_path)
            or evaluation['binding'].get('run_config_sha256') != sha_file(config_path)
            or evaluation['binding'].get('source_manifest_sha256') != sha_file(manifest_path)
            or len(manifest['traces']) != 50 or evaluation.get('requests_per_method') != 50):
        raise ValueError('Original 50-request sealed source identity differs')
    proof = verify_official_assets({'model_path': manifest['model_path'], 'model_key': 'deepseek',
                                    'revision': REVISION})
    if proof != manifest['model_proof']:
        raise ValueError('Pinned checkpoint identity differs')
    calibration = Path(manifest['source_dir'])/'route_replay_audit.json'
    if sha_file(calibration) != manifest['calibration_sha256']:
        raise ValueError('Original calibration identity differs')
    reference_precision = json.loads(calibration.read_text())['precision']
    if runtime_precision() != reference_precision:
        raise ValueError('Installed runtime/precision differs from original')
    records = {}
    for item in manifest['traces']:
        check_lease(lease_path)
        meta_path, trace_path = Path(item['metadata_path']), Path(item['trace_path'])
        if (meta_path.is_symlink() or trace_path.is_symlink()
                or sha_file(meta_path) != item['metadata_sha256']
                or sha_file(trace_path) != item['trace_sha256']):
            raise ValueError('Native metadata/trace changed')
        meta = json.loads(meta_path.read_text())
        if (meta.get('id') != item['id'] or meta.get('document_group') != item['document_group']
                or meta.get('n_decode') != item['n_decode']):
            raise ValueError('Trace metadata identity differs')
        rec = dict(item, **load_file(str(trace_path), device='cpu'))
        records[item['id']] = rec
    if len(records) != 50:
        raise ValueError('Repeated trace identity')
    paths = {rid: _events(ROOT, 'local_first', rid, evaluation)[0] for rid in records}
    gatebank = GateBank.from_checkpoint(manifest['model_path'], device='cpu')
    seen_counts = {}
    # No B result is produced unless all sealed A states and IDs are verified.
    with torch.inference_mode():
        for rid in sorted(records):
            current = records[rid]; seen = set()
            with gzip.open(paths[rid], 'rt', encoding='utf-8') as stream:
                for line in stream:
                    check_lease(lease_path)
                    e = json.loads(line); t, layer, stage = event_key(e)
                    if (t, layer) in seen:
                        raise ValueError('Duplicate first event')
                    seen.add((t, layer))
                    state = _validate_event(e, current, records)
                    state_hash = _state_sha(state)
                    if state_hash != e['predicted_state_sha256']:
                        atomic_json(output/'a_mismatch.json', {'passed': False, 'phase':'a_state',
                            'request_id':rid, 'decode_step':t, 'target_layer':layer,
                            'expected_state_sha256':e['predicted_state_sha256'],
                            'actual_state_sha256':state_hash, 'b_scored':False})
                        raise ValueError(f'A BF16 state hash mismatch at {rid}/{t}/{layer}')
                    actual = _ids(gatebank.native_details(layer, state))
                    if set(actual) != set(e['predicted_experts']):
                        atomic_json(output/'a_mismatch.json', {'passed':False, 'phase':'a_top6',
                            'request_id':rid, 'decode_step':t, 'target_layer':layer,
                            'candidate':e['candidate'], 'fallback_reason':e['fallback_reason'],
                            'state_sha256':state_hash, 'expected_ids':e['predicted_experts'],
                            'actual_ids':actual, 'b_scored':False, 'device':'cpu'})
                        raise ValueError(f'A CPU/native-CUDA Top-6 mismatch at {rid}/{t}/{layer}; no B result')
            if len(seen) != current['n_decode']*len(LAYERS):
                raise ValueError('Missing saved event')
            seen_counts[rid] = len(seen)
    rows = []
    with torch.inference_mode():
        for rid in sorted(records):
            current = records[rid]
            with gzip.open(paths[rid], 'rt', encoding='utf-8') as stream:
                for line in stream:
                    check_lease(lease_path)
                    e = json.loads(line); t, layer, _ = event_key(e)
                    state = _validate_event(e, current, records)
                    if _state_sha(state) != e['predicted_state_sha256']:
                        raise ValueError('BF16 state hash changed between passes')
                    a, b = route_pair(gatebank, layer, state)
                    if not bool(torch.isfinite(b[0]).all()):
                        atomic_json(output/'b_invalid.json', {'passed':False, 'phase':'b_logits',
                            'request_id':rid, 'decode_step':t, 'target_layer':layer,
                            'state_sha256':e['predicted_state_sha256'], 'reason':'nonfinite_b_logits'})
                        raise ValueError('B produced non-finite Gate logits; no aggregate results')
                    ai, bi = _ids(a), _ids(b)
                    if set(ai) != set(e['predicted_experts']):
                        raise ValueError('A set changed between validation and measurement')
                    rows.append({'request_id': rid, 'decode_step': t, 'target_layer': layer,
                        'scope': e['scope'], 'candidate': e['candidate'],
                        'fallback_reason': e['fallback_reason'], 'state_sha256': e['predicted_state_sha256'],
                        'a_ids': ai, 'b_ids': bi, 'truth_ids': e['native_selected_experts']})
    summary = summarize(rows)
    events = output/'events.jsonl.gz'
    with gzip.open(events, 'wt', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
    atomic_json(output/'summary.json', dict(summary, passed=True, device='cpu',
        code_sha256=sha_file(__file__), model_path=str(Path(manifest['model_path']).resolve()),
        model_revision=REVISION, model_proof=proof, cpu_threads=torch.get_num_threads(),
        source_manifest_sha256=sha_file(manifest_path), evaluation_sha256=sha_file(eval_path),
        reference_precision=reference_precision, a_validated_events=sum(seen_counts.values()),
        events_sha256=sha_file(events), replay_only=True,
        timing_measured=False, note='CPU A/B replay; full-request timing not measured'))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--lease', required=True)
    args = parser.parse_args()
    replay(args.output, args.lease)


if __name__ == '__main__':
    main()
