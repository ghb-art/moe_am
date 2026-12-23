"""Guarded real-model diagnostic for CPU five-row prestaging.

The only supported stage is a two-request, eight-decode diagnostic. It never
claims a speedup. Replay and geometry audit happen after the live actor drains.
"""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path

from .common import atomic_json, check_lease, read_json
from .five_core_prepare import REVISION
from .local_single_benchmark import _commit, _inputs, _receipt, _stage_receipt
from .local_single_pipeline import PRIOR, budget, validate_config, verify
from .local_single_cpu_benchmark import (LAYERS, METHODS, REQUIRED_SOURCES, TIMING_IDS,
    _csv, _load_diagnostic, _trial, assemble_input, posthoc_calibrate)
from .local_single_cpu_core import CpuGateBank, CpuSingleHistory
from .local_single_cpu_prestage import PrestagedCpuHistory
from .local_single_cpu_staged import audit_projection_geometry
from .local_single_async_v2 import ReusablePredictionStream
from .joint_adapters import decoder_spec
from .joint_collector import load_native
from .history_capture_v2 import validate_architecture


def replay(rid, record, captured, old_history, new_history, lease):
    """Strict post-forward CPU replay, plus two/five geometry diagnostics."""
    import numpy as np
    import torch

    old = old_history.for_request(record, capacity=64, audit=True)
    new = new_history.for_request(record, capacity=64, audit=True)
    sealed = {(r['step'], r['layer']): r for r in captured}
    if len(sealed) != 8 * len(LAYERS):
        raise ValueError('Live capture has missing or duplicate events')
    rows = []
    for step in range(8):
        check_lease(lease)
        for request in (old, new):
            request.begin_token(step)
            request.reveal('m', 0, record['ffn'][step, 0])
        for layer in LAYERS:
            for request in (old, new):
                request.reveal('a', layer-1, record['a'][step, layer-1])
            geometry = audit_projection_geometry(new, layer,
                new.current[('a', layer-1)], new.current[('ffn', layer-2)])
            z = record['router_residual'][step, layer-2]
            before, after = old.first(layer, z), new.first(layer, z)
            live = sealed[(step, layer)]
            fields = ('ids', 'candidate', 'fallback_reason', 'raw_candidates',
                      'valid_candidates', 'score', 'attention_score', 'moe_score')
            differences = [name for name in fields if before[name] != after[name]]
            if not torch.equal(before['state'], after['state']): differences.append('state')
            for name in ('ids', 'candidate', 'fallback_reason', 'raw_candidates', 'valid_candidates'):
                if after[name] != live[name]: differences.append('live_'+name)
            if not torch.equal(after['state'], live['state']): differences.append('live_state')
            for area in ('offline', 'online'):
                for name in ('valid_mask', 'attention_scores', 'moe_scores'):
                    a, b = before['audit'][area][name], after['audit'][area][name]
                    if (a is None) != (b is None) or (a is not None and not np.array_equal(a, b, equal_nan=True)):
                        differences.append(area+'_'+name)
            if differences:
                raise ValueError(f'Event mismatch {rid}/{step}/{layer}: {differences}')
            rows.append({'request_id':rid, 'decode_step':step, 'target_layer':layer,
                         'old_and_prestage_equal':True, **geometry})
            for request in (old, new):
                request.reveal('m', layer-1, record['ffn'][step, layer-1])
        for request in (old, new):
            request.reveal('a', max(LAYERS), record['a'][step, max(LAYERS)])
            request.finish_token()
        if step >= 1:
            for layer in LAYERS:
                for key in ('a', 'old'):
                    for first, second in zip(old.online[layer][key], new.online[layer][key]):
                        if not np.array_equal(first[step], second[step]):
                            raise ValueError(f'Five-row staged key mismatch {rid}/{step}/{layer}/{key}')
                for key in ('value_a', 'value_m'):
                    if old.online[layer][key][step] != new.online[layer][key][step]:
                        raise ValueError(f'Online value validity mismatch {rid}/{step}/{layer}/{key}')
    return rows


def run(job):
    import torch
    stage = job['stage']
    if stage != 'cpu_prestage_smoke' or job.get('gpu') is not True:
        raise ValueError('Only guarded real-model smoke is implemented')
    root = Path(job['output_dir'])
    config = read_json(job['run_config_path'])
    required = set(REQUIRED_SOURCES) | {'moe_am/local_single_cpu_prestage.py',
        'moe_am/local_single_cpu_staged.py', 'moe_am/local_single_cpu_prestage_smoke.py',
        'tests/test_local_single_cpu_prestage.py'}
    if (config.get('identity') != job.get('identity') or
            Path(config['config']['output_dir']).resolve() != root.resolve() or
            not required.issubset(config.get('sources', {}))):
        raise ValueError('Prestage source identity is incomplete')
    verify(config, root)
    _, execution, _, _ = validate_config(config['config'])
    check_lease(job['lease_path']); budget(64 << 20, execution=execution)
    records, gpu_gate, manifest, prompts, items, binding, precision, settings = _inputs(dict(job, stage='smoke'))
    cpu_gate = CpuGateBank.from_checkpoint(job['model_path'])
    history = PrestagedCpuHistory(records, cpu_gate, history_gate=gpu_gate, layers=LAYERS,
                                   lease_path=job['lease_path'])
    # Share exactly the same immutable offline keys; request-private regions
    # exist only during diagnostic replay and never enter performance timing.
    old_history = CpuSingleHistory.__new__(CpuSingleHistory)
    old_history.__dict__.update(history.__dict__)
    model, tokenizer, _, proof = load_native({'model_key':'deepseek', 'model_path':job['model_path'],
                                               'revision':REVISION, 'lease_path':job['lease_path']})
    if proof != manifest['model_proof']:
        raise ValueError('Native model proof differs')
    spec, modules = decoder_spec(model, 'deepseek')
    validate_architecture(model, spec, modules)
    stream = ReusablePredictionStream(torch, device='cuda:0')
    base = root/stage
    base.mkdir(parents=True, exist_ok=True)
    outputs, requests, geometry_rows = [], [], []
    for rid in TIMING_IDS[:2]:
        for method in METHODS:
            check_lease(job['lease_path']); budget(2 << 20, execution=execution)
            token = hashlib.sha256(json.dumps([rid,method,0],separators=(',',':')).encode()).hexdigest()[:24]
            folder = base/'trials'/token
            identity = hashlib.sha256((job['identity']+':'+stage+':'+token).encode()).hexdigest()
            done = _receipt(folder/'complete.json', identity)
            if done is None:
                meta = read_json(items[rid]['metadata_path'])
                plain = assemble_input(prompts[rid], items[rid], meta)
                record, _ = _load_diagnostic(items[rid], plain, PRIOR)
                summary, events, clock, captured, maintenance = _trial(model, tokenizer, spec, modules,
                    history, record, prompts[rid]['prompt'], meta, method=method, maximum=9,
                    lease=job['lease_path'], round_index=0, prediction_stream=stream, diagnostic=True)
                if summary['real_decode_forwards'] != 8:
                    raise ValueError('Smoke requires eight real decode forwards')
                calibration, geometry = [], []
                if method == 'cpu_async':
                    calibration, stats = posthoc_calibrate(rid, record, captured, cpu_gate, gpu_gate,
                                                           history, lease=job['lease_path'])
                    if any(stats['difference_counts'].values()):
                        raise ValueError('Live prestage CPU/GPU calibration differs')
                    summary['posthoc_calibration'] = stats
                    geometry = replay(rid, record, captured, old_history, history, job['lease_path'])
                folder.mkdir(parents=True, exist_ok=True)
                atomic_json(folder/'request.json', summary); atomic_json(folder/'clock.json', clock)
                _csv(folder/'events.csv', events); _csv(folder/'calibration.csv', calibration)
                _csv(folder/'geometry.csv', geometry); _csv(folder/'maintenance.csv', maintenance)
                done = _commit(folder, identity, {'request_id':rid, 'method':method},
                    ['request.json','clock.json','events.csv','calibration.csv','geometry.csv','maintenance.csv'])
            requests.append(read_json(folder/'request.json'))
            if method == 'cpu_async':
                import csv
                with (folder/'geometry.csv').open(newline='') as handle:
                    geometry_rows.extend(csv.DictReader(handle))
            outputs += [folder/'complete.json'] + [folder/name for name in done['outputs']]
            gc.collect()
    if len(requests) != 4 or len(geometry_rows) != 400:
        raise ValueError('Real smoke coverage incomplete')
    summary = {'passed':True, 'trials':4, 'prediction_events':400,
        'five_row_keys_and_live_events_match':True,
        'two_vs_five_raw_mismatch_events':sum(int(r['raw_bitwise_differences']) > 0 for r in geometry_rows),
        'two_vs_five_normalized_mismatch_events':sum(int(r['normalized_bitwise_differences']) > 0 for r in geometry_rows),
        'note':'Diagnostic only; five-row arithmetic retained. No performance claim.',
        'requests':requests}
    atomic_json(base/'summary.json', summary); outputs.append(base/'summary.json')
    return _stage_receipt(job, outputs, trials=4, prediction_events=400)


def main():
    import argparse
    from .common import BusinessBusy
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    args = parser.parse_args()
    try:
        run(read_json(args.job))
    except BusinessBusy:
        raise SystemExit(75)


if __name__ == '__main__':
    main()
