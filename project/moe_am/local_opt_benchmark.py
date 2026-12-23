"""Guarded single-event replay benchmark for the local three-key index.

Each request receipt is committed atomically. Profiling is a separate pass;
the main path never checks predictions against truth or writes event logs.
"""
from __future__ import annotations

import csv
import hashlib
import math
import os
from pathlib import Path
import resource
import shutil
import statistics
import time
import uuid

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from .history_evaluation import _native_ids
from .history_full_online import CausalPredictor, _ProfileGate
from .history_full_timing_a import _rss_bytes
from .history_v2_budget import v2_budget
from .local_cross_layer_index import SharedLocalIndex

METHODS = ('baseline', 'old_local', 'optimized_local')
LAYERS = tuple(range(2, 27))
LIMIT = 24 << 30


def _ms(start): return (time.perf_counter_ns() - start) / 1e6


def replay(record, gate, method, *, shared=None, old_runtime=None, layers=LAYERS,
           round_id=0, kind='main', steps=None, profile=False, lease_path=None):
    """Expose branch outputs in the same order as the model, with CPU IDs ready.

    Returned rows are held in memory and written only after the request. The
    measured token wall includes lightweight row bookkeeping and two clocks per
    event, which is disclosed rather than subtracted from the independent wall.
    """
    import torch
    if method not in METHODS: raise ValueError('Unknown timing method')
    if method == 'optimized_local':
        runtime = shared.for_request(record, capacity=max(1, int(record['a'].shape[0])))
        runtime.profile = profile
        saved_bank_lease = shared.lease_path
        # The common outer replay checks the live lease once per token, while
        # the guard independently monitors and preempts the container.
        shared.lease_path = None
    elif method in ('baseline', 'old_local'):
        runtime = old_runtime
        if runtime is None: raise ValueError('Old broker is required')
        runtime.reset(); runtime.profile = profile
    run_gate = gate
    proxy = None
    if profile and method == 'optimized_local':
        proxy = _ProfileGate(gate); shared.gate = proxy; run_gate = proxy
    count = int(record['a'].shape[0]); count = count if steps is None else min(steps, count)
    event_data = [None] * (count * len(layers) * 2)
    token_data = [None] * count
    event_index = 0
    request_start = time.perf_counter_ns()
    try:
        for step in range(count):
            check_lease(lease_path)
            token_start = time.perf_counter_ns(); maintenance_ms = 0.
            runtime.begin_token(step)
            def reveal(branch, layer):
                nonlocal maintenance_ms
                if method == 'baseline': return
                started = time.perf_counter_ns()
                runtime.reveal(branch, layer, record[branch][step, layer])
                maintenance_ms += _ms(started)
            reveal('ffn', 0)
            for layer in layers:
                reveal('a', layer-1)
                z = record['router_residual'][step, layer-2]
                if proxy is not None: proxy.events = []
                started = time.perf_counter_ns()
                if method == 'optimized_local':
                    first = runtime.first(layer, z)
                else:
                    first = runtime.predict(runtime.snapshot(layer, 'first', z))
                first_ms = _ms(started)
                if proxy is not None:
                    first['gpu_profile'] = proxy.report()
                    first['gpu_profile']['transfer_gpu_ms'] = ''  # Direct .to() has no transfer event markers.
                reveal('ffn', layer-1)
                true_m = record['ffn'][step, layer-1]
                if proxy is not None: proxy.events = []
                started = time.perf_counter_ns()
                if method == 'optimized_local':
                    corrected = runtime.correct(layer, z, true_m)
                else:
                    corrected = runtime.predict(runtime.snapshot(layer, 'corrected', z, true_m=true_m,
                                                                 preserved=first['internal']))
                corrected_ms = _ms(started)
                if proxy is not None:
                    corrected['gpu_profile'] = proxy.report()
                    corrected['gpu_profile']['transfer_gpu_ms'] = ''
                for stage, pred, elapsed in (('first', first, first_ms), ('corrected', corrected, corrected_ms)):
                    event_data[event_index] = (step, layer, stage, elapsed,
                        pred.get('valid_candidates', 0), pred.get('raw_candidates', 0),
                        pred.get('fallback_reason') or '', pred.get('profile') if profile else None,
                        pred.get('gpu_profile') if profile else None)
                    event_index += 1
            reveal('a', max(layers))
            started = time.perf_counter_ns(); runtime.finish_token(); commit_ms = _ms(started)
            token_data[step] = (maintenance_ms, commit_ms, _ms(token_start))
        if torch.cuda.is_available() and gate.device.type == 'cuda': torch.cuda.synchronize(gate.device)
        request_ms = _ms(request_start)
    finally:
        if proxy is not None: shared.gate = gate
        if method == 'optimized_local': shared.lease_path = saved_bank_lease
    # Formatting the event log is deliberately outside the measured request.
    events = []
    for step, layer, stage, elapsed, valid, raw, reason, prof, gpu in event_data:
        prof, gpu = prof or {}, gpu or {}
        events.append({'request_id':str(record['id']), 'decode_step':step, 'layer':layer,
            'method':method, 'stage':stage, 'round':round_id, 'kind':kind,
            'token_period':'early' if step < count/2 else 'late', 'total_ms':elapsed,
            'candidate_count':valid, 'raw_candidate_count':raw, 'fallback_reason':reason,
            'query_preparation_projection_ms':prof.get('query_preparation_projection_ms',''),
            'attention_matching_ms':prof.get('attention_matching_ms',''),
            'matching_ms':prof.get('matching_ms',''), 'mask_select_ms':prof.get('mask_select_ms',''),
            'value_fetch_transfer_ms':prof.get('value_fetch_transfer_ms',''),
            'residual_compose_ms':prof.get('residual_compose_ms',''),
            'native_route_id_delivery_ms':prof.get('native_route_id_delivery_ms',''),
            'old_query_projection_ms':prof.get('query_projection_wall_ms',''),
            'old_candidate_view_ms':prof.get('candidate_view_wall_ms',''),
            'old_selection_route_ms':prof.get('select_transfer_route_wall_ms',''),
            'project_gpu_ms':gpu.get('project_gpu_ms',''), 'route_gpu_ms':gpu.get('route_gpu_ms',''),
            'transfer_gpu_ms':gpu.get('transfer_gpu_ms',''),
            'profile_status':'separate_instrumented_pass' if profile else 'not_profiled', 'consumer':'cpu'})
    tokens = [{'request_id':str(record['id']), 'decode_step':step, 'method':method, 'round':round_id,
               'kind':kind, 'token_period':'early' if step < count/2 else 'late',
               'maintenance_ms':maintenance, 'commit_ms':commit, 'token_wall_ms':wall}
              for step, (maintenance, commit, wall) in enumerate(token_data)]
    return events, tokens, request_ms


def _csv(path, rows):
    if not rows: raise ValueError('Cannot commit empty timing data')
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        stream.flush(); os.fsync(stream.fileno())


def _read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream: return list(csv.DictReader(stream))


def _array_bytes(value):
    import numpy as np
    seen = set()
    def visit(obj):
        if isinstance(obj, np.ndarray):
            base = obj
            while isinstance(base.base, np.ndarray): base = base.base
            if id(base) in seen: return 0
            seen.add(id(base)); return base.nbytes
        if isinstance(obj, dict): return sum(visit(x) for x in obj.values())
        if isinstance(obj, (list, tuple)): return sum(visit(x) for x in obj)
        return 0
    return visit(value)


def _q(xs, q):
    if not xs: return None
    values = sorted(xs); p = (len(values)-1)*q; lo = math.floor(p); hi = math.ceil(p)
    return values[lo] + (values[hi]-values[lo])*(p-lo)


def summarize(events, tokens, requests=()):
    output = []
    for method in METHODS:
        for stage in ('first', 'corrected'):
            for period in ('all', 'early', 'late'):
                for layer in ('all', *LAYERS):
                    rows = [r for r in events if r['kind'] == 'main' and r['method'] == method
                            and r['stage'] == stage and (layer == 'all' or int(r['layer']) == layer)
                            and (period == 'all' or r['token_period'] == period)]
                    vals = [float(r['total_ms']) for r in rows]
                    output.append({'method': method, 'stage': stage, 'layer': layer, 'token_period': period, 'n_events': len(vals),
                        'mean_ms': statistics.mean(vals) if vals else None, 'p50_ms': _q(vals, .5), 'p95_ms': _q(vals, .95)})
        for period in ('all', 'early', 'late'):
            rows = [r for r in tokens if r['kind'] == 'main' and r['method'] == method and (period=='all' or r['token_period']==period)]
            vals = [float(r['token_wall_ms']) for r in rows]
            output.append({'method': method, 'stage': 'both_token_wall', 'layer': 'all', 'token_period':period, 'n_events': len(vals),
                           'mean_ms': statistics.mean(vals) if vals else None, 'p50_ms': _q(vals, .5), 'p95_ms': _q(vals, .95)})
        vals = [float(r['request_wall_ms']) for r in requests if r['kind']=='main' and r['method']==method]
        output.append({'method': method, 'stage': 'request_wall', 'layer': 'all', 'token_period':'all', 'n_events':len(vals),
                       'mean_ms':statistics.mean(vals) if vals else None,'p50_ms':_q(vals,.5),'p95_ms':_q(vals,.95)})
    return output


def run(job):
    import torch
    from . import history_full_accuracy as prior
    from . import local_cross_layer_index as index_source
    output = Path(job['output_dir']).resolve(); lease = job['lease_path']; limit = job.get('result_limit_bytes', LIMIT)
    if limit != LIMIT or job.get('seed', 17) != 17: raise ValueError('Frozen budget or seed differs')
    mode = job.get('mode', 'run')
    if mode not in ('smoke', 'run'): raise ValueError('Expected smoke or run')
    started = time.perf_counter(); check_lease(lease); v2_budget(64 << 20, limit_bytes=limit)
    pre = read_json(job['source_precheck_path'])
    chosen = pre['timing_request_ids']
    if pre.get('passed') is not True or len(chosen) != 5 or len(set(chosen)) != 5:
        raise ValueError('Original fixed five-request precheck is required')
    if mode == 'run':
        equi = read_json(output/'equivalence'/'complete.json')
        accuracy = read_json(output/'accuracy'/'complete.json')
        if not equi.get('passed') or equi.get('requests') != 50 or not accuracy.get('passed') or accuracy.get('requests') != 50:
            raise ValueError('All-request equivalence and accuracy must complete before timing')
        if accuracy['equivalence_sha256'] != sha_file(output/'equivalence'/'complete.json'):
            raise ValueError('Accuracy belongs to a different equivalence receipt')
    source_start = time.perf_counter()
    _, records, gate, _, binding = prior._source(job)
    load_seconds = time.perf_counter()-source_start
    identity = digest({'source': binding, 'index_sha256': sha_file(index_source.__file__),
                       'implementation_sha256': sha_file(__file__), 'precheck_sha256': sha_file(job['source_precheck_path']),
                       'methods': METHODS, 'layers': LAYERS, 'rounds': 3, 'warmup': 8, 'consumer': 'cpu'})
    if mode == 'run':
        smoke = read_json(output/'replay'/'smoke'/'complete.json')
        if not smoke.get('passed') or smoke.get('identity') != identity:
            raise ValueError('Timing smoke must pass with this exact code and inputs')
    memory_before = _rss_bytes(); build_start = time.perf_counter()
    shared = SharedLocalIndex(records, gate, layers=LAYERS, lease_path=lease)
    build_seconds = time.perf_counter()-build_start; byid = {str(r['id']): r for r in records}
    source_bytes = sum(v.numel()*v.element_size() for r in records for v in r.values() if isinstance(v,torch.Tensor))
    key_bytes = _array_bytes(shared.keys)
    base = output/'replay'; base.mkdir(parents=True, exist_ok=True)
    all_events, all_tokens, all_requests, setup = [], [], [], []
    with torch.inference_mode():
        for ix, rid in enumerate(chosen[:1] if mode == 'smoke' else chosen):
            folder = base/('smoke' if mode == 'smoke' else 'requests')
            if mode == 'run': folder = folder / f'{ix:04d}_{hashlib.sha256(rid.encode()).hexdigest()[:12]}'
            if (folder/'complete.json').is_file():
                receipt = read_json(folder/'complete.json')
                if not receipt.get('passed') or receipt.get('identity') != identity or receipt.get('request_id') != rid:
                    raise ValueError('Existing timing receipt has a different identity')
                for name, expected in receipt['outputs'].items():
                    if sha_file(folder/name) != expected: raise ValueError('Committed timing output changed')
                if mode == 'smoke': return receipt
                all_events += _read_csv(folder/'events.csv'); all_tokens += _read_csv(folder/'tokens.csv')
                all_requests += _read_csv(folder/'requests.csv'); setup += read_json(folder/'setup.json')
                continue
            rec = byid[rid]; other = [r for r in records if str(r['id']) != rid]
            predictors, request_setup = {}, []
            for method in ('baseline', 'old_local'):
                t = time.perf_counter()
                predictors[method] = CausalPredictor(other, gate, 'baseline' if method == 'baseline' else 'space',
                                                     rec, layers=LAYERS, lease_path=lease)
                # Construction remains lease-checked. During the timed replay,
                # the common outer loop checks the real lease once per token;
                # the independent guard still revokes the whole container.
                # Do not charge the old method a disk read on every event.
                predictors[method].lease_path = None
                request_setup.append({'request_id': rid, 'method': method, 'index_build_seconds': time.perf_counter()-t})
            t = time.perf_counter(); view = shared.for_request(rec, capacity=int(rec['a'].shape[0]))
            packed_bytes = _array_bytes(view.offline); online_bytes = _array_bytes(view.online)
            cache_upper = (len(view.offline_coordinates) + int(rec['a'].shape[0])) * 4
            del view
            request_setup.append({'request_id': rid, 'method': 'optimized_local',
                                  'offline_request_pack_seconds': time.perf_counter()-t,
                                  'offline_packed_array_bytes':packed_bytes,'online_preallocated_array_bytes':online_bytes,
                                  'one_event_attention_score_cache_upper_bound_bytes':cache_upper,
                                  'excluded_request_ids': sorted(str(r['id']) for r in records if r['document_group']==rec['document_group'])})
            erows, trows, reqrows = [], [], []
            for method in METHODS:
                t = time.perf_counter()
                replay(rec, gate, method, shared=shared, old_runtime=predictors.get(method),
                       round_id=-1, kind='warmup', steps=8, lease_path=lease)
                next(s for s in request_setup if s['method']==method)['warmup_seconds'] = time.perf_counter()-t
            for method in METHODS:
                e, _, elapsed = replay(rec, gate, method, shared=shared, old_runtime=predictors.get(method),
                                       round_id=-1, kind='profile', steps=8, profile=True, lease_path=lease)
                erows.extend(e); reqrows.append({'request_id':rid,'method':method,'round':-1,'kind':'profile','request_wall_ms':elapsed})
            for round_id in range(1 if mode == 'smoke' else 3):
                for method in METHODS[round_id:] + METHODS[:round_id]:
                    e, t, elapsed = replay(rec, gate, method, shared=shared, old_runtime=predictors.get(method),
                                           round_id=round_id, kind='main', steps=8 if mode=='smoke' else None, lease_path=lease)
                    erows.extend(e); trows.extend(t)
                    reqrows.append({'request_id':rid,'method':method,'round':round_id,'kind':'main','request_wall_ms':elapsed})
            check_lease(lease); v2_budget(32 << 20, limit_bytes=limit)
            folder.parent.mkdir(parents=True, exist_ok=True)
            staging = folder.parent/('.'+folder.name+'.'+uuid.uuid4().hex+'.partial'); staging.mkdir()
            try:
                _csv(staging/'events.csv', erows); _csv(staging/'tokens.csv', trows); _csv(staging/'requests.csv', reqrows)
                atomic_json(staging/'setup.json', request_setup)
                names = ('events.csv','tokens.csv','requests.csv','setup.json')
                receipt = {'passed':True,'identity':identity,'request_id':rid,'consumer':'cpu',
                           'outputs':{name:sha_file(staging/name) for name in names},'completed_at':now()}
                check_lease(lease); atomic_json(staging/'complete.json', receipt)
                staging.replace(folder)
            finally:
                if staging.exists(): shutil.rmtree(staging)
            all_events += erows; all_tokens += trows; all_requests += reqrows; setup += request_setup
            if mode == 'smoke': return receipt
    v2_budget(32 << 20, limit_bytes=limit)
    _csv(base/'timing_events.csv', all_events); _csv(base/'timing_tokens.csv', all_tokens)
    _csv(base/'timing_requests.csv', all_requests); _csv(base/'timing_summary.csv', summarize(all_events, all_tokens, all_requests))
    atomic_json(base/'setup_and_memory.json', {'input_load_and_gate_seconds':load_seconds,
        'shared_index_build_seconds':build_seconds,'raw_history_tensor_bytes':source_bytes,
        'shared_three_key_and_validity_array_bytes':key_bytes, 'rss_before_index_bytes':memory_before,
        'rss_after_bytes':_rss_bytes(), 'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(), 'sample_request_ids':chosen,
        'rounds':3, 'warmup_steps':8, 'consumer':'cpu', 'route_mode':'native', 'setup':setup,
        'token_wall_measurement':'Includes lightweight in-memory event bookkeeping; no truth checks or I/O in hot path.',
        'lease_measurement':'Common real lease checked once per replay token; old per-event lease reads suppressed only for timing. External guard remains active.',
        'profile_measurement':'Separate eight-token instrumented pass; CPU/GPU operations may overlap. Optimized GPU transfer events are unmeasured; CPU transfer submission is recorded.',
        'elapsed_seconds_before_final_receipt':time.perf_counter()-started})
    names = ('timing_events.csv','timing_tokens.csv','timing_requests.csv','timing_summary.csv','setup_and_memory.json')
    receipt = {'passed':True,'identity':identity,'requests':len(chosen),'rounds':3,
               'outputs':{name:sha_file(base/name) for name in names},'completed_at':now()}
    check_lease(lease); atomic_json(base/'complete.json', receipt); return receipt


def main():
    import argparse
    parser = argparse.ArgumentParser(); parser.add_argument('--job', required=True)
    args = parser.parse_args()
    try: run(read_json(args.job))
    except BusinessBusy: raise SystemExit(75)


if __name__ == '__main__': main()
