"""Independent readback for the same-layout expert H2D submission CPU-prefetch experiment.

No model/CUDA initialization and no experiment are triggered on import. The
report accepts only completed, released phases and actual committed requests.
GPU event brackets and CPU acquire calls are not summed into a causal decode
cost; the independently measured request/decode wall clocks remain primary.
"""
from pathlib import Path
import collections
import csv
import gzip
import hashlib
import struct
import json
import math
import random
import statistics

from .common import atomic_json, now, read_json, sha_file

ARMS = ('demand','demand_new','prefetch','prefetch_new')
PREDICT = ('prefetch','prefetch_new')
BUDGET = {'prefetch':3,'prefetch_new':3}
CAPACITY = {'prefetch':2,'prefetch_new':2}
TARGETS = tuple(range(2, 27))
EXPERT_BYTES = 17_301_504
OLD = Path('/opt/moe/data/results/deepseek_oneahead_top3_v1')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def quantile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered)-1)*p
    left = int(position)
    right = min(left+1, len(ordered)-1)
    return ordered[left] + (ordered[right]-ordered[left])*(position-left)


def latency(values):
    return dict(mean=statistics.mean(values) if values else None,
                p50=quantile(values, .5), p95=quantile(values, .95),
                p99=quantile(values, .99), maximum=max(values) if values else None)


def paired_interval(differences, *, repeats=2000, seed=17):
    require(bool(differences), 'Cannot bootstrap missing requests as zero')
    require(all(math.isfinite(x) for x in differences), 'Nonfinite paired value')
    rng = random.Random(seed)
    draws = sorted(statistics.mean(rng.choices(differences, k=len(differences)))
                   for _ in range(repeats))
    # Match the experiment's existing 2,000-draw empirical percentile rule.
    return statistics.mean(differences), draws[int(.025*repeats)-1], draws[int(.975*repeats)-1]



def balanced_positions(trials):
    """Check actual serial order from immutable first-prefill-copy timestamps."""
    blocks = collections.defaultdict(list)
    for row in trials:
        blocks[row['id'],row['round']].append(row)
    positions = collections.defaultdict(list)
    for (rid,repeat),rows in blocks.items():
        require(len(rows) == 4 and {r['method'] for r in rows} == set(ARMS),
                'Unbalanced or incomplete four-method block')
        require(len({r['first_copy_submit_ns'] for r in rows}) == 4,
                'Actual method order cannot be resolved')
        for position,row in enumerate(sorted(rows,key=lambda r:r['first_copy_submit_ns'])):
            row['execution_position'] = position
            positions[rid,row['method']].append(position)
    require(all(len(p) == 4 and set(p) == {0,1,2,3} for p in positions.values()),
            'Each method must occupy all four execution positions per request')
    return len(positions)

def _read(path, inputs):
    path = Path(path)
    inputs[str(path)] = sha_file(path)
    with gzip.open(path, 'rt') as file:
        return json.load(file)


def validate_request(r, *, steps, arm, reference):
    """Inspect raw event coverage and reconcile physical copies independently."""
    require(r['method'] == arm and arm in ARMS, 'Unexpected method')
    require(r['decode_steps'] == steps and r['expert_slots'] == 310,
            'Wrong decode extent or physical cache layout')
    require(r.get('resident_layer1') is True, 'Resident layout not recorded')
    require(len(r['generated_token_ids']) == steps+1, 'Prefill token counted as decode')
    require(all(t['completion_event_count'] == 2 for t in r['transfers']),
            'Transfer instrumentation differs')
    require(not any(t['layer'] == 1 for t in r['transfers']),
            'Resident layer was copied during the request')
    sc = r['shared_copy']
    require(sc['prepared_batches'] == 26*steps and sc['prepared_leases'] == 156*steps,
            'Native expert batch coverage differs')
    require(sc['shared_computed_once'] and sc['original_expert_order'] and sc['original_final_addition'],
            'Shared/routed numerical contract changed')
    require(r.get('demand_diagnostics_enabled') is False,
            'All cache benchmark arms must use the thin diagnostic path')
    require(r.get('cache_fast_enabled') is True,
            'Fast cache path marker does not match the method')
    newer=arm.endswith('_new')
    require(r.get('native_h2d_enabled') is newer and r.get('idempotent_transfer_finish') is newer,
            'Wrong H2D/finish variant markers')
    if newer:
        transfer=r['native_h2d']
        require(transfer['enabled'] and transfer['copier_handles']==1
                and transfer['submissions']==len(r['transfers'])
                and transfer['completion_event_count']==2
                and transfer['new_GPU_or_pinned_storage_bytes']==0,'Native H2D coverage differs')
    require(r.get('prefetch_score_order') is (not arm.startswith('demand')),'Wrong full6 transport order flag')
    require(r.get('prediction_distance')==(None if arm.startswith('demand') else 2 if arm.startswith('two') else 1),
            'Wrong declared prediction horizon')
    if arm in PREDICT:
        normal=r['queue']['inputs']
        require(normal['d2h_packets']==26*steps and normal['d2h_logical_vectors']==53*steps
                and normal['d2h_input_bytes']==217088*steps,'Normal incremental D2H coverage changed')
        optimized=True
        require(r.get('light_producer_enabled') is optimized,'Incorrect producer optimization marker')
        if optimized:
            pf=r['serial_prefill']
            require(pf['requests']==1 and pf['decode_transitions']==1
                    and pf['new_GPU_or_pinned_storage_bytes']==0
                    and pf['native_cache_callbacks_unchanged'] is True,'Prefill specialization did not execute')
            require(normal['light_native_snapshot'] and normal['light_static_packets'],
                    'Light source/packet publication did not execute')
            stats=r['cache_stats']
            require(stats['serial_prefill_acquires']>0 and stats['serial_prefill_misses']>0
                    and stats['serial_prefill_decode_transitions']==1,'Missing actual prefill counters')
        if arm.startswith('two'):
            first=r['queue']['first_inputs']
            require(first['packets']==steps and first['bytes']==12288*steps,'Source0 D2H coverage changed')
            extra=r['source0_direct_inputs']
            require(extra['vectors_per_token']==56 and extra['first_packets']==steps
                    and extra['first_d2h_bytes']==12288*steps,'Source0 direct shim did not execute')
            require(normal['retained_native_payload_bound_bytes']==64*56*4096,'Source0 borrowed bound differs')
    require(all(d.get('state_before_acquire') is None and d.get('acquire_wall_ns') is None
                and d.get('prefetch_origin') is None for d in r['demand_events']),
            'Reconstructed native-ID rows contain fabricated diagnostic measurements')
    native = r['native_expert_ids']
    require(isinstance(native,list) and len(native) == steps,
            'Actual captured native-ID token extent differs')
    flattened = []
    for token in native:
        require(isinstance(token,list) and len(token) == 26, 'Actual captured native layer extent differs')
        for experts in token:
            require(isinstance(experts,list) and len(experts) == 6 and len(set(experts)) == 6
                    and all(type(e) is int and 0 <= e < 64 for e in experts),
                    'Actual captured native Top6 IDs invalid')
            flattened.extend(experts)
    actual_sha = hashlib.sha256(struct.pack('<'+str(len(flattened))+'q',*flattened)).hexdigest()
    require(actual_sha == r['native_expert_sha256'], 'Actual captured native-ID payload SHA differs')
    require(all(d['phase'] == 'decode' and d.get('source',r.get('demand_events_source')) == 'actual_native_gate_after_timing'
                for d in r['demand_events']), 'Native-ID reconstruction source is unrecorded')
    truth = collections.defaultdict(set)
    native_ids_rows = collections.Counter()
    for d in r['demand_events']:
        if d['phase'] == 'decode':
            key = d['step'], d['layer']
            native_ids_rows[key] += 1
            truth[key].add(d['expert'])
    native_keys = {(t, ell) for t in range(steps) for ell in range(1, 27)}
    require(set(truth) == native_keys and all(native_ids_rows[k] == 6 and len(truth[k]) == 6 for k in native_keys),
            'Native Top6 ID rows missing, duplicated, or joined across tokens')
    require(all(truth[t,ell] == set(native[t][ell-1]) for t,ell in native_keys),
            'Native ID rows disagree with the actual captured GPU route')
    for c in r['transfers']:
        if c['phase'] == 'decode' and c['kind'] == 'demand':
            require(c['expert'] in truth.get((c['step'],c['layer']),set()), 'Demand copy not requested by native Top6')
    pred = {(p['step'], p['layer']): p for p in r['prediction_events']}
    gate = {(g['step'], g['target']): g for g in r['gate_events']}
    require(len(pred) == len(r['prediction_events']) and len(gate) == len(r['gate_events']),
            'Duplicate prediction or Gate target')
    expected = {(t, ell) for t in range(steps) for ell in TARGETS}
    prefetch = collections.defaultdict(list)
    for c in r['transfers']:
        require(c['phase'] in ('prefill', 'decode') and c['kind'] in ('demand', 'prefetch'),
                'Unknown transfer scope')
        if c['kind'] == 'prefetch':
            require(c['phase'] == 'decode', 'Prefill prefetch introduced')
            key = c['step'], c['layer']
            require(key in expected, 'Copy has no legal forecast target')
            prefetch[key].append(c)
    if arm not in PREDICT:
        require(not pred and not gate and not prefetch, 'Demand baseline executes predictor or prefetch')
        return dict(reference_checks=0, truth=truth)
    require(set(pred) == expected and set(gate) == expected, 'Prediction target coverage changed')
    pipeline = r['prefetch_pipeline']
    require(pipeline['capacity'] == CAPACITY[arm], 'Incorrect prefetch pipeline capacity')
    observed = pipeline['observed_max_inflight']
    require(type(observed) is int and 0 <= observed <= CAPACITY[arm],
            'Prefetch queue exceeded its bounded in-flight capacity')
    for key, p in pred.items():
        want = reference[key]
        require(len(p['ids']) == 6 and len(set(p['ids'])) == 6,
                'Forecast no longer preserves the full Top6')
        require(p['candidate'] == want['candidate'] and p['fallback_reason'] == want['fallback_reason']
                and set(p['ids']) == set(want['predicted_experts']),
                'Candidate, fallback or forecast IDs changed from old CPU reference')
        if arm.startswith('two'):
            require(p.get('distance')==2 and p.get('source_layer')==key[1]-2,'Fake one-layer boundary inside twoahead')
        g = gate[key]
        require(tuple(g['ranked_prediction_ids']) == tuple(p['ids']), 'Score order lost before scheduling')
        require(g.get('prefetch_top_k') == BUDGET[arm], 'Incorrect prediction rank budget')
        require(set(g['predicted_ids']) == set(p['ids']), 'Gate record forecast identity changed')
        chosen = set(p['ids'][:BUDGET[arm]])
        started = {int(e) for e, action in g['actions'].items() if action == 'started'}
        copies = prefetch.get(key, [])
        require(len(started) <= BUDGET[arm] and started <= chosen, 'Copy outside the score-ranked prediction budget')
        actual_order=[x['expert'] for x in sorted(copies,key=lambda x:x['submit_ns'])]
        wanted_order=([e for e in p['ids'] if e in started] if not arm.startswith('demand') else sorted(started))
        require(actual_order==wanted_order,'Physical H2D ordering differs from the declared all-six policy')
        require(len(copies) == len(started) and {x['expert'] for x in copies} == started,
                'Physical prefetch copies do not match started actions exactly')
        require(all(g['actions'].get(str(e), g['actions'].get(e)) == 'outside_budget' for e in p['ids'][BUDGET[arm]:]),
                'Unselected ranks were backfilled or scheduled')
        require(p['enqueued_ns'] <= p['worker_started_ns'] <= p['cpu_result_ready_ns'],
                'CPU result timing is not causal')
    return dict(reference_checks=len(pred), truth=truth)


def _write(root, name, rows):
    require(bool(rows), 'Missing rows for '+name)
    path = root/'report'/name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report():
    # Parent module is deliberately imported only after an explicit invocation.
    from .prefetch_h2d_bench import ROOT, EX, config, budget, prediction_reference
    from .speculating_experts import usable
    cfg = config()
    require(tuple(cfg['formal']['arms']) == ARMS, 'Frozen arms changed')
    inputs = {}
    for phase in ('audit','smoke','profile','timing'):
        receipt_path = ROOT/'receipts'/(phase+'.json')
        proof = read_json(receipt_path)
        output = ROOT/'phases'/(phase+'.json')
        require(proof['passed'] and proof['identity'] == cfg['identity']
                and proof['output_sha256'] == sha_file(output), 'Unsealed phase: '+phase)
        require(usable(Path(proof['attempt']), phase in ('smoke','profile','timing')), 'Worker exit/release unverified: '+phase)
        inputs[str(receipt_path)] = sha_file(receipt_path)
        inputs[str(output)] = sha_file(output)
    for path, expected in {**cfg['sources'], **cfg.get('retained', {})}.items():
        require(sha_file(path) == expected, 'Frozen source changed: '+path)
    # Old timing values are never used for performance. Only immutable native
    # outputs provide an independent generation/routing reference.
    old_manifest_path = OLD/'independent_verification.json'
    old_manifest = read_json(old_manifest_path)
    require(old_manifest['passed'], 'Old native reference was not verified')
    inputs[str(old_manifest_path)] = sha_file(old_manifest_path)
    old_native = {}
    for path in sorted((OLD/'timing/requests').glob('*_demand.json.gz')):
        require(old_manifest['inputs'].get(str(path)) == sha_file(path), 'Old native reference changed')
        value = _read(path, inputs)
        old_native.setdefault(value['id'], value)
    old_smoke = {}
    for path in sorted((OLD/'smoke').glob('*_demand.json.gz')):
        require(old_manifest['inputs'].get(str(path)) == sha_file(path), 'Old smoke reference changed')
        value = _read(path, inputs)
        old_smoke[value['id']] = value
    require(len(old_native) == 5 and len(old_smoke) == 2, 'Fixed old request list changed')
    references = {arm:{rid:prediction_reference(arm,rid) for rid in old_native} for arm in ARMS}
    trials, layer_trials, latency_rows, smoke_rows = [], [], [], []
    native = collections.defaultdict(set)
    checked = collections.Counter()
    for phase, expected_count, steps in (('smoke',8,8),('timing/requests',80,64)):
        paths = sorted((ROOT/phase).glob('*.json.gz'))
        require(len(paths) == expected_count, 'Incomplete '+phase)
        unique = set()
        for path in paths:
            r = _read(path, inputs)
            rid, arm = r['id'], r['method']
            require(rid in old_native, 'Unknown fixed request')
            key = (rid, arm) if phase == 'smoke' else (r['round'], rid, arm)
            require(key not in unique, 'Duplicate request trial')
            unique.add(key)
            proof = validate_request(r, steps=steps, arm=arm, reference=references[arm][rid])
            checked[phase] += proof['reference_checks']
            expected = old_smoke[rid] if phase == 'smoke' else old_native[rid]
            require(r['generated_token_ids'] == expected['generated_token_ids']
                    and r['stop_reason'] == expected['stop_reason']
                    and r['native_expert_sha256'] == expected['native_expert_sha256'],
                    'Real native generation, stop or routes changed')
            prefill_sequence=lambda value:[(t['layer'],t['expert'],t['kind']) for t in value['transfers'] if t['phase']=='prefill']
            require(prefill_sequence(r)==prefill_sequence(expected),
                    'Prefill physical copy sequence differs from retained native LRU')
            if phase == 'smoke':
                if arm.startswith('two'):require(r['queue']['source_residual_checks']==26*steps,'Missing real source0/ordinary residual audits')
                require(r['audit_checks'] == (200 if arm in PREDICT else 0), 'Smoke state audits incomplete')
                smoke_rows.append(dict(id=rid, method=arm, decode_steps=steps,
                    prediction_state_checks=r['audit_checks'],
                    shared_bitwise_checks=r['shared_copy']['bitwise_shared_checks'], passed=True))
                continue
            require(r['round'] in (0,1,2,3), 'Unexpected timing repeat')
            native[rid].add((tuple(r['generated_token_ids']), r['stop_reason'], r['native_expert_sha256']))
            decode_copies = [t for t in r['transfers'] if t['phase'] == 'decode']
            prefill_copies = [t for t in r['transfers'] if t['phase'] == 'prefill']
            require(bool(prefill_copies), 'Actual request order needs first prefill copy timestamps')
            row = dict(id=rid, method=arm, round=r['round'], decode_steps=steps,
                first_copy_submit_ns=min(t['submit_ns'] for t in prefill_copies),
                demand_diagnostics_enabled=r['demand_diagnostics_enabled'],
                cache_fast_enabled=r['cache_fast_enabled'],
                prefetch_capacity=0 if arm not in PREDICT else r['prefetch_pipeline']['capacity'],
                prefetch_observed_max_inflight=0 if arm not in PREDICT else r['prefetch_pipeline']['observed_max_inflight'],
                request_ms=r['request_ms'], decode_ms=r['decode_ms'],
                decode_ms_per_token=r['decode_ms']/steps, prefill_ms=r['prefill_ms'],
                text_ready_ms=r['text_ready_ms'], tail_ms=r['tail_drain_ms'],
                demand=sum(t['kind'] == 'demand' for t in decode_copies),
                prefetch=sum(t['kind'] == 'prefetch' for t in decode_copies), copies=len(decode_copies),
                decode_copy_bytes=len(decode_copies)*EXPERT_BYTES, prefill_copies=len(prefill_copies),
                gpu_allocated_bytes=r['gpu_allocated_bytes'], gpu_reserved_bytes=r['gpu_reserved_bytes'],
                gpu_peak_allocated_bytes=r['gpu_peak_allocated_bytes'], gpu_peak_reserved_bytes=r['gpu_peak_reserved_bytes'])
            trials.append(row)
            by_layer = collections.defaultdict(list)
            for p in r['prediction_events']:
                by_layer[p['layer']].append(p)
            for ell in range(1, 27):
                copies = [c for c in decode_copies if c['layer'] == ell]
                predictions = by_layer[ell]
                values = [(p['cpu_result_ready_ns']-p['enqueued_ns'])/1e6 for p in predictions]
                queue = [(p['worker_started_ns']-p['enqueued_ns'])/1e6 for p in predictions]
                layer_trials.append(dict(id=rid, method=arm, round=r['round'], layer=ell,
                    prediction_events=len(predictions), demand=sum(c['kind'] == 'demand' for c in copies),
                    prefetch=sum(c['kind'] == 'prefetch' for c in copies), copies=len(copies),
                    cpu_ready_ms_mean=statistics.mean(values) if values else None,
                    cpu_queue_ms_mean=statistics.mean(queue) if queue else None,
                    cpu_ready_ms_p50=quantile(values, .5), cpu_ready_ms_p95=quantile(values, .95)))
                for p in predictions:
                    latency_rows.append(dict(id=rid, method=arm, round=r['round'], step=p['step'], layer=ell,
                        cpu_ready_ms=(p['cpu_result_ready_ns']-p['enqueued_ns'])/1e6,
                        queue_ms=(p['worker_started_ns']-p['enqueued_ns'])/1e6))
    require(checked['timing/requests'] == 64000 and checked['smoke'] == 800, 'Incomplete reference checks')
    require(len(native) == 5 and all(len(v) == 1 for v in native.values()), 'Native identity differs between methods')
    require(balanced_positions(trials) == 20, 'Incomplete actual-order audit')
    _write(ROOT, 'smoke_checks.csv', smoke_rows)
    _write(ROOT, 'timing_trials.csv', trials)
    _write(ROOT, 'layer_trials.csv', layer_trials)
    _write(ROOT, 'pipeline_trials.csv', [{k:r[k] for k in ('id','method','round','prefetch_capacity','prefetch_observed_max_inflight')} for r in trials])
    # Aggregate repeats within each request first. Different tokens/layers and
    # the four repeated runs never become independent bootstrap subjects.
    numeric = [k for k in trials[0] if k not in ('id', 'method', 'round','first_copy_submit_ns','execution_position','demand_diagnostics_enabled','cache_fast_enabled')]
    by_request = []
    for rid in sorted(native):
        for arm in ARMS:
            part = [r for r in trials if r['id'] == rid and r['method'] == arm]
            require(len(part) == 4, 'Missing repeated measurement')
            by_request.append(dict(id=rid, method=arm,
                **{k: statistics.mean(r[k] for r in part) for k in numeric}))
    summary = [dict(method=arm,
        **{k: statistics.mean(r[k] for r in by_request if r['method'] == arm) for k in numeric}) for arm in ARMS]
    paired = []
    for a,b in (('demand_new','demand'),('prefetch','demand'),('prefetch_new','demand_new'),('prefetch_new','demand'),('prefetch_new','prefetch'),('prefetch','demand_new')):
        for metric in ('request_ms', 'decode_ms_per_token', 'copies', 'demand', 'prefetch', 'tail_ms'):
            diffs = [next(x[metric] for x in by_request if x['id'] == rid and x['method'] == a)
                     - next(x[metric] for x in by_request if x['id'] == rid and x['method'] == b) for rid in sorted(native)]
            mean, lo, hi = paired_interval(diffs)
            paired.append(dict(candidate=a, reference=b, metric=metric, difference=mean, low=lo, high=hi,
                requests=5, repeats_within_request=4, bootstrap_repeats=2000, seed=17))
    layers = []
    for arm in ARMS:
        for ell in range(1,27):
            rows = [r for r in layer_trials if r['method'] == arm and r['layer'] == ell]
            layer_numeric = [k for k in rows[0] if k not in ('id','method','round','layer')]
            request_means = {rid: {k: statistics.mean(r[k] for r in rows if r['id'] == rid)
                                  if any(r[k] is not None for r in rows if r['id'] == rid) else None
                                  for k in layer_numeric} for rid in native}
            layers.append(dict(method=arm, layer=ell, **{k: statistics.mean(v[k] for v in request_means.values())
                if any(v[k] is not None for v in request_means.values()) else None for k in layer_numeric}))
    predictor = []
    for arm in PREDICT:
        values = [r['cpu_ready_ms'] for r in latency_rows if r['method'] == arm]
        queues = [r['queue_ms'] for r in latency_rows if r['method'] == arm]
        predictor.append(dict(method=arm, events=len(values),
            **{'cpu_ready_ms_'+k:v for k,v in latency(values).items()},
            **{'cpu_queue_ms_'+k:v for k,v in latency(queues).items()},
            boundary='task enqueue through CPU ID delivery; includes queue, real-input completion waits and D2H preparation; not GPU-input-ready latency or pure mathematics'))
    for name, rows in (('timing_by_request.csv',by_request), ('timing_summary.csv',summary),
                       ('paired.csv',paired), ('layer_summary.csv',layers), ('predictor_summary.csv',predictor)):
        _write(ROOT,name,rows)
    # Preserve compact per-event CPU wall/queue information; no activations or
    # similarity matrices are duplicated by this report.
    _write(ROOT, 'predictor_events.csv', latency_rows)
    quality_path=ROOT.parent/'deepseek_twoahead_resident_v1/accuracy/summary.json';quality=read_json(quality_path);inputs[str(quality_path)]=sha_file(quality_path)
    require(quality['passed'] and quality['events']==80000,'Incomplete historical forecast reference')
    copy_proof_path=ROOT/'smoke/native_h2d_bitwise.json';copy_proof=read_json(copy_proof_path);inputs[str(copy_proof_path)]=sha_file(copy_proof_path)
    require(copy_proof['passed'] and len(copy_proof['cases'])==3
            and all(x['bitwise_equal'] and x['parts']==2 and x['bytes']==EXPERT_BYTES for x in copy_proof['cases']),
            'Native complete-payload bitwise checks missing')
    profile_rows=[];expert_rows=[];expert_counters=[]
    for arm in ARMS:
        value=_read(ROOT/'profile'/(arm+'.json.gz'),inputs)
        require(value['method']==arm and value['decode_steps']==64,'Incomplete separate tail diagnostic')
        for name,part in value['tail_profile_summary'].items():
            profile_rows.append(dict(method=arm,label=name,**part))
        submit=value['expert_submit_profile']
        require(submit['diagnostic_only'] and submit['retained_per_copy_rows']==0,'Wrong submit profiling scope')
        require(submit['counters']['successful_submit_calls']==len(value['transfers']),'Diagnostic copy counts differ')
        expert_rows.extend(dict(method=arm,**row) for row in submit['metrics'])
        expert_counters.append(dict(method=arm,**submit['counters']))
    _write(ROOT,'tail_profile_summary.csv',profile_rows)
    _write(ROOT,'expert_submit_profile.csv',expert_rows)
    _write(ROOT,'expert_submit_counts.csv',expert_counters)
    memory = {}
    for phase in ('smoke','profile','timing'):
        p = ROOT/phase/'memory.json';memory[phase] = read_json(p);inputs[str(p)] = sha_file(p)
        require(memory[phase]['sampled_peak'] < 13_000_000_000, 'GPU sample target exceeded')
    setup = read_json(ROOT/'timing/setup.json');inputs[str(ROOT/'timing/setup.json')] = sha_file(ROOT/'timing/setup.json')
    atomic_json(ROOT/'report/setup_and_memory.json', dict(actual_setup=setup, gpu_sampling=memory,
        direct_input_lifetime=dict(common_original_gpu_arena_bytes=64*77*2048*2,
            maximum_retained_native_sources_bytes={arm:(0 if arm.startswith('demand') else 64*(56 if arm.startswith('two') else 53)*2048*2) for arm in ARMS}, borrowed_value_payload_copies=False,
            note='Borrowing keeps original activation storage alive; this can increase temporary GPU memory despite eliminating D2D copies. Inspect per-trial peaks instead of assuming no memory increase.'),
        demand_diagnostic_scopes={arm:'unmeasured: native IDs reconstructed after timer; state/acquire latency/origin remain None' for arm in ARMS},
        cpu_ram_measured=None, cpu_ram_reason='Per-request RSS/PSS sampling not present in this raw result schema; do not infer it from cgroup limits.',
        note='GPU sampled peak is not an instantaneous hard limit. RSS/PSS are not cgroup charge. Common resources retained for demand baseline.'))
    text = ['CPU一层Top3预取：专家H2D原生提交与收尾同轮对照','',
        '固定DeepSeek/GSM8K五题，各方法四轮；310专家槽、首层64专家常驻、其余分层LRU容量相同。',
        '用各请求首笔prefill物理复制提交时间核对实际轮换：每种方法在每题中恰好各占一次第1/2/3/4执行位置。',
        '全部预测组为CPU联合检索、gamma-only、提前一层，保留完整Top6预测；真实模型仍按原生Top6计算。',
        'demand/demand_new是LRU；prefetch/prefetch_new均为一层Top3，保留相同prefill和输入包装优化；new仅原生提交两笔H2D并复用完成证明。Top3不向低名次补位。',
        '所有预测组共同采用独立输入D2H流、原生输出借用、Gate hook合并及请求引用环清理；均保持原预测数学与候选定义。',
        '同一项搬运优化同时应用于LRU和预取；主要比较prefetch_new与demand_new，并保留原demand。不能只优化预取、弱化按需基线。',
        '首次两路查询和原逐次BF16残差加法不变；两笔H2D物理复制仍存在，不宣称带宽增加。必要收尾仍在完整请求计时内。',
        '这不是更换LRU替换策略、不增加专家槽或历史库，也不通过迁移历史/扩大GPU驻留获得收益。',
        '实际修改范围以冻结源码/配置为准，旧时间仅作背景，不参与本轮差值。','',
        '方法 | 完整请求ms | decode ms/Token | 按需复制/请求 | 预取复制/请求 | 总复制/请求']
    text += [f"{r['method']} | {r['request_ms']:.3f} | {r['decode_ms_per_token']:.3f} | {r['demand']:.3f} | {r['prefetch']:.3f} | {r['copies']:.3f}" for r in summary]
    q=quality['results']['main']
    text += ['',f"复用50题历史一层预测质量：Recall@6 {q['oneahead_recall']:.6%} / 完整命中 {q['oneahead_exact']:.6%}；本轮对照不改变预测数学，Top3只控制预取范围，真实模型和预测器仍输出完整Top6。"]
    text += ['','请求先平均四轮，再对五题等权；以下区间为2000次请求级配对bootstrap：']
    text += [f"{r['candidate']}−{r['reference']} {r['metric']}: {r['difference']:+.6f}, 95%CI[{r['low']:+.6f},{r['high']:+.6f}]" for r in paired]
    text += ['','任务入队至CPU收到ID的墙钟（含排队、等待真实输入与D2H，不是GPU输入真正就绪后的纯预测耗时，也不等同于decode增加值）：']
    text += [f"{r['method']}: mean {r['cpu_ready_ms_mean']:.6f}ms / P50 {r['cpu_ready_ms_p50']:.6f} / P95 {r['cpu_ready_ms_p95']:.6f} / max {r['cpu_ready_ms_maximum']:.6f}" for r in predictor]
    text += ['','结论：']
    for arm,reference_arm in (('prefetch','demand'),('prefetch_new','demand_new'),('prefetch_new','demand')):
        rows = {r['metric']:r for r in paired if r['candidate'] == arm and r['reference'] == reference_arm}
        wall, decode = rows['request_ms'],rows['decode_ms_per_token']
        text.append(f"{arm} 对 {reference_arm}: 完整请求"+('在本批条件下有下降证据' if wall['high'] < 0 else '尚未证实快于对应LRU')+
                    '；decode'+('在本批条件下有下降证据' if decode['high'] < 0 else '尚未证实快于对应LRU')+'。')
    text += ['', '每目标仅一次预测，候选/回退/完整Top6与旧CPU参考逐事件对齐；smoke额外核对BF16预测状态和真实分支。',
        '所有预测组使用相同一层完整Top6预测/两笔流水、预测截止和CPU ID交付终点；真实Top6路由不变。原生专家计算/累加顺序均保持原样；不启用上轮失败的重排。',
        '所有组的demand_events在计时后从真实捕获的GPU原生专家ID重建，不能当作热路径逐次cache查询的测量结果。',
        'pipeline_trials逐轮保存实际在途峰值；容量2不要求每轮实际达到2。',
        '两笔在途不等于两笔DMA实际重叠；本轮只做CPU提交诊断，未采集CUDA activity profiler，不宣称传输并行或GPU计算重叠。',
        'predictor_events的单次时延可互相重叠，不能相加当作整Token/整段墙钟或独占GPU阻塞。',
        '借用原生输出延长引用寿命：一层最多53×64×4096，两层56×64×4096；原公共GPU工作区及FirstInputs pinned存储共同驻留。新增source0实际传输成本纳入预测/请求计时。',
        'GPU allocated/reserved及峰值逐请求保留；CPU RSS/PSS若未采样则标为未测，不能用64GiB容器限额替代。',
        '本轮未另测就绪率及纯DMA时间，不从CPU submit或acquire时长推断专家是否及时就绪。',
        '五题仅支持本机固定条件下的对照，不作为跨请求分布泛化证明。']
    (ROOT/'report/RESULTS.txt').write_text('\n'.join(text)+'\n')
    (ROOT/'REPRODUCE.txt').write_text('cd /opt/moe/project\npython3 -m moe_am.prefetch_h2d_bench run\npython3 -m moe_am.prefetch_h2d_bench status\n')
    outputs = {str(p):sha_file(p) for p in sorted((ROOT/'report').glob('*')) if p.is_file()}
    value = dict(passed=True, at=now(), formal=80, smokes=8,
        formal_reference_checks=checked['timing/requests'], smoke_reference_checks=checked['smoke'],
        checks=sum(checked.values()), balanced_actual_positions_verified=True, summary=summary, paired=paired,
        inputs=inputs, outputs=outputs, resources=budget(), native_generation_routes_unchanged=True, captured_native_ids_sha_and_reconstructed_rows_verified=True,
        inferential_scope='5 independent request identities with four repeated runs, conditional on the fixed historical library')
    atomic_json(ROOT/'independent_verification.json',value)
    return dict(passed=True, checks=sum(checked.values()), formal=80, summary=summary,
                verification_sha256=sha_file(ROOT/'independent_verification.json'))
