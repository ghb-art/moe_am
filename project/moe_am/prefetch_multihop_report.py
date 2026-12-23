"""Read-only pilot selection and held-out system confirmation statistics.

Importing this file does not freeze configuration or launch a worker. Raw
compressed request/event files remain the audit source; only compact request,
layer and aggregate CSV tables are written by the explicit entry points.
"""
from pathlib import Path
import collections
import csv
import gzip
import hashlib
import json
import math
import random
import statistics
import struct

from .common import atomic_json, digest, now, read_json, sha_file

EXPERT_BYTES = 17_301_504
TARGETS = tuple(range(2, 27))
PERFORMANCE = ('request_ms', 'decode_ms_per_token', 'prefill_ms', 'text_ready_ms',
               'tail_ms', 'copies', 'demand', 'prefetch', 'copy_bytes',
               'cpu_ready_ms_mean', 'cpu_ready_ms_p95', 'cpu_queue_ms_mean',
               'cpu_queue_ms_p95', 'gpu_allocated_bytes', 'gpu_reserved_bytes',
               'gpu_peak_allocated_bytes', 'gpu_peak_reserved_bytes')
PAIRED_METRICS = ('request_ms', 'decode_ms_per_token', 'copies', 'demand', 'prefetch', 'tail_ms')


def require(value, message):
    if not value:
        raise ValueError(message)


def _mean(values):
    present = [v for v in values if v is not None]
    require(not present or len(present) == len(values), 'Partially missing metric cannot be averaged as complete')
    require(all(math.isfinite(v) for v in present), 'Nonfinite summary metric')
    return statistics.mean(present) if present else None


def quantile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    at = (len(ordered)-1)*p
    lo = int(at)
    hi = min(lo+1, len(ordered)-1)
    return ordered[lo]+(ordered[hi]-ordered[lo])*(at-lo)


def paired_interval(differences, *, repeats=2000, seed=17):
    require(bool(differences) and all(math.isfinite(x) for x in differences), 'Missing or nonfinite paired request')
    rng = random.Random(seed)
    boot = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(repeats))
    return statistics.mean(differences), boot[int(.025*repeats)-1], boot[int(.975*repeats)-1]


def aggregate_trials(rows, methods, request_ids, rounds):
    """Average repeats within each request, then weight requests equally."""
    expected = {(rid, method, repeat) for rid in request_ids for method in methods for repeat in range(rounds)}
    actual = [(r['id'], r['method'], r['round']) for r in rows]
    require(len(actual) == len(set(actual)) and set(actual) == expected, 'Missing, duplicate or unexpected request trial')
    request_rows = []
    for rid in request_ids:
        for method in methods:
            part = [r for r in rows if r['id'] == rid and r['method'] == method]
            require(len(part) == rounds, 'Incomplete request repeats')
            request_rows.append(dict(id=rid, method=method,
                **{name: _mean([r[name] for r in part]) for name in PERFORMANCE}))
    summary = [dict(method=method, requests=len(request_ids), repeats_per_request=rounds,
        **{name: _mean([r[name] for r in request_rows if r['method'] == method]) for name in PERFORMANCE})
        for method in methods]
    return request_rows, summary


def select_pilot(rows, arm_meta):
    """Predeclared exact tie order; no confidence interval or oracle selection."""
    methods = tuple(arm_meta)
    ids = sorted({r['id'] for r in rows})
    require(len(methods) == 13 and len(ids) == 5 and 'demand' in methods, 'Pilot must contain thirteen methods and five requests')
    request_rows, summary = aggregate_trials(rows, methods, ids, 1)
    candidates = []
    for row in summary:
        method = row['method']
        if method == 'demand':
            continue
        meta = arm_meta[method]
        require(meta['lead'] in (1,2,3,4) and meta['k'] in (3,4,6), 'Unknown pilot mechanism')
        candidates.append(dict(method=method, lead=meta['lead'], k=meta['k'],
            request_ms=row['request_ms'], decode_ms_per_token=row['decode_ms_per_token']))
    ranking = sorted(candidates, key=lambda r: (r['request_ms'], r['decode_ms_per_token'], -r['k'], r['lead'], r['method']))
    return dict(selected_arm=ranking[0]['method'], ranking=ranking,
        rule='Min request-equal complete request ms; exact tie min decode ms/Token; exact tie larger K; exact tie shorter lead; then method name',
        request_rows=request_rows, summary=summary)


def _read(path, inputs):
    path = Path(path)
    inputs[str(path)] = sha_file(path)
    return read_json(path)


def _zipped(path, inputs):
    path = Path(path)
    inputs[str(path)] = sha_file(path)
    with gzip.open(path, 'rt') as file:
        return json.load(file)


def _write(path, rows):
    require(bool(rows), 'Missing table rows: '+str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _configuration(root, inputs):
    require((root/'config.json').is_file(), 'Report must not create the first experiment configuration')
    cfg = _read(root/'config.json', inputs)
    original = dict(cfg)
    identity = original.pop('identity')
    require(digest(original) == identity, 'Frozen configuration identity differs')
    for path, expected in {**cfg['sources'], **cfg.get('retained', {})}.items():
        actual = sha_file(path)
        require(actual == expected, 'Frozen source changed: '+path)
        inputs[path] = actual
    return cfg


def _phases(root, cfg, phases, inputs):
    from .speculating_experts import usable
    for phase in phases:
        receipt = _read(root/'receipts'/(phase+'.json'), inputs)
        output_path = root/'phases'/(phase+'.json')
        output = _read(output_path, inputs)
        require(receipt['passed'] and output['passed'] and receipt['identity'] == output['identity'] == cfg['identity']
                and receipt['output_sha256'] == sha_file(output_path), 'Unsealed or changed stage: '+phase)
        require(usable(Path(receipt['attempt']), phase in ('smoke','pilot','timing')), 'Worker exit or resource release unverified: '+phase)


def _input_sets(parent, confirmation_path, cfg, inputs):
    pilot_path = parent/'inputs.json'
    pilot = _read(pilot_path, inputs)
    confirmation = _read(confirmation_path, inputs)
    require(sha_file(pilot_path) == cfg['inputs_sha256']
            and sha_file(confirmation_path) == cfg['confirmation_sha256'], 'Request manifest changed')
    before, after = pilot['requests'], confirmation['requests']
    require(len(before) == len(after) == 5 and len({v['id'] for v in before+after}) == 10,
            'Pilot and confirmation request identities overlap')
    require([r['id'] for r in after] == confirmation['request_ids'], 'Confirmation manifest order differs')
    groups = []
    for items in (before, after):
        own = set()
        for item in items:
            meta = _read(item['metadata_path'], inputs)
            require(sha_file(item['metadata_path']) == item['metadata_sha256'] and meta['passed']
                    and meta['id'] == item['id'] and meta['input_ids'] == item['input_ids'], 'Original request metadata/input IDs differ')
            own.add(meta['document_group'])
        require(len(own) == 5, 'Repeated document group in timing requests')
        groups.append(own)
    require(groups[0].isdisjoint(groups[1]), 'Pilot and confirmation document groups overlap')
    return before, after


def _truth(item, inputs):
    """Read original int64 native labels without importing Torch/model code."""
    path = Path(item['trace_path'])
    inputs[str(path)] = sha_file(path)
    require(inputs[str(path)] == item['trace_sha256'], 'Original native trajectory SHA differs')
    meta = _read(item['metadata_path'], inputs)
    require(inputs[item['metadata_path']] == item['metadata_sha256'], 'Original native metadata SHA differs')
    with path.open('rb') as file:
        raw_size = file.read(8)
        require(len(raw_size) == 8, 'Safetensors header is incomplete')
        size = struct.unpack('<Q', raw_size)[0]
        require(0 < size <= 1 << 20, 'Invalid bounded safetensors header')
        header = json.loads(file.read(size))
        labels = header['expert_ids']
        require(labels['dtype'] == 'I64' and labels['shape'] == [64,26,6], 'Native expert label geometry differs')
        lo, hi = labels['data_offsets']
        require(hi-lo == 64*26*6*8, 'Native expert label extent differs')
        file.seek(8+size+lo)
        data = file.read(hi-lo)
    require(len(data) == 64*26*6*8, 'Native expert payload is truncated')
    return dict(generated=meta['generated_token_ids'], stop=meta['stop_reason'], ids_bytes=data)


def validate_request(r, *, steps, arm, meta, reference, truth):
    """Reconcile actual native IDs, complete forecast paths and physical copies."""
    lead, k = meta['lead'], meta['k']
    require(r['method'] == arm and r['decode_steps'] == steps and r['expert_slots'] == 310
            and r['resident_layer1'] and r['cache_fast_enabled']
            and r['demand_diagnostics_enabled'] is False, 'Request/layout identity differs')
    require(r['native_h2d_enabled'] is True and r['idempotent_transfer_finish'] is True,
            'Best native-H2D LRU must be used in every arm')
    h2d = r['native_h2d']
    require(h2d['enabled'] and h2d['submissions'] == len(r['transfers']) and h2d['copier_handles'] == 1
            and h2d['completion_event_count'] == 2 and h2d['new_GPU_or_pinned_storage_bytes'] == 0,
            'Native H2D physical-copy coverage differs')
    require(r['prediction_distance'] == (lead if lead else None)
            and r['prefetch_score_order'] is bool(lead), 'Lookahead marker differs')
    require(r['generated_token_ids'] == truth['generated'][:steps+1]
            and r['stop_reason'] == (truth['stop'] if steps == 64 else 'max_new_tokens'), 'Actual greedy generation or stop changed')
    flattened = [expert for token in r['native_expert_ids'] for layer in token for expert in layer]
    require(len(r['native_expert_ids']) == steps and
            all(len(token) == 26 and all(len(layer) == len(set(layer)) == 6 and
                all(type(e) is int and 0 <= e < 64 for e in layer) for layer in token) for token in r['native_expert_ids']),
            'Actual native Top6 geometry differs')
    raw = struct.pack('<'+'q'*len(flattened), *flattened)
    require(raw == truth['ids_bytes'][:steps*26*6*8]
            and hashlib.sha256(raw).hexdigest() == r['native_expert_sha256'], 'Actual native label bytes/SHA changed')
    visits = collections.defaultdict(list)
    for row in r['demand_events']:
        require(row['phase'] == 'decode' and row.get('source', r.get('demand_events_source')) == 'actual_native_gate_after_timing'
                and all(row.get(name) is None for name in ('state_before_acquire','acquire_wall_ns','prefetch_origin')),
                'Unmeasured cache diagnostics were fabricated')
        visits[row['step'], row['layer']].append(row['expert'])
    require(set(visits) == {(t,l) for t in range(steps) for l in range(1,27)}
            and all(len(v) == 6 and set(v) == set(r['native_expert_ids'][t][l-1]) for (t,l), v in visits.items()),
            'Native routed visits differ from captured real labels')
    shared = r['shared_copy']
    require(shared['prepared_batches'] == 26*steps and shared['prepared_leases'] == 156*steps
            and all(shared[name] for name in ('shared_computed_once','original_expert_order','original_final_addition')),
            'Native expert/shared execution contract differs')
    predictions = {(p['step'],p['layer']):p for p in r['prediction_events']}
    gates = {(g['step'],g['target']):g for g in r['gate_events']}
    require(len(predictions) == len(r['prediction_events']) and len(gates) == len(r['gate_events']), 'Duplicate forecast or Gate event')
    copies = collections.defaultdict(list)
    for copy in r['transfers']:
        require(copy['layer'] in range(2,27) and copy['phase'] in ('prefill','decode')
                and copy['kind'] in ('demand','prefetch') and copy['completion_event_count'] == 2
                and math.isfinite(copy['gpu_stream_ms']) and copy['gpu_stream_ms'] >= 0,
                'Invalid physical-copy identity or completion')
        if copy['kind'] == 'prefetch':
            require(copy['phase'] == 'decode', 'Unexpected prefill prefetch')
            copies[copy['step'],copy['layer']].append(copy)
        elif copy['phase'] == 'decode':
            require(copy['expert'] in r['native_expert_ids'][copy['step']][copy['layer']-1], 'Demand copy is outside true native Top6')
    if not lead:
        require(not predictions and not gates and not copies, 'LRU baseline executed prediction')
        return 0
    expected = {(t,l) for t in range(steps) for l in TARGETS}
    require(set(predictions) == set(gates) == expected and set(copies) <= expected, 'Forecast/deadline coverage differs')
    pipeline = r['prefetch_pipeline']
    require(pipeline['requests'] == 1 and pipeline['capacity'] == 2 and
            0 <= pipeline['observed_max_inflight'] <= 2, 'Bounded pipeline/drain contract differs')
    normal = r['queue']['inputs']
    require(normal['d2h_packets'] == 26*steps and normal['d2h_logical_vectors'] == 53*steps
            and normal['d2h_input_bytes'] == 217088*steps, 'Real incremental D2H coverage changed')
    require(r['light_producer_enabled'] is (lead == 1), 'Producer variant marker differs')
    prefill = r['serial_prefill']
    require(prefill['requests'] == prefill['decode_transitions'] == 1
            and prefill['new_GPU_or_pinned_storage_bytes'] == 0
            and prefill['native_cache_callbacks_unchanged'] is True
            and r['cache_stats']['serial_prefill_decode_transitions'] == 1
            and r['cache_stats']['serial_prefill_misses'] > 0, 'Quiet-prefill specialization did not run')
    streams = r['stream_identities']
    require(r['actual_input_D2H_stream'] == streams['prediction_P'], 'Predictive D2H stream identity differs')
    if lead >= 2:
        first = r['queue']['first_inputs']
        require(first['packets'] == steps and first['bytes'] == 12288*steps
                and r['source0_direct_inputs']['vectors_per_token'] == 56, 'Genuine source0 input coverage differs')
    for key, value in predictions.items():
        target = key[1]
        want = reference[key]
        require(value['candidate'] == want['candidate'] and value['fallback_reason'] == want['fallback_reason']
                and set(value['ids']) == set(want['predicted_experts']), 'Frozen CPU candidate/fallback/Top6 differs')
        if lead >= 2:
            source = max(0, target-lead)
            require(value['source_layer'] == source and value['distance'] == target-source
                    and value['max_lead'] == lead and value['ids'] == want['predicted_experts']
                    and list(value['hop_records']) == list(want.get('hops', want.get('hop_records', ())))
                    and all(value.get(name) == want.get(name) for name in
                            ('intermediate_candidate','intermediate_fallback_reason','failed_hop')),
                    'Multi-hop source, ranked result or retrieval path differs')
        require(value['enqueued_ns'] <= value['worker_started_ns'] <= value['cpu_result_ready_ns'], 'Noncausal CPU prediction timestamps')
        gate = gates[key]
        require(list(gate['ranked_prediction_ids']) == list(value['ids'])
                and set(gate['predicted_ids']) == set(value['ids']) and gate['prefetch_top_k'] == k,
                'Scheduling changed the complete ranked forecast')
        started = {int(e) for e, action in gate['actions'].items() if action == 'started'}
        actual = [c['expert'] for c in sorted(copies.get(key, ()), key=lambda c:c['submit_ns'])]
        require(actual == [e for e in value['ids'] if e in started] and len(actual) == len(started) <= k
                and started <= set(value['ids'][:k]), 'Physical copy ordering or prefetch prefix differs')
        require(all(gate['actions'].get(str(e),gate['actions'].get(e)) == 'outside_budget' for e in value['ids'][k:]),
                'Ranks outside the selected prefix were backfilled')
    return len(predictions)


def _trial_row(r, meta):
    copies = [v for v in r['transfers'] if v['phase'] == 'decode']
    starts = [v['submit_ns'] for v in r['transfers'] if v['phase'] == 'prefill']
    require(starts, 'Actual serial order needs a prefill physical-copy timestamp')
    times = [(v['cpu_result_ready_ns']-v['enqueued_ns'])/1e6 for v in r['prediction_events']]
    queues = [(v['worker_started_ns']-v['enqueued_ns'])/1e6 for v in r['prediction_events']]
    return dict(id=r['id'], method=r['method'], round=r['round'], lead=meta['lead'], k=meta['k'],
        first_copy_submit_ns=min(starts), request_ms=r['request_ms'],
        decode_ms_per_token=r['decode_ms']/r['decode_steps'], prefill_ms=r['prefill_ms'],
        text_ready_ms=r['text_ready_ms'], tail_ms=r['tail_drain_ms'], copies=len(copies),
        demand=sum(c['kind'] == 'demand' for c in copies), prefetch=sum(c['kind'] == 'prefetch' for c in copies),
        copy_bytes=len(copies)*EXPERT_BYTES, cpu_ready_ms_mean=_mean(times), cpu_ready_ms_p95=quantile(times,.95),
        cpu_queue_ms_mean=_mean(queues), cpu_queue_ms_p95=quantile(queues,.95),
        **{name:r[name] for name in ('gpu_allocated_bytes','gpu_reserved_bytes','gpu_peak_allocated_bytes','gpu_peak_reserved_bytes')})


def _collect(root, phase, items, methods, rounds, arm_meta, prediction_reference, inputs):
    paths = sorted((root/phase/'requests').glob('*.json.gz'))
    require(len(paths) == len(items)*len(methods)*rounds, 'Incomplete '+phase+' request files')
    truths = {item['id']:_truth(item,inputs) for item in items}
    references = {}
    for method in methods:
        lead = arm_meta[method]['lead']
        if lead:
            for rid in truths:
                if (lead,rid) not in references:
                    references[lead,rid] = prediction_reference(method,rid)
    rows, checks = [], 0
    for path in paths:
        r = _zipped(path, inputs)
        rid, arm = r['id'],r['method']
        require(rid in truths and arm in methods and r['phase_kind'] ==
                ('exploratory_pilot' if phase == 'pilot' else 'heldout_confirmation'), 'Wrong experiment request scope')
        require(r['audit_checks'] == 0 and not any(name in r for name in ('tail_profile_events','expert_submit_profile')),
                'Scientific auditing/profiling leaked into official timing')
        checks += validate_request(r, steps=64, arm=arm, meta=arm_meta[arm],
            reference=references.get((arm_meta[arm]['lead'],rid), {}), truth=truths[rid])
        rows.append(_trial_row(r,arm_meta[arm]))
    request_rows, summary = aggregate_trials(rows,methods,[i['id'] for i in items],rounds)
    return rows, request_rows, summary, checks


def _warmups(root, phase, items, methods, arm_meta, prediction_reference, inputs):
    """Check every actual warmup, including additional restored-worker warmups."""
    paths = sorted((root/phase/'warmup').glob('*.json.gz'))
    require(len(paths) >= len(methods), 'Missing measured-method warmups: '+phase)
    item = items[0]
    truth = _truth(item,inputs)
    references, counts, checks = {}, collections.Counter(), 0
    for path in paths:
        r = _zipped(path,inputs)
        arm = r['method']
        require(arm in methods and r['id'] == item['id'] and 'round' not in r
                and 'phase_kind' not in r, 'Warmup is mixed with official timing or another input')
        lead = arm_meta[arm]['lead']
        if lead and lead not in references:
            references[lead] = prediction_reference(arm,item['id'])
        checks += validate_request(r,steps=8,arm=arm,meta=arm_meta[arm],
                                   reference=references.get(lead,{}),truth=truth)
        require(r['audit_checks'] == (200 if lead else 0), 'Warmup BF16 prediction-state audit incomplete')
        if lead >= 2:
            require(r['queue']['source_residual_checks'] == 26*8, 'Warmup true-source residual audit incomplete')
        counts[arm] += 1
    require(set(counts) == set(methods) and all(counts[m] >= 1 for m in methods), 'Warmup method coverage incomplete')
    return dict(requests=len(paths),reference_checks=checks,method_requests=dict(counts),
                included_in_performance=False)


def select():
    """Freeze one predictor using the original-five exploratory pilot only."""
    from .prefetch_multihop_bench import ROOT, PARENT, CONFIRMATION, ARMS, ARM_META, prediction_reference
    inputs = {}
    cfg = _configuration(ROOT,inputs)
    _phases(ROOT,cfg,('audit','smoke','pilot'),inputs)
    pilot, confirmation = _input_sets(PARENT,CONFIRMATION,cfg,inputs)
    rows, request_rows, summary, checks = _collect(ROOT,'pilot',pilot,ARMS,1,ARM_META,prediction_reference,inputs)
    require(checks == 96000, 'Incomplete exploratory pilot forecast validation')
    warmup = _warmups(ROOT,'pilot',pilot,ARMS,ARM_META,prediction_reference,inputs)
    chosen = select_pilot(rows,ARM_META)
    value = dict(passed=True,identity=cfg['identity'],selected_arm=chosen['selected_arm'],
        selection_rule=chosen['rule'],ranking=chosen['ranking'],
        pilot_request_ids=[r['id'] for r in pilot],confirmation_request_ids=[r['id'] for r in confirmation],
        confirmation_sha256=cfg['confirmation_sha256'],pilot_inputs=inputs,
        scope='Exploratory fixed-five complete-request minimum; no claim of confirmed improvement. Candidate must be tested on the untouched preselected timing identities.')
    value['selection_fingerprint'] = digest(value)
    path = ROOT/'selection.json'
    if path.exists():
        existing = read_json(path)
        require(all(existing.get(name) == val for name,val in value.items()), 'Frozen pilot selection changed')
    else:
        atomic_json(path,dict(value,at=now()))
    _write(ROOT/'report/pilot_by_request.csv',request_rows)
    _write(ROOT/'report/pilot_summary.csv',[dict(**r,**ARM_META[r['method']]) for r in summary])
    return dict(passed=True,selected_arm=chosen['selected_arm'],selection_sha256=sha_file(path),
                pilot_requests=65,reference_checks=checks,warmup=warmup)


def _quality(quality_root, native_root, cfg, inputs):
    seal = _read(quality_root/'final_complete.json',inputs)
    require(seal['passed'] and seal['cpu_science_complete'] and
            sha_file(quality_root/'final_complete.json') == cfg['quality_complete_sha256'], 'Multi-hop CPU quality is not sealed')
    summary = _read(quality_root/'quality/summary.json',inputs)
    require(summary['passed'] and summary['events'] == 240000 and summary['d2_reference_checks'] == 80000
            and sha_file(quality_root/'quality/summary.json') == cfg['quality_summary_sha256'], 'Full fifty-request multi-hop quality incomplete')
    native_cfg = _read(native_root/'config.json',inputs)
    prior = native_cfg['quality_proof']
    old = _read(prior['path'],inputs)
    require(old['passed'] and sha_file(prior['path']) == prior['sha256'], 'Retained one-layer quality reference differs')
    result = [dict(lead=1,scope='main_all_layers',requests=50,events=78750,
        recall_at_6=old['results']['main']['oneahead_recall'],exact_match=old['results']['main']['oneahead_exact'],
        selected_top3_precision=None,selected_top4_precision=None,
        prefix_precision_note='Full50 ranked-prefix quality not measured for D1 here; full6 reference only')]
    for lead in (2,3,4):
        panel = summary['panels'][str(lead)]['main_all_layers']
        result.append(dict(lead=lead,scope='main_all_layers',requests=50,events=78750,
            recall_at_6=panel['recall_at_6'],exact_match=panel['exact_match'],
            selected_top3_precision=panel['selected_top3_precision'],selected_top4_precision=panel['selected_top4_precision'],
            prefix_precision_note='Forecast prefix membership in true Top6; not physical readiness'))
    return result,summary


def report():
    from .prefetch_multihop_bench import (ROOT, EX, PARENT, QUALITY, NATIVE_ROOT, CONFIRMATION,
                                        ARMS, ARM_META, prediction_reference, budget)
    inputs = {}
    cfg = _configuration(ROOT,inputs)
    _phases(ROOT,cfg,('audit','smoke','pilot','select','timing'),inputs)
    native_seal = _read(NATIVE_ROOT/'final_complete.json',inputs)
    require(native_seal['passed'] and native_seal['science_complete']
            and sha_file(NATIVE_ROOT/'final_complete.json') == cfg['previous_complete_sha256'], 'Best native-H2D baseline proof changed')
    pilot, confirmation = _input_sets(PARENT,CONFIRMATION,cfg,inputs)
    selection = _read(ROOT/'selection.json',inputs)
    select_phase = _read(ROOT/'phases/select.json',inputs)
    require(selection['passed'] and selection['identity'] == cfg['identity']
            and selection['confirmation_sha256'] == cfg['confirmation_sha256']
            and sha_file(ROOT/'selection.json') == select_phase['result']['selection_sha256'], 'Selected candidate was changed after confirmation')
    for path,h in selection['pilot_inputs'].items():
        require(sha_file(path) == h, 'Pilot input changed after selection: '+path)
    pilot_rows,pilot_requests,pilot_summary,pilot_checks = _collect(ROOT,'pilot',pilot,ARMS,1,ARM_META,prediction_reference,inputs)
    chosen = select_pilot(pilot_rows,ARM_META)
    require(chosen['selected_arm'] == selection['selected_arm'] and chosen['ranking'] == selection['ranking'], 'Pilot selection did not follow the frozen rule')
    selected = selection['selected_arm']
    methods = ('demand',selected)
    timing_rows,request_rows,summary,checks = _collect(ROOT,'timing',confirmation,methods,4,ARM_META,prediction_reference,inputs)
    require(pilot_checks == 96000 and checks == 32000, 'System prediction audit is incomplete')
    warmups = dict(pilot=_warmups(ROOT,'pilot',pilot,ARMS,ARM_META,prediction_reference,inputs),
                   timing=_warmups(ROOT,'timing',confirmation,methods,ARM_META,prediction_reference,inputs))
    # Confirm actual two-way order from the original physical submission timestamps.
    for rid in [r['id'] for r in confirmation]:
        positions = collections.defaultdict(list)
        for repeat in range(4):
            part = [r for r in timing_rows if r['id'] == rid and r['round'] == repeat]
            require(len(part) == 2 and len({r['first_copy_submit_ns'] for r in part}) == 2, 'Actual confirmation order unknown')
            for position,row in enumerate(sorted(part,key=lambda r:r['first_copy_submit_ns'])):
                positions[row['method']].append(position)
        require(all(v.count(0) == v.count(1) == 2 for v in positions.values()), 'Held-out execution order is unbalanced')
    paired = []
    for name in PAIRED_METRICS:
        differences = [next(r[name] for r in request_rows if r['id'] == item['id'] and r['method'] == selected)
                       - next(r[name] for r in request_rows if r['id'] == item['id'] and r['method'] == 'demand') for item in confirmation]
        mean,low,high = paired_interval(differences)
        paired.append(dict(candidate=selected,reference='demand',metric=name,difference=mean,low=low,high=high,
                           requests=5,repeats_within_request=4,bootstrap_repeats=2000,seed=17))
    speed = all(next(r for r in paired if r['metric'] == name)['high'] < 0 for name in ('request_ms','decode_ms_per_token'))
    smoke_paths = sorted((ROOT/'smoke').glob('*.json.gz'))
    require(len(smoke_paths) == 26, 'Not all thirteen methods completed both real smokes')
    items = {r['id']:r for r in pilot}
    truths = {rid:_truth(item,inputs) for rid,item in items.items()}
    smoke_checks = 0
    for path in smoke_paths:
        r = _zipped(path,inputs)
        rid,arm = r['id'],r['method']
        require(rid in items and arm in ARMS, 'Unknown smoke identity')
        lead = ARM_META[arm]['lead']
        smoke_checks += validate_request(r,steps=8,arm=arm,meta=ARM_META[arm],
            reference=prediction_reference(arm,rid) if lead else {},truth=truths[rid])
        require(r['audit_checks'] == (200 if lead else 0), 'Real BF16 prediction-state smoke incomplete')
        if lead >= 2:
            require(r['queue']['source_residual_checks'] == 26*8, 'Source0 and incremental true residual smoke incomplete')
    require(smoke_checks == 4800, 'Incomplete smoke forecast reference checks')
    quality,full_quality = _quality(QUALITY,NATIVE_ROOT,cfg,inputs)
    memory = {}
    for phase in ('smoke','pilot','timing'):
        memory[phase] = _read(ROOT/phase/'memory.json',inputs)
        require(memory[phase]['sampled_peak'] < 13_000_000_000, 'GPU sampled target exceeded')
    for name,rows in (('pilot_by_request.csv',pilot_requests),('pilot_summary.csv',pilot_summary),
                      ('confirmation_trials.csv',timing_rows),('confirmation_by_request.csv',request_rows),
                      ('confirmation_summary.csv',summary),('confirmation_paired.csv',paired),('quality_reference.csv',quality)):
        _write(ROOT/'report'/name,rows)
    setup = {phase:_read(ROOT/phase/'setup.json',inputs) for phase in ('smoke','pilot','timing')}
    atomic_json(ROOT/'report/setup_and_memory.json',dict(setup=setup,sampled_GPU=memory,
        cpu_RSS_PSS=None,cpu_RSS_PSS_reason='Not sampled in this request schema; cgroup limit is not measured resident memory',
        readiness=None,readiness_reason='No common-time readiness probe in formal trials; prefix precision and physical-copy count are not readiness',
        instantaneous_GPU_hard_cap=False,raw_events='Retained in original gzip request files; no expanded per-event CSV'))
    fmt = lambda value: '未测/不适用' if value is None else f'{value:.3f}'
    lines = ['DeepSeek多层预测：探索选择与独立请求计时确认','',
        '全部方法使用相同310槽、首层64专家常驻、13GB显存采样目标、完整50题历史，以及当前最快原生H2D＋完成证明复用的LRU执行路径。',
        '真实模型保持BF16原生Top-6；预测始终输出完整Top-6，K仅控制最多参与预取的分数前缀，不向低排名补位。','',
        '先在原固定5题上探索13组，每组每题1轮。它用于按预定规则选配置，不能单独作为已证明加速的证据。',
        f'选择：{selected}；规则：完整请求均值最小，严格同分才比较decode，再偏向较大K、较短提前层数。',
        '随后在提前冻结的另5个请求上，只比较选定配置和同配置原生H2D按需LRU，各4轮。新旧5题及其文档组不重叠，但历史库仍重叠，因此不是新数据集上的泛化证明。','',
        '探索结果（5题×1轮，仅用于选择）：',
        '方法 | 提前层数 | 预取K | 完整请求ms | decode ms/Token | 按需复制/请求 | 预取复制/请求 | CPU排队均值ms | 尾部ms']
    for row in pilot_summary:
        meta = ARM_META[row['method']]
        lines.append(f"{row['method']} | {meta['lead']} | {meta['k']} | {fmt(row['request_ms'])} | {fmt(row['decode_ms_per_token'])} | {fmt(row['demand'])} | {fmt(row['prefetch'])} | {fmt(row['cpu_queue_ms_mean'])} | {fmt(row['tail_ms'])}")
    lines += ['', '独立计时确认（先每题平均4轮，再对5题等权）：',
        '方法 | 提前层数 | 预取K | 完整请求ms | decode ms/Token | 总复制/请求 | CPU预测均值ms | CPU排队均值ms | 尾部ms']
    for row in summary:
        meta = ARM_META[row['method']]
        lines.append(f"{row['method']} | {meta['lead']} | {meta['k']} | {fmt(row['request_ms'])} | {fmt(row['decode_ms_per_token'])} | {fmt(row['copies'])} | {fmt(row['cpu_ready_ms_mean'])} | {fmt(row['cpu_queue_ms_mean'])} | {fmt(row['tail_ms'])}")
    lines += ['', '确认集请求级配对差值及2000次bootstrap 95%区间：']
    lines += [f"{r['metric']}: {r['difference']:+.6f}，95%CI[{r['low']:+.6f},{r['high']:+.6f}]" for r in paired]
    lines += ['', '判定：'+('完整请求和decode两项差值区间上界均低于0，本批固定条件满足预定加速判据。' if speed else '未同时满足完整请求和decode差值区间上界均低于0，尚不能确认预取快于公平LRU。'),
        '', '50题离线质量参考（主集排除首decode，目标2–26等权）：',
        '提前层数 | 完整预测Recall@6 | 完整集合命中 | 预测前3精度 | 预测前4精度']
    for row in quality:
        percent = lambda v: '未测' if v is None else f'{100*v:.4f}%'
        lines.append(f"{row['lead']} | {percent(row['recall_at_6'])} | {percent(row['exact_match'])} | {percent(row['selected_top3_precision'])} | {percent(row['selected_top4_precision'])}")
    lines += ['', 'D2新核心的80,000事件逐项复现旧候选、回退、排序Top-6及BF16状态SHA；D3和D4为新计算的质量结果。',
        '前3/前4精度表示预测专家是否属于真实Top-6，不表示它们已在Gate前搬完。本轮物理就绪率、纯DMA时间与计算重叠率均未测。',
        'CPU预测时延从任务入队至CPU收到ID，包含排队、真实输入完成等待和D2H；事件时延可重叠，不相加冒充decode开销。',
        '完整请求时延包含必要预测排空及请求维护；尾部时间单列。初始化、历史建库和预热在各阶段setup与warmup文件中保留。',
        '物理复制计数按实际搬运记录计；一个专家仍有两个H2D memcpy及17,301,504字节。薄诊断路径未测逐次cache命中，不能从重建的原生ID访问行推断命中时点。',
        'GPU统计是采样目标及PyTorch分配记录，不是瞬时硬隔离；CPU RSS/PSS未采样。原始gzip事件保留，不输出大规模逐事件CSV。']
    (ROOT/'report/RESULTS.txt').write_text('\n'.join(lines)+'\n')
    (ROOT/'REPRODUCE.txt').write_text('cd /opt/moe/project\npython3 -m moe_am.prefetch_multihop_bench run\npython3 -m moe_am.prefetch_multihop_bench status\n')
    outputs = {str(p):sha_file(p) for p in (ROOT/'report').glob('*') if p.is_file()}
    value = dict(passed=True,at=now(),selected_arm=selected,pilot_trials=65,confirmation_trials=40,smokes=26,
        pilot_reference_checks=pilot_checks,confirmation_reference_checks=checks,smoke_reference_checks=smoke_checks,
        primary_reference_checks=pilot_checks+checks+smoke_checks,warmups=warmups,
        warmup_reference_checks=sum(v['reference_checks'] for v in warmups.values()),
        reference_checks=pilot_checks+checks+smoke_checks+sum(v['reference_checks'] for v in warmups.values()),summary=summary,paired=paired,
        pilot_summary=pilot_summary,quality_reference=quality,selection_sha256=sha_file(ROOT/'selection.json'),
        native_generation_routes_unchanged=True,confirmation_meets_speed_criterion=speed,
        confirmation_inferential_scope='Five preselected unseen timing identities, conditional on the same50 history; not independent dataset generalization',
        inputs=inputs,outputs=outputs,resources=budget(),raw_event_expansion=False)
    atomic_json(ROOT/'independent_verification.json',value)
    return dict(passed=True,selected_arm=selected,confirmation_meets_speed_criterion=speed,
        verification_sha256=sha_file(ROOT/'independent_verification.json'),reference_checks=value['reference_checks'])
