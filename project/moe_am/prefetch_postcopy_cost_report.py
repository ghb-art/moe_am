"""Four genuine Postcopy arms: raw verification and request-equal reporting.

This module is inert on import. It never builds, launches, changes a cache or
uses old timings as new results. Validation-only aliases never rename actual
method IDs. CPU receipts are geometry-only until actual pinned smoke proves
this run's lifecycle. Incremental intervals are descriptive, not extra gates.
"""
from collections import Counter
from pathlib import Path
import datetime
import hashlib
import json
import math
import statistics

from .common import atomic_json, sha_file
from . import prefetch_multihop_report as old
from .prefetch_stable_report import aggregate, paired_results, _phase, CORE_METRICS
from .prefetch_fair_report import service_values
from .prefetch_lossless_log import decode, SCHEMA
from .prefetch_first_complete_report import quality
from .prefetch_input_event_report import input_proof as event_input_proof
from .prefetch_postcopy_report import postcopy_proof
from .prefetch_postcopy_cost_runtime import METHODS as METHOD_SPECS

require = old.require
METHODS = tuple(row[0] for row in METHOD_SPECS)
CANDIDATES = METHODS[1:]
INPUT_METRICS = ('d2h_native_submit_ms_per_token', 'd2h_native_wait_ms_per_token',
    'd2h_prepare_ms_per_token', 'event_setup_us', 'event_teardown_us')
PAIRS = tuple((name, 'demand') for name in CANDIDATES) + (
    ('finite_postcopy', 'old_postcopy'), ('finite_inputs', 'finite_postcopy'), ('finite_inputs', 'old_postcopy'))


def input_proof(raw):
    require(raw['method'] in CANDIDATES, 'Actual predictor method required for Event validation')
    return event_input_proof(dict(raw, method='event'), enabled=True)


def variant_proof(raw, *, steps, audit):
    """Retain exact actual method and CPU-ready endpoint; no fictitious counts."""
    from .cpu_postcopy_complete import NAME as ORIGINAL
    from .cpu_postcopy_finite import NAME as FINITE
    name = raw['method']
    require(name in CANDIDATES, 'Foreign actual Postcopy variant')
    proof = raw['candidate_optimization']
    require(proof['compact_projection'] and proof['finite_commit']
        and proof['additional_GPU_history_storage_bytes'] == 0
        and proof['first_complete'] is None and proof['ranked_gate_smoke'] is None
        and proof['finite_commit_backend'] == 'postcopy_native', 'Unchanged compact/query/true commit path required')
    postcopy_proof(raw, steps=steps, audit=audit)
    finite = proof['route_finite']
    require(finite['enabled'] is (name != 'old_postcopy')
        and finite['native_module'] == (ORIGINAL if name == 'old_postcopy' else FINITE)
        and finite['checks'] == 'Original composed-state then logits predicates; no numerical/order/fallback change',
        'Actual selected native finite backend changed or was only relabeled')
    require(raw['residual_mechanism'] == 'postcopy_native' and not raw['old_residual_python_binding_executed'],
        'Never fabricate old Python residual/checker calls for the genuine Postcopy core')
    no_views = name == 'finite_inputs'
    inputs = raw['queue']['inputs']
    details = proof['postcopy'].get('no_cpu_views')
    require(proof['input_publication'] == ('completed_store_ready' if no_views else 'original_CPU_vector_views'),
        'Actual input-publication selector differs')
    if not no_views:
        require(details is None and inputs.get('d2h_cpu_view_publication') is None
            and inputs.get('d2h_packet_prepared_marker') is None,
            'Unused-view removal leaked into its unchanged comparator')
        return
    require(details['input_publication'] == 'original_completed_store_ready'
        and details['packet_prepared_marker'] == 'm_a_z_ready_all_None'
        and details['actual_CPU_views_created'] == 0 and details['original_CPU_view_publication_removed']
        and details['actual_D2H_packets'] == 26*steps and details['actual_D2H_logical_vectors'] == 53*steps
        and details['original_Copier_and_Event'] and details['original_CachedLease_before_and_after_D2H']
        and details['new_tensor_payload_bytes'] == details['new_state_tables'] == details['new_queues'] == details['new_threads'] == 0
        and details['source_AST_reversion_verified'] and details['binding_restored'] and details['drained']
        and inputs['d2h_cpu_view_publication'] == 'none_store_ready' and inputs['d2h_cpu_views_created'] == 0
        and inputs['d2h_packet_prepared_marker'] == 'm_a_z_ready_all_None',
        'Actual completed pinned store/presence marker/restoration differs; no extra staging or fake DMA omission')
    require(details['CPU_view_count_scope'].startswith('Only Python direct.prepare publication'),
        'Zero Packet-view publication must not be mislabeled as zero native Tensor handles')


def prediction_signature(raw):
    """Hash every actual candidate, fallback and ranked6, never summary Recall."""
    records = raw['prediction_events']
    coords = [(r['step'], r['layer']) for r in records]
    require(len(coords) == len(set(coords)), 'Duplicate predictor events')
    rows = [dict(step=r['step'], layer=r['layer'], candidate=r['candidate'],
                 fallback_reason=r['fallback_reason'], ids=r['ids'])
            for r in sorted(records, key=lambda r: (r['step'], r['layer']))]
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def candidate_gate(pairs, *, phase):
    """Exactly the three measured lower95 bounds; no extra incremental gate."""
    require(phase in ('confirm1', 'confirm2'), 'Unknown confirmation batch')
    selected = [r for r in pairs if r['reference'] == 'demand']
    require(len(selected) == 9 and {(r['candidate'], r['metric']) for r in selected} ==
        {(name, metric) for name in CANDIDATES for metric in CORE_METRICS}, 'All nine actual candidate/LRU timing bounds required')
    require(all(r['phase'] == phase and r['requests'] == 10 and r['repeats_per_request'] == 3
        and r['bootstrap_repeats'] == 2000 and r['bootstrap_seed'] == 17
        and all(math.isfinite(r[k]) for k in ('request_equal_relative_speedup', 'relative_speedup_low95', 'relative_speedup_high95'))
        and r['relative_speedup_low95'] <= r['relative_speedup_high95'] for r in selected),
        'Wrong fixed-ten scope, bootstrap, clock or nonfinite bound')
    return [name for name in CANDIDATES if all(r['relative_speedup_low95'] >= .02 for r in selected if r['candidate'] == name)]


def confirmation_outcome(batches):
    require(set(batches) in ({'confirm1'}, {'confirm1', 'confirm2'}), 'Only first batch and its permitted fresh repeat')
    first = candidate_gate(batches['confirm1'], phase='confirm1')
    if 'confirm2' not in batches:
        return dict(first_batch_eligible=first, confirmed_methods=[], stable_two_percent_achieved=False,
            recommended_method=None, recommendation_scope='Descriptive simplest confirmed method; no extra performance gate',
            second_worker_measured=False, reason='Second worker unmeasured; one batch cannot confirm the two-worker criterion')
    require(first, 'A second worker was forbidden after no first-batch eligible candidate')
    second = candidate_gate(batches['confirm2'], phase='confirm2')
    confirmed = [name for name in CANDIDATES if name in first and name in second]
    return dict(first_batch_eligible=first, second_batch_eligible=second, confirmed_methods=confirmed,
        stable_two_percent_achieved=bool(confirmed), recommended_method=next(iter(confirmed), None),
        recommendation_scope='Descriptive simplest confirmed method old→finite→inputs; does not prove incremental superiority',
        second_worker_measured=True, reason='All three lower95>=2% bounds passed in both fresh workers' if confirmed else
            'No candidate passed the three-boundary criterion in both fresh workers')


def cpu_evidence(experiment, cfg, inputs):
    """Bind actual31 CPU contracts/80k proof; no CPU wall substitutes for GPU."""
    from .speculating_experts import usable
    original = old._read(experiment.CPU_POST/'complete.json', inputs)
    value = old._read(experiment.CPU_FINITE/'complete.json', inputs)
    worker = old._read(experiment.CPU_FINITE/'worker_complete.json', inputs)
    receipt = old._read(experiment.CPU_FINITE/'release_receipt.json', inputs)
    attempt = Path(receipt['attempt'])
    require(inputs[str(experiment.CPU_POST/'complete.json')] == cfg['CPU_post_complete_sha256'] and original['passed']
        and inputs[str(experiment.CPU_FINITE/'complete.json')] == cfg['CPU_finite_complete_sha256']
        and value['passed'] and value['tests'] == 18 and value['requests'] == 50 and value['events'] == 80000
        and value['cuda_initialized'] is False and value['reference_ledgers_reused'] and not value['old_full50_replayed']
        and value['true_sources_unchanged'] and value['storage_unchanged'] and value['gate_unchanged']
        and value['common_input_store_geometry_only'] and not value['pinned_D2H_actor_model_verified'],
        'Actual new finite-only full50 numerical proof must remain sealed and CPU geometry-only')
    require(worker['passed'] and worker['tests'] == 18 and worker['input_tests'] == 13
        and worker['cuda_initialized'] is False and not worker['GPU_model_work'] and worker['input_geometry_only']
        and worker['production_pinned_D2H_verified'] is False
        and worker['output_sha256'] == inputs[str(experiment.CPU_FINITE/'complete.json')]
        and receipt['passed'] and worker['identity'] == receipt['identity']
        and receipt['worker_sha256'] == inputs[str(experiment.CPU_FINITE/'worker_complete.json')]
        and receipt['output_sha256'] == worker['output_sha256']
        and receipt['terminal_sha256'] == sha_file(attempt/'terminal.json')
        and receipt['release_sha256'] == sha_file(attempt/'release.json') and usable(attempt, False),
        'Actual18 finite/native/stage plus13 no-view CPU contracts and normal exit/release required')
    return dict(original_complete_sha256=cfg['CPU_post_complete_sha256'],finite_complete_sha256=cfg['CPU_finite_complete_sha256'],
        finite_contracts=18, input_contracts=13, full50_events=80000, old_full50_replayed=False,
        reference_ledgers_reused=True, CPU_geometry_only=True, production_pinned_D2H_model_verified_by_CPU=False,
        quiet_CPU_results_not_substituted_for_model_latency=True)


def collect(root, phase, cfg, inputs, reference):
    from .prefetch_postcopy_cost_bench import plan_for, REQUEST_IDS
    from .prefetch_fused_grid_report import validate_request, _setup, _row
    from .prefetch_stable_runtime import request_plan
    require(phase in ('confirm1', 'confirm2'), 'Unknown postcopy confirmation phase')
    fresh = old._read(cfg['pilot_manifest'], inputs)
    items, ids = fresh['requests'], fresh['request_ids']
    require(sha_file(cfg['pilot_manifest']) == cfg['pilot_manifest_sha256']
        and tuple(ids) == tuple(REQUEST_IDS) and ids == [r['id'] for r in items]
        and len(ids) == len(set(ids)) == 10, 'All ten original requests including203 are required')
    plan = plan_for()
    methods = {m['name']: m for m in plan['methods']}
    require(tuple(methods) == METHODS and stage_specs(plan['methods']), 'Exact four original-D1 arms required')
    modes = {name: False for name in METHODS}
    stage = _phase(root, phase, cfg, inputs)
    require(stage['methods'] == plan['methods'] and stage['request_ids'] == ids and stage['rounds'] == 3
        and stage['slots'] == 310 and stage['resident_depth'] == 1, 'Actual request plan/layout differs')
    truth = {r['id']: old._truth(r, inputs) for r in items}
    refs = {(lead, rid): reference(lead, rid) for lead in (1,) for rid in ids}
    resources = _setup(root, phase, 1, inputs)
    rows, quality_rows, proofs, event_handles = [], [], [], []
    seen, order, kinds, prefill = set(), [], Counter(), {}
    checks = postcopy_requests = input_requests = 0
    signatures, observed_variants = {}, {}
    for item in stage['outputs']:
        path = Path(item['path'])
        require(path.is_relative_to(root/phase) and sha_file(path) == item['sha256'], 'Actual raw file changed')
        packed = old._zipped(path, inputs)
        require(packed.get('schema') == SCHEMA, 'Full lossless actual raw archive required')
        raw = decode(packed)
        rid, name, kind = raw['id'], raw['method'], raw['grid_kind']
        require(rid in truth and name in methods and raw['grid_identity'] == cfg['identity']
            and (item['id'], item['method'], item['kind']) == (rid, name, kind), 'Foreign or reused raw identity')
        marker = kind, rid, name, raw['round']
        require(marker not in seen, 'Duplicate actual request')
        seen.add(marker)
        order.append(marker)
        audit = kind != 'timing'
        require(kind in ('smoke', 'warmup', 'timing') and raw['decode_steps'] == (8 if audit else 64)
            and raw['performance_comparison'] is (not audit) and raw['profiling'] is None
            and raw['prefetch_readiness'] is None, 'Diagnostic or partial run substituted for formal timing')
        actual = raw['candidate_optimization']
        extra = {key: None for key in INPUT_METRICS}
        if name == 'demand':
            require(actual is None, 'Prediction work leaked into fair demand LRU')
        else:
            variant_proof(raw, steps=raw['decode_steps'], audit=audit)
            postcopy_requests += 1
            input_requests += name == 'finite_inputs'
            key = rid, raw['decode_steps']
            signature = prediction_signature(raw)
            require(key not in signatures or signatures[key] == signature,
                'Actual candidate/fallback/ranked6 changed between old Postcopy and finite/input variants or repeats')
            signatures[key] = signature
            observed_variants.setdefault(key, set()).add(name)
            extra.update(input_proof(raw))
            event_handles.append(dict(kind=kind, proof=actual['input_event']))
            ordinary = raw['queue']['inputs']
            for native, metric in (('d2h_native_inner_submit_ns', 'd2h_native_submit_ms_per_token'),
                    ('d2h_native_inner_wait_ns', 'd2h_native_wait_ms_per_token'), ('d2h_prepare_wall_ns', 'd2h_prepare_ms_per_token')):
                extra[metric] = ordinary[native]/raw['decode_steps']/1e6
            if audit:
                proofs.append(dict(id=rid, method=name, kind=kind, postcopy=actual['postcopy'],
                    route_finite=actual['route_finite'], input_publication=actual['input_publication'], input_event=actual['input_event']))
        method = methods[name]
        checks += validate_request(raw, steps=raw['decode_steps'], method=method, depth=1,
            reference=refs[method['lead'], rid] if method['lead'] else {}, truth=truth[rid], audit=audit)
        sequence = [(r['layer'], r['expert']) for r in raw['transfers'] if r['phase'] == 'prefill']
        require(rid not in prefill or prefill[rid] == sequence, 'Logical-cold prefill physical sequence changed')
        prefill[rid] = sequence
        gc = raw['cpu_memory_after_request']['gc_policy']
        require(gc['name'] == 'original_auto_all' and gc['automatic_gc_enabled'] is True
            and gc['forced_collection_per_request'] is False and gc['natural_gc_cost_included_in_wall'] is True
            and gc['natural_gc_time_ms'] is None, 'Default automatic-GC accounting changed')
        kinds[kind] += 1
        if not audit:
            row = _row(raw, method)
            row.update(service_values(raw, managed=False))
            row.update(extra, phase=phase, resident_depth=1, expert_slots=310, decode_steps=raw['decode_steps'])
            rows.append(row)
            if name != 'demand':
                quality_rows.extend(quality(raw))
    require(kinds == Counter(smoke=8, warmup=4, timing=120) and stage['formal_requests'] == 120
            and postcopy_requests == 99 and input_requests == 33 and checks == 145800, 'All132 actual requests,99 postcopy retirements and145800 forecasts are required')
    require(order == [(r['kind'], r['item']['id'], r['method']['name'], r['repeat']) for r in request_plan(plan, items)],
            'Frozen request/method/repeat rotation changed')
    require(len(event_handles) == 99 and len({r['proof']['actual_completion_handle'] for r in event_handles}) == 1
        and sum(r['proof']['initialization_this_scope'] for r in event_handles) == 1
        and event_handles[0]['kind'] == 'smoke' and event_handles[0]['proof']['initialization_this_scope'],
        'One worker-lifetime Event must initialize once in smoke and serve all99 predictor requests')
    require(all(names == set(CANDIDATES) for names in observed_variants.values()),
        'All three actual prediction implementations must share each evaluated request trace')
    maintenance = []
    for path in sorted((root/phase/'maintenance').glob('*.json')):
        value = old._read(path, inputs)
        gc = value['gc']
        require(value['passed'] and value['identity'] == cfg['identity'] and value['gc_policy'] == 'original_auto_all'
            and gc['managed_by_method'] == modes and gc['original_gc_enabled'] and gc['gc_state_restored']
            and not gc['diagnostic_only'] and gc['tail_maintenance'] is None and gc['request_maintenance_wall_ms_sum'] == 0
            and gc['initial_maintenance']['reason'] == 'common_post_warmup_initial_full_gc',
            'Actual default-GC continuous/setup accounting changed')
        maintenance.append(value)
    require(maintenance, 'Actual worker/maintenance receipt is missing')
    requests, summary = aggregate(rows, list(METHODS), ids, 3)
    for record in requests:
        own = [r for r in rows if (r['id'], r['method']) == (record['id'], record['method'])]
        record.update({key: old._mean([r[key] for r in own]) for key in INPUT_METRICS})
    for record in summary:
        own = [r for r in requests if r['method'] == record['method']]
        record.update({key: old._mean([r[key] for r in own]) for key in INPUT_METRICS})
        for metric in CORE_METRICS:
            record[metric+'_p95_over_request_means'] = old.quantile([r[metric] for r in own], .95)
    return dict(rows=rows, requests=requests, summary=summary, quality=quality_rows, proofs=proofs,
        resources=resources, maintenance=maintenance, ids=ids, reference_checks=checks,
        actual_event_scopes=99, actual_postcopy_requests=postcopy_requests,
        actual_no_view_requests=input_requests, actual_prediction_trace_equality_checked=True, prediction_trace_signatures=
        [dict(id=rid, decode_steps=steps, sha256=sig) for (rid, steps), sig in sorted(signatures.items())])


def stage_specs(methods):
    return methods == [dict(name=n, lead=l, k=k, candidate=c) for n, l, k, c in METHOD_SPECS]


def quality_summary(rows, ids):
    output = []
    for method, scope in sorted({(r['method'], r['scope']) for r in rows}):
        part = [r for r in rows if (r['method'], r['scope']) == (method, scope)]
        groups = [[r for r in part if r['id'] == rid] for rid in ids]
        require(all(len(group) == 3 for group in groups), 'All ten request/quality repeats required')
        output.append(dict(method=method, scope=scope, requests=10, repeats_per_request=3,
            recall_at_6=statistics.mean(statistics.mean(r['recall_at_6'] for r in group) for group in groups),
            exact_match=statistics.mean(statistics.mean(r['exact_match'] for r in group) for group in groups)))
    for scope in {r['scope'] for r in output}:
        own = [r for r in output if r['scope'] == scope]
        require(len(own) == 3 and len({(r['recall_at_6'], r['exact_match']) for r in own}) == 1,
            'Finite/input change altered actual quality; aggregate equality is additional to strict event-trace equality')
    return output


def report_batch(phase):
    from . import prefetch_postcopy_cost_bench as experiment
    inputs = {}
    cfg = old._configuration(experiment.ROOT, inputs)
    CPU = cpu_evidence(experiment, cfg, inputs)
    result = collect(experiment.ROOT, phase, cfg, inputs, experiment.prediction_reference)
    pairs = [r for candidate, reference in PAIRS for r in paired_results(
        result['requests'], result['ids'], phase=phase, candidate=candidate, reference=reference)]
    eligible = candidate_gate(pairs, phase=phase)
    quality = quality_summary(result['quality'], result['ids'])
    value = dict(passed=True, identity=cfg['identity'], phase=phase, eligible_methods=eligible,
        performance=result['summary'], paired=pairs, actual_fixed10_quality=quality,
        resources=result['resources'], maintenance=result['maintenance'], metadata_and_input_smokes=result['proofs'],
        reference_checks=145800, actual_raw_requests=132, actual_event_scopes=99,
        actual_postcopy_requests=99, actual_no_view_requests=33, actual_prediction_trace_equality_checked=True,
        prediction_trace_signatures=result['prediction_trace_signatures'], CPU_evidence=CPU,
        aggregation='Within each request mean of3 rounds, then10 requests equal;2000 whole-request paired bootstrap,seed17',
        inputs=inputs, objective_complete=False)
    dest = experiment.ROOT/'report'/phase
    experiment.budget(3 << 20)
    dest.mkdir(parents=True, exist_ok=True)
    for filename, key in (('trials.csv', 'rows'), ('by_request.csv', 'requests'), ('summary.csv', 'summary'), ('quality.csv', 'quality')):
        old._write(dest/filename, result[key])
    old._write(dest/'paired.csv', pairs)
    old._write(dest/'quality_summary.csv', quality)
    atomic_json(dest/'summary.json', value)
    return dict(passed=True, phase=phase, eligible_methods=eligible, paired=pairs,
        summary_path=str(dest/'summary.json'), summary_sha256=sha_file(dest/'summary.json'),
        reference_checks=145800, raw_requests=132, objective_complete=False)


def _batch(root, phase, cfg, inputs):
    from .speculating_experts import usable
    name = 'report'+phase[-1]
    receipt = old._read(root/'receipts'/(name+'.json'), inputs)
    output_path = root/'phases'/(name+'.json')
    output = old._read(output_path, inputs)
    attempt = Path(receipt['attempt'])
    require(receipt['passed'] and output['passed'] and not receipt['gpu']
        and receipt['identity'] == output['identity'] == cfg['identity']
        and receipt['output_sha256'] == sha_file(output_path)
        and receipt['terminal_sha256'] == sha_file(attempt/'terminal.json')
        and receipt['release_sha256'] == sha_file(attempt/'release.json') and usable(attempt, False),
        'Actual batch report must exit normally and release before its decision')
    result = output['result']
    value = old._read(result['summary_path'], inputs)
    require(sha_file(result['summary_path']) == result['summary_sha256']
        and value['identity'] == cfg['identity'] and value['phase'] == phase
        and value['reference_checks'] == 145800 and value['actual_raw_requests'] == 132
        and value['actual_event_scopes'] == 99 and value['actual_postcopy_requests'] == 99
        and value['actual_no_view_requests'] == 33 and value['actual_prediction_trace_equality_checked']
        and value['paired'] == result['paired']
        and candidate_gate(value['paired'], phase=phase) == result['eligible_methods'], 'Actual batch report coverage/paired values changed')
    return value


def _fresh_workers(root, cfg, inputs):
    from .speculating_experts import usable
    records = []
    for phase in ('confirm1', 'confirm2'):
        receipt = old._read(root/'receipts'/(phase+'.json'), inputs)
        attempt = Path(receipt['attempt'])
        terminal = old._read(attempt/'terminal.json', inputs)
        release = old._read(attempt/'release.json', inputs)
        require(receipt['passed'] and receipt['gpu'] and receipt['identity'] == cfg['identity']
            and receipt['terminal_sha256'] == sha_file(attempt/'terminal.json')
            and receipt['release_sha256'] == sha_file(attempt/'release.json') and usable(attempt, True),
            'Each measured GPU worker must have actual normal exit/release')
        records.append((receipt, terminal, release))
    one, two = records
    parse = lambda value: datetime.datetime.fromisoformat(value.replace('Z', '+00:00'))
    require(one[0]['attempt'] != two[0]['attempt'] and one[2]['container_id'] != two[2]['container_id']
        and parse(one[1]['FinishedAt']) <= parse(two[1]['StartedAt'])
        and parse(one[2]['gpu_release']['checked_at']) <= parse(two[1]['StartedAt']),
        'Worker1 actual exit/NVML release must precede independent fresh worker2')
    report1 = old._read(root/'receipts/report1.json', inputs)
    term = old._read(Path(report1['attempt'])/'terminal.json', inputs)
    require(parse(term['FinishedAt']) <= parse(two[1]['StartedAt']), 'CPU report1 decision must finish before worker2 starts')


def report():
    from . import prefetch_postcopy_cost_bench as experiment
    inputs = {}
    root = experiment.ROOT
    cfg = old._configuration(root, inputs)
    summaries = {'confirm1': _batch(root, 'confirm1', cfg, inputs)}
    decision = old._read(root/'confirmation_decision.json', inputs)
    first = candidate_gate(summaries['confirm1']['paired'], phase='confirm1')
    require(decision['identity'] == cfg['identity'] and decision['all_ten_request_ids'] == list(experiment.REQUEST_IDS)
        and decision['no_request_exclusion'] and decision['eligible_methods'] == first
        and decision['second_worker_enabled'] is bool(first), 'First-batch continuation decision changed')
    if first:
        summaries['confirm2'] = _batch(root, 'confirm2', cfg, inputs)
        _fresh_workers(root, cfg, inputs)
    else:
        require(not any((root/name).exists() for name in ('receipts/confirm2.json', 'phases/confirm2.json',
            'receipts/report2.json', 'phases/report2.json', 'confirm2/setup.json', 'report/confirm2/summary.json')),
            'Second worker remains unmeasured after no first-batch eligible candidate')
    outcome = confirmation_outcome({phase: value['paired'] for phase, value in summaries.items()})
    performance = [dict(row, phase=phase) for phase, value in summaries.items() for row in value['performance']]
    pairs = [row for value in summaries.values() for row in value['paired']]
    qualities = [dict(row, phase=phase) for phase, value in summaries.items() for row in value['actual_fixed10_quality']]
    value = dict(passed=True, identity=cfg['identity'], objective_complete=False, **outcome,
        performance=performance, paired=pairs, actual_fixed10_quality=qualities,
        request_ids=list(experiment.REQUEST_IDS), inputs=inputs, caveats=[
            'All four methods retain310 layer-local slots/resident physical1/full50/default automaticGC/native model/Top4 prefetch.',
            'Every predictor has the same single-layer local gamma math and strict actual candidate/fallback/ranked6 trace; no quality subset is selected.',
            'CPU finite proof has18 native/stage plus13 input contracts. It covers geometry, not production pinned/D2H; genuine per-request smoke evidence is separate.',
            'No-view means no Python Packet CPU-vector publication. Original53 pinned transfers and native52 true-value handles remain, and CPU IDs stay the completion endpoint.',
            'First-batch candidate qualifies only with all three lower95>=2% bounds; stable confirmation requires the same candidate in both fresh workers.',
            'Incremental finite-old and inputs-finite/old intervals are descriptive and impose no extra eligibility gate.',
            'Recommendation merely chooses the simplest confirmed implementation; it makes no incremental superiority claim.',
            'All ten requests include203 and belong to the prior50. They are not newly unseen prompts; two workers are not independent new data.',
            'CPU quiet and profile numbers never substitute for fresh model latency, and this report does not mark the user goal complete.'])
    dest = root/'report'
    experiment.budget(2 << 20)
    old._write(dest/'summary.csv', performance)
    old._write(dest/'paired.csv', pairs)
    old._write(dest/'quality_summary.csv', qualities)
    atomic_json(dest/'summary.json', value)
    lines = ['DeepSeek：相同310槽的CPU预测成本优化对照', '',
        '固定十题全部保留（含203），每批每方法三轮；默认自动GC、原生模型、提前一层、Top4。', '',
        '批次 | 方法 | 请求ms | decode ms/Token | 服务ms | CPU-ready mean/P95 ms | decode按需/预取/总复制',
        '--- | --- | ---: | ---: | ---: | ---: | ---:']
    for row in performance:
        ready = 'NA' if row['cpu_ready_ms_mean'] is None else '%.4f / %.4f' % (row['cpu_ready_ms_mean'], row['cpu_ready_ms_p95'])
        lines.append('%s | %s | %.3f | %.6f | %.3f | %s | %.1f / %.1f / %.1f' % (
            row['phase'], row['method'], row['request_ms'], row['decode_ms_per_token'], row['service_wall_ms'],
            ready, row['demand'], row['prefetch'], row['copies']))
    lines += ['', '批次 | 方法 | 主集Recall@6 | 完整Top6命中', '--- | --- | ---: | ---:']
    for row in qualities:
        if row['scope'] == 'main':
            lines.append('%s | %s | %.4f%% | %.4f%%' % (row['phase'], row['method'], 100*row['recall_at_6'], 100*row['exact_match']))
    lines += ['', '资格只看相对LRU三界：请求、decode ms/Token、服务墙钟各自请求级2000次bootstrap的95%下界均≥2%。',
        '两批交集确认：'+('、'.join(outcome['confirmed_methods']) or '无'),
        '第二批：'+('已实际测量，使用新worker' if outcome['second_worker_measured'] else '未测，首批未通过既定条件'),
        '最简已确认实现（描述性）：'+(outcome['recommended_method'] or '无'),
        'finite−old与inputs−finite/old三项增量CI单列paired.csv；不用于新增准入，不预设改动更快。',
        '数学与专家预测质量必须逐事件保持一致；no-view只取消Python Packet CPU视图，不删除53个真实输入或52个原生句柄。',
        '图片/Trace诊断与CPU quiet均不混入上述正式计时。CPU样本内存不是瞬时峰值，13GB采样目标不是硬隔离。']
    (dest/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    return dict(passed=True, objective_complete=False, stable_two_percent_achieved=outcome['stable_two_percent_achieved'],
        confirmed_methods=outcome['confirmed_methods'], recommended_method=outcome['recommended_method'],
        second_worker_measured=outcome['second_worker_measured'], summary_sha256=sha_file(dest/'summary.json'))
