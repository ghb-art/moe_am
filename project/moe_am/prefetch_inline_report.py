"""Common no-timing native coverage plus inline-observer request-equal reporting.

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
from .prefetch_postcopy_report import postcopy_proof
from .prefetch_input_event_report import input_proof as event_input_proof
from .prefetch_postcopy_cost_report import cpu_evidence
METHOD_SPECS=(('demand',0,0,False),('finite_event',1,4,True),('inline',1,4,True))

require = old.require
METHODS = tuple(row[0] for row in METHOD_SPECS)
CANDIDATES = METHODS[1:]
INPUT_METRICS = ('d2h_native_submit_ms_per_token', 'd2h_native_wait_ms_per_token',
    'd2h_prepare_ms_per_token', 'event_setup_us', 'event_teardown_us', 'd2h_API_calls_per_token', 'd2h_logical_vectors_per_token',
    'd2h_input_bytes_per_token', 'd2h_completion_packets_per_token')
PAIRS = tuple((name, 'demand') for name in CANDIDATES) + (('inline', 'finite_event'),)


def input_proof(raw):
    """Validation-only role alias; raw methods and53 actual APIs stay intact."""
    require(raw['method'] in CANDIDATES, 'Actual finite predictor required')
    result = event_input_proof(dict(raw,method='event'),enabled=True)
    inputs = raw['queue']['inputs'];steps = raw['decode_steps']
    require(inputs.get('d2h_backend') is None and inputs.get('d2h_batch_native_counts') is None,
        'Batch submission is disabled for this inline observer comparison')
    result.update(d2h_API_calls_per_token=inputs['d2h_copy_calls']/steps,
        d2h_logical_vectors_per_token=inputs['d2h_logical_vectors']/steps,
        d2h_input_bytes_per_token=inputs['d2h_input_bytes']/steps,
        d2h_completion_packets_per_token=inputs['d2h_packets']/steps)
    return result


def native_entry_proof(raw, cfg):
    """Coverage is real in all arms; GPU entry timing remains unmeasured."""
    require('native_entry_coverage' in raw, 'Actual common native entry scope is missing')
    value=raw['native_entry_coverage'];sources={**cfg.get('retained',{}),**cfg.get('sources',{})}
    require(value['coverage_passed'] and value['actual_entries']==26*raw['decode_steps']
        and value['timing_collected'] is False and value['drained']
        and value['captures']==1 and value['actual_decode_steps']==raw['decode_steps']
        and value['original_native_I64_validation_calls']==1
        and value['original_native_I64_validation_passed'] and value['capture_hooks_removed_before_validation']
        and value['scope_restored']
        and value['GPU_drain_verified_by_this_scope'] is False
        and isinstance(value['source_path'],str)
        and sources.get(value['source_path'])==value['source_sha256'],
        'All arms need source-bound26-layer coverage; this scope does not prove GPU drain')


def inline_proof(raw, *, steps, audit, cfg):
    """Inline callbacks change observation, never the CPU prediction math."""
    require('inline_observer' in raw, 'Explicit inline observer applicability is required')
    value=raw['inline_observer']
    if raw['method']!='inline':
        require(value is None, 'Inline forward patch leaked into a comparator')
        return
    require(value['source_sha256']==cfg['inline_source_sha256']
        and value['source_AST_reversion_verified'] and value['observer_hook_count']==2
        and value['patched_blocks']==27 and value['restored'] and value['drained']
        and value['audit_enabled'] is audit
        and value['actual_branch_callbacks']==(52*steps if audit else None)
        and value['actual_trigger_callbacks']==(25*steps if audit else None),
        'Actual inline source/27 forwards/root hooks/callback coverage/retirement differ')


def variant_proof(raw, *, steps, audit, cfg):
    from .cpu_postcopy_finite import NAME as FINITE
    require(raw['method'] in CANDIDATES, 'Foreign finite input variant')
    proof = raw['candidate_optimization']
    require(proof['compact_projection'] and proof['finite_commit']
        and proof['additional_GPU_history_storage_bytes'] == 0
        and proof['first_complete'] is None and proof['ranked_gate_smoke'] is None
        and proof['finite_commit_backend'] == 'postcopy_native', 'Same compact/query/true commit path required')
    postcopy_proof(raw, steps=steps, audit=audit)
    finite = proof['route_finite']
    require(finite['enabled'] and finite['native_module'] == FINITE
        and finite['checks'] == 'Original composed-state then logits predicates; no numerical/order/fallback change',
        'Both predictors must execute the exact same accepted finite native math')
    require(raw['residual_mechanism'] == 'postcopy_native' and not raw['old_residual_python_binding_executed'],
        'Never fabricate old Python residual/checker calls for native Postcopy')
    inputs = raw['queue']['inputs']
    require(proof['input_publication'] == 'original_CPU_vector_views' and proof['postcopy'].get('no_cpu_views') is None
        and inputs.get('d2h_cpu_view_publication') is None and inputs.get('d2h_packet_prepared_marker') is None,
        'Unproven no-view publication must not leak into either predictor')
    require(proof['postcopy'].get('native_queue') is None,
        'C-queue candidate must not leak into the inline observer comparison')
    inline_proof(raw,steps=steps,audit=audit,cfg=cfg)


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
    require(len(selected) == 6 and {(r['candidate'], r['metric']) for r in selected} ==
        {(name, metric) for name in CANDIDATES for metric in CORE_METRICS}, 'All six actual candidate/LRU timing bounds required')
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
        recommendation_scope='Descriptive simplest confirmed method finite_event→inline; does not prove incremental superiority',
        second_worker_measured=True, reason='All three lower95>=2% bounds passed in both fresh workers' if confirmed else
            'No candidate passed the three-boundary criterion in both fresh workers')



def collect(root, phase, cfg, inputs, reference):
    from .prefetch_inline_bench import plan_for, REQUEST_IDS
    from .prefetch_fused_grid_report import validate_request, _setup, _row
    from .prefetch_stable_runtime import request_plan
    require(phase in ('confirm1', 'confirm2'), 'Unknown postcopy confirmation phase')
    fresh = old._read(cfg['pilot_manifest'], inputs)
    items, ids = fresh['requests'], fresh['request_ids']
    require(sha_file(cfg['pilot_manifest']) == cfg['pilot_manifest_sha256']
        and tuple(ids) == tuple(REQUEST_IDS) and ids == [r['id'] for r in items]
        and len(ids) == len(set(ids)) == 10 and 'gsm8k:test:203' in ids,
        'All ten original requests including203 are required')
    plan = plan_for()
    methods = {m['name']: m for m in plan['methods']}
    require(tuple(methods) == METHODS and stage_specs(plan['methods']), 'Exact three original-D1 arms required')
    modes = {name: False for name in METHODS}
    stage = _phase(root, phase, cfg, inputs)
    require(stage['methods'] == plan['methods'] and stage['request_ids'] == ids and stage['rounds'] == 3
        and stage['slots'] == 310 and stage['resident_depth'] == 1, 'Actual request plan/layout differs')
    truth = {r['id']: old._truth(r, inputs) for r in items}
    refs = {(lead, rid): reference(lead, rid) for lead in (1,) for rid in ids}
    resources = _setup(root, phase, 1, inputs)
    rows, quality_rows, proofs, event_handles = [], [], [], []
    seen, order, kinds, prefill = set(), [], Counter(), {}
    checks = postcopy_requests = inline_requests = native_entries = 0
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
        native_entry_proof(raw,cfg)
        native_entries += raw['native_entry_coverage']['actual_entries']
        inline_proof(raw,steps=raw['decode_steps'],audit=audit,cfg=cfg)
        actual = raw['candidate_optimization']
        extra = {key: None for key in INPUT_METRICS}
        if name == 'demand':
            require(actual is None, 'Prediction work leaked into fair demand LRU')
        else:
            variant_proof(raw, steps=raw['decode_steps'], audit=audit, cfg=cfg)
            postcopy_requests += 1
            inline_requests += name == 'inline'
            key = rid, raw['decode_steps']
            signature = prediction_signature(raw)
            require(key not in signatures or signatures[key] == signature,
                'Actual candidate/fallback/ranked6 changed between Event and inline variants or repeats')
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
                    route_finite=actual['route_finite'], input_publication=actual['input_publication'],
                    input_event=actual['input_event'], inline_observer=raw['inline_observer'],
                    native_entry_coverage=raw['native_entry_coverage']))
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
    require(kinds == Counter(smoke=6, warmup=3, timing=90) and stage['formal_requests'] == 90
            and postcopy_requests == 66 and inline_requests == 33 and checks == 97200
            and native_entries == 151632,
            'All99 requests,66 postcopy retirements,33 inline requests,151632 native entries and97200 forecasts required')
    require(order == [(r['kind'], r['item']['id'], r['method']['name'], r['repeat']) for r in request_plan(plan, items)],
            'Frozen request/method/repeat rotation changed')
    require(len(event_handles) == 66 and len({r['proof']['actual_completion_handle'] for r in event_handles}) == 1
        and sum(r['proof']['initialization_this_scope'] for r in event_handles) == 1
        and event_handles[0]['kind'] == 'smoke' and event_handles[0]['proof']['initialization_this_scope'],
        'One worker-lifetime Event must initialize once in smoke and serve all66 predictor requests')
    require(all(names == set(CANDIDATES) for names in observed_variants.values()),
        'Both actual prediction implementations must share each evaluated request trace')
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
        actual_native_entry_requests=99,actual_native_entries=native_entries,native_entry_timing_collected=False,
        actual_event_scopes=66, actual_postcopy_requests=postcopy_requests,
        actual_inline_requests=inline_requests, actual_prediction_trace_equality_checked=True, prediction_trace_signatures=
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
        require(len(own) == 2 and len({(r['recall_at_6'], r['exact_match']) for r in own}) == 1,
            'Observation implementation changed actual quality; aggregate equality is additional to strict event-trace equality')
    return output


def protocol_evidence(experiment,cfg,inputs):
    """Actual host observer protocol audit is separate from the reused numerical proof."""
    from .speculating_experts import usable
    receipt=old._read(experiment.ROOT/'receipts/audit.json',inputs)
    output_path=experiment.ROOT/'phases/audit.json'
    output=old._read(output_path,inputs);attempt=Path(receipt['attempt']);value=output['result']
    require(receipt['passed'] and not receipt['gpu'] and output['passed']
        and receipt['identity']==output['identity']==cfg['identity']
        and receipt['output_sha256']==sha_file(output_path)
        and receipt['terminal_sha256']==sha_file(attempt/'terminal.json')
        and receipt['release_sha256']==sha_file(attempt/'release.json') and usable(attempt,False)
        and value['passed'] and value['cuda_initialized'] is False
        and type(value['tests']) is int and value['tests']>0,
        'Actual released host observer/protocol contracts required; no new math/build is claimed')
    return dict(tests=value['tests'],cuda_initialized=False,protocol_only=True,
        newly_built_native_extension=False,new_full50_math_replayed=False,
        scope='Observer/native-entry source and protocol contracts; exact CPU mathematics reuses the sealed finite proof')


def report_batch(phase):
    from . import prefetch_inline_bench as experiment
    inputs = {}
    cfg = old._configuration(experiment.ROOT, inputs)
    CPU = dict(accepted_math=cpu_evidence(experiment, cfg, inputs),
        current_protocol=protocol_evidence(experiment,cfg,inputs))
    result = collect(experiment.ROOT, phase, cfg, inputs, experiment.prediction_reference)
    pairs = [r for candidate, reference in PAIRS for r in paired_results(
        result['requests'], result['ids'], phase=phase, candidate=candidate, reference=reference)]
    eligible = candidate_gate(pairs, phase=phase)
    quality = quality_summary(result['quality'], result['ids'])
    value = dict(passed=True, identity=cfg['identity'], phase=phase, eligible_methods=eligible,
        performance=result['summary'], paired=pairs, actual_fixed10_quality=quality,
        resources=result['resources'], maintenance=result['maintenance'], metadata_and_input_smokes=result['proofs'],
        reference_checks=97200, actual_raw_requests=99, actual_event_scopes=66,
        actual_postcopy_requests=66, actual_inline_requests=33, actual_prediction_trace_equality_checked=True,
        actual_native_entry_requests=result['actual_native_entry_requests'],
        actual_native_entries=result['actual_native_entries'],native_entry_timing_collected=False,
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
        reference_checks=97200, raw_requests=99, objective_complete=False)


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
        and value['reference_checks'] == 97200 and value['actual_raw_requests'] == 99
        and value['actual_event_scopes'] == 66 and value['actual_postcopy_requests'] == 66
        and value['actual_inline_requests'] == 33 and value['actual_prediction_trace_equality_checked']
        and value['actual_native_entry_requests']==99 and value['actual_native_entries']==151632
        and value['native_entry_timing_collected'] is False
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
    from . import prefetch_inline_bench as experiment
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
        'All three methods retain310 layer-local slots/resident physical1/full50/default automaticGC/native arithmetic. Both predictors retain original D1 Top4 prefetch.',
            'Every predictor has the same single-layer local gamma math and strict actual candidate/fallback/ranked6 trace; no quality subset is selected.',
            'Accepted finite CPU31-contract/full50/80000 mathematical proof is reused. New observer contracts do not rerun or replace the mathematical proof.',
            'Both predictors retain53 CUDA memcpy APIs,53 logical vectors,217088 bytes,26 completion waits and52 native true-value handles per Token. C-queue, Batch and no-view candidates are disabled.',
            'Inline replaces77 observer module hooks by52 direct callbacks inside27 original decoder forwards, retaining only2 observer root hooks. Common cache-boundary and NativeGate hooks are separate and retained.',
            'All three methods omit common26 native-entry timing Events per Token, retaining actual entry-key coverage and original I64 route validation. GPU entry timestamps are unmeasured, not zero.',
            'Original FIFO8192/64MiB admission, worker.join, two CachedLease checks and required CUDA completion remain unchanged.',
            'First-batch candidate qualifies only with all three lower95>=2% bounds; stable confirmation requires the same candidate in both fresh workers.',
            'Incremental inline-minus-Event intervals are descriptive and impose no extra eligibility gate.',
            'Recommendation merely chooses the simplest confirmed implementation; it makes no incremental superiority claim.',
            'All ten requests include203 and belong to the prior50. They are not newly unseen prompts; two workers are not independent new data.',
            'CPU quiet and profile numbers never substitute for fresh model latency, and this report does not mark the user goal complete.'])
    dest = root/'report'
    experiment.budget(2 << 20)
    old._write(dest/'summary.csv', performance)
    old._write(dest/'paired.csv', pairs)
    old._write(dest/'quality_summary.csv', qualities)
    atomic_json(dest/'summary.json', value)
    lines = ['DeepSeek：相同310槽的原生覆盖与inline观察器对照', '',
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
        'inline−原Event增量CI单列paired.csv；不新增准入，不预设inline更快。',
        '数学与预测逐事件保持一致；两组均保留原CPU视图、53个真实输入和52个原生句柄。',
        '三组共同取消26个原生Gate入口计时Event，只保留实际覆盖；入口GPU时点未测。真实原生I64路由验证保留。',
        'inline的77→52只描述预测观察回调；公共Gate与缓存边界回调未删除。正式计时不采样callback计数。',
        '两预测组每Token均保留53次D2H API、53个逻辑向量、26次完成等待、原队列和线程join排空。',
        '图片/Trace诊断与CPU quiet均不混入上述正式计时。CPU样本内存不是瞬时峰值，13GB采样目标不是硬隔离。']
    (dest/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    return dict(passed=True, objective_complete=False, stable_two_percent_achieved=outcome['stable_two_percent_achieved'],
        confirmed_methods=outcome['confirmed_methods'], recommended_method=outcome['recommended_method'],
        second_worker_measured=outcome['second_worker_measured'], summary_sha256=sha_file(dest/'summary.json'))
