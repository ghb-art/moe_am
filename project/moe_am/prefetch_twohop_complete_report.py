"""Same-layout D1/D2 actual raw readback and two-worker request-level bounds."""
from collections import Counter
from pathlib import Path
import statistics

from .common import atomic_json, sha_file
from . import prefetch_multihop_report as old
from .prefetch_stable_report import aggregate, paired_results, _phase
from .prefetch_fair_report import service_values
from .prefetch_lossless_log import decode, SCHEMA
from .prefetch_first_complete_report import metadata_proof, quality
from .prefetch_input_event_report import input_proof as event_input_proof
from . import prefetch_cold_confirm_report as bounds

require = old.require
METHODS = ('demand', 'one_event', 'two_complete_event')
ROLES = {'demand': 'demand', 'one_event': 'event', 'two_complete_event': 'cold'}
INPUT_METRICS = ('d2h_native_submit_ms_per_token', 'd2h_native_wait_ms_per_token',
    'd2h_prepare_ms_per_token', 'event_setup_us', 'event_teardown_us',
    'source0_submit_ms_per_token', 'source0_wait_ms_per_token', 'source0_bytes_per_token')


def twohop_proof(proof, *, steps, audit):
    require(proof['enabled'] and proof['mechanism'] == 'original_two_hop_rolling_one_native_entry'
        and proof['prediction_ids'] == 6 and proof['prefetch_prefix'] == 4 and proof['max_lead'] == 2
        and proof['requests'] == proof['retired_requests'] == 1 and proof['drained']
        and proof['request_audit_enabled'] is audit and proof['source0_and_actor_unchanged']
        and proof['input_D2H_vectors_per_token'] == 56
        and proof['additional_GPU_history_storage_bytes'] == proof['additional_tensor_payload_bytes'] == 0,
        'Actual original rolling-D2 path or request lifecycle changed')
    inv = proof['inventory']
    require(inv['mechanism'] == proof['mechanism'] and inv['max_lead'] == 2
        and inv['original_normal_key_bank_shared'] and inv['original_first_layer_key_bank_shared']
        and inv['history_rows'] == 50*63 and inv['online_capacity'] == 64
        and inv['online_handle_capacity'] == 64*54
        and inv['added_history_key_or_value_payload_bytes'] == inv['added_gpu_storage_bytes'] == 0
        and not inv['intermediate_Gate'] and not inv['direct_one_row_method'],
        'D2 implementation copied/reduced history or changed its two-hop mechanism')
    if not audit:
        require(proof['actual_native_calls'] is None and proof['metadata'] is None,
                'D2 call proxy or metadata probes contaminated formal timing')
        return
    require(proof['actual_native_calls'] == dict(chain_complete=25*steps, maintain_real=steps,
        publish_completed=steps, close_values=1), 'Actual D2 native-entry smoke coverage differs')
    before = proof['metadata']['before']
    full = proof['metadata']['before_retirement']
    retired = proof['metadata']['after_retirement']
    require(before['published_tokens'] == before['rolling_total_published_handles'] == 0
        and full['published_tokens'] == steps and full['rolling_total_published_handles'] == 54*steps
        and full['first_bank_online_handles'] == 2*steps
        and full['actual_audit_chain_calls'] == full['actual_audit_route_calls'] == 25*steps
        and full['actual_audit_maintenance_calls'] == steps
        and 26*steps <= full['actual_audit_match_calls'] <= 51*steps
        and retired['rolling_total_published_handles'] == retired['offline_tensor_handles'] == 0,
        'D2 true handles, final-only Gate, real maintenance or retirement is incomplete')
    for item in (before, full, retired):
        require(item['new_tensor_payload_bytes'] == item['new_gpu_storage_bytes'] == 0
            and not item['new_history_keys_or_values_copied']
            and item['rolling_online_handle_capacity'] == 64*54
            and item['rolling_metadata_capacity_bytes_estimate'] > 0
            and item['metadata_bytes_are_estimate_not_rss_peak'],
            'D2 metadata capacity or zero-added-payload evidence missing')


def input_proof(raw):
    require(raw['method'] in METHODS[1:], 'Only genuine Event predictor methods are supported')
    # Validation role only: actual raw method, timing, candidate and IDs stay
    # untouched. The existing native53-vector/Event proof is identical in D2;
    # source0's additional3 vectors are separately checked by validate_request.
    return event_input_proof(dict(raw, method='event'), enabled=True)


def _role_pairs(rows):
    require(all(r['candidate'] in ROLES and r['reference'] in ROLES for r in rows), 'Foreign paired method name')
    return [dict(r, candidate=ROLES[r['candidate']], reference=ROLES[r['reference']]) for r in rows]


def candidate_gate(pairs, *, phase):
    inverse = {value: key for key, value in ROLES.items()}
    return [inverse[name] for name in bounds.candidate_gate(_role_pairs(pairs), phase=phase)]


def confirmation_outcome(batches):
    # Reuse only the sealed statistical decision, not its model data/collector.
    result = bounds.confirmation_outcome({phase: _role_pairs(rows) for phase, rows in batches.items()})
    inverse = {value: key for key, value in ROLES.items()}
    for key in ('first_batch_eligible', 'second_batch_eligible', 'confirmed_methods'):
        if key in result:
            result[key] = [inverse[name] for name in result[key]]
    if result['recommended_method'] is not None:
        result['recommended_method'] = inverse[result['recommended_method']]
    field = 'cold_increment_proven_at_all_three_boundaries_in_both_batches'
    if field in result:
        result['two_vs_one_increment_proven_at_all_three_boundaries_in_both_batches'] = result.pop(field)
    return result


def collect(root, phase, cfg, inputs, reference):
    from .prefetch_twohop_complete_bench import plan_for, REQUEST_IDS
    from .prefetch_fused_grid_report import validate_request, _setup, _row
    from .prefetch_stable_runtime import request_plan
    require(phase in ('confirm1', 'confirm2'), 'Unknown D1/D2 confirmation phase')
    fresh = old._read(cfg['pilot_manifest'], inputs)
    items, ids = fresh['requests'], fresh['request_ids']
    require(sha_file(cfg['pilot_manifest']) == cfg['pilot_manifest_sha256']
        and tuple(ids) == tuple(REQUEST_IDS) and ids == [r['id'] for r in items]
        and len(ids) == len(set(ids)) == 10, 'All ten original requests including203 are required')
    plan = plan_for()
    methods = {m['name']: m for m in plan['methods']}
    require(tuple(methods) == METHODS and [(m['lead'], m['k']) for m in methods.values()] == [(0, 0), (1, 4), (2, 4)],
            'Wrong D1/D2 fair comparator or prefetch prefix')
    modes = {name: False for name in METHODS}
    stage = _phase(root, phase, cfg, inputs)
    require(stage['methods'] == plan['methods'] and stage['request_ids'] == ids and stage['rounds'] == 3
        and stage['slots'] == 310 and stage['resident_depth'] == 1, 'Actual request plan/layout differs')
    truth = {r['id']: old._truth(r, inputs) for r in items}
    refs = {(lead, rid): reference(lead, rid) for lead in (1, 2) for rid in ids}
    resources = _setup(root, phase, 1, inputs)
    rows, quality_rows, proofs, event_handles = [], [], [], []
    seen, order, kinds, prefill = set(), [], Counter(), {}
    checks = twohop_requests = 0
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
            require(actual['compact_projection'] and actual['finite_commit']
                and actual['additional_GPU_history_storage_bytes'] == 0, 'Shared exact CPU helpers are missing')
            if name == 'one_event':
                metadata_proof(actual['first_complete'], steps=raw['decode_steps'], audit=audit)
                require(actual['twohop_complete'] is None, 'D2 path leaked into D1')
                ranked = actual['ranked_gate_smoke']
                if audit:
                    require(ranked['enabled'] and ranked['coverage_passed'] and ranked['calls'] == 25*raw['decode_steps']
                        and ranked['additional_history_key_value_or_weight_storage_bytes'] == 0, 'D1 original ranked-Gate smoke is incomplete')
                else:
                    require(ranked is None, 'Ranked-Gate diagnostic leaked into formal D1')
            else:
                require(actual['first_complete'] is None and actual['ranked_gate_smoke'] is None,
                        'D1-only implementation/diagnostics were attached to D2')
                twohop_proof(actual['twohop_complete'], steps=raw['decode_steps'], audit=audit)
                twohop_requests += 1
                source0 = raw['queue']['first_inputs']
                extra.update(source0_submit_ms_per_token=source0['submit_ns']/raw['decode_steps']/1e6,
                    source0_wait_ms_per_token=source0['wait_ns']/raw['decode_steps']/1e6,
                    source0_bytes_per_token=source0['bytes']/raw['decode_steps'])
            extra.update(input_proof(raw))
            event_handles.append(dict(kind=kind, proof=actual['input_event']))
            ordinary = raw['queue']['inputs']
            for native, metric in (('d2h_native_inner_submit_ns', 'd2h_native_submit_ms_per_token'),
                    ('d2h_native_inner_wait_ns', 'd2h_native_wait_ms_per_token'), ('d2h_prepare_wall_ns', 'd2h_prepare_ms_per_token')):
                extra[metric] = ordinary[native]/raw['decode_steps']/1e6
            if audit:
                proofs.append(dict(id=rid, method=name, kind=kind, first_complete=actual['first_complete'],
                    twohop_complete=actual['twohop_complete'], input_event=actual['input_event']))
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
            and twohop_requests == 33 and checks == 97200, 'All99 actual requests,33 D2 retirements and97200 forecasts are required')
    require(order == [(r['kind'], r['item']['id'], r['method']['name'], r['repeat']) for r in request_plan(plan, items)],
            'Frozen request/method/repeat rotation changed')
    require(len(event_handles) == 66 and len({r['proof']['actual_completion_handle'] for r in event_handles}) == 1
        and sum(r['proof']['initialization_this_scope'] for r in event_handles) == 1
        and event_handles[0]['kind'] == 'smoke' and event_handles[0]['proof']['initialization_this_scope'],
        'One worker-lifetime Event must initialize once in smoke and serve all66 predictor requests')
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
        for metric in bounds.CORE_METRICS:
            record[metric+'_p95_over_request_means'] = old.quantile([r[metric] for r in own], .95)
    return dict(rows=rows, requests=requests, summary=summary, quality=quality_rows, proofs=proofs,
        resources=resources, maintenance=maintenance, ids=ids, reference_checks=checks,
        actual_event_scopes=66, actual_twohop_complete_requests=twohop_requests)


def report_batch(phase):
    from .prefetch_twohop_complete_bench import ROOT, CPU_ONE, CPU_TWO, budget, prediction_reference
    inputs = {}
    cfg = old._configuration(ROOT, inputs)
    for folder, key in ((CPU_ONE, 'CPU_one_complete_sha256'), (CPU_TWO, 'CPU_two_complete_sha256')):
        path = folder/'complete.json'
        old._read(path, inputs)
        require(inputs[str(path)] == cfg[key], 'CPU completion evidence changed: '+key)
    result = collect(ROOT, phase, cfg, inputs, prediction_reference)
    pairs = [r for candidate, reference in (('one_event', 'demand'), ('two_complete_event', 'demand'), ('two_complete_event', 'one_event'))
             for r in paired_results(result['requests'], result['ids'], phase=phase, candidate=candidate, reference=reference)]
    eligible = candidate_gate(pairs, phase=phase)
    quality_summary = []
    for method, scope in sorted({(r['method'], r['scope']) for r in result['quality']}):
        part = [r for r in result['quality'] if (r['method'], r['scope']) == (method, scope)]
        groups = [[r for r in part if r['id'] == rid] for rid in result['ids']]
        require(all(len(group) == 3 for group in groups), 'Actual accuracy request repeats are incomplete')
        quality_summary.append(dict(method=method, scope=scope, requests=10, repeats_per_request=3,
            recall_at_6=statistics.mean(statistics.mean(r['recall_at_6'] for r in group) for group in groups),
            exact_match=statistics.mean(statistics.mean(r['exact_match'] for r in group) for group in groups)))
    value = dict(passed=True, identity=cfg['identity'], phase=phase, eligible_methods=eligible,
        performance=result['summary'], paired=pairs, actual_fixed10_quality=quality_summary,
        resources=result['resources'], maintenance=result['maintenance'], metadata_and_input_smokes=result['proofs'],
        reference_checks=97200, actual_raw_requests=99, actual_event_scopes=66, actual_twohop_complete_requests=33,
        inputs=inputs, objective_complete=False)
    dest = ROOT/'report'/phase
    budget(3 << 20)
    dest.mkdir(parents=True, exist_ok=True)
    for filename, key in (('trials.csv', 'rows'), ('by_request.csv', 'requests'), ('summary.csv', 'summary'), ('quality.csv', 'quality')):
        old._write(dest/filename, result[key])
    old._write(dest/'paired.csv', pairs)
    old._write(dest/'quality_summary.csv', quality_summary)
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
        'Actual batch report CPU exit/release is unverified')
    result = output['result']
    value = old._read(result['summary_path'], inputs)
    require(sha_file(result['summary_path']) == result['summary_sha256']
        and value['identity'] == cfg['identity'] and value['phase'] == phase
        and value['reference_checks'] == 97200 and value['actual_raw_requests'] == 99
        and value['actual_event_scopes'] == 66 and value['actual_twohop_complete_requests'] == 33
        and value['paired'] == result['paired']
        and candidate_gate(value['paired'], phase=phase) == result['eligible_methods'], 'Batch summary/coverage changed')
    return value


def report():
    from .prefetch_twohop_complete_bench import ROOT, REQUEST_IDS, budget
    inputs = {}
    cfg = old._configuration(ROOT, inputs)
    summaries = {'confirm1': _batch(ROOT, 'confirm1', cfg, inputs)}
    decision = old._read(ROOT/'confirmation_decision.json', inputs)
    require(decision['identity'] == cfg['identity'] and decision['all_ten_request_ids'] == list(REQUEST_IDS)
        and decision['no_request_exclusion'] and decision['eligible_methods'] == candidate_gate(
            summaries['confirm1']['paired'], phase='confirm1')
        and decision['second_worker_enabled'] is bool(decision['eligible_methods']), 'Actual first-batch continuation decision changed')
    worker1 = old._read(ROOT/'receipts/confirm1.json', inputs)
    if decision['second_worker_enabled']:
        summaries['confirm2'] = _batch(ROOT, 'confirm2', cfg, inputs)
        worker2 = old._read(ROOT/'receipts/confirm2.json', inputs)
        require(worker1['attempt'] != worker2['attempt'], 'Two independent fresh GPU workers are required')
    else:
        require(not (ROOT/'receipts/confirm2.json').exists() and not (ROOT/'phases/confirm2.json').exists(),
                'Second GPU worker was forbidden after unsuccessful first-batch bounds')
    outcome = confirmation_outcome({phase: value['paired'] for phase, value in summaries.items()})
    performance = [dict(row, phase=phase) for phase, value in summaries.items() for row in value['performance']]
    pairs = [row for value in summaries.values() for row in value['paired']]
    quality_rows = [dict(row, phase=phase) for phase, value in summaries.items() for row in value['actual_fixed10_quality']]
    result = dict(passed=True, identity=cfg['identity'], objective_complete=False, **outcome,
        performance=performance, paired=pairs, actual_fixed10_quality=quality_rows, inputs=inputs,
        request_ids=list(REQUEST_IDS), caveats=[
            'All three methods use identical310slots/resident physical layer1/full50 history/default automaticGC/native execution and Top4 prefetch budget.',
            'D2 is the original two distinct Gate/match hops with four ordered BF16 additions and only the final Gate. It is not the direct-one-row approximation.',
            'D2 adds source0 three-vector input to the shared original53-vector D2H. Submission/wait durations overlap and are not additive causal model overhead.',
            'Pure implementation equivalence/timing of oldD2 versus newD2 is the independently measured CPU stage; this system trial compares D1,D2 and fairLRU.',
            'Request/Token/whole-service timing each require lower95>=2% in both workers. Completion alone does not update the user goal.',
            'All ten requests,including203,belong to the original50 and are not unseen data. Two fresh workers do not create independent new request samples.'])
    dest = ROOT/'report'
    budget(2 << 20)
    old._write(dest/'summary.csv', performance)
    old._write(dest/'paired.csv', pairs)
    old._write(dest/'quality_summary.csv', quality_rows)
    atomic_json(dest/'summary.json', result)
    lines = ['DeepSeek：同310槽的一层与真正两层预测预取', '',
        '固定十题全部保留；各批独立新worker，同默认自动GC，十题×三方法×三轮。', '',
        '批次 | 方法 | 请求ms | decode ms/Token | 服务ms | CPU-ready mean/P95 ms | decode按需/预取/总复制',
        '--- | --- | ---: | ---: | ---: | ---: | ---:']
    for row in performance:
        ready = 'NA' if row['cpu_ready_ms_mean'] is None else '%.4f / %.4f' % (row['cpu_ready_ms_mean'], row['cpu_ready_ms_p95'])
        lines.append('%s | %s | %.3f | %.6f | %.3f | %s | %.1f / %.1f / %.1f' % (
            row['phase'], row['method'], row['request_ms'], row['decode_ms_per_token'], row['service_wall_ms'],
            ready, row['demand'], row['prefetch'], row['copies']))
    lines += ['', '批次 | 方法 | 主集Recall@6 | 完整Top6命中', '--- | --- | ---: | ---:']
    for row in quality_rows:
        if row['scope'] == 'main':
            lines.append('%s | %s | %.4f%% | %.4f%%' % (row['phase'], row['method'], 100*row['recall_at_6'], 100*row['exact_match']))
    lines += ['', '三项界限：请求、decode ms/Token、含维护服务墙钟，各自请求级2000次bootstrap。',
        '达成两批2%门槛的方法：'+('、'.join(outcome['confirmed_methods']) or '无'),
        '建议：'+(outcome['recommended_method'] or '证据不足，未确认新方法'),
        '第二批：'+('已实际测量' if outcome['second_worker_measured'] else '未测；首批未通过预设条件'),
        'two_complete_event−one_event的各项95%区间单列于paired.csv，不能把更早触发直接解释为端到端加速。',
        '一层是原FirstComplete/Event；两层共用原source0、actor、56向量输入与Event，仅将已验证的原两hop数学合并为一个native入口。',
        '以上是固定十题的条件结果；不剔除203、不称新未见数据、不自动标记用户目标完成。']
    (dest/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    return dict(passed=True, objective_complete=False, stable_two_percent_achieved=outcome['stable_two_percent_achieved'],
        confirmed_methods=outcome['confirmed_methods'], recommended_method=outcome['recommended_method'],
        second_worker_measured=outcome['second_worker_measured'], summary_sha256=sha_file(dest/'summary.json'))
