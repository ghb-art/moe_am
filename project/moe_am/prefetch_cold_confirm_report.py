"""Strict ten-request, two-fresh-worker readback; no model execution."""
from pathlib import Path
import ast
import inspect
import math
import textwrap

from .common import atomic_json, sha_file
from . import prefetch_cold_insert_report as sealed
from .prefetch_stable_report import CORE_METRICS, paired_results

old, require = sealed.old, sealed.require
METHODS = ('demand', 'event', 'cold')
CANDIDATES = ('event', 'cold')
SEALED_COLLECTOR_SHA256 = '7b03b77373bcd8e473df1756ecb1e96fe08e7129f5cad7f94e2626a747b75cfb'


def adapted_collector(phase):
    """Retain every sealed raw validator, changing only phase and list counts."""
    require(phase in ('confirm1', 'confirm2'), 'Unknown confirmation batch')
    require(sha_file(sealed.__file__) == SEALED_COLLECTOR_SHA256, 'Frozen cold collector changed')
    source = textwrap.dedent(inspect.getsource(sealed.collect))
    replacements = (
        ('from .prefetch_cold_insert_bench import plan_for', 'from .prefetch_cold_confirm import plan_for'),
        ('len(ids)==len(set(ids))==5', 'len(ids)==len(set(ids))==10'),
        ("_phase(root,'pilot',cfg,inputs)", '_phase(root,CURRENT_PHASE,cfg,inputs)'),
        ("_setup(root,'pilot',1,inputs)", '_setup(root,CURRENT_PHASE,1,inputs)'),
        ("root/'pilot'", 'root/CURRENT_PHASE'),
        ("root/'pilot/maintenance'", "root/CURRENT_PHASE/'maintenance'"),
        ('Counter(smoke=6,warmup=3,timing=45)', 'Counter(smoke=6,warmup=3,timing=90)'),
        ("stage['formal_requests']==45", "stage['formal_requests']==90"),
        ('All54 real requests are required', 'All99 real requests are required'),
        ('len(events)==36', 'len(events)==66'),
        ('checks==49200', 'checks==97200'),
        ('all49200 smoke/warmup/formal', 'all97200 smoke/warmup/formal'),
    )
    changed = source
    for before, after in replacements:
        require(changed.count(before) == 1, 'Expected one sealed collector adaptation: '+before)
        changed = changed.replace(before, after)
    restored = changed
    for before, after in reversed(replacements):
        require(restored.count(after) == 1, 'Ambiguous collector restoration: '+after)
        restored = restored.replace(after, before)
    require(ast.dump(ast.parse(restored), include_attributes=False) ==
            ast.dump(ast.parse(source), include_attributes=False), 'Collector validators changed beyond declared literal/import substitutions')
    namespace = dict(sealed.collect.__globals__, CURRENT_PHASE=phase)
    exec(compile(changed, __file__+'<sealed-count-phase-adapter>', 'exec'), namespace)
    return namespace.pop('collect')


def candidate_gate(pairs, *, phase):
    """Ignore saved pass flags: inspect all six actual lower confidence bounds."""
    require(phase in ('confirm1', 'confirm2'), 'Unknown confirmation gate')
    selected = [r for r in pairs if r['candidate'] in CANDIDATES and r['reference'] == 'demand']
    require(len(selected) == 6 and {(r['candidate'], r['metric']) for r in selected} ==
            {(name, metric) for name in CANDIDATES for metric in CORE_METRICS}, 'All six candidate/LRU timing bounds are required')
    require(all(r['phase'] == phase and r['requests'] == 10 and r['repeats_per_request'] == 3
                and r['bootstrap_repeats'] == 2000 and r['bootstrap_seed'] == 17
                and all(math.isfinite(r[key]) for key in ('request_equal_relative_speedup',
                    'relative_speedup_low95', 'relative_speedup_high95'))
                and r['relative_speedup_low95'] <= r['relative_speedup_high95'] for r in selected),
            'Wrong request count, clock boundary, bootstrap or nonfinite confirmation bound')
    return [name for name in CANDIDATES if all(r['relative_speedup_low95'] >= .02
            for r in selected if r['candidate'] == name)]


def confirmation_outcome(batches):
    require(set(batches) in ({'confirm1'}, {'confirm1', 'confirm2'}), 'Require first batch and only its permitted independent repeat')
    first = candidate_gate(batches['confirm1'], phase='confirm1')
    if 'confirm2' not in batches:
        return dict(first_batch_eligible=first, confirmed_methods=[], stable_two_percent_achieved=False,
            recommended_method=None, second_worker_measured=False,
            reason='Second worker not measured; one batch cannot establish the two-worker criterion')
    require(first, 'Batch2 was forbidden after no candidate passed batch1')
    second = candidate_gate(batches['confirm2'], phase='confirm2')
    confirmed = [name for name in CANDIDATES if name in first and name in second]
    incremental = []
    for phase in ('confirm1', 'confirm2'):
        own = [r for r in batches[phase] if (r['candidate'], r['reference']) == ('cold', 'event')]
        require(len(own) == 3 and {r['metric'] for r in own} == set(CORE_METRICS)
                and all(r['phase'] == phase and r['requests'] == 10
                        and r['repeats_per_request'] == 3 and r['bootstrap_repeats'] == 2000
                        and r['bootstrap_seed'] == 17 and math.isfinite(r['difference_high95']) for r in own),
                'Cold-Event incremental intervals are required separately in both batches')
        incremental.extend(own)
    cold_increment = all(r['difference_high95'] < 0 for r in incremental)
    chosen = ('cold' if cold_increment and 'cold' in confirmed else 'event') if 'event' in confirmed else (
        'cold' if 'cold' in confirmed else None)
    return dict(first_batch_eligible=first, second_batch_eligible=second, confirmed_methods=confirmed,
        stable_two_percent_achieved=bool(confirmed), recommended_method=chosen,
        cold_increment_proven_at_all_three_boundaries_in_both_batches=cold_increment,
        second_worker_measured=True,
        reason='All three predeclared lower95 bounds passed in both fresh workers' if confirmed else
            'No candidate passed all three lower95>=2% bounds in both fresh workers')


def report_batch(phase):
    from .prefetch_cold_confirm import ROOT, EVENT_CPU, REQUEST_IDS, budget, prediction_reference
    inputs = {}
    cfg = old._configuration(ROOT, inputs)
    old._read(EVENT_CPU/'complete.json', inputs)
    require(inputs[str(EVENT_CPU/'complete.json')] == cfg['Event_CPU_complete_sha256'], 'Sealed CPU Event receipt changed')
    result = adapted_collector(phase)(ROOT, cfg, inputs, prediction_reference)
    require(tuple(result['ids']) == REQUEST_IDS and len(result['rows']) == 90 and result['reference_checks'] == 97200,
            'All ten fixed requests,90 formal rows and97200 original forecast checks are mandatory')
    cold_requests = sum(r['method'] == 'cold' for r in result['rows']) + sum(r['method'] == 'cold' for r in result['proofs'])
    require(cold_requests == 33, 'Exactly33 cold metadata lifecycles must be validated per worker')
    pairs = [r for candidate, reference in (('event', 'demand'), ('cold', 'demand'), ('cold', 'event'))
             for r in paired_results(result['requests'], result['ids'], phase=phase, candidate=candidate, reference=reference)]
    eligible = candidate_gate(pairs, phase=phase)
    value = dict(passed=True, identity=cfg['identity'], phase=phase, eligible_methods=eligible,
        performance=result['summary'], paired=pairs, resources=result['resources'], maintenance=result['maintenance'],
        metadata_and_input_smokes=result['proofs'], reference_checks=97200, actual_raw_requests=99,
        actual_event_scopes=66, actual_cold_metadata_requests=cold_requests,
        cold_prepare_calls=result['cold_prepare_calls'], cold_prepare_wall_ms=result['cold_prepare_wall_ms'], inputs=inputs,
        collector_reference_sha256=SEALED_COLLECTOR_SHA256,
        aggregation='Three repeats within each request, then ten requests equally;2000 whole-request bootstrap,seed17',
        objective_complete=False)
    dest = ROOT/'report'/phase
    budget(3 << 20)
    dest.mkdir(parents=True, exist_ok=True)
    for filename, key in (('trials.csv', 'rows'), ('by_request.csv', 'requests'), ('summary.csv', 'summary'), ('quality.csv', 'quality')):
        old._write(dest/filename, result[key])
    old._write(dest/'paired.csv', pairs)
    atomic_json(dest/'summary.json', value)
    return dict(passed=True, phase=phase, eligible_methods=eligible, paired=pairs,
        summary_path=str(dest/'summary.json'), summary_sha256=sha_file(dest/'summary.json'),
        reference_checks=97200, raw_requests=99, objective_complete=False)


def _batch_result(root, phase, cfg, inputs):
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
            'Unverified CPU batch-report exit/release/identity')
    result = output['result']
    summary = old._read(result['summary_path'], inputs)
    require(sha_file(result['summary_path']) == result['summary_sha256']
            and summary['identity'] == cfg['identity'] and summary['phase'] == phase
            and summary['reference_checks'] == 97200 and summary['actual_raw_requests'] == 99
            and summary['actual_event_scopes'] == 66 and summary['actual_cold_metadata_requests'] == 33,
            'Batch summary or required coverage changed')
    require(summary['paired'] == result['paired'] and candidate_gate(summary['paired'], phase=phase) == result['eligible_methods'],
            'Saved batch continuation gate differs from actual paired bounds')
    return summary


def report():
    from .prefetch_cold_confirm import ROOT, REQUEST_IDS, budget
    inputs = {}
    cfg = old._configuration(ROOT, inputs)
    summaries = {'confirm1': _batch_result(ROOT, 'confirm1', cfg, inputs)}
    decision = old._read(ROOT/'confirmation_decision.json', inputs)
    require(decision['identity'] == cfg['identity'] and decision['all_ten_request_ids'] == list(REQUEST_IDS)
            and decision['no_request_exclusion'] and decision['eligible_methods'] == candidate_gate(
                summaries['confirm1']['paired'], phase='confirm1')
            and decision['second_worker_enabled'] is bool(decision['eligible_methods']), 'Batch1 continuation decision changed')
    worker_receipts = [old._read(ROOT/'receipts/confirm1.json', inputs)]
    if decision['second_worker_enabled']:
        summaries['confirm2'] = _batch_result(ROOT, 'confirm2', cfg, inputs)
        worker_receipts.append(old._read(ROOT/'receipts/confirm2.json', inputs))
        require(len({r['attempt'] for r in worker_receipts}) == 2, 'Confirmation batches must use separate fresh GPU workers')
    else:
        require(not (ROOT/'receipts/confirm2.json').exists() and not (ROOT/'phases/confirm2.json').exists(),
                'A forbidden second worker was run after failed batch1 bounds')
    outcome = confirmation_outcome({phase: value['paired'] for phase, value in summaries.items()})
    pairs = [r for value in summaries.values() for r in value['paired']]
    performance = [dict(row, phase=phase) for phase, value in summaries.items() for row in value['performance']]
    value = dict(passed=True, identity=cfg['identity'], objective_complete=False,
        **outcome, performance=performance, paired=pairs, inputs=inputs,
        request_ids=list(REQUEST_IDS), batch_summaries={phase: str(ROOT/'report'/phase/'summary.json') for phase in summaries},
        caveats=['All times are newly measured within each worker; neither previous pilot nor batch1 time is substituted for a batch2 comparator.',
            'Ten requests are held apart from the five-request selection pilot, but belong to the existing50 and have appeared in previous studies. They are not unseen independent data.',
            'Both predictor groups retain full-six output and Top4 prefetch budget, original native route and same310-slot layer-local fair LRU.',
            'Default automatic GC and CPU-ready/service boundaries are identical; physical storage persists and metadata is newly created/retired per request.',
            'Cold-Event intervals are reported separately. Net extra copies cannot be decomposed uniquely into wrong predictions and cache pollution.',
            'A two-worker conditional timing criterion is not an automatic goal-completion action or a cross-dataset generalization claim.'])
    dest = ROOT/'report'
    budget(2 << 20)
    old._write(dest/'summary.csv', performance)
    old._write(dest/'paired.csv', pairs)
    atomic_json(dest/'summary.json', value)
    lines = ['DeepSeek：固定十题，两次新worker确认', '',
        '同默认自动GC、310槽、第1层常驻、全50历史、提前一层、Top4；每批各方法十题三轮。', '',
        '批次 | 方法 | 请求ms | decode ms/Token | 服务ms | CPU-ready mean/P95 ms | decode按需/预取/总复制',
        '--- | --- | ---: | ---: | ---: | ---: | ---:']
    for row in performance:
        ready = '未测' if row['cpu_ready_ms_mean'] is None else '%.4f / %.4f' % (row['cpu_ready_ms_mean'], row['cpu_ready_ms_p95'])
        lines.append('%s | %s | %.3f | %.6f | %.3f | %s | %.1f / %.1f / %.1f' % (
            row['phase'], row['method'], row['request_ms'], row['decode_ms_per_token'], row['service_wall_ms'],
            ready, row['demand'], row['prefetch'], row['copies']))
    lines += ['', '方法 | 批次 | 指标 | 请求等权加速% | 95%区间% | 下界达到2%',
              '--- | --- | --- | ---: | --- | ---']
    for row in pairs:
        if row['reference'] != 'demand':
            continue
        lines.append('%s | %s | %s | %.4f | [%.4f, %.4f] | %s' % (
            row['candidate'], row['phase'], row['metric'], 100*row['request_equal_relative_speedup'],
            100*row['relative_speedup_low95'], 100*row['relative_speedup_high95'],
            '是' if row['relative_speedup_low95'] >= .02 else '否'))
    lines += ['', '两批三项门槛全部通过：' + ('是' if outcome['stable_two_percent_achieved'] else '否'),
        '满足门槛的方法：' + ('、'.join(outcome['confirmed_methods']) or '无'),
        '简单优先的建议：' + (outcome['recommended_method'] or '证据不足，未确认新策略'),
        '第二批：' + ('已测，独立新worker' if outcome['second_worker_measured'] else '未测；首批未通过，按预设停止'),
        'Cold−Event的三项增量差值及95%区间均单列于paired.csv，不能仅凭其均值宣称冷插入解决污染。',
        '这些十题并非新的未见数据；固定请求条件下的两worker重复，不代表跨任务泛化。',
        '本报告不会自行标记用户目标完成；最终结论仍须审计与Root确认。']
    (dest/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    return dict(passed=True, stable_two_percent_achieved=outcome['stable_two_percent_achieved'],
        confirmed_methods=outcome['confirmed_methods'], recommended_method=outcome['recommended_method'],
        second_worker_measured=outcome['second_worker_measured'], objective_complete=False,
        summary_sha256=sha_file(dest/'summary.json'))
