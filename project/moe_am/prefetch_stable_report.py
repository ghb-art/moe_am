"""Request-equal selection and two-batch >=2% confirmation, without GPU work."""
from collections import Counter, defaultdict
from pathlib import Path
import math
import random
import statistics

from .common import atomic_json, read_json, sha_file
from . import prefetch_multihop_report as old

CORE_METRICS = ('request_ms', 'decode_ms_per_token', 'service_wall_ms')
SERVICE_METRICS = ('service_wall_ms', 'callback_wall_ms', 'maintenance_wall_ms')
EXTRA_METRICS = SERVICE_METRICS + ('cpu_rss_bytes', 'cpu_pss_bytes', 'prefill_copies',
                                  'all_physical_copies', 'all_copy_bytes')
require = old.require


def bootstrap_interval(values, *, repeats=2000, seed=17):
    """Whole-request resampling; positive relative values mean faster."""
    require(repeats == 2000 and values and all(math.isfinite(v) for v in values),
            'Need finite request pairs and the frozen2000 bootstrap resamples')
    rng = random.Random(seed)
    boot = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(repeats))
    return statistics.mean(values), boot[49], boot[1949]


def aggregate(rows, methods, request_ids, rounds=3):
    """Never let a long trajectory or an extra repeat increase request weight."""
    expected = {(rid, method, repeat) for rid in request_ids for method in methods for repeat in range(rounds)}
    actual = [(r['id'], r['method'], r['round']) for r in rows]
    require(len(actual) == len(set(actual)) and set(actual) == expected,
            'Missing, duplicate or unexpected stable request/round')
    metrics = old.PERFORMANCE + EXTRA_METRICS
    requests = []
    for rid in request_ids:
        for method in methods:
            own = [r for r in rows if r['id'] == rid and r['method'] == method]
            requests.append(dict(id=rid, method=method,
                **{name: old._mean([r[name] for r in own]) for name in metrics}))
    summary = [dict(method=method, requests=len(request_ids), repeats_per_request=rounds,
        **{name: old._mean([r[name] for r in requests if r['method'] == method]) for name in metrics})
        for method in methods]
    return requests, summary


def paired_results(requests, request_ids, *, phase, candidate='optimized', reference='demand'):
    index = {(r['id'], r['method']): r for r in requests}
    require(len(index) == len(requests), 'Duplicate request average')
    output = []
    for metric in CORE_METRICS:
        pairs = [(index[rid, candidate][metric], index[rid, reference][metric]) for rid in request_ids]
        require(all(math.isfinite(p) and math.isfinite(d) and p > 0 and d > 0 for p, d in pairs),
                'Missing, zero or nonfinite paired latency')
        gain, low, high = bootstrap_interval([1-p/d for p, d in pairs])
        difference, dlow, dhigh = bootstrap_interval([p-d for p, d in pairs])
        output.append(dict(phase=phase, candidate=candidate, reference=reference, metric=metric,
            request_equal_relative_speedup=gain, relative_speedup_low95=low, relative_speedup_high95=high,
            difference=difference, difference_low95=dlow, difference_high95=dhigh,
            requests=len(request_ids), repeats_per_request=3, bootstrap_repeats=2000, bootstrap_seed=17,
            two_percent_passed=low >= .02))
    return output


def stable_two_percent_achieved(batches):
    """A completed campaign, a negative difference or a good pilot is insufficient."""
    require(set(batches) == {'confirm1', 'confirm2'}, 'Two complete confirmation batches are required')
    for phase, rows in batches.items():
        require(len(rows) == 3 and {r['metric'] for r in rows} == set(CORE_METRICS),
                'All three confirmation timing boundaries are required')
        require(all(r['phase'] == phase and r['candidate'] == 'optimized' and r['reference'] == 'demand'
                    and r['requests'] == 10 and r['repeats_per_request'] == 3
                    and r['bootstrap_repeats'] == 2000 for r in rows), 'Foreign confirmation scope')
    return all(r['relative_speedup_low95'] >= .02 for rows in batches.values() for r in rows)


def select_configuration(summaries, requests):
    candidates = [r for r in summaries if r['method'] == 'optimized']
    require(len(candidates) == 3 and {r['resident_depth'] for r in candidates} == {1, 2, 3}
        and all(r['lead'] == r['resident_depth'] and r['k'] == 4 for r in candidates),
        'Selection must cover all three optimized Top4 pilots')
    ranked = [];reference_ids = None
    for candidate in candidates:
        depth = candidate['resident_depth']
        pairs = {(r['id'], r['method']): r for r in requests if r['resident_depth'] == depth
                 and r['method'] in ('demand', 'optimized')}
        ids = {rid for rid, method in pairs if method == 'demand'}
        require(ids and set(pairs) == {(rid, method) for rid in ids for method in ('demand', 'optimized')},
                'Pilot selection requires each optimized request paired with its same-layout LRU')
        require(reference_ids is None or ids == reference_ids, 'Pilot selection request identities differ')
        reference_ids = ids
        gains = {}
        for metric in CORE_METRICS:
            values = [(pairs[rid, 'optimized'][metric], pairs[rid, 'demand'][metric]) for rid in sorted(ids)]
            require(all(math.isfinite(p) and math.isfinite(d) and p > 0 and d > 0 for p, d in values),
                    'Pilot selection has invalid paired latency')
            gains[metric] = statistics.mean(1-p/d for p, d in values)
        ranked.append(dict(candidate, selection_mean_relative_gains=gains,
                           selection_min_mean_relative_gain=min(gains.values())))
    ranking = sorted(ranked, key=lambda r: (-r['selection_min_mean_relative_gain'],
                                            r['service_wall_ms'], r['lead']))
    best = ranking[0]
    return dict(depth=best['resident_depth'], lead=best['lead'], k=4, method='optimized'), ranking


def _phase(root, phase, cfg, inputs):
    from .speculating_experts import usable
    proof = old._read(root/'receipts'/(phase+'.json'), inputs)
    path = root/'phases'/(phase+'.json')
    stage = old._read(path, inputs)
    require(proof['passed'] and stage['passed'] and proof['identity'] == stage['identity'] == cfg['identity']
        and proof['output_sha256'] == sha_file(path) and proof['gpu'] is True
        and usable(Path(proof['attempt']), True), 'Unverified normal exit/release or changed stage: '+phase)
    for name in ('terminal.json', 'release.json'):
        require(proof[name.split('.')[0]+'_sha256'] == sha_file(Path(proof['attempt'])/name),
                'Worker terminal/release receipt changed: '+phase)
    return stage['result']


def _input_sets(cfg, inputs):
    manifests = []
    for key, count in (('pilot_manifest', 5), ('confirmation_manifest', 10)):
        path = Path(cfg[key]);value = old._read(path, inputs)
        require(inputs[str(path)] == cfg[key+'_sha256'], 'Frozen input manifest changed')
        rows = value['requests'];ids = [r['id'] for r in rows]
        require(len(ids) == len(set(ids)) == count and value['request_ids'] == ids,
                'Wrong or duplicate frozen request identities')
        groups = set()
        for row in rows:
            meta = old._read(row['metadata_path'], inputs)
            require(inputs[str(row['metadata_path'])] == row['metadata_sha256']
                and meta['id'] == row['id'] and meta['input_ids'] == row['input_ids'],
                'Original metadata or input IDs changed')
            groups.add(meta['document_group'])
        require(len(groups) == count, 'Repeated document group in evaluation list')
        manifests.append((rows, groups))
    require(manifests[0][1].isdisjoint(manifests[1][1]), 'Pilot and confirmation groups overlap')
    return manifests[0][0], manifests[1][0]


def _service(raw):
    timing = raw['cpu_memory_after_request'].get('service_timing')
    require(isinstance(timing, dict) and timing['method'] == raw['method']
        and timing['request_id'] == raw['id'] and timing['managed'] is True
        and timing['diagnostic_trace'] is False, 'Formal service timing or shared GC policy missing')
    values = {name: timing[name] for name in SERVICE_METRICS}
    require(all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0 for x in values.values())
        and values['service_wall_ms']+1e-6 >= values['callback_wall_ms']+values['maintenance_wall_ms']
        and values['callback_wall_ms'] >= raw['request_ms'], 'Service does not include actual request and maintenance')
    maintenance = timing['maintenance']
    require(maintenance['generation'] == 2 and maintenance['reason'] == 'request_full_gc'
        and abs(maintenance['wall_ns']/1e6-values['maintenance_wall_ms']) < 1e-6,
        'Per-request full GC cost is unmeasured or excluded')
    return values


def _collect(root, phase, cfg, items, inputs, reference, *, selected_depth=None):
    from .prefetch_fused_grid_cache import slots
    from .prefetch_fused_grid_report import validate_request, _setup
    stage = _phase(root, phase, cfg, inputs)
    depth = int(phase[-1]) if phase.startswith('pilot') else selected_depth
    require(depth in (1, 2, 3) and stage['resident_depth'] == depth and stage['rounds'] == 3,
            'Wrong stable layout or repetitions')
    parameters = {'demand': dict(name='demand', lead=0, k=0, candidate=False),
                  'optimized': dict(name='optimized', lead=depth, k=4, candidate=True)}
    if phase.startswith('pilot'):
        parameters['base'] = dict(name='base', lead=depth, k=4, candidate=False)
    require({m['name']: m for m in stage['methods']} == parameters, 'Stable method plan differs')
    names = list(parameters);ids = [r['id'] for r in items]
    require(stage['request_ids'] == ids and stage['slots'] == slots(depth), 'Committed input/layout list differs')
    truths = {item['id']: old._truth(item, inputs) for item in items}
    refs = {rid: reference(depth, rid) for rid in ids}
    resources = _setup(root, phase, depth, inputs)
    rows = [];seen = set();kinds = Counter();checks = 0;prefill = {}
    for proof in stage['outputs']:
        path = Path(proof['path'])
        require(path.is_relative_to(root/phase) and sha_file(path) == proof['sha256'], 'Committed raw path/SHA differs')
        raw = old._zipped(path, inputs)
        rid, name, kind = raw['id'], raw['method'], raw['grid_kind']
        require(rid in truths and name in parameters and proof['id'] == rid and proof['method'] == name
            and proof['kind'] == kind and raw['grid_identity'] == cfg['identity'], 'Foreign stable raw receipt')
        marker = kind, rid, name, raw['round']
        require(marker not in seen, 'Duplicate committed stable raw');seen.add(marker)
        require(kind in ('smoke', 'warmup', 'timing') and raw['decode_steps'] == (64 if kind == 'timing' else 8),
                'Short/incomplete or foreign measured request')
        require(raw['performance_comparison'] is (kind == 'timing') and raw['prefetch_readiness'] is None
            and raw['profiling'] is None, 'Diagnostic work contaminated formal measurement')
        actual = raw['candidate_optimization']
        if parameters[name]['candidate']:
            require(isinstance(actual, dict) and actual['compact_projection'] is True
                and actual['finite_commit'] is True and actual['additional_GPU_history_storage_bytes'] == 0,
                'Optimized CPU implementation was not actually enabled')
        else:
            require(actual is None, 'Candidate implementation leaked into the fair reference')
        checks += validate_request(raw, steps=raw['decode_steps'], method=parameters[name], depth=depth,
            reference=refs[rid] if name != 'demand' else {}, truth=truths[rid], audit=kind != 'timing')
        sequence = [(c['layer'], c['expert']) for c in raw['transfers'] if c['phase'] == 'prefill']
        require(rid not in prefill or prefill[rid] == sequence, 'Same-layout cold prefill copy order changed')
        prefill[rid] = sequence;kinds[kind] += 1
        if kind != 'timing':
            continue
        from .prefetch_fused_grid_report import _row
        row = _row(raw, parameters[name]);row.update(_service(raw))
        row.update(phase=phase, resident_depth=depth, expert_slots=slots(depth),
            lead=parameters[name]['lead'], k=parameters[name]['k'])
        rows.append(row)
    expected_formal = len(ids)*len(names)*3
    require(kinds == Counter(smoke=2*len(names), warmup=len(names), timing=expected_formal)
        and stage['formal_requests'] == expected_formal, 'Stable stage did not execute its complete scope')
    requests, summary = aggregate(rows, names, ids, 3)
    for collection in (requests, summary):
        for row in collection:
            row.update(phase=phase, resident_depth=depth, expert_slots=slots(depth),
                lead=parameters[row['method']]['lead'], k=parameters[row['method']]['k'])
    maintenance = []
    for path in sorted((root/phase/'maintenance').glob('*.json')):
        value = old._read(path, inputs)
        require(value['identity'] == cfg['identity'] and value['gc']['managed'] is True
            and value['gc']['gc_state_restored'] is True and value['gc']['diagnostic_only'] is False,
            'Missing GC state restoration or wrong formal maintenance policy')
        maintenance.append(value)
    require(maintenance, 'Independent worker maintenance/continuous timing is missing')
    return dict(rows=rows, requests=requests, summary=summary, resources=resources,
                maintenance=maintenance, reference_checks=checks)


def _selection(root, cfg, pilot, inputs, reference):
    results = {f'pilot{d}': _collect(root, f'pilot{d}', cfg, pilot, inputs, reference) for d in (1, 2, 3)}
    summaries = [r for result in results.values() for r in result['summary']]
    selected, ranking = select_configuration(summaries,
        [r for result in results.values() for r in result['requests']])
    value = dict(passed=True, identity=cfg['identity'], selected=selected, ranking=ranking,
        rule='Maximize minimum of three same-layout-LRU paired request-equal mean relative gains (service INCLUDING fullGC, core request, decode); tie min service then shorter lead; K4 fixed',
        scope='Pilot selection on five requests only; independent confirmation criteria are evaluated afterward',
        cache_and_lead_coupled=True, inputs=dict(inputs),
        reference_checks=sum(r['reference_checks'] for r in results.values()))
    return value, results


def select():
    from .prefetch_stable import ROOT, budget, prediction_reference
    inputs = {};cfg = old._configuration(ROOT, inputs)
    pilot, _ = _input_sets(cfg, inputs)
    value, _ = _selection(ROOT, cfg, pilot, inputs, prediction_reference)
    path = ROOT/'selection.json'
    if path.exists():
        require(read_json(path) == value, 'Frozen stable selection changed')
    else:
        budget(128 << 10);atomic_json(path, value)
    return value


def _trace_summary(root, cfg, inputs):
    stage = _phase(root, 'trace', cfg, inputs)
    files = sorted((root/'trace'/'maintenance').glob('*.json'))
    require(files, 'Default-GC diagnostic trace is missing')
    summaries = [];events = []
    for path in files:
        value = old._read(path, inputs);gc = value['gc']
        require(value['identity'] == cfg['identity'] and gc['managed'] is False and gc['diagnostic_only'] is True
            and gc['gc_state_restored'] and gc['trace_complete'], 'GC diagnostic was incomplete or unrestored')
        summaries.append(dict(path=str(path), passed=value['passed'], requests=gc['requests'],
            continuous_wall_ms=gc['continuous_wall_ms'], controller_total_wall_ms=gc['controller_total_wall_ms']))
        for row in gc['trace_events']:
            events.append(dict(row, source_path=str(path)))
    return dict(diagnostic_only=True, stage_requests=stage['requests'], worker_summaries=summaries,
        events=events, events_by_generation=dict(Counter(r['generation'] for r in events)),
        gen2_max_ms=max((r['wall_ns']/1e6 for r in events if r['generation'] == 2 and r['wall_ns'] is not None), default=None),
        interpretation='GC trigger stacks locate the allocation that triggered scanning; they do not identify the types of reclaimed objects. Diagnostic latency is not formal performance.')


def report():
    from .prefetch_stable import ROOT, budget, prediction_reference
    from .prefetch_fused_grid_report import _quality
    inputs = {};cfg = old._configuration(ROOT, inputs)
    pilot, confirmation = _input_sets(cfg, inputs)
    selection, pilots = _selection(ROOT, cfg, pilot, inputs, prediction_reference)
    require(read_json(ROOT/'selection.json') == selection, 'Selection changed after confirmation')
    selected_depth = selection['selected']['depth']
    confirmations = {phase: _collect(ROOT, phase, cfg, confirmation, inputs, prediction_reference,
        selected_depth=selected_depth) for phase in ('confirm1', 'confirm2')}
    trace = _trace_summary(ROOT, cfg, inputs)
    paired = {phase: paired_results(value['requests'], [r['id'] for r in confirmation], phase=phase)
              for phase, value in confirmations.items()}
    achieved = stable_two_percent_achieved(paired)
    results = {**pilots, **confirmations}
    trials = [row for result in results.values() for row in result['rows']]
    requests = [row for result in results.values() for row in result['requests']]
    summaries = [row for result in results.values() for row in result['summary']]
    pilot_pairs = [row for phase, value in pilots.items() for candidate in ('base', 'optimized')
        for row in paired_results(value['requests'], [r['id'] for r in pilot], phase=phase, candidate=candidate)]
    all_pairs = pilot_pairs+[row for rows in paired.values() for row in rows]
    quality = _quality(inputs)
    memory = {phase: dict(setup=result['resources']['setup'], sampled=result['resources']['memory']['sampled_peak'],
                         continuous_maintenance=result['maintenance']) for phase, result in results.items()}
    summary = dict(passed=True, campaign_complete=True, identity=cfg['identity'],
        stable_two_percent_achieved=achieved, selected=selection['selected'],
        acceptance='BOTH batches individually require lower95% of request-equal relative gain >=.02 for request, decode and GC-inclusive service',
        confirmation_paired=paired, summaries=summaries, reused_quality_reference=quality,
        gc_diagnostic=trace, resources=memory, reference_checks=sum(r['reference_checks'] for r in results.values()),
        inputs=inputs, caveats=[
            'Three rounds are averaged within each request, then requests are weighted equally. Bootstrap resamples whole requests2000 times with seed17.',
            'Both confirmation batches use the same held-out10 requests in separate workers: run-to-run replication, not two independent datasets.',
            'The10 confirmation requests are disjoint from the5 pilot groups but still reuse the conditional overlapping50-request history.',
            'Service includes per-request full GC. Core request and decode are reported separately; maintenance is not hidden outside the acceptance endpoint.',
            'Layout capacity310/364/418 changes with lead; pilot comparisons across layouts do not isolate lookahead alone.',
            'Reused50-request Recall is previous exact-reference evidence; new real smokes verify unchanged prediction semantics, not a new full accuracy experiment.',
            'Completion of this campaign does not imply the stable2% optimization goal succeeded.'])
    destination = ROOT/'report';budget(4 << 20);destination.mkdir(parents=True, exist_ok=True)
    old._write(destination/'trials.csv', trials);old._write(destination/'by_request.csv', requests)
    old._write(destination/'summary.csv', summaries);old._write(destination/'paired.csv', all_pairs)
    atomic_json(destination/'summary.json', summary)
    lines = ['DeepSeek CPU局部预测：稳定提速验证', '',
        '正式阶段完整完成；稳定至少2%目标：'+('通过' if achieved else '未通过')+'。',
        '选择配置：提前%d层、Top4、%d槽。按同布局公平LRU三指标中最弱的平均相对增益最大化选择；service包含每请求完整GC。' %
            (selected_depth, {1:310, 2:364, 3:418}[selected_depth]), '',
        '阶段 | 方法 | 核心请求ms | decode ms/Token | 含GC服务ms | GC维护ms | 按需/预取复制',
        '--- | --- | ---: | ---: | ---: | ---: | ---:']
    for row in summaries:
        lines.append('%s | %s | %.3f | %.6f | %.3f | %.3f | %.1f / %.1f' %
            (row['phase'], row['method'], row['request_ms'], row['decode_ms_per_token'],
             row['service_wall_ms'], row['maintenance_wall_ms'], row['demand'], row['prefetch']))
    lines += ['', '确认批次 | 指标 | 请求等权相对提速 | 95%区间 | 下界≥2%',
              '--- | --- | ---: | --- | ---']
    for phase, rows in paired.items():
        for row in rows:
            lines.append('%s | %s | %.3f%% | [%.3f%%, %.3f%%] | %s' %
                (phase, row['metric'], 100*row['request_equal_relative_speedup'],
                 100*row['relative_speedup_low95'], 100*row['relative_speedup_high95'],
                 '是' if row['two_percent_passed'] else '否'))
    lines += ['', '两批使用同10道未参与试点的请求，属于不同worker重复验证；不是两套独立数据。',
        '先每请求平均三轮，再请求等权；2000次整请求bootstrap。不会把负结果抹平成目标完成。',
        'GC默认行为单独诊断，触发栈不代表被回收对象的类型；诊断耗时未混入正式统计。',
        '连续worker墙钟及初始/段尾回收见summary.json，不用请求耗时之和替代连续墙钟。',
        'CPU RSS/PSS是请求结束后的采样，GPU峰值和总显存采样分别保留；不把请求后RSS称为CPU峰值。',
        '跨布局lead和缓存容量同时变化，不宣称独立的提前层数收益。']
    (destination/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    return dict(passed=True, stable_two_percent_achieved=achieved, selected=selection['selected'],
                summary_sha256=sha_file(destination/'summary.json'), output=str(destination),
                campaign_complete=True)
