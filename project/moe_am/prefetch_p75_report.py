"""Read-only reporting for same-layout Direct-D3 Top6 versus p75 prefetch.

Prediction IDs remain the original ordered six. A separate, possibly empty,
ranked admission set controls physical prefetch. Import performs no science,
model loading, native build or GPU initialization.
"""
from collections import Counter, defaultdict
from pathlib import Path
import math
import statistics

from .common import atomic_json, sha_file
from . import prefetch_multihop_report as old
from .prefetch_lossless_log import decode, SCHEMA
from .prefetch_stable_report import aggregate, paired_results, _phase
from .prefetch_fair_report import service_values

METHODS = ('demand', 'top6', 'p75')
PAIRS = (('top6', 'demand'), ('p75', 'demand'), ('p75', 'top6'))
LIMIT = 24_000_000_000
SLOTS = 560
SLOT_BYTES = 17_301_504
require = old.require


def _field(mapping, key):
    """JSON object keys may have been converted to strings in lossless logs."""
    return mapping.get(key, mapping.get(str(key)))


def _ids(values, maximum=64):
    require(isinstance(values, (list, tuple)) and len(values) <= maximum
        and len(set(values)) == len(values)
        and all(type(value) is int and 0 <= value < 64 for value in values),
        'Invalid or duplicate expert admission IDs')
    return tuple(values)


def prediction_quality(raw):
    """Request/layer/position equal quality; candidates use true-six denominator.

    Returns per-request panels and per-layer panels for one actual repeat.
    This is coverage of a larger candidate set, never a new Top6 Recall.
    """
    method = raw['method']
    require(method in METHODS[1:], 'Demand LRU has no prediction accuracy')
    steps = raw['decode_steps']
    predictions = {(row['step'], row['layer']): row for row in raw['prediction_events']}
    gates = {(row['step'], row['target']): row for row in raw['gate_events']}
    expected = {(step, layer) for step in range(steps) for layer in range(2, 27)}
    require(len(predictions) == len(raw['prediction_events']) and set(predictions) == expected
        and len(gates) == len(raw['gate_events']) and set(gates) == expected,
        'Missing or duplicate actual forecast/admission event')
    cells = []
    for (step, layer), prediction in sorted(predictions.items()):
        predicted = _ids(prediction['ids'], 6)
        require(len(predicted) == 6, 'Forecast quality must retain six original IDs')
        gate = gates[step, layer]
        eligible = _ids(gate['ranked_prediction_ids'], 6 if method == 'top6' else 16)
        require(tuple(gate['forecast_ids']) == predicted and gate['candidate_policy'] == method
            and gate['candidate_count'] == len(eligible)
            and gate['prefetch_top_k'] == (6 if method == 'top6' else 16),
            'Prediction six and variable physical admission policy were conflated')
        if method == 'top6':
            require(eligible == predicted, 'Top6 control changed its prediction/admission order')
        true = set(_ids(raw['native_expert_ids'][step][layer-1], 6))
        require(len(true) == 6, 'Expected native six-expert truth')
        selected = set(predicted)
        cells.append(dict(step=step, layer=layer,
            recall_at_6=len(selected & true)/6, exact_match=float(selected == true),
            candidate_coverage_at_6=len(set(eligible) & true)/6,
            all_true6_in_candidates=float(true <= set(eligible)),
            candidate_count=len(eligible), empty_candidates=float(not eligible),
            fallback_rate=float(prediction['fallback_reason'] is not None)))
    panels = []
    layers = []
    metrics = ('recall_at_6', 'exact_match', 'candidate_coverage_at_6',
        'all_true6_in_candidates', 'candidate_count', 'empty_candidates', 'fallback_rate')
    for scope, first, nonresident in (('main', False, False), ('first_decode', True, False),
            ('main_nonresident', False, True), ('first_decode_nonresident', True, True)):
        own = [row for row in cells if (row['step'] == 0) is first and (not nonresident or row['layer'] > 3)]
        if not own:
            continue
        per_layer = []
        for layer in sorted({row['layer'] for row in own}):
            part = [row for row in own if row['layer'] == layer]
            entry = dict(id=raw['id'], method=method, round=raw['round'], scope=scope,
                layer=layer, events=len(part), **{key: statistics.mean(row[key] for row in part) for key in metrics})
            layers.append(entry)
            per_layer.append(entry)
        panels.append(dict(id=raw['id'], method=method, round=raw['round'], scope=scope,
            events=len(own), target_layers=len(per_layer),
            **{key: statistics.mean(row[key] for row in per_layer) for key in metrics}))
    return panels, layers


def reconcile_prefetch(raw):
    """Bind physical prefetches to the originating intent, not transport.step.

    The single background submitter serializes admissions and physical starts.
    Each (layer, expert) stream is reconciled by order plus timestamp. This
    avoids treating a model-observer step as proof of the intent's Token.
    A non-selected copy is not automatically lifetime waste or cache pollution.
    """
    physical = defaultdict(list)
    intents = defaultdict(list)
    for index, copy in enumerate(raw['transfers']):
        if copy['kind'] == 'prefetch':
            require(copy['phase'] == 'decode', 'Prefill cannot make speculative copies')
            physical[copy['layer'], copy['expert']].append((copy['submit_ns'], index, copy))
    for event in raw['gate_events']:
        for expert, action in event['actions'].items():
            if action != 'started':
                continue
            expert = int(expert)
            stamp = _field(event.get('admitted_ns', {}), expert)
            generation = _field(event.get('started_generations', {}), expert)
            require(type(stamp) is int and type(generation) is int and generation > 0,
                'Started prefetch lacks its actual admitted timestamp/generation')
            intents[event['target'], expert].append((stamp, event['step'], generation))
    require(set(physical) == set(intents), 'Physical prefetch and started-intent key sets differ')
    selected = wrong = 0
    seen = set()
    for key in physical:
        copies = sorted(physical[key], key=lambda row: (row[0], row[1]))
        events = sorted(intents[key])
        require(len(copies) == len(events), 'Physical prefetch count differs from started intentions')
        for (submit, index, copy), (admitted, step, generation) in zip(copies, events):
            require(admitted <= submit and 0 <= step < raw['decode_steps'] and index not in seen,
                'Prefetch admission/physical order is ambiguous or noncausal')
            seen.add(index)
            if key[1] in raw['native_expert_ids'][step][key[0]-1]:
                selected += 1
            else:
                wrong += 1
    return dict(prefetch_selected_at_target=selected, prefetch_not_selected_at_target=wrong,
        prefetch_intents_reconciled=len(seen))


def quality_aggregate(rows, request_ids):
    metrics = ('recall_at_6', 'exact_match', 'candidate_coverage_at_6',
        'all_true6_in_candidates', 'candidate_count', 'empty_candidates', 'fallback_rate')
    requests = []
    summary = []
    for method, scope in sorted({(row['method'], row['scope']) for row in rows}):
        for rid in request_ids:
            part = [row for row in rows if (row['id'], row['method'], row['scope']) == (rid, method, scope)]
            require(len(part) == 3 and {row['round'] for row in part} == {0, 1, 2},
                'Quality must retain three real repeats per request')
            requests.append(dict(id=rid, method=method, scope=scope,
                **{key: statistics.mean(row[key] for row in part) for key in metrics}))
        part = [row for row in requests if row['method'] == method and row['scope'] == scope]
        summary.append(dict(method=method, scope=scope, requests=len(request_ids), repeats_per_request=3,
            **{key: statistics.mean(row[key] for row in part) for key in metrics}))
    # Expanding admission must not change the six-ID predictor.
    index = {(row['id'], row['method'], row['scope']): row for row in requests}
    for rid in request_ids:
        for scope in {row['scope'] for row in rows}:
            a, b = index[rid, 'top6', scope], index[rid, 'p75', scope]
            require(all(a[key] == b[key] for key in ('recall_at_6', 'exact_match', 'fallback_rate')),
                'Candidate expansion changed the original Top6 forecast quality')
    paired = []
    for scope in sorted({row['scope'] for row in rows}):
        for metric in metrics:
            values = [index[rid, 'p75', scope][metric]-index[rid, 'top6', scope][metric] for rid in request_ids]
            mean, low, high = old.paired_interval(values)
            paired.append(dict(candidate='p75', reference='top6', scope=scope, metric=metric,
                difference=mean, low95=low, high95=high, requests=len(request_ids),
                repeats_per_request=3, bootstrap_repeats=2000, seed=17))
    return requests, summary, paired


def cost_pairs(requests, request_ids):
    """Counts, bytes and predictor costs use the same request-level pairing."""
    index = {(row['id'], row['method']): row for row in requests}
    metrics = ('copies', 'demand', 'prefetch', 'copy_bytes', 'tail_ms',
        'cpu_ready_ms_mean', 'cpu_ready_ms_p95', 'cpu_queue_ms_mean',
        'prefetch_selected_at_target', 'prefetch_not_selected_at_target')
    output = []
    for candidate, reference in PAIRS:
        for metric in metrics:
            pairs = [(index[rid, candidate][metric], index[rid, reference][metric]) for rid in request_ids]
            valid = all(type(a) in (int, float) and type(b) in (int, float)
                and math.isfinite(a) and math.isfinite(b) for a, b in pairs)
            mean, low, high = old.paired_interval([a-b for a, b in pairs]) if valid else (None, None, None)
            output.append(dict(candidate=candidate, reference=reference, metric=metric,
                difference=mean, low95=low, high95=high, measured=valid,
                reason=None if valid else 'Metric absent for one arm; no prediction cost is assigned to demand LRU',
                requests=len(request_ids), repeats_per_request=3, bootstrap_repeats=2000, seed=17))
    return output


def _resources(root, inputs):
    setup = old._read(root/'timing/setup.json', inputs)
    memory = old._read(root/'timing/memory.json', inputs)
    plan = setup['actual_memory_plan']
    init = setup['resident_initialization']
    counts = {int(key): value for key, value in setup['residency']['layer_slot_counts'].items()}
    require(setup['resident_depth'] == 3 and setup['actual_slot_count'] == SLOTS
        and plan['expert_slots'] == SLOTS and plan['per_expert_bytes'] == SLOT_BYTES
        and plan['total_gpu_limit'] == LIMIT and plan['external_context_reserve'] == 2_000_000_000
        and counts == {layer: 64 if layer <= 3 else 16 for layer in range(1, 27)}
        and init['experts'] == 192 and init['bytes'] == 192*SLOT_BYTES
        and init['resident_layers'] == [1, 2, 3], 'Actual 24GB/560-slot/front3 layout differs')
    require({(row['layer'], row['expert']) for row in init['transfers']} ==
        {(layer, expert) for layer in (1, 2, 3) for expert in range(64)}
        and len(init['transfers']) == 192, 'Resident experts were not initialized exactly once')
    require(type(memory['sampled_peak']) in (int, float) and math.isfinite(memory['sampled_peak'])
        and 0 <= memory['sampled_peak'] < LIMIT, 'Actual GPU sample target exceeded or missing')
    return dict(setup=setup, memory=memory, sampled_target_bytes=LIMIT,
        cache_payload_bytes=SLOTS*SLOT_BYTES, allocator_limit_bytes=22_000_000_000,
        interpretation='Device-wide finite-rate NVML samples, not an instantaneous hard partition')


def report(experiment):
    """Read the released 99-raw timing phase and write report tables.

    experiment supplies ROOT, EX, config(), plan_for('timing'), REQUEST_IDS,
    prediction_reference(3, request_id), and budget(additional_bytes).
    """
    from .prefetch_p75_runtime import validate_saved
    from .prefetch_stable_runtime import request_plan
    root = Path(experiment.ROOT)
    inputs = {}
    cfg = old._configuration(root, inputs)
    require(cfg['GPU_sample_target'] == LIMIT, 'Report cannot silently use the old 13GB target')
    manifest = old._read(cfg['pilot_manifest'], inputs)
    require(inputs[str(Path(cfg['pilot_manifest']))] == cfg['pilot_manifest_sha256'], 'Frozen request manifest changed')
    items, ids = manifest['requests'], manifest['request_ids']
    require(ids == [row['id'] for row in items] and tuple(ids) == tuple(experiment.REQUEST_IDS)
        and len(ids) == len(set(ids)) == 10 and 'gsm8k:test:203' in ids, 'All original fixed10 requests required')
    plan = experiment.plan_for('timing')
    methods = {row['name']: row for row in plan['methods']}
    require(tuple(methods) == METHODS and plan['depth'] == 3 and plan['rounds'] == 3
        and [(row['lead'], row['k']) for row in methods.values()] == [(0, 0), (3, 6), (3, 16)],
        'Three-arm Direct-D3 Top6/p75 comparison required')
    stage = _phase(root, 'timing', cfg, inputs)
    require(stage['methods'] == plan['methods'] and stage['request_ids'] == ids
        and stage['rounds'] == 3 and stage['resident_depth'] == 3 and stage['slots'] == SLOTS,
        'Released real timing plan/layout differs')
    resources = _resources(root, inputs)
    truths = {row['id']: old._truth(row, inputs) for row in items}
    references = {rid: experiment.prediction_reference(3, rid) for rid in ids}
    seen = set(); order = []; kinds = Counter(); rows = []; qrows = []; layers = []; checks = 0
    source_prefill = {}; signatures = {}
    for receipt in stage['outputs']:
        path = Path(receipt['path'])
        require(path.is_relative_to(root/'timing') and sha_file(path) == receipt['sha256'], 'Raw archive path/SHA differs')
        archive = old._zipped(path, inputs)
        require(archive.get('schema') == SCHEMA, 'Full lossless actual raw archive required')
        raw = decode(archive)
        rid, method, kind = raw['id'], raw['method'], raw['grid_kind']
        marker = kind, rid, method, raw['round']
        require(rid in truths and method in methods and marker not in seen
            and raw['grid_identity'] == cfg['identity']
            and (receipt['id'], receipt['method'], receipt['kind']) == (rid, method, kind),
            'Foreign, duplicate or changed actual raw result')
        seen.add(marker); order.append(marker); kinds[kind] += 1
        audit = kind in ('smoke', 'warmup')
        require(kind in ('smoke', 'warmup', 'timing') and raw['decode_steps'] == (8 if audit else 64)
            and raw['performance_comparison'] is (not audit) and raw['profiling'] is None
            and raw.get('prefetch_readiness') is None, 'Diagnostics or shortened requests leaked into formal timing')
        checked = validate_saved(raw, steps=raw['decode_steps'], method=methods[method], depth=3,
            reference={} if method == 'demand' else references[rid], truth=truths[rid], audit=audit)
        require(checked == (0 if method == 'demand' else 25*raw['decode_steps']), 'Actual reference-check coverage differs')
        checks += checked
        prefill = [(row['layer'], row['expert']) for row in raw['transfers'] if row['phase'] == 'prefill']
        require(rid not in source_prefill or source_prefill[rid] == prefill, 'Logical-cold prefill sequence changed')
        source_prefill[rid] = prefill
        if method != 'demand':
            # Full ranked-six candidate/fallback/hop identity, including score;
            # p75 admission metadata deliberately does not replace that truth.
            signature = tuple((row['step'], row['layer'], tuple(row['ids']), repr(row['candidate']),
                row['fallback_reason'], repr(row['hop_records'])) for row in raw['prediction_events'])
            key = rid, raw['decode_steps']
            require(key not in signatures or signatures[key] == signature, 'Forecast changed across policy/repeat')
            signatures[key] = signature
        if audit:
            continue
        row = old._trial_row(raw, methods[method]); row.update(service_values(raw, managed=False))
        memory = raw['cpu_memory_after_request']
        row.update(cpu_rss_bytes=memory['rss_bytes'], cpu_pss_bytes=memory['pss_bytes'],
            prefill_copies=sum(copy['phase'] == 'prefill' for copy in raw['transfers']),
            all_physical_copies=len(raw['transfers']), all_copy_bytes=len(raw['transfers'])*SLOT_BYTES,
            **reconcile_prefetch(raw))
        rows.append(row)
        if method != 'demand':
            panels, per_layer = prediction_quality(raw); qrows.extend(panels); layers.extend(per_layer)
    require(kinds == Counter(smoke=6, warmup=3, timing=90) and stage['formal_requests'] == 90
        and checks == 97200 and len(seen) == 99, 'Actual 99-raw/90-formal/97200-reference comparison incomplete')
    require(order == [(row['kind'], row['item']['id'], row['method']['name'], row['repeat'])
        for row in request_plan(plan, items)], 'Frozen round/request/method rotation differs')
    requests, summary = aggregate(rows, list(METHODS), ids, 3)
    copy_metrics = ('prefetch_selected_at_target', 'prefetch_not_selected_at_target', 'prefetch_intents_reconciled')
    for output, group_keys in ((requests, ('id', 'method')), (summary, ('method',))):
        source = rows if group_keys == ('id', 'method') else requests
        for target in output:
            own = [row for row in source if all(row[key] == target[key] for key in group_keys)]
            target.update({key: statistics.mean(row[key] for row in own) for key in copy_metrics})
    pairs = [row for candidate, reference in PAIRS for row in paired_results(requests, ids,
        phase='timing', candidate=candidate, reference=reference)]
    costs = cost_pairs(requests, ids)
    quality_requests, qualities, quality_pairs = quality_aggregate(qrows, ids)
    dest = root/'report'; experiment.budget(3 << 20); dest.mkdir(parents=True, exist_ok=True)
    for name, values in (('trials.csv', rows), ('by_request.csv', requests), ('summary.csv', summary),
            ('paired.csv', pairs), ('cost_paired.csv', costs), ('quality_repeats.csv', qrows), ('quality_by_request.csv', quality_requests),
            ('quality_summary.csv', qualities), ('quality_paired.csv', quality_pairs), ('quality_by_layer.csv', layers)):
        old._write(dest/name, values)
    value = dict(passed=True, identity=cfg['identity'], phase='timing', actual_raw_requests=99,
        formal_requests=90, actual_reference_checks=checks, requests=10, rounds=3,
        methods=list(METHODS), performance=summary, paired=pairs, cost_paired=costs, quality=qualities,
        quality_paired=quality_pairs, resources=resources,
        readiness=dict(measured=False, reason='No independent diagnostic phase was included in formal timing'),
        candidate_coverage_definition='|native Top6 intersect actual eligible candidates| / 6; p75 count <=16, not fixed-six Recall',
        copy_label_definition='Physical copies reconciled to admitted intent; not-selected at that target is not proof of lifetime waste or cache pollution',
        aggregation='Three repeats within request, then ten requests equal;2000 paired whole-request bootstrap,seed17',
        science_scope='One same-layout worker; not a two-fresh-worker stable-speedup confirmation', inputs=inputs)
    atomic_json(dest/'summary.json', value)
    text = ['DeepSeek Direct提前三层：同560槽的LRU / Top6 / p75对照', '',
        '真实模型Top6、原50题历史和原Direct单次检索不变；p75仅扩大可预取候选。',
        '同固定10题、每方法3轮；前3个MoE层全常驻，物理4–26层各16槽；24,000,000,000字节采样目标。', '',
        '方法 | 请求ms | decode ms/Token | 服务ms | CPU-ready mean/P95 ms | 按需/预取/总复制',
        '--- | ---: | ---: | ---: | ---: | ---:']
    for row in summary:
        ready = 'NA' if row['cpu_ready_ms_mean'] is None else f"{row['cpu_ready_ms_mean']:.4f}/{row['cpu_ready_ms_p95']:.4f}"
        text.append(f"{row['method']} | {row['request_ms']:.3f} | {row['decode_ms_per_token']:.6f} | {row['service_wall_ms']:.3f} | {ready} | {row['demand']:.1f}/{row['prefetch']:.1f}/{row['copies']:.1f}")
    text += ['', '方法 | 范围 | 原Top6 Recall | 完整Top6命中 | 候选覆盖真实Top6 | 候选均数', '--- | --- | ---: | ---: | ---: | ---:']
    for row in qualities:
        text.append(f"{row['method']} | {row['scope']} | {row['recall_at_6']:.4%} | {row['exact_match']:.4%} | {row['candidate_coverage_at_6']:.4%} | {row['candidate_count']:.3f}")
    text += ['', '同轮配对差值95%区间（负值更快；请求等权）：']
    for row in pairs:
        text.append(f"{row['candidate']}−{row['reference']} {row['metric']}: {row['difference']:+.6f} [{row['difference_low95']:+.6f},{row['difference_high95']:+.6f}]")
    text += ['', 'p75为64个预测概率的严格75分位以上集合，通常16个，空集/同分如实保留；本轮不作时间预算裁剪。',
        'p75候选覆盖率不是固定Top6准确率，也不表示已全部搬运。就绪率未测；不得用旧实验或召回率替代。',
        'CPU-ready终点为CPU收到原Top6和本组预取候选；P95列是逐请求P95经三轮、十请求等权后的值，不是全部事件池化P95。',
        '非真实目标Top6的预取复制单列，不能直接称生命周期浪费；缓存后续复用与污染未作因果拆分。',
        '本轮为同机固定10题单worker对照，不新增任务评分，不称完整Fate系统复现。GPU样本峰值不是瞬时硬隔离。',
        '旧13GB/418槽和其他轮次绝对时间只作背景，不能拼接为本轮加速率。']
    (dest/'RESULTS.txt').write_text('\n'.join(text)+'\n')
    return dict(passed=True, identity=cfg['identity'], summary_path=str(dest/'summary.json'),
        summary_sha256=sha_file(dest/'summary.json'), actual_raw_requests=99, formal_requests=90,
        actual_reference_checks=checks, readiness_measured=False)
