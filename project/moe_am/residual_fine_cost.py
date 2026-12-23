"""On-model ablation of fine-history delivery and updates, without prefetch."""

import argparse
from pathlib import Path
from statistics import fmean, median

from paper80_v2.resident import _derive

from . import residual_prefetch_balance as original
from . import residual_fine_cost_runtime as variants
from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs, usable
from .common import atomic_json, digest, read_json, sha_file
from .residual_anchor_report import paired


ROOT = original.ROOT.with_name('deepseek_residual_fine_cost_v1')
EXECUTION = original.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.residual_fine_cost'
UNIT = 'moe-residual-fine-cost-20261127-v1'
METHODS = ('demand', 'prediction_only', 'delivery_only', 'coarse_only')
ORDERS = (METHODS, METHODS[::-1])
FIXED = ('delivery_only', 'coarse_only')
LABELS = dict(demand='按需 LRU', prediction_only='预测＋更新细库', delivery_only='预测＋交付历史输入',
              coarse_only='仅粗库预测')
SOURCES = (Path(__file__), Path(variants.__file__))
budget = _derive(original.previous.previous.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)
publish = _derive(original.old_publish, (), ROOT=ROOT)


def configuration():
    cfg = read_json(original.ROOT/'config.json')
    seal = read_json(original.ROOT/'complete.json')
    receipt = original.ROOT/'measurement.json'
    owner = read_json(original.ROOT/'owners/residual_prefetch_balance.json')
    if (seal['passed'] is not True or seal['measurement_sha256'] != sha_file(receipt)
            or owner['sha256'] != seal['measurement_sha256'] or not usable(Path(owner['attempt']), True)):
        raise ValueError('The fine-update experiment requires the completed 6544 comparison')
    checked_outputs(original.ROOT, seal['files'])
    checked_outputs(original.ROOT, read_json(receipt)['files'])
    checked_outputs(Path(__file__).parent, cfg['sources'])
    return dict(cfg, order=[list(order) for order in ORDERS], diagnostic=['overlap'],
                input_experiment=str(original.ROOT), input_config_sha256=sha_file(original.ROOT/'config.json'),
                input_seal_sha256=sha_file(original.ROOT/'complete.json'), prefetch=False,
                new_prefetch_copies_inflight=0,
                fine_history_update={'prediction_only': True, 'delivery_only': False, 'coarse_only': False},
                sources={**cfg['sources'], **{p.name: sha_file(p) for p in SOURCES}})


def summarize(row, result, method):
    item = original.summarize(row, result, 'demand' if method == 'demand' else 'prediction_only')
    if method in FIXED and item['queue']['history_commit_ns']:
        raise ValueError('A fixed-history arm ran CPU fine maintenance')
    if method != 'demand':
        expected = item['decode_steps'] * 4096 * (7 if method == 'coarse_only' else 61)
        if item['queue']['input_d2h_bytes'] != expected or item['decode_prefetch_copies']:
            raise ValueError('Unexpected input or expert transfer in the ablation')
    return item


def compare_phase(results, phase):
    if phase == 'diagnosis':
        for row in results['overlap']:
            timeline = row['queue']['history_timeline']
            if ([a['step'] for a in timeline] != list(range(row['decode_steps']))
                    or any(not a['first_group_publication_ns'] <= a['last_group_publication_ns']
                           <= a['history_publication_ns'] <= a['update_start_ns'] <= a['update_end_ns']
                           for a in timeline)):
                raise ValueError('Incomplete or noncausal overlap timestamps')
        return
    for method, rows in results.items():
        for item, lru in zip(rows, results['demand'], strict=True):
            original.validate_pair(item, lru, forecasts=False)
            if item['demand_sequence_sha256'] != lru['demand_sequence_sha256']:
                raise ValueError('Prediction ablation changed the demand-copy sequence')
    for delivery, coarse in zip(results['delivery_only'], results['coarse_only'], strict=True):
        original.validate_pair(delivery, coarse, forecasts=True)
        if phase == 'smoke' and delivery['source_match_sha256'] != coarse['source_match_sha256']:
            raise ValueError('Omitting history delivery changed the frozen-bank match')


worker = _derive(original.worker, (
    ('            buffers, capture = live.capture_types(predictor.plan)\n'
     '            _, reused_capture = runtime.reusing_capture(predictor.plan)',
     '            buffers, captures = variants.capture_variants(predictor.plan)'),
    ("short = phase in ('smoke', 'diagnosis')", "short = phase == 'smoke'"),
    ('delivery = reused_capture if method in REUSES else capture', 'delivery = captures.get(method)'),
    ('maximum=maximum, probes=is_probe)', 'maximum=maximum)'),
    ('predictor=active, smoke=is_smoke, method=method, probes=is_probe)',
     "predictor=active, smoke=is_smoke, method='prediction_only')"),
    ('validate_pair(item, reference[i], forecasts=method != \'demand\')',
     "validate_pair(item, reference[i], forecasts=method in ('prediction_only', 'overlap'))"),
    ("                    if is_probe:\n                        item['diagnosis'] = result['_diagnosis']\n", ''),
    ("                base = results['full']\n"
     '                for method, actual in results.items():\n'
     '                    for row, ref in zip(actual, base, strict=True):\n'
     "                        validate_pair(row, ref, forecasts=method != 'demand')\n"
     "                        if phase == 'smoke' and method != 'demand':\n"
     "                            if row['source_match_sha256'] != ref['source_match_sha256']:\n"
     "                                raise ValueError('Selected source row or score changed in smoke')\n"
     "                if 'prediction_only' in results:\n"
     "                    for pred, lru in zip(results['prediction_only'], results['demand'], strict=True):\n"
     "                        if pred['demand_sequence_sha256'] != lru['demand_sequence_sha256']:\n"
     "                            raise ValueError('Prediction-only changed the physical LRU decode copy sequence')",
     '                compare_phase(results, phase)'),
), ROOT=ROOT, budget=budget, METHODS=METHODS, ORDERS=ORDERS, DIAGNOSTIC=('overlap',),
   summarize=summarize, compare_phase=compare_phase, variants=variants)


def report(cfg):
    measurement = read_json(ROOT/'measurement.json')
    expected = cfg['timing_requests'] * len(METHODS) * len(ORDERS)
    if not measurement['passed'] or measurement['requests'] != expected or measurement['binding'] != digest(cfg):
        raise ValueError('Incomplete fine-history timing grid')
    checked_outputs(ROOT, measurement['files'])
    samples = []
    fields = (*original.TIMES, 'd2h_kib_per_token', 'update_ms_per_token', 'decode_demand_copies')
    per_request = {method: [] for method in METHODS}
    for method in METHODS:
        for i in range(cfg['timing_requests']):
            trials = []
            for j in range(len(ORDERS)):
                row = read_json(ROOT/f'timing{j}'/method/f'{i:03d}.json')
                steps = row['decode_steps']
                queue = row.get('queue', {})
                quality = [a for a in row.get('quality', ()) if not a['first']]
                fields_read = {k: row[k] for k in (*original.TIMES, 'decode_demand_copies')}
                item = dict(method=method, id=row['id'], round=j+1, steps=steps, **fields_read,
                    d2h_kib_per_token=queue.get('input_d2h_bytes', 0)/steps/1024,
                    update_ms_per_token=queue.get('history_commit_ns', 0)/steps/1e6,
                    recall=100*fmean(a['hits']/a['events']/6 for a in quality) if quality else None,
                    exact=100*fmean(a['exact']/a['events'] for a in quality) if quality else None)
                samples.append(item)
                trials.append(item)
            keys = fields if method == 'demand' else (*fields, 'recall', 'exact')
            per_request[method].append({k: fmean(s[k] for s in trials) for k in keys})
    means = {m: {k: fmean(r[k] for r in rows) for k in rows[0]} for m, rows in per_request.items()}
    comparisons = {}
    for a, b in (('prediction_only', 'demand'), ('coarse_only', 'demand'),
                 ('coarse_only', 'prediction_only'), ('delivery_only', 'coarse_only'),
                 ('prediction_only', 'delivery_only')):
        comparisons[f'{a}-{b}'] = {field: paired([('knowledge', x[field] - y[field])
            for x, y in zip(per_request[a], per_request[b], strict=True)], stratified=False)
            for field in ('decode_ms_per_token', 'request_ms')}
    timeline = []
    for i in range(cfg['diagnostic_requests']):
        row = read_json(ROOT/'diagnosis/overlap'/f'{i:03d}.json')
        edges = row['queue']['history_timeline']
        for end, nxt in zip(edges[:-1], edges[1:], strict=True):
            publication = nxt['first_group_publication_ns']
            timeline.append(dict(id=row['id'], **end, next_group_publication_ns=publication,
                delivery_to_worker_ms=(end['update_start_ns'] - end['history_publication_ns'])/1e6,
                update_ms=(end['update_end_ns']-end['update_start_ns'])/1e6,
                publication_to_next_group_ms=(publication-end['history_publication_ns'])/1e6,
                still_pending_at_next_group_ms=max(0, end['update_end_ns']-publication)/1e6))
    overlap = dict(events=len(timeline), overlaps=sum(r['still_pending_at_next_group_ms'] > 0 for r in timeline),
        update_median_ms=median(r['update_ms'] for r in timeline),
        available_gap_median_ms=median(r['publication_to_next_group_ms'] for r in timeline),
        pending_median_ms=median(r['still_pending_at_next_group_ms'] for r in timeline))
    folder = ROOT/'report'
    folder.mkdir(exist_ok=True)
    write_csv(folder/'timing_by_request.csv', samples)
    write_csv(folder/'fine_update_timeline.csv', timeline)
    atomic_json(folder/'metrics.json', dict(means=means, comparisons=comparisons, timing_probe=overlap,
        request_count=expected, peak_sample_bytes=measurement['peak_sample_bytes']))
    lines = ['# 6544 细库开销消融', '',
        '同一批八题，24 GB 采样目标，895 槽分层 LRU。各组从空缓存开始，两轮反向执行。',
        '预测组都执行七次检索、输出二十五层 Top-6。两个固定历史组使用相同的 384 条粗库。',
        '交付历史输入组保留真实分支捕获与 D2H，在 CPU 拿到历史输入后结束。', '',
        '| 方案 | Decode ms/Token | 请求 ms | Recall@6 | D2H KiB/Token | 细库更新 ms/Token |',
        '|---|---:|---:|---:|---:|---:|']
    for method, values in means.items():
        recall = f"{values['recall']:.2f}%" if 'recall' in values else '—'
        lines.append(f"| {LABELS[method]} | {values['decode_ms_per_token']:.3f} | {values['request_ms']:.2f} | "
                     f"{recall} | {values['d2h_kib_per_token']:.0f} | {values['update_ms_per_token']:.3f} |")
    lines += ['', '| 配对差值 | Decode ms/Token [95% 区间] |', '|---|---:|']
    for key, values in comparisons.items():
        a, b = key.split('-')
        interval = values['decode_ms_per_token']
        lines.append(f"| {LABELS[a]} 减 {LABELS[b]} | {interval['difference']:+.3f} "
                     f"[{interval['low']:+.3f}, {interval['high']:+.3f}] |")
    lines += ['', '## 更新与下一 Token 的交叠', '',
        f"两题独立诊断中，{overlap['events']} 个相邻 Token 边界有 {overlap['overlaps']} 个在「下一组输入已发布」时仍有细库更新在途。",
        f"CPU 更新时间中位数 {overlap['update_median_ms']:.3f} ms，历史输入发布至下一组输入发布间隔中位数 {overlap['available_gap_median_ms']:.3f} ms。",
        '发布时刻来自模型线程的 CPU 时钟。更新在途包含等待历史输入交付，GPU 残差完成时间与实际模型等待另有边界。',
        '两轮先按题平均，区间采用 2,000 次整题配对 bootstrap。原生路由、生成与 demand-copy 序列逐题校验。']
    (folder/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in folder.iterdir() if p.is_file()}


control = _derive(original.previous.control, (
    ("arm='ours_residual_group_sweep'", "arm='residual_fine_cost'"),
    ("attempt('ours_residual_group_sweep',", "attempt('residual_fine_cost',"),
), ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, UNIT=UNIT, SOURCES=SOURCES,
   configuration=configuration, report=report, budget=budget, publish=publish)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        control()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            path = ROOT/name
            if path.is_file():
                print(path.read_text())
