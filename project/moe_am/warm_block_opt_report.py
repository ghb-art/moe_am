"""Report the observed optimizer effects with matched request-level differences."""

from collections import defaultdict
from statistics import fmean

from . import warm_block_opt_ablation as run
from .cache_followup_live import require, write_csv
from .common import read_json, sha_file
from .warm_block_handoff_report import _interval, decode


def estimate(cells, method, reference, metric):
    rounds = sorted(i for i, label in cells if label == method)
    pairs = [(cells[i, method], cells[i, reference]) for i in rounds]
    categories = [row['category'] for row in pairs[0][0]]
    diffs = []
    for a, b in pairs:
        require([x['id'] for x in a] == [x['id'] for x in b] == [x['id'] for x in pairs[0][0]],
                'Paired request order changed')
        diffs.append([metric(x) - metric(y) for x, y in zip(a, b, strict=True)])
    effect, low, high = _interval(list(map(fmean, zip(*diffs, strict=True))), categories)
    return dict(difference=effect, low95=low, high95=high,
                first_round=fmean(diffs[0]), second_round=fmean(diffs[1]) if len(diffs) > 1 else None,
                improves_each_round=all(fmean(d) < 0 for d in diffs))


def eligible(cells, method, reference):
    effect = estimate(cells, method, reference, decode)
    return effect['improves_each_round'] and effect['high95'] < 0


def select(screen):
    return dict(lru_batch=eligible(screen, 'lru_batch', 'lru_ids'),
                local=[option for option in run.OPTIONS
                       if eligible(screen, f'combined_{option}', 'combined_ids')])


def summarize(cells, phase):
    by_method, output, raw = defaultdict(list), [], []
    for (round_no, method), rows in cells.items():
        by_method[method].extend(rows)
        raw.extend(dict(phase=phase, **row) for row in rows)
    for method, rows in by_method.items():
        steps = sum(int(row['decode_steps']) for row in rows)

        def mean(field):
            values = [float(row[field]) for row in rows if row[field] not in (None, '')]
            return fmean(values) if values else None

        options = run.variants(method)
        batched = sum(int(row['batched_layers']) for row in rows)
        output.append(dict(phase=phase, method=method, rounds=sum(key[1] == method for key in cells),
            paired_requests=len(next(iter(cells.values()))), decode_ms_per_token=fmean(map(decode, rows)),
            request_ms=mean('request_ms'), demand=mean('decode_demand_copies'), prefetch=mean('decode_prefetch_copies'),
            copies=mean('decode_demand_copies') + mean('decode_prefetch_copies'),
            copy_stream_ms=mean('copy_stream_ms'), searches_per_token=mean('history_lookups') * len(rows) / steps,
            batched_pct=100 * batched / (steps * 26), recall_active=mean('recall_top6_when_offered'),
            recall_all=mean('recall_top6_all_targets'),
            group_trigger_pct=100 * (1 - mean('skipped_groups') * len(rows) / (steps * 7))
                if method.startswith('combined') else None,
            meets_batch_coverage=batched > 0 if 'batch' in options else batched == 0,
            peak_device_bytes=max(int(row['device_sample_peak']) for row in rows)))
    return output, raw


def comparisons(cells, phase, pairs):
    rows = []
    for method, reference in pairs:
        for name, metric in (('decode_ms_per_token', decode), ('request_ms', lambda r: float(r['request_ms']))):
            rows.append(dict(phase=phase, method=method, reference=reference, metric=name,
                             **estimate(cells, method, reference, metric)))
    return rows


def report(cfg, screen, full, selected):
    a, raw1 = summarize(screen, '独立小试')
    b, raw2 = summarize(full, '80题')
    cases = [('combined_group', 'combined_ids'), ('lru_batch', 'lru_ids'),
             ('combined_batch', 'combined_ids'), ('combined_pressure', 'combined_ids')]
    demand = 'lru_batch' if selected['lru_batch'] else 'lru_ids'
    candidate = 'combined_' + '+'.join(selected['local']) if selected['local'] else 'combined_ids'
    extra = [(candidate, 'combined_ids'), ('combined_ids', demand)] if candidate != 'combined_ids' else []
    pairs = comparisons(screen, '独立小试', cases) + comparisons(full, '80题', [(candidate, demand), *extra])
    diagnostics = []
    for stage, cells in (('screen', screen), ('full', full)):
        for round_no, method in cells:
            if round_no != 0:
                continue
            records = read_json(run.ROOT / stage / 'r0' / method / 'diagnostic.json')
            for row in records:
                diagnostics.append(dict(stage=stage, method=method, id=row['id'], steps=row['decode_steps'],
                    explicit_weight_wait_ms_per_token=row['explicit_weight_wait_ms_per_token'],
                    batched_layers=row['batched_layers'], skipped_groups=row['skipped_groups']))

    out = run.ROOT / 'report'
    out.mkdir(exist_ok=True)
    raw = raw1 + raw2
    fields = dict.fromkeys(k for row in raw for k in row)
    tables = {'system.csv': a + b, 'paired.csv': pairs, 'requests.csv': [{k: r.get(k) for k in fields} for r in raw],
              'short_weight_wait.csv': diagnostics}
    for name, rows in tables.items():
        write_csv(out / name, rows)

    labels = {'lru_ids': '按需 LRU', 'lru_batch': '按需 LRU＋六专家批量',
              'combined_ids': '当前 6544', 'combined_group': '6544＋整组交接',
              'combined_batch': '6544＋六专家批量', 'combined_pressure': '6544＋按压力触发'}
    if candidate not in labels:
        labels[candidate] = '6544＋' + '＋'.join(
            {'group': '整组交接', 'batch': '六专家批量', 'pressure': '按压力触发'}[s] for s in selected['local'])
    lines = [
        '# 6544 的三项优化对照', '',
        f"同一暖缓存请求顺序。独立小试使用固定前 {cfg['screen_count']} 题，两轮反向执行。"
        '各预测组沿用整专家搬运和 6/5/4/4 前缀。24 GB 采样预算、895 GPU 槽、384＋LRU64、a:m 40:60。',
        '计时按请求等权。预测命中率分母为实际发布的目标或全部预测目标，压力策略的跳过项在全部目标中计为零。',
        '',
        '| 阶段 | 方法 | Decode ms/Token | 请求秒 | 按需/预取复制每题 | 启用预测组 | Recall@6 已发布/全部 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in a + b:
        trigger = '—' if row['group_trigger_pct'] is None else f"{row['group_trigger_pct']:.1f}%"
        recall = '—' if row['recall_all'] is None else f"{row['recall_active']:.2%}／{row['recall_all']:.2%}"
        lines.append(f"| {row['phase']} | {labels[row['method']]} | {row['decode_ms_per_token']:.3f} | "
                     f"{row['request_ms']/1000:.3f} | {row['demand']:.1f}／{row['prefetch']:.1f} | "
                     f"{trigger} | {recall} |")
    lines += ['', '| 阶段 | 方法相对对照 | Decode 增量 ms/Token | 配对 95% 区间 |',
              '| --- | --- | ---: | ---: |']
    for row in pairs:
        if row['metric'] == 'decode_ms_per_token':
            lines.append(f"| {row['phase']} | {labels[row['method']]} 相对 {labels[row['reference']]} | "
                         f"{row['difference']:+.3f} | {row['low95']:+.3f} 至 {row['high95']:+.3f} |")
    lines += ['', f"小试晋级依据为两轮均降低 decode 耗时且请求级配对 95% 区间上界低于零。"
                   f"80 题采用 {labels[candidate]} 与 {labels[demand]}，并保留同轮当前 6544。",
              '权重等待来自独立的两题八步逐层诊断，正式时间来自无逐层探针的请求。',
              '真实专家顺序和生成逐请求通过封存基线收据校验。整组交接及专家批量比较核对预测选行和结果。'
              '压力组使用上一完整 Token 的复制数，预取副本在本请求首次被需求使用时计一次。',
              '', '[逐题结果](requests.csv) · [配对结果](paired.csv) · [短程权重等待](short_weight_wait.csv)', '']
    (out / 'summary.md').write_text('\n'.join(lines), encoding='utf8')
    return {name: sha_file(out / name) for name in (*tables, 'summary.md')}
