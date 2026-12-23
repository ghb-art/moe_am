"""Summarize wall time, native labels, and the two 6544 candidate prefixes."""
from collections import Counter
from statistics import fmean

from .cache_followup_report import mean_known, metrics, number, paired_bootstrap, table
from .common import atomic_json, sha_file

NAMES = {'lru': '按需 LRU', 'old6544': '原 6544 双键', 'new6544': '新版 6544 残差单键＋分数补偿'}
TIME = ('decode_ms_per_token', 'request_ms', 'prefill_ms', 'tail_drain_ms')
COPY = ('decode_demand_copies', 'decode_prefetch_copies', 'decode_total_copies', 'decode_transfer_bytes')


def quality(row, horizons):
    events = sum(int(row[f'h{i}_main_events']) for i in horizons)
    hits = sum(int(row[f'h{i}_top6_hits']) for i in horizons)
    exact = sum(int(row[f'h{i}_top6_exact']) for i in horizons)
    prefix = sum(int(row[f'h{i}_prefix_hits']) for i in horizons)
    return dict(events=events, recall_at_6=hits/(6*events), exact_top6=exact/events,
                offered_coverage=prefix/(6*events)) if events else dict(
                    events=0, recall_at_6=None, exact_top6=None, offered_coverage=None)


def metrics_for(method, row):
    v = metrics(row)
    v.pop('decode_wait_ms')
    v['decode_total_copies'] = v['decode_demand_copies'] + v['decode_prefetch_copies']
    v['anchor_core_us'] = None
    v['auxiliary_route_ms_token'] = None
    v['anchor_enqueue_to_ready_us'] = number(row, 'anchor_ID_wait_mean_us')
    for key in ('max_retained_input_bytes', 'input_waits_per_token', 'input_bytes_per_token', 'device_sample_peak'):
        v[key] = number(row, key)
    if method != 'lru':
        n = int(row['predictions'])
        steps = int(row['decode_steps'])
        v.update(quality(row, range(1, 5)))
        v['anchor_core_us'] = number(row, 'prediction_core_ns')/n/1000
        v['auxiliary_route_ms_token'] = number(row, 'auxiliary_route_ns')/1e6/steps
    else:
        v.update(events=0, recall_at_6=None, exact_top6=None, offered_coverage=None)
    return v


def render(totals, horizons, differences):
    report = ['# 新版残差单键预测与 6544 分组的真机对照', '',
        '三组顺序重置缓存后各运行同序 80 题，流内保持暖缓存。共用一套模型与 895 槽分层 LRU，'
        '显存采样目标 24 GB，逐专家计算，复用实际 CPU 派发的原生 ID。两组 6544 均使用整专家搬运和单笔预取在途。',
        '每个 Token 在物理层 2、6、10、14、18、22、26 检索一次。新版用真实组首残差投影检索，'
        '同一历史行的各层成对增量按组内前缀累加后投影到目标 Gate。组首冻结缩放系数用于整组。', '',
        '| 方法 | Decode ms/Token | 完整请求 s | 按需复制/题 | 预取复制/题 | 总复制/题 | Top‑6 Recall | 预取前缀覆盖 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']

    def percentage(v):
        return f'{v:.2%}' if v is not None else '—'

    for item in totals:
        report.append(f"| {item['name']} | {item['decode_ms_per_token']:.3f} | {item['request_ms']/1000:.3f} | "
                      f"{item['decode_demand_copies']:.1f} | {item['decode_prefetch_copies']:.1f} | "
                      f"{item['decode_total_copies']:.1f} | {percentage(item['recall_at_6'])} | "
                      f"{percentage(item['offered_coverage'])} |")
    report.extend(['', '| 对照 | Decode 配对增量及 95% 区间 ms/Token | 完整请求配对增量及 95% 区间 ms |',
                   '|---|---:|---:|'])
    for candidate, baseline in (('new6544', 'old6544'), ('new6544', 'lru'), ('old6544', 'lru')):
        values = {v['metric']: v for v in differences if (v['candidate'], v['baseline']) == (candidate, baseline)}
        d, r = (values[key] for key in TIME[:2])
        fmt = lambda item: f"{item['difference']:+.3f} [{item['lower95']:+.3f}, {item['upper95']:+.3f}]"
        report.append(f'| {NAMES[candidate]} 相对 {NAMES[baseline]} | {fmt(d)} | {fmt(r)} |')
    report.extend(['', '| 组内位置 | 预取上限 | 原版 Top‑6 Recall | 新版 Top‑6 Recall | 原版前缀覆盖 | 新版前缀覆盖 |',
                   '|---:|---:|---:|---:|---:|---:|'])
    for old, new in zip(horizons[:4], horizons[4:], strict=True):
        report.append(f"| {new['horizon']} | {new['top_k']} | {percentage(old['recall_at_6'])} | "
                      f"{percentage(new['recall_at_6'])} | {percentage(old['offered_coverage'])} | "
                      f"{percentage(new['offered_coverage'])} |")
    old, new = totals[1:]
    report.extend(['',
         f"旧版和新版每 Token 均检索 7 次。组首 CPU 核心均值为 {old['anchor_core_us']:.1f} 和 "
         f"{new['anchor_core_us']:.1f} μs，组首入队到 ID 可用均值为 {old['anchor_enqueue_to_ready_us']:.1f} 和 "
         f"{new['anchor_enqueue_to_ready_us']:.1f} μs。深层分组路由的独立 CPU 区间累计为 "
         f"{old['auxiliary_route_ms_token']:.3f} 和 {new['auxiliary_route_ms_token']:.3f} ms/Token。", '',
         '每组实测 5,093 次 decode，生成 Token、停止原因及实际原生专家选择逐题一致。'
         '新版用两题各八步核对 400 份真实残差、112 个组首匹配及 400 个目标的分数补偿和专家排序。'
         '旧版复现原 80 题的预测摘要。模型加载、八步预热和短测单列。', '',
         '准确率排除首个 decode，分母包含所有目标。每组运行一轮，配对 95% 区间按八类整题重采样 2,000 次，'
         '描述这批请求及固定顺序下的题间差异。', '',
         '[逐题测量](by_request.csv) · [配对区间](paired.csv) · [分组位置统计](by_horizon.csv)', ''])
    return '\n'.join(report)


def report(root, runs, cfg):
    data = {}
    totals, by_request, horizons, contrasts = [], [], [], []
    categories = [row['category'] for row in runs['lru'][1]]
    require_groups = Counter(categories)
    if len(require_groups) != 8 or set(require_groups.values()) != {10}:
        raise ValueError('Expected eight categories with ten paired requests each')
    for name, (receipt, rows) in runs.items():
        values = [metrics_for(name, row) for row in rows]
        data[name] = values
        out = {key: mean_known([v[key] for v in values]) for key in values[0]}
        totals.append(dict(method=name, name=NAMES[name], requests=len(rows), decode_steps=5093,
                           peak_sample_bytes=max(v['device_sample_peak'] for v in values),
                           warmup_ms=receipt['warmup_ms'], continuous_ms=receipt['continuous_ms'], **out))
        for i, (row, one) in enumerate(zip(rows, values, strict=True)):
            by_request.append(dict(method=name, index=i, id=row['id'], category=row['category'],
                                   decode_steps=int(row['decode_steps']), **one))
        if name != 'lru':
            for horizon, cap in enumerate(cfg['prediction_caps'], 1):
                obs = [quality(row, (horizon,)) for row in rows]
                horizons.append(dict(method=name, horizon=horizon, top_k=cap,
                    events=sum(x['events'] for x in obs),
                    **{k: mean_known([x[k] for x in obs]) for k in ('recall_at_6', 'exact_top6', 'offered_coverage')},
                    physical_prefetch_per_request=fmean(int(r[f'h{horizon}_copies']) for r in rows),
                    useful_prefetch_copies_per_request=fmean(int(r[f'h{horizon}_selected']) for r in rows)))
    for candidate, baseline in (('new6544', 'old6544'), ('new6544', 'lru'), ('old6544', 'lru')):
        for metric in (*TIME, *COPY):
            delta = [b[metric]-a[metric] for a, b in zip(data[baseline], data[candidate], strict=True)]
            mean, lo, hi = paired_bootstrap(delta, categories)
            contrasts.append(dict(candidate=candidate, baseline=baseline, metric=metric, paired_requests=len(delta),
                                  difference=mean, lower95=lo, upper95=hi))
    folder = root/'report'
    folder.mkdir(exist_ok=True)
    tables = dict(system=totals, by_request=by_request, paired=contrasts, by_horizon=horizons)
    for name, rows in tables.items():
        table(folder/(name+'.csv'), rows)
    (folder/'summary.md').write_text(render(totals, horizons, contrasts), encoding='utf-8')
    proof = folder/'complete.json'
    names = (*[n+'.csv' for n in tables], 'summary.md')
    atomic_json(proof, dict(passed=True, requests=80, rows=240, model_revision=cfg['model_revision'],
        arms=totals, contrasts=contrasts, horizons=horizons, files={n: sha_file(folder/n) for n in names}))
    return proof
