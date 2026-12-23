"""Report same-run latency, physical copies, and the new rank coverage."""

from collections import Counter
from statistics import fmean

from .cache_followup_live import require, write_csv
from .cache_followup_queue import checked_outputs
from .common import read_json, sha_file
from .warm_block_handoff_report import _interval, decode
from .warm_lookahead import NATIVE


LABELS = {'lru': '原按需 LRU（逐专家执行）', '6788': '6788 预取（逐专家执行）'}


def summarize(method, rows, receipt):
    def mean(name):
        return fmean(float(r[name]) for r in rows)

    return dict(method=method, requests=len(rows), decode_ms_per_token=fmean(map(decode, rows)),
                request_ms=mean('request_ms'), prefill_ms=mean('prefill_ms'),
                tail_ms=mean('tail_drain_ms'), demand_copies=mean('decode_demand_copies'),
                prefetch_copies=mean('decode_prefetch_copies'),
                total_copies=mean('decode_demand_copies') + mean('decode_prefetch_copies'),
                copied_bytes=mean('decode_transfer_bytes'), acquire_cpu_ms=mean('decode_acquire_cpu_ms'),
                copy_stream_ms=mean('copy_stream_ms'), index=int(rows[0]['round']),
                continuous_ms=receipt['continuous_ms'],
                peak_gpu_bytes=max(int(r['device_sample_peak']) for r in rows),
                mean_rss_bytes=mean('cpu_rss_bytes'))


def report(root, cfg):
    from . import warm_block_handoff_bench as worker

    full = root / 'full'
    receipt = read_json(full / 'complete.json')
    checked_outputs(full, receipt['files'])
    tables = {method: worker.read_cell(full, cfg, 0, method, 80) for method in LABELS}
    _, lru = tables['lru']
    _, wide = tables['6788']
    require(all(all(x[k] == y[k] for k in NATIVE) for x, y in zip(lru, wide, strict=True)),
            'True generation and native expert selection differ')
    require(all(int(r['decode_prefetch_copies']) == int(r['inflight_max']) == 0 for r in lru)
            and all(int(r['inflight_max']) <= 1 for r in wide), 'Unexpected prefetch activity')
    overview = [summarize(method, rows, seal) for method, (seal, rows) in tables.items()]
    contrasts = []
    details = []
    for a, b in zip(lru, wide, strict=True):
        details.append(dict(id=a['id'], category=a['category'], lru_ms_per_token=decode(a),
                            wide_ms_per_token=decode(b), delta_decode=decode(b)-decode(a),
                            lru_request_ms=float(a['request_ms']), wide_request_ms=float(b['request_ms']),
                            delta_request=float(b['request_ms'])-float(a['request_ms'])))
    for key in ('delta_decode', 'delta_request'):
        mean, low, high = _interval([r[key] for r in details], [r['category'] for r in details])
        contrasts.append(dict(metric=key, difference=mean, low95=low, high95=high))
    opportunities = sum(int(r['quality_opportunities']) for r in wide)
    quality = dict(top6_hits=sum(int(r['top6_hits']) for r in wide),
                   expanded_hits=sum(int(r['expanded_hits']) for r in wide), opportunities=opportunities)
    diagnostic = read_json(full / 'r0/6788/diagnostic.json')
    require(len(diagnostic) == 2 and all(r['decode_steps'] == 8 for r in diagnostic), 'Short diagnostic incomplete')
    probes = [dict(id=r['id'], **copy) for r in diagnostic for copy in r['prefetch_copy_probe']]
    ranks = []
    for tag, lo, hi in (('1–6', 1, 6), ('7', 7, 7), ('8', 8, 8)):
        counts = Counter(c['status'] for c in probes if lo <= c['rank'] <= hi)
        totals = {f'diagnostic_{k}': counts[k] for k in ('before_gate', 'after_gate', 'uncertain')}
        if lo > 6:
            totals.update({key: sum(int(r[f'rank{lo}_{key}']) for r in wide)
                           for key in ('offered', 'hits', 'copied', 'copies_matched')})
        else:
            totals.update(offered=None, hits=None, copied=None, copies_matched=None)
        ranks.append(dict(rank=tag, **totals))
    require(quality['expanded_hits'] == quality['top6_hits'] + sum(r['hits'] for r in ranks[1:]),
            'Additional rank coverage does not reconcile')

    out = root / 'report'
    out.mkdir(exist_ok=True)
    for name, rows in (('summary', overview), ('paired', contrasts), ('by_request', details),
                       ('by_rank', ranks), ('short_copy_probe', probes), ('quality', [quality])):
        if rows:
            write_csv(out / f'{name}.csv', rows)
    x, y = overview
    delta = contrasts[0]
    pct = 100 * delta['difference'] / x['decode_ms_per_token']
    lines = ['# 6788 预取与按需 LRU', '',
             '固定 80 道 WildChat 暖缓存请求，每组一轮、5,093 个真实 decode。两组均逐专家执行。',
             '共用 895 槽分层 LRU、24 GB 显存采样目标、原生 Gate Top‑6 和共享分支执行顺序。'
             '预取使用 384 条粗库、LRU64 细库、40:60 检索权重及单笔在途限制。', '',
             '| 方法 | 完整请求 ms | Decode ms/Token | 每题按需复制 | 每题预取复制 | 每题总复制 |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for row in overview:
        lines.append(f"| {LABELS[row['method']]} | {row['request_ms']:.2f} | {row['decode_ms_per_token']:.3f} | "
                     f"{row['demand_copies']:.2f} | {row['prefetch_copies']:.2f} | {row['total_copies']:.2f} |")
    lines += ['', f"6788 的 decode 差值为 **{delta['difference']:+.3f} ms/Token（{pct:+.2f}%）**，"
              f"请求级配对 95% 区间为 [{delta['low95']:+.3f}, {delta['high95']:+.3f}]。"
              f"完整请求差值为 {contrasts[1]['difference']:+.2f} ms。", '',
              f"原预测六名的 Recall@6 为 {quality['top6_hits']/opportunities:.2%}。"
              f"放宽预取候选后，真实 Top‑6 被候选覆盖的比例为 {quality['expanded_hits']/opportunities:.2%}。", '',
              '| 名次 | 全量入候选 | 全量命中真实专家 | 全量发起实体复制 | 复制且命中真实专家 | 两题 Gate 前完成 | 两题 Gate 后完成 | 两题不确定 |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in ranks:
        cells = [str(row[key]) if row[key] is not None else '—' for key in
                 ('offered', 'hits', 'copied', 'copies_matched', 'diagnostic_before_gate',
                  'diagnostic_after_gate', 'diagnostic_uncertain')]
        lines.append(f"| {row['rank']} | " + ' | '.join(cells) + ' |')
    lines += ['', 'Gate 前完成依据两题各八步的 CUDA 时序探针，比较实际 H2D 完成和目标 Gate 入口。'
              '两题诊断单独运行。复制完成时点不检验副本的后续驻留。',
              f"GPU 采样峰值为 {x['peak_gpu_bytes'] / 1e9:.2f} GB 和 {y['peak_gpu_bytes'] / 1e9:.2f} GB。"
              '两组生成、原生专家和停止原因逐请求一致。', '',
              '[逐题配对](by_request.csv) · [置信区间](paired.csv) · [复制完成时间](short_copy_probe.csv)', '']
    (out / 'summary.md').write_text('\n'.join(lines), encoding='utf8')
    return {p.name: sha_file(p) for p in sorted(out.iterdir()) if p.is_file()}
