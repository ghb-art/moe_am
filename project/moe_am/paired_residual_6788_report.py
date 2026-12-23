"""Summarize wider prefetch coverage and paired real-model latency."""
from collections import Counter

from paper80_v2.resident import _derive

from . import paired_residual_6544_report as retained
from .cache_followup_live import require
from .common import atomic_json, read_json, sha_file

NAMES = {'lru': '按需 LRU', 'new6544': '新版 6544', 'new6788': '新版 6788'}
COMPARISONS = (('new6788', 'new6544'), ('new6788', 'lru'), ('new6544', 'lru'))


def render(totals, horizons, differences):
    def pct(value):
        return f'{value:.2%}' if value is not None else '—'

    lines = ['# 新版残差单键预测的 6788 真机对照', '',
             '三组各跑同序 80 道 WildChat 请求，每组 5,093 次 decode，流内使用暖缓存。'
             '三组共享 DeepSeek-V2-Lite、895 槽分层 LRU、24 GB 显存采样目标及逐专家原生计算。'
             '两种预取设置每 Token 均在物理层 2、6、10、14、18、22、26 检索，'
             '使用单笔预取在途和同一套排名规则。', '',
             '| 方法 | Decode ms/Token | 完整请求 s | 按需复制/题 | 预取复制/题 | 总复制/题 | Recall@6 | 完整 Top-6 | 预取候选覆盖 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in totals:
        lines.append(f"| {row['name']} | {row['decode_ms_per_token']:.3f} | {row['request_ms']/1000:.3f} | "
                     f"{row['decode_demand_copies']:.1f} | {row['decode_prefetch_copies']:.1f} | "
                     f"{row['decode_total_copies']:.1f} | {pct(row['recall_at_6'])} | "
                     f"{pct(row['exact_top6'])} | {pct(row['offered_coverage'])} |")
    lines.extend(['', '| 对照 | Decode 配对差及 95% 区间 ms/Token | 完整请求配对差及 95% 区间 ms |',
                  '|---|---:|---:|'])
    for method, ref in COMPARISONS:
        rows = {v['metric']: v for v in differences if (v['candidate'], v['baseline']) == (method, ref)}
        intervals = [f"{r['difference']:+.3f} [{r['lower95']:+.3f}, {r['upper95']:+.3f}]"
                     for r in (rows['decode_ms_per_token'], rows['request_ms'])]
        lines.append(f'| {NAMES[method]}减{NAMES[ref]} | {intervals[0]} | {intervals[1]} |')
    lines.extend(['', '| 组内位置 | 6544 上限 | 6788 上限 | 6544 候选覆盖 | 6788 候选覆盖 |',
                  '|---:|---:|---:|---:|---:|'])
    for four, eight in zip(horizons[:4], horizons[4:], strict=True):
        lines.append(f"| {four['horizon']} | {four['top_k']} | {eight['top_k']} | "
                     f"{pct(four['offered_coverage'])} | {pct(eight['offered_coverage'])} |")
    lines.extend(['', '两组预测 Top-6、组首历史命中及原生生成逐题核对。第 7、8 名从同一概率向量选出，'
                  '并列时优先专家 ID 较小者。候选覆盖以真实 Top-6 为分母，排除首个 decode。',
                  '每组正式测量一轮。配对区间以八类整题重采样 2,000 次，描述本批固定请求顺序。',
                  '', '[逐题测量](by_request.csv) · [配对区间](paired.csv) · [分组位置](by_horizon.csv)'])
    return '\n'.join(lines) + '\n'


def report(root, runs, cfg):
    summarize = _derive(retained.report, (
        ("enumerate(cfg['prediction_caps'], 1)", "enumerate(cfg['prediction_caps'][name], 1)"),
        ("(('new6544', 'old6544'), ('new6544', 'lru'), ('old6544', 'lru'))", 'COMPARISONS'),
    ), NAMES=NAMES, render=render, COMPARISONS=COMPARISONS)
    proof = summarize(root, runs, cfg)
    diag = read_json(root/'full/r0/new6788/diagnostic.json')
    probes = [dict(id=r['native']['id'], **copy) for r in diag for copy in r['copy_probe']]
    groups = []
    _, rows = runs['new6788']
    for tag, lo, hi in (('1–6', 1, 6), ('7', 7, 7), ('8', 8, 8)):
        statuses = Counter(c['status'] for c in probes if lo <= c['rank'] <= hi)
        metrics = ('offered', 'hits', 'copies', 'copies_matched')
        values = {key: sum(int(r[f'rank{lo}_{key}']) for r in rows) if lo > 6 else None for key in metrics}
        groups.append(dict(rank=tag, **values, **{k: statuses[k] for k in ('before_gate', 'after_gate', 'uncertain')}))
    require(probes and sum(sum(g[k] for k in ('before_gate', 'after_gate', 'uncertain')) for g in groups)
            == len(probes), 'The short copy diagnostic has an invalid rank')
    folder = proof.parent
    retained.table(folder/'by_rank.csv', groups)
    retained.table(folder/'short_copy_probe.csv', probes)
    lines = ['','额外名次的命中与复制次数统计整轮；H2D 完成时点来自独立的两题各八步短测。'
             '以目标 Gate 入口作短测比较点，样本中的完成比例仅描述这些复制。',
             '', '| 预取名次 | 候选次数 | 命中真实专家 | 发起复制 | 复制且命中真实专家 | 短测 Gate 前完成 | Gate 后完成 | 不确定 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in groups:
        lines.append('| ' + ' | '.join(str(v) if v is not None else '—' for v in row.values()) + ' |')
    lines.extend(['', '[名次统计](by_rank.csv) · [短测物理复制](short_copy_probe.csv)', ''])
    with (folder/'summary.md').open('a', encoding='utf-8') as output:
        output.write('\n'.join(lines))
    data = read_json(proof)
    for name in ('by_rank.csv', 'short_copy_probe.csv', 'summary.md'):
        data['files'][name] = sha_file(folder/name)
    atomic_json(proof, data)
    return proof
