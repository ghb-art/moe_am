"""Paired held-out comparison and concise report for a completed maxdiv bank."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .common import check_lease, read_json, sha_file
from .coarse_maxdiv_eval import publish_comparison
from .wildchat_bank import CATEGORIES

ROOT = Path('/opt/moe/data/results/deepseek_coarse_maxdiv_2000_v1')
OLD = Path('/opt/moe/data/results/deepseek_coarse_diverse_2000_v1')


def summary(path):
    with path.open(encoding='utf-8', newline='') as handle:
        rows = [row for row in csv.DictReader(handle) if row['scope'] == 'main' and row['category'] == 'all']
    if len(rows) != 1:
        raise ValueError('One main category-balanced aggregate is required')
    row = rows[0]
    return {key: float(row[key]) for key in ('recall_at_6','exact_match','mean_retrieval_similarity')}


def run(lease):
    check_lease(lease)
    sel, audit, old = (read_json(path) for path in
        (ROOT/'selection.json', ROOT/'bank_audit.json', OLD/'build_report.json'))
    if not sel['passed'] or not audit['passed'] or audit['selection_sha256'] != sha_file(ROOT/'selection.json'):
        raise ValueError('Verified bound selection and bank audit required')
    if audit['records'] != 2000 or audit['similarity']['nearest_max'] >= .9:
        raise ValueError('Bank count or strict similarity requirement failed')
    results = {}
    for mode in ('coarse_only','coarse_fifo64'):
        check_lease(lease)
        olddir, newdir = (ROOT/'validation'/f'{bank}_{mode}' for bank in ('baseline','spread'))
        comparison = ROOT/'validation'/f'comparison_{mode}'
        receipt = publish_comparison(olddir, newdir, comparison, categories=CATEGORIES)
        results[mode] = {'baseline': summary(olddir/'summary.csv'),
                         'spread': summary(newdir/'summary.csv'), 'paired': receipt['rows']}
    def paired(mode, metric):
        return next(x for x in results[mode]['paired'] if x['scope']=='main' and x['metric']==metric)
    def pct(v): return f'{100*v:.3f}%'
    def ci(x): return f"[{100*x['ci95_low']:+.3f}, {100*x['ci95_high']:+.3f}] 个百分点"
    categories = ', '.join(f'{k}: {v}' for k,v in sorted(sel['selected_by_category'].items()))
    oldmean, oldmax = old['similarity']['nearest_mean'], old['similarity']['nearest_max']
    newmean, newmax = audit['similarity']['nearest_mean'], audit['similarity']['nearest_max']
    lines = [
        '# 2000 条粗库：最大差异选点', '',
        '复用 DeepSeek-V2-Lite 的 800 条 WildChat 建库请求、50,076 条真实 Token 轨迹候选，未重新采集或使用 GPU。', '',
        '| 指标 | 原 2000 条 | 新 2000 条 |', '|---|---:|---:|',
        f'| 最近邻相似度平均值 | {oldmean:.6f} | {newmean:.6f} |',
        f'| 最近邻相似度最高值 | {oldmax:.6f} | {newmax:.6f} |',
        f"| 全部记录对相似度平均值 | {read_json(ROOT/'validation/baseline_coarse_only/complete.json')['full_bank_all_pairs_geometry']['mean']:.6f} | {sel['all_pair_mean']:.6f} |",
        f"| 来源请求数 | 793 | {sel['selected_request_count']} |", '',
        '相似度是每个物理目标层 2–26 的 a、m 检索键余弦各占 50%，再对 25 层等权平均。逐条最近邻平均值是每条记录与其他记录最高相似度的平均。',
        f"对实际装载的新库独立复核 {audit['similarity']['pairs_checked']:,} 对，全部严格小于 0.9。该约束不表示每一层单独都小于 0.9。", '',
        '从全部候选中比较三个确定性起点的最远点贪心，先确保 2000 条，再选择最高相似度最低的一组；无旧代表优先或类别配额。它是启发式结果，未证明全局最优。',
        f"获选起点：{sel['selected_trial']}；类别数量：{categories}。", '',
        '## 同一批 WildChat 验证请求', '',
        '| 方法 | 原库 Recall@6 | 新库 Recall@6 | 原库完整命中率 | 新库完整命中率 |',
        '|---|---:|---:|---:|---:|']
    for mode, label in (('coarse_only','仅粗库'),('coarse_fifo64','粗库 + FIFO64')):
        a,b=results[mode]['baseline'],results[mode]['spread']
        lines.append(f"| {label} | {pct(a['recall_at_6'])} | {pct(b['recall_at_6'])} | {pct(a['exact_match'])} | {pct(b['exact_match'])} |")
    for mode,label in (('coarse_only','仅粗库'),('coarse_fifo64','粗库 + FIFO64')):
        r=paired(mode,'recall_at_6'); e=paired(mode,'exact_match')
        lines.append(f"\n{label}的新减旧：Recall {100*r['difference']:+.3f} 个百分点，95% 配对区间 {ci(r)}；完整命中率 {100*e['difference']:+.3f} 个百分点，区间 {ci(e)}。")
    lines += ['', '主集排除首个 decode，80 个固定验证请求中 79 个有主集事件，共 122,200 个 Token×层事件；先请求内按层平均、各类别内请求等权、八类等权。区间为 2000 次按类别分层的整请求配对 bootstrap。',
        '更大的轨迹差异并不保证更好的历史覆盖或专家预测。只测离线预测准确率，不是模型吞吐或真实预取性能。', '',
        '## 存储和使用', '',
        f"2000 条逻辑数据为 {audit['storage']['logical_payload_bytes']:,} 字节，低于 500,000,000 字节；索引按 SHA 只读引用 {audit['storage']['dependency']['selected_trace_count']} 个已有轨迹文件（合计 {audit['storage']['dependency']['selected_trace_total_bytes']:,} 字节）。原始轨迹是额外依赖，因此该索引不是自包含库。",
        '读取时从源轨迹重建一份连续内存库；源文件被删除或修改将导致校验失败。旧库和原始轨迹均未改动。', '',
        '```python', 'from moe_am.coarse_maxdiv_bank import load_bank',
        'from moe_am.fine_sim_lru_state import FineState',
        f'arrays, coordinates, audit = load_bank("{ROOT}/bank")',
        'state = FineState(arrays, coordinates, mode="coarse_recent", capacity=64)', '```', '',
        '完整选点、审计和验证文件保存在本目录；运行代码和阶段收据保存在项目与对应 execution 目录。', '']
    path=ROOT/'README.md'
    if path.exists():
        raise FileExistsError('Preserve existing report')
    path.write_text('\n'.join(lines), encoding='utf-8')
    print(str(path), flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lease', type=Path, required=True)
    run(parser.parse_args().lease)


if __name__ == '__main__':
    main()
