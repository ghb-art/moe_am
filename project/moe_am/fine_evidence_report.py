"""Render the completed metadata-only evidence; never execute a predictor."""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json

ROOT = Path('/opt/moe/data/results/deepseek_fine_evidence_v1')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, values):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def main():
    release, worker = load(ROOT/'release_complete.json'), load(ROOT/'worker_complete.json')
    assert release['passed'] and worker['passed'] and worker['CUDA_initialized'] is False
    assert release['worker_sha256'] == sha(ROOT/'worker_complete.json')
    assert release['binding'] == worker['binding']
    for directory, receipt in [('paired', 'summary.json'), ('attribution', 'complete.json')]:
        proof = load(ROOT/directory/receipt)
        assert proof['passed']
        for name, expected in proof['outputs'].items():
            assert sha(ROOT/directory/name) == expected, name
    attribution = load(ROOT/'attribution/complete.json')
    assert all(x['exact_fraction_reconciliation'] for x in attribution['weighted_reconciliation'])
    quality = rows(ROOT/'paired/overall_summary.csv')
    counts, weights = Counter(), defaultdict(float)
    for row in rows(ROOT/'attribution/attribution_counts.csv'):
        if row['scope'] != 'main' or row['reference_direction'] not in ('fifo_better', 'sim_better'):
            continue
        key = (int(row['seed']), row['reference_direction'], row['reason'], row['subreason'])
        counts[key] += int(row['events'])
        weights[key] += float(row['weighted_fifo_minus_sim_recall_contribution'])
    table = []
    for seed in (17, 23):
        for direction in ('fifo_better', 'sim_better'):
            def total(reason, subreason=None):
                return sum(v for k, v in counts.items() if k[:3] == (seed, direction, reason)
                           and (subreason is None or k[3] == subreason))
            table.append(dict(seed=seed, scope='main', better_method=direction,
                coarse_rejected=total('admission', 'never_admitted_coarse'),
                fine_rejected=total('admission', 'never_admitted_fine'),
                previously_admitted_then_evicted=total('eviction'),
                present_but_other_candidate_selected=total('ranking'),
                unattributable=total('unattributable'),
                better_events=sum(v for k, v in counts.items() if k[:2] == (seed, direction))))
    net = [dict(seed=seed, scope='main', availability_class=reason,
                weighted_fifo_minus_sim_recall_pp=100*sum(v for k,v in weights.items()
                    if k[0] == seed and k[2] == reason))
           for seed in (17,23) for reason in ('admission','eviction','ranking')]
    for seed in (17,23):
        expected = next(x['fifo_minus_sim_recall'] for x in attribution['weighted_reconciliation']
                        if x['seed'] == seed and x['scope'] == 'main')
        assert abs(sum(x['weighted_fifo_minus_sim_recall_pp'] for x in net if x['seed']==seed)/100-expected)<1e-12
    output = ROOT/'report'
    output.mkdir(exist_ok=True)
    write_csv(output/'attribution_summary.csv', table)
    write_csv(output/'weighted_attribution_summary.csv', net)
    write_csv(output/'coarse_fifo_summary.csv', quality)
    sample_rows = load(ROOT/'attribution/examples.json')['examples']
    selected = []
    for wanted in [('fifo_better','admission','never_admitted_coarse'),
                   ('fifo_better','admission','never_admitted_fine'),
                   ('sim_better','eviction','admitted_then_evicted')]:
        event = next(row for row in sample_rows if row['scope']=='main' and any(
            (x['reference_direction'],x['reason'],x['subreason'])==wanted for x in row['attributions']))
        selected.append(dict(reason=wanted,event=event))
    if (output/'example_fifo_present.json').exists():
        selected.append(dict(reason=('fifo_better','ranking','present'),
                             event=load(output/'example_fifo_present.json')['event']))
    (output/'selected_examples.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2)+'\n')
    text = ['本轮结论：FIFO细库有明确的准确率收益；SIM-LRU的主要损失出现在准入过滤。', '',
        '仅复用封存轨迹的预测和更新日志。本轮没有重新生成、重新执行预测器或重新计时，没有改阈值或搜索索引。', '',
        '两种顺序均为同一批200条WildChat测试请求；各有313,325个主集事件，排除首decode。另各5,000个首步事件单列。目标为物理层2–26，先请求内逐层平均，再请求与层等权，不能把两种顺序当400个独立请求。', '',
        '| 顺序 | 方法 | Recall@6 | 完整Top-6命中 | 审计回放 ms/Token | 请求末态 RSS / PSS（MiB） |',
        '|---|---|---:|---:|---:|---:|']
    for q in quality:
        text.append(f"| {q['seed']} | {'仅粗库' if q['mode']=='coarse_only' else '粗库＋FIFO'} | "
                    f"{100*float(q['main_recall_at6']):.4f}% | {100*float(q['main_exact_set']):.4f}% | "
                    f"{float(q['audit_token_wall_us'])/1000:.3f} | "
                    f"{float(q['audit_mean_request_end_rss_bytes'])/(1<<20):.2f} / "
                    f"{float(q['audit_mean_request_end_pss_bytes'])/(1<<20):.2f} |")
    text += ['', '该表时间是已有全量准确率运行中的每Token墙钟，包含SHA、评分和日志诊断，不能当作独立稳态或真实模型decode。内存是每题结束快照的请求等权均值；累计进程峰值没有冒充方法独立峰值。', '',
        '主集Recall增益：顺序17为+6.4797个百分点，顺序23为+6.3870个百分点；完整命中率分别+19.4849、+19.1153个百分点。两个顺序各200题的请求平均Recall和完整命中率均改善，25个目标层的均值也均改善；这不代表所有Token事件改善。首decode增益较小且存在下降请求。', '',
        '唯一独立稳态计时为顺序17、固定5题×3轮、正确长历史前缀（顺序位置195–199）：每Token总回放6.301941→8.736220 ms，+2.434279 ms（+38.63%）；已包含维护。单次预测244.689→339.917 μs；请求预测器回放358.188→497.724 ms。这些均不是模型完整请求或decode延迟。顺序23没有独立稳态计时，保持未测。', '',
        'FIFO额外预分配载荷231,236,608字节（220.524 MiB），另有元数据与工作区。稳态计时实际请求后RSS为831.456→1049.161 MiB、PSS为699.263→916.969 MiB。粗库和细库各1024条；不把载荷大小等同于进程RSS。', '',
        '以下只统计严格更准的事件：命中真实Top-6数量更多。每行将“更准方法选中的那条历史记录”定位到另一方法当时的库状态。', '',
        '| 顺序 | 更准方向 | 从未入库：粗库判重 | 从未入库：细库判重 | 入库后淘汰 | 仍在库但未选中 | 更准事件合计 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for q in table:
        assert q['unattributable']==0
        assert sum(q[k] for k in ('coarse_rejected','fine_rejected','previously_admitted_then_evicted',
                                  'present_but_other_candidate_selected')) == q['better_events']
        text.append(f"| {q['seed']} | {'FIFO更准' if q['better_method']=='fifo_better' else 'SIM-LRU更准'} | "
            f"{q['coarse_rejected']:,} | {q['fine_rejected']:,} | {q['previously_admitted_then_evicted']:,} | "
            f"{q['present_but_other_candidate_selected']:,} | {q['better_events']:,} |")
    text += ['', 'FIFO更准事件中，被SIM-LRU准入拒绝的记录占95.80%和95.54%；没有找到FIFO更准且对应记录在SIM-LRU被淘汰的事件。SIM-LRU实际仍有6,168/6,216次淘汰，不能把上述零计数误解为从未发生淘汰。', '',
        '反向事件也保留：SIM-LRU更准8,417/8,513次，其中FIFO已淘汰对应记录2,182/2,312次。按请求等权归一化后的FIFO−SIM净Recall差为+1.58315/+1.54438个百分点，状态分类的带符号贡献逐项精确对账。', '',
        '| 状态分类的净差分账 | 顺序17（百分点） | 顺序23（百分点） |', '|---|---:|---:|']
    for reason,label in [('admission','从未入库'),('eviction','入库后淘汰'),('ranking','仍在库/候选竞争')]:
        values=[next(x['weighted_fifo_minus_sim_recall_pp'] for x in net if x['seed']==seed and x['availability_class']==reason) for seed in (17,23)]
        text.append(f'| {label} | {values[0]:+.5f} | {values[1]:+.5f} |')
    text += ['', '固定日志抽查（完整坐标、阻挡记录、提交/淘汰文件行号及SHA见selected_examples.json）：', '']
    for sample in selected:
        e=sample['event']
        text.append(f"- 顺序{e['seed']}，{e['request_id']}，decode {e['decode_step']}，物理层{e['target_layer']}："
                    f"FIFO命中{e['fifo']['hits']}/6，SIM-LRU命中{e['sim']['hits']}/6；记录状态为{' / '.join(sample['reason'])}。")
        if sample['reason'][1]=='ranking':
            text.append(f"  FIFO记录仍在SIM库内，但SIM所选记录的保存相似度{e['sim']['score']:.9f}高于FIFO记录{e['fifo']['score']:.9f}。后者得到更好的真实专家命中，说明键相似度排序不保证路由质量排序；双向记录证明SIM赢家已在FIFO被淘汰，不能认定相同候选池的索引选错。")
    text += ['', '这属于候选可用性和竞争的后验分类，不是唯一因果分解；“判重拒绝”不意味着代表记录完全没有相似信息，但不能保证保留同样有效的未来配对a/m。仍在库只排除缺失解释。本次双方获选记录互相都存在却选不同记录的异常为0，负分数代理异常为0，没有索引错误证据。分数来自各自获选日志，没有重算未选记录的跨库精确分差。', '',
        '同Recall但集合不同的主事件为11,329/11,303；同集合事件260,145/260,661，未被强行归入更准方向。记录不同但最终集合相同也在完整差异日志中保留。', '',
        '建议保留FIFO作为首版细库，保留仅粗库作为低成本对照；暂缓SIM-LRU搜索索引优化。若继续研究SIM-LRU，应先只检验一个针对准入保留信息的改动，并在原80条验证集评价，不使用本200题调阈值。本轮到此为止，不自动启动GPU或系统预取实验。', '',
        '证据：paired/下为两种顺序的配对质量、时间与内存；attribution/differences.jsonl.gz为全部差异及更新文件行号/SHA，examples.json为固定分层样例，weighted_reconciliation.csv为精确对账。', '',
        '复现：python3 -m moe_am.fine_evidence run（已完成会校验并复用收据，不重跑预测）；python3 -m moe_am.fine_evidence_report（仅从本轮派生表重建此报告）。43项CPU合同通过，CUDA未初始化，资源释放已确认。']
    (output/'summary.md').write_text('\n'.join(text)+'\n')
    proof = dict(passed=True, no_new_model_prediction_timing=True,
        analysis_identity=worker['binding']['identity'], source_sha256=sha(__file__),
        worker_receipt_sha256=sha(ROOT/'worker_complete.json'),
        release_receipt_sha256=sha(ROOT/'release_complete.json'),
        outputs={p.name:sha(p) for p in sorted(output.iterdir()) if p.is_file() and p.name!='complete.json'})
    (output/'complete.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'passed':True,'report':str(output/'summary.md')}))


if __name__ == '__main__':
    main()
