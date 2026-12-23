"""Render the retrieval-key audit tables from the persisted per-request summaries."""
import csv
import json
from pathlib import Path
import sys

TITLE = {'residual':'Residual State', 'scores':'Gate Scores',
         'probabilities':'Gate Probabilities', 'relative':'Relative Gate Scores'}


def report(p):
    def read(name):
        with (p/name).open(encoding='utf-8') as f:
            return list(csv.DictReader(f))
    def ci(r, col, unit):
        v, lo, hi = [float(r[f'{col}{suffix}_{unit}']) for suffix in ['', '_low','_high']]
        if unit == 'pp':
            return f'{v:+.4f} [{lo:+.4f}, {hi:+.4f}]'
        return f'{v:.3f} [{lo:.3f}, {hi:.3f}]'
    assert json.loads((p/'passed.json').read_text())['passed']
    meta = json.loads((p/'manifest.json').read_text())
    sums = read('summary_accuracy.csv')
    timings = {row['method']:row for row in read('timing.csv')}
    raw = read('time_by_request.csv')
    pairs = read('paired.csv')
    projections = read('projection_checks.csv')
    requests = read('requests.csv')
    assert meta['num_requests']==160 and int(sums[0]['main_events'])==260338
    lines = []
    add = lines.append
    add('# ReTrace 组首检索键消融')
    add('')
    add('DeepSeek-V2-Lite · WildChat 160 题 · 真实 Decode 轨迹的 CPU 回放')
    add('')
    add('## 主结果')
    add('')
    add('四种方法都从同一源层残差出发。每个检索事件共享离线库、在线库的槽位内容和可见范围。主结果排除每题首个 Decode 步，共 10,013 步、260,338 个目标层事件。')
    add('')
    add('| 检索键 | Recall@6 % [95% CI] | 完整 Top-6 命中率 % [95% CI] | 纯搜索 μs/组 | 构键加搜索 μs/组 | 键容量 MiB |')
    add('|---|---:|---:|---:|---:|---:|')
    for row in sums:
        m = row['method']
        t = timings[m]
        add(f"| {TITLE[m]} | {ci(row,'recall','pct')} | {ci(row,'exact','pct')} | {float(t['search_us']):.2f} | {float(t['combined_us']):.2f} | {int(t['key_bytes'])/2**20:g} |")
    add('')
    add('Expert Prediction Accuracy 采用预测集合与真实集合的交集大小除以 6。Full Hit Rate 要求两个集合完全一致，忽略集合内顺序。每题先对各层各步求平均，再类内按题等权、八类等权。')
    add('')
    add('## 结果解读')
    add('')
    relative = {r['reference']:r for r in pairs if r['method']=='relative'}
    saved = 100*(1-float(timings['relative']['combined_us'])/float(timings['residual']['combined_us']))
    add(f"原始残差键的两项预测指标最高。当前相对得分键的 Recall@6 低 {abs(float(relative['residual']['recall_pp'])):.3f} 个百分点，完整命中率低 {abs(float(relative['residual']['exact_pp'])):.3f} 个百分点。相对得分键的存储量为原始残差键的 1/32，本次 CPU 构键和搜索合计耗时减少 {saved:.2f}%。这一结果支持将 Gate 投影视为压缩检索表示的选择。")
    add('')
    queries = int(timings['scores']['lookups_per_pass'])
    changed = round(queries*(1-float(timings['scores']['same_row_as_relative_pct'])/100))
    add(f'最直接的中心化对照是两种得分键。两者在 {queries:,} 次检索中有 {changed:,} 次选择不同的轨迹。中心化后 Recall@6 小幅下降，配对区间位于零以下。对任意常数 c，给 64 个分数同时加上 c 不会改变专家排序。减去均值可使余弦检索也对这种平移保持不变。可以将此性质作为设计动机，当前数据不支持中心化具有稳定的提准效果。')
    add('')
    add('概率键的两项指标均最低。完整 RMSNorm 和 Softmax 保留了专家排序相关的信息，但 Softmax 会非线性地改变向量间的角度，候选轨迹的余弦近邻也可能随之改变。该实验测量了不同表示的整体结果，尚未分离概率集中程度等因素的独立影响。')
    add('')
    add('## 同题配对差值')
    add('')
    add('左侧方法减右侧方法，单位为百分点。每次在八个类别内分别按请求有放回抽样，四种方法使用相同的请求索引。固定种子 17，共 2,000 次，取 2.5% 和 97.5% 分位数。各区间单独计算，未做多重比较校正。区间反映固定候选快照下的请求间变动，未重新模拟请求顺序变化对缓存的影响。')
    add('')
    add('| 比较 | Recall@6 差值 [95% CI] | 完整命中率差值 [95% CI] |')
    add('|---|---:|---:|')
    for row in pairs:
        add(f"| {TITLE[row['method']]} − {TITLE[row['reference']]} | {ci(row,'recall','pp')} | {ci(row,'exact','pp')} |")
    add('')
    add('## 时间、存储和首步')
    add('')
    add('| 检索键 | 维度 | 构键 μs/组 | 纯搜索四轮均值范围 μs/组 | 与当前方法选中同一条轨迹的比例 | 首步 Recall@6 | 首步完整命中率 |')
    add('|---|---:|---:|---:|---:|---:|---:|')
    for m,t in timings.items():
        runs = []
        for r in range(4):
            batch = [row for row in raw if row['method']==m and int(row['repeat'])==r]
            runs.append(sum(int(row['search_ns']) for row in batch)/1000/sum(int(row['lookups']) for row in batch))
        sub = [row for row in requests if row['method']==m]
        a = sum(int(row['first_hits']) for row in sub)*100/(160*26*6)
        b = sum(int(row['first_exact']) for row in sub)*100/(160*26)
        add(f"| {TITLE[m]} | {t['dimension']} | {float(t['query_us']):.2f} | {min(runs):.2f}–{max(runs):.2f} | {float(t['same_row_as_relative_pct']):.3f}% | {a:.3f}% | {b:.3f}% |")
    add('')
    add('每轮都计入首步，共 81,384 次组首检索。先预热，再按请求轮换四种方法的先后次序，每种方法在每题上各占一次第一至第四位。纯搜索包含两次矩阵向量乘、可见性掩码、并列处理和两库取优。构键从已取得的 BF16 残差开始计时。两段都不含真实模型计算、轨迹写入、目标评分修正、专家搬运及结果核验。')
    add('')
    add('采用单线程 CPU 算子和高精度墙钟计时。正式相对得分键调用原生 C++ 算子，未中心化得分与概率键的归一化使用 NumPy。构键耗时包含实现差异，不能把它们之间的差异直接归因于是否减均值。计时没有抵扣后续评分可能复用的投影。')
    add('')
    add('每条记录只存八个组首键。按两库满容量 448 条、FP32 每元素 4 字节计算，2,048 维残差键占 29,360,128 字节，64 维键占 917,504 字节。换成 64 维后，键存储减少 96.875%。不含逐层评分修正、元数据、临时缓冲区和 GPU 专家缓存。')
    add('')
    add('## 实验口径与核验')
    add('')
    add('1. 复用动机实验留出集的前 160 题，八类交替，每类 20 题。与 800 题建库集做同源及近重复排除。模型版本为 `'+meta['revision']+'`，数据版本为 `'+meta['isolation']['dataset_revision']+'`。')
    add('2. 八组目标层为 1–3、4–6、7–9、10–12、13–15、16–18、19–22、23–26。每组使用组首前一物理层注意力残差更新后的状态。四种键均做 L2 归一化后用内积计算余弦相似度，选取唯一最近邻，并列时按原始请求和步号排序。')
    add('3. 原始残差直接用 2,048 维状态。得分与相对得分均使用目标组首 Gate 对源残差的同一投影，先用 BF16 乘归一化权重，再以 FP32 投影。相对得分额外减去 64 个专家得分的均值。概率键用完整 RMSNorm，包含分母与 1e−6 稳定项，再做目标组首 Gate 投影与全部 64 个专家的 Softmax，最后才做 L2 归一化。概率组与得分组还存在归一化路径差异，无法仅由此比较分离 Softmax 的作用。')
    add('4. 离线库为来自 267 题的同一批 384 条代表。在线库用正式相对得分键驱动的 LRU64 快照，逐步核验每题的候选、命中、插入及淘汰。只在整步完成后发布真实记录，首步不入库。四种键都不改变后续可见候选。该设计测量同一候选集下检索键的效果，各方案独立更新在线库后的长期表现尚未测量。')
    add('5. 组内各层共享所选轨迹，使用各自历史修正量，系数固定为 1。首组沿用真实分支和投影，其他组使用历史两状态的目标 Gate 投影差。使用正式 C++ 专家排序实现，真实标签始终来自已存的原生 Gate 路由。')
    add('6. 当前键四轮各 81,384 次轨迹编号和相似度与已有记录完全相同。计入首步的 264,498 个目标层命中数逐项复现。四种方法合计 1,057,992 次排序均与独立的批量 Softmax 和 Top-6 计算一致。')
    err = max(float(r['source_prob_max_abs']) for r in projections)
    native = max(float(r['target_cpu_vs_saved_gpu_prob_max_abs']) for r in projections)
    add(f'7. 源残差上的概率计算与独立批量公式逐项对照，64 维概率的最大绝对差为 {err:.3g}。另用实际目标层输入检查 CPU 与历史 GPU 记录的概率，最大绝对差为 {native:.3g}。未假设两端数值逐位相同。目标层状态只用于核验、真值和已完成历史的修正。')
    add('')
    add('## 复核方式')
    add('')
    add('在解压目录下使用 Python 和 NumPy 即可复核候选可见性、命中率、置信区间、计时汇总和键大小。')
    add('')
    add('```bash\npython3 moe_am/retrace_key_verify.py full/deepseek\n```')
    add('')
    add('在原项目环境中重新提取历史并执行消融需要模型、原始轨迹、已归档快照和项目原生扩展。为防止覆盖，完整回放仅向没有通过标志的新结果目录写入。')
    add('')
    add('```bash\nbash moe_am/retrace_key_run.sh -m moe_am.retrace_key_ablation --smoke\nbash moe_am/retrace_key_run.sh -m moe_am.retrace_key_ablation\n```')
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    print(report(Path(sys.argv[1])),end='')
