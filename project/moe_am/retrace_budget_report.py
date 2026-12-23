"""Paired request summaries for the DeepSeek nested-group CPU pilot."""
from bisect import bisect_right
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
import shutil
from statistics import mean


OUT = Path('/opt/moe/data/results/deepseek_retrace_budget_groups_v1')
NAMES = {'eight':'原固定八组','repartition':'重新划分的固定八组','cycle':'轮换三套分组','confidence':'按首次匹配相似度选组'}
FIELDS = ('searches','recall','exact','forecast_ms','history_ms','cpu_ms')


def rows(file):
    with (OUT/file).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def report():
    plan = json.loads((OUT/'policy.json').read_text())
    checks = json.loads((OUT/'checks.json').read_text())
    ids = checks['validation_ids']
    assert len(set(ids))==len(ids)==48 and not set(checks['calibration_ids']).intersection(ids)
    by_step = defaultdict(list)
    by_id = defaultdict(dict)
    by_category = defaultdict(list)
    bands = defaultdict(list)
    choices = defaultdict(int)
    for r in rows('tokens.csv'):
        key = (r['id'],r['arm'])
        assert int(r['step'])==len(by_step[key])
        hits = list(map(int,r['per_layer']))
        assert len(hits)==26 and max(hits)<=6 and sum(hits)==int(r['hits']) and hits.count(6)==int(r['full'])
        by_step[key].append(r)
        if r['arm']=='confidence':
            b=bisect_right(plan['cuts'],float(r['similarity']))
            assert b==int(r['band']) and int(r['searches'])==len(plan['ends'][b])
            choices[b]+=1
            if int(r['step'])>0:
                bands[b].append((r['id'],int(r['step'])))
    for r in rows('requests.csv'):
        k,name=r['id'],r['arm']
        items=by_step[k,name]
        assert len(items)==64 and k not in by_id[name]
        by_id[name][k]={f:float(r[f]) for f in FIELDS}
        assert abs(mean(int(s['hits']) for s in items[1:])*100/156-float(r['recall']))<1e-8
        assert abs(mean(int(s['full']) for s in items[1:])*100/26-float(r['exact']))<1e-8
        if name=='eight':
            by_category[r['category']].append(k)
    assert all(set(by_id[name])==set(ids) for name in NAMES)
    assert len(by_category)==8 and all(len(v)==6 for v in by_category.values())
    rng=random.Random(17)
    samples = [[rng.choice(group) for group in by_category.values() for _ in group] for _ in range(2000)]
    summary = {name:{f:mean(x[f] for x in values.values()) for f in FIELDS} for name,values in by_id.items()}
    differences={}
    for name in ('eight','cycle','repartition'):
        dif={}
        for f in FIELDS:
            d={k:by_id['confidence'][k][f]-by_id[name][k][f] for k in ids}
            v=sorted(sum(d[k] for k in draw)/len(draw) for draw in samples)
            dif[f]=[mean(d.values()),v[49],v[1949]]
        differences[name]=dif
    tiers={}
    for b,indices in sorted(bands.items()):
        tiers[b]={arm:mean(int(by_step[rid,arm][step]['hits']) for rid,step in indices)*100/156
                  for arm in ['eight','confidence']}
        tiers[b].update(n=len(indices),all_steps=choices[b])
    result=dict(summary=summary,paired_vs=differences,tiers=tiers)
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))
    lines=['# DeepSeek-V2-Lite 按首次匹配质量分配检索次数','',
           '沿用 WildChat 开发流。前 32 题校准，后 48 题比较。各方案独立从空细库开始，以前 32 题自然填充。固定 384 条离线记录、LRU64、α=1。所有真实轨迹在完成后才能入库，首步不入库。原八组 80 题和重新划分八组的验证 48 题均与归档预测序列摘要一致。','',
           '| 方法 | 检索/Token | Recall@6 | 完整 Top-6 | 预测 ms/Token | 维护 ms/Token | CPU 总计 ms/Token |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for arm,name in NAMES.items():
        r=summary[arm]
        lines.append(f"|{name}|{r['searches']:.3f}|{r['recall']:.3f}%|{r['exact']:.3f}%|{r['forecast_ms']:.3f}|{r['history_ms']:.3f}|{r['cpu_ms']:.3f}|")
    lines+=['','## 分组选择','',
        f"每个 Token 只用第 0 层真实 attention 后残差的首个 Top-1 匹配相似度选一次分组，全程不等真实 Gate 反馈。两条切分值来自 2016 个校准步的三分位数，分别为 {plan['cuts'][0]:.8f} 和 {plan['cuts'][1]:.8f}，等于切分值时进入更高档。三个方案的所有组首均属于最细方案。按相似度升序列出组末层和实际覆盖步数。",'',
        '| 相似度 | 各组末层 | 全部步数 | 主集步数 | 原八组 Recall@6 | 新方案 Recall@6 |','|---|---|---:|---:|---:|---:|']
    for b,level in enumerate(['低','中','高']):
        r=tiers[b]
        lines.append(f"|{level}|{'、'.join(map(str,plan['ends'][b]))}|{choices[b]}|{r['n']}|{r['eight']:.3f}%|{r['confidence']:.3f}%|")
    lines+=['',f"在 {plan['num_count_combinations']} 种可行的组数组合中，用动态规划同时选取分界，最大化校准集的真实专家命中数。设 g 是校准平均检索次数，H 是各层候选组首的并集大小，约束为 {plan['lookup_ms']:.5f} g + {plan['key_ms']:.5f} (H−g) ≤ {plan['budget_ms']:.5f} 毫秒。首项用以往不同组数的 CPU 回放斜率估算，次项用前 8 题测量补建键与复用键的时间差。预算参照原八组的可变成本，未强制每一步查八次，也没有把预测命中换算成 GPU 节省毫秒。轮换对照依次选相同三套分组，不依据相似度，实际平均检索次数可能不完全相等。",'',
        '## 按相似度选择相对其他方案的配对差值','',
        '按八类分层，以整题为单位配对重采样 2000 次，种子 17。括号中为 95% 区间。','']
    for arm,diff in differences.items():
        parts=[]
        for key,label,unit in [('recall','Recall@6','个百分点'),('exact','完整命中率','个百分点'),('cpu_ms','CPU 总计','ms/Token')]:
            x,lo,hi=diff[key]
            parts.append(f'{label} {x:+.3f} {unit} [{lo:+.3f}, {hi:+.3f}]')
        lines.append(f"- 相对{NAMES[arm]}，"+'，'.join(parts)+'。')
    lines+=['','这是同一批开发题上的探索性回放。主集排除首步，共 78,624 个层步。计时和检索次数包括首步，覆盖预测与历史更新。没有运行 GPU、搬运权重或测量实际 Decode。各题轮换方案执行顺序，同一机器只测一轮，CPU 时间区间不反映跨轮噪声。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    shutil.copyfile(__file__, OUT/Path(__file__).name)


if __name__=='__main__':
    report()
