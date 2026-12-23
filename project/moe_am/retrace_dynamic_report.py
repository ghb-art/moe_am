"""Read-only evaluation of paired forecasts from retrace_dynamic_quick."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import json
import random
from statistics import mean
import shutil

ROOT = Path('/opt/moe/data/results/deepseek_retrace_dynamic_quick_v1')
NAMES = dict(eight='原固定八组', static='校准后固定分组', adaptive='动态分组', feedback='动态分组＋真实路由反馈', quarter='动态分组，命中价值按四分之一估算')


NAMES.update(fixed15='固定 15 组，对齐检索次数',paired='动态分组，同样本比较',paired_feedback='同样本比较＋真实路由反馈')


NAMES.update(fixed8='固定 8 组，重新划分',fixed16='固定 16 组，对齐检索次数')


def load(name):
    with (ROOT/name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def ci(values, sampled):
    means = sorted(sum(values[i] for i in ids)/len(ids) for ids in sampled)
    return [means[49],means[1949]]


def evaluate():
    config = json.loads((ROOT/'config.json').read_text())
    assert not set(config['calibration']) & set(config['test'])
    assert config['reference_matches']==80
    groups = defaultdict(list)
    records = defaultdict(list)
    for r in load('requests.csv')+load('control_requests.csv')+load('matched_requests.csv'):
        groups[r['arm']].append(r)
    for r in load('tokens.csv')+load('control_tokens.csv')+load('matched_tokens.csv'):
        counts = list(map(int,r['hits_by_layer']))
        ends = tuple(map(int,r['ends'].split('-')))
        assert len(counts)==26 and min(counts)>=0 and max(counts)<=6 and sum(counts)==int(r['hits'])
        assert counts.count(6)==int(r['full'])
        assert tuple(sorted(set(ends)))==ends and ends[0]>=1 and ends[-1]==26 and len(ends)==int(r['groups'])
        records[r['arm'],r['id']].append(r)
    assert set(groups)==set(NAMES) and len(records)==48*len(groups)
    actual = json.loads(Path(config['baseline_path']).read_text())['requests'][32:]
    strata = defaultdict(list)
    for i,r in enumerate(groups['eight']):
        assert actual[i]['forecast_sha256']==r['forecast_sha256']
        strata[r['category']].append(i)
    assert len(strata)==8 and set(map(len,strata.values()))=={6}
    rng=random.Random(17)
    sampled = [[rng.choice(lst) for lst in strata.values() for _ in lst] for _ in range(2000)]
    metrics = ['recall','exact','cold_recall','searches','changes','splits','cpu_forecast_ms','cpu_history_ms','cpu_total_ms','feedback_ms']
    result={}
    for arm, rows in groups.items():
        assert [r['id'] for r in rows]==config['test']
        layouts = Counter()
        group_counts = Counter()
        lengths = Counter()
        layers = [0]*26
        for r in rows:
            recs = records[arm,r['id']]
            assert list(map(lambda x:int(x['step']),recs))==list(range(64))
            for s in recs:
                layouts[s['ends']]+=1
                group_counts[int(s['groups'])]+=1
                ends = [0]+list(map(int,s['ends'].split('-')))
                lengths.update(b-a for a,b in zip(ends, ends[1:]))
            for s in recs[1:]:
                for i,hits in enumerate(s['hits_by_layer']):
                    layers[i]+=int(hits)
            assert abs(sum(int(s['hits']) for s in recs[1:])*100/(63*156)-float(r['recall']))<1e-9
        entry = {k:mean(float(r[k]) for r in rows) for k in metrics}
        for key in ('recall','exact','cpu_total_ms','searches'):
            for base in ('eight','static','adaptive','fixed15','paired','fixed16','fixed8'):
                diff = [float(a[key])-float(b[key]) for a,b in zip(rows,groups[base])]
                entry[f'{key}_vs_{base}'] = [mean(diff),*ci(diff,sampled)]
        entry.update(variants=len(layouts), common=layouts.most_common(3), counts=dict(group_counts),
                     lengths=dict(lengths), recall_by_layer=[x*100/(48*63*6) for x in layers])
        result[arm] = entry
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for key in NAMES:
        r=result[key]
        print(key, ' '.join(f'{k}={r[k]:.4f}' for k in metrics),r['variants'],r['common'][0],r['recall_vs_eight'],r['cpu_total_ms_vs_eight'])
    return config,result


def report(cfg, results):
    def diff(key, base):
        x,lo,hi = results[key]['recall_vs_'+base]
        return f'{x:+.3f} 个百分点，95% 区间 [{lo:+.3f}, {hi:+.3f}]'
    c=cfg['costs']
    text=['# DeepSeek-V2-Lite 动态分组可行性回放','',
          '使用 WildChat 80 道开发题，按原顺序取前 32 题校准、后 48 题配对验证，八类各 4＋6 题。每题 64 个真实 decode 步，主集排除首步，共 78,624 个 Token × 层。固定八组的全部 80 题逐题预测序列 SHA256 与归档 α=1 一致。没有使用 1600 题正式流。','',
          '各方案共享同一批原生路由真值和 384 条离线轨迹，分别维护自己的在线 LRU64。各自从空细库按原顺序回放 80 题，前 32 题也用于自然填充。每个 Token 的初始步编号为 0，首步不入库。完整真实轨迹仅在当前步全部层完成后提交。保留原检索和评分规则，用组首前一层的真实 attention 后残差检索 Top-1，组内共用一条轨迹，逐目标层加上各自的历史评分增量。','',
          '|方案|平均检索/Token|Recall@6|完整集合命中|首步 Recall|预测 ms/Token|历史维护 ms/Token|CPU 合计 ms/Token|',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,name in NAMES.items():
        r=results[key]
        text.append(f"|{name}|{r['searches']:.2f}|{r['recall']:.3f}%|{r['exact']:.3f}%|{r['cold_recall']:.3f}%|{r['cpu_forecast_ms']:.3f}|{r['cpu_history_ms']:.3f}|{r['cpu_total_ms']:.3f}|")
    text += ['', '## 选组依据','',
             f"对所有 351 个连续区间，按组首轨迹预测区间内每一层，统计漏掉的真实专家数。动态规划最小化各段检索代价加预期漏预测代价的总和，不固定段数。每次检索代价以旧回放中前 32 题的组数与 CPU 总耗时拟合，约 {c['search_ms']:.4f} ms。命中收益的参考尺度取旧 13 GB、428 槽、前 8 题独立诊断的显式等待 {c['wait_ms_per_token']:.3f} ms/Token 除以 156 次真实需求，约 {c['proxy_ms_per_hit']:.4f} ms。该均摊值不能代表增加一次正确预测能节省的实际时间。决策未读取当前 GPU 缓存、传输通道或未来路由。把均摊值乘以 1/4 时，离线分组由 14 组变为 6 组，动态运行时的实际平均组数见表。",
             '', '固定方案使用全体校准样本的平均损失。动态方案在每次检索时根据该源位置的匹配相似度落入校准三分位的哪一档选组长，当前区间按该档估分，后续区间采用总体估计。反馈方案在目标层 j 尚未预测时只读取已完成的 j−2 层真实路由，按其命中数重新评估是否切组。小样本以 32 个同档先验观测平滑。反馈可能缩短预取提前量，回放未计等待路由反馈的墙钟时间。','',
             '## 配对结果与限制','',
             f"动态加反馈相对固定八组的召回差为 {diff('feedback','eight')}。相对纯动态分组为 {diff('feedback','adaptive')}。八类内按整题配对重采样 2000 次，种子 17，区间只描述固定请求流下的题间差异。检索次数和 CPU 耗时包含首步。",'',
             f"最后五行是看到初步结果后追加的探索性对照。15 组取最接近反馈方案平均检索次数的固定整数，切分只用校准集求解。反馈方案相对固定 15 组的召回差为 {diff('feedback','fixed15')}。同样本比较方案对继续与重新检索两种动作的后续区间也使用相同校准子集，加入反馈相对不加入反馈的召回差为 {diff('paired_feedback','paired')}。追加对照分两轮 CPU 回放，绝对耗时受机器负载影响。",'',
             f"把检索次数限制在原来 8 次，仅重新分组相对固定八组的召回差为 {diff('fixed8','eight')}。同样本比较方案不加反馈和加反馈时，平均检索次数分别为 {results['paired']['searches']:.2f} 和 {results['paired_feedback']['searches']:.2f}，相对固定 16 组的召回差分别为 {diff('paired','fixed16')} 和 {diff('paired_feedback','fixed16')}。16 组是观察动态方案后追加的近似等检索次数对照，不能当作未见测试集上的确认性结论。",'',
             '## 接近相同检索次数时的判断','',
             f"带反馈的同样本方案相对固定 16 组，Recall@6 差为 {diff('paired_feedback','fixed16')}，完整 Top-6 命中率差为 {results['paired_feedback']['exact_vs_fixed16'][0]:+.3f} 个百分点。CPU 回放每 Token 差 {results['paired_feedback']['cpu_total_ms_vs_fixed16'][0]:+.3f} ms。前后两个 Token 的组边界有 {100*results['paired_feedback']['changes']:.1f}% 发生变化。它允许按进度切组，但表格参数来自校准阶段，没有在线重训练。以上是探索性证据，暂时保留原八组作为部署默认。",'',
             '## 固定分组的实际边界','',
             *[f"- {NAMES[k]}的各组末层为 {results[k]['common'][0][0].replace('-', '、')}。" for k in ['eight','fixed8','static','fixed15','fixed16']],'',
             '## 计时范围','',
             'CPU 统计覆盖查表、预测、候选排序、在线建键和历史更新，不含加载、预先生成的离线库、准确率汇总、真实推理、线程协作和传输。所有动态方案维护 26 个可用组首键，固定方案只维护实际组首键。回放为每个细库记录保留真实残差并按需缓存评分增量，与固定分组部署中提前算好增量的成本不同。没有运行 GPU、模拟专家驻留或测量真实 Decode，不能把 CPU 时间差直接加到或减去模型时延。','',
             '逐题与逐 Token 数值见 requests.csv 和 tokens.csv，追加对照文件名以 control_ 开头。tokens.csv 中 ends 是各组末层，hits_by_layer 为第 1 至 26 层各自命中的专家数。逐层统计、区间与组数分布见 summary.json。']
    (ROOT/'report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    shutil.copyfile(__file__,ROOT/Path(__file__).name)


if __name__=='__main__':
    report(*evaluate())
