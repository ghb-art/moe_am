"""Paired timing and rank/queue attribution for Top-5 versus Top-6."""
import csv
import gzip
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from .common import atomic_json, read_json, sha_file
from .gap80_admission_report import quantile


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def original_ranks(root, original):
    """Count physical H2Ds by score rank over the previous sealed, probed Top-6 stream."""
    proof=read_json(original/'diagnostic/complete.json')
    source=Path(proof['stream_path'])
    counts=[Counter() for _ in range(6)]
    ended=0
    events=0
    for name, block_sha in sorted(proof['ledger'].items()):
        block=source/name
        if sha_file(block)!=block_sha:
            raise ValueError(f'Original ledger differs: {block}')
        for rel, sha in read_json(block)['files'].items():
            if not rel.endswith('/timeline.json.gz'):
                continue
            timeline=block.parent/rel
            if sha_file(timeline)!=sha:
                raise ValueError(f'Timeline content differs: {timeline}')
            with gzip.open(timeline,'rt') as f:
                data=json.load(f)
            prefetched={(c['origin_step'],c['origin_layer'],c['expert']) for c in data['copies']
                        if c['kind']=='prefetch' and c['phase']=='decode'}
            demand={(c['step'],c['layer'],c['expert']) for c in data['copies']
                    if c['kind']=='demand' and c['phase']=='decode'}
            n=0
            for forecast in data['forecasts']:
                t,l=forecast['step'],forecast['layer']
                ids=forecast['ranked_ids']
                if len(set(ids))!=6:
                    raise ValueError('Expected six distinct scored candidates')
                events+=1
                for i,e in enumerate(ids):
                    key=(t,l,e)
                    correct=e in forecast['native_ids']
                    issued=key in prefetched
                    if issued:
                        n+=1
                    counts[i].update(candidates=1, real=int(correct), actual_prefetch=int(issued),
                                     useful_prefetch=int(correct and issued), actual_demand=int(key in demand))
            if n!=len(prefetched):
                raise ValueError('Unassigned old physical prefetch')
            ended+=1
    if ended!=80:
        raise ValueError('Incomplete historical rank evidence')
    atomic_json(root/'original_ranks.json',dict(requests=ended,events=events,
                source_sha256=sha_file(original/'diagnostic/complete.json'),ranks=[dict(r) for r in counts]))


def formal_rows(directory):
    with (directory/'requests.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    by_id=defaultdict(dict)
    for r in rows:
        v=r['variant']
        if v not in ('top5','top6') or v in by_id[r['id']]:
            raise ValueError('Unknown variant or duplicate request')
        for key in ('request_ms','decode_ms','prefill_ms','decode_acquire_cpu_ms'):
            r[key]=float(r[key])
        for key in ('decode_demand_copies','decode_prefetch_copies','decode_steps'):
            r[key]=int(r[key])
        r['decode_total_copies']=r['decode_demand_copies']+r['decode_prefetch_copies']
        r['decode_ms_per_token']=r['decode_ms']/r['decode_steps'] if r['decode_steps'] else None
        by_id[r['id']][v]=r
    if len(rows)!=160 or len(by_id)!=80:
        raise ValueError('Expected two runs per request')
    pairs=[(p['top6'],p['top5']) for p in by_id.values()]
    for a,b in pairs:
        for key in ('index','category','decode_steps','generated_sha256','native_expert_sha256','prediction_sha256','stop_reason'):
            if a[key] != b[key] or a[key] in ('',None):
                raise ValueError(f'Paired prediction or route mismatch: {key}')
    return pairs


def formal_stats(pairs):
    groups=defaultdict(list)
    for a,b in pairs:
        groups[a['category']].append((a,b))
    if len(groups)!=8 or {len(v) for v in groups.values()}!={10}:
        raise ValueError('Wrong test cohort')
    results=[]
    titles={'decode_ms_per_token':'decode（ms/Token）','request_ms':'完整请求（ms/题）',
            'prefill_ms':'prefill（ms/题）','decode_demand_copies':'decode 按需复制（次/题）',
            'decode_prefetch_copies':'decode 预取复制（次/题）','decode_total_copies':'decode 总复制（次/题）',
            'decode_acquire_cpu_ms':'decode 按需获取调用累计墙钟（ms/题）'}
    for key,title in titles.items():
        levels=[[(a[key],b[key]) for a,b in g if a[key] is not None] for g in groups.values()]
        means=[statistics.fmean(statistics.fmean(v[i] for v in g) for g in levels) for i in (0,1)]
        diffs=[[b-a for a,b in g] for g in levels]
        rng=random.Random(17)
        samples=[statistics.fmean(sum(rng.choices(g,k=len(g)))/len(g) for g in diffs) for _ in range(2000)]
        results.append(dict(metric=key,title=title,top6=means[0],top5=means[1],delta=means[1]-means[0],
                            low=quantile(samples,.025),high=quantile(samples,.975),pairs=sum(map(len,levels))))
    return results


def report(root):
    root=Path(root)
    work=root/'benchmark'
    pairs=formal_rows(work)
    stats=formal_stats(pairs)
    out=root/'report'
    out.mkdir(exist_ok=True)
    write_csv(out/'paired_summary.csv',stats)
    old=read_json(root/'original_ranks.json')
    lines=['# 少预取一名能否缓解上一层按需搬运积压','',
           f'WildChat 原 80 题，八类各十题，各组 {sum(a["decode_steps"] for a,b in pairs):,} 次真实 decode。'
           '正式计时在同一 worker 内轮换每题的两组先后顺序，每题每组一次。'
           '预测仍计算完整 Top-6，真实模型仍执行六个专家。只改变可以排队的预测得分前缀，从六个缩为五个。'
           '两组均使用原 Python 调度、单 H2D 流、最多一笔预取在途、按需优先，专家权重跨 Token 复用关闭。','',
           '| 指标 | Top-6 | Top-5 | Top-5 减 Top-6 | 配对 95% 区间 |',
           '| --- | ---: | ---: | ---: | ---: |']
    for s in stats:
        lines.append('| {title} | {top6:.3f} | {top5:.3f} | {delta:+.3f} | [{low:+.3f}, {high:+.3f}] |'.format(**s))
    lines+=['','按类别等权，每次在类内重采样配对请求，种子 17，共 2,000 次。每题的 decode 毫秒数除以自己的实际步数。'
            '获取调用累计时间包括调度协调，与端到端墙钟可能重叠。','',
            '### 先前完整 80 题诊断的物理复制排名','',
            '| 预测排名 | 真实命中次数 | 实际提交预取 | 实际按需复制 |',
            '| ---: | ---: | ---: | ---: |']
    for n,x in enumerate(old['ranks'],1):
        lines.append(f"| {n} | {x['real']:,} | {x['actual_prefetch']:,} | {x['actual_demand']:,} |")
    lines+=['',f"每个排名均有 {old['events']:,} 次预测机会。以上来自旧 Top-6 独立诊断，有探针，正式耗时只使用本轮配对数据。"]
    with (work/'rank6_by_request.csv').open(newline='') as handle:
        rank_rows = list(csv.DictReader(handle))
    if len(rank_rows)!=len(pairs):
        raise ValueError('Incomplete event-matched sixth-rank receipts')
    columns=('events','selected','top6_prefetched','top6_demand','top5_demand',
             'top6_prefetched_selected','prefetch_to_demand','new_demand','avoided_demand')
    totals = {k:sum(int(r[k]) for r in rank_rows) for k in columns}
    if (totals['top5_demand']-totals['top6_demand'] != totals['new_demand']-totals['avoided_demand']
        or totals['prefetch_to_demand']>totals['top6_prefetched_selected']):
        raise ValueError('Unreconciled paired sixth-rank demand outcomes')
    lines += ['', '### 同轮正式 80 题，第六名在两组中去了哪里', '',
              f"在 {totals['events']:,} 个 Token×层事件中，预测第六名被真实 Gate 选中 {totals['selected']:,} 次。"
              f"允许 Top-6 时，它实际启动预取 {totals['top6_prefetched']:,} 次，其中 {totals['top6_prefetched_selected']:,} 次为真实需求。",
              f"第六名触发物理按需复制的次数为 Top-6 组 {totals['top6_demand']:,}，Top-5 组 {totals['top5_demand']:,}。"
              f"对齐请求、Token、层和专家后，原来成功发起预取且无需按需复制、裁掉后转为按需复制的只有 {totals['prefetch_to_demand']:,} 次。",
              '', '[逐题第六名账本](../benchmark/rank6_by_request.csv)']
    atomic_json(out/'rank6_formal.json',totals)
    from .gap80_rankcap_diagnosis_report import summarize_backlog
    lines+=summarize_backlog(work,out)
    lines+=['','[正式逐请求数据](../benchmark/requests.csv) · [配对区间](paired_summary.csv) · [实验配置](../config.json)']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    atomic_json(out/'summary.json',dict(formal=stats,original_rank=old))
