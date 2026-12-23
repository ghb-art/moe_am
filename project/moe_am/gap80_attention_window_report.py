"""Measure and count expert transfers within adjacent native attention boundaries."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
import gzip
import json
import statistics

from .common import atomic_json
from .gap80_admission_report import quantile


def complement(begin, end, busy):
    """Contiguous free pieces; a running expert copy cannot straddle two pieces."""
    cursor=begin
    gaps=[]
    for a,b in sorted(busy):
        a,b=max(a,begin),min(b,end)
        if b<=cursor or a>=end or a>=b:
            continue
        if a>cursor:
            gaps.append(a-cursor)
        cursor=max(cursor,b)
    if end>cursor:
        gaps.append(end-cursor)
    return gaps


def analyze(trace):
    copies=sorted(trace['copies'],key=lambda c:c['gpu_start_ns'])
    starts=[c['gpu_start_ns'] for c in copies]
    maxends=[]
    pref=defaultdict(list)
    for c in copies:
        maxends.append(max(c['gpu_end_ns'],maxends[-1] if maxends else 0))
        if c['kind']=='prefetch':
            pref[c['origin_step'],c['origin_layer']].append(c)
    durations=[c['gpu_ms']*1e6 for c in copies if c['phase']=='decode' and c['gpu_ms']>0]
    tau,p90=statistics.median(durations),quantile(durations,.9)
    forecasts={(f['step'],f['layer']):f for f in trace['forecasts']}
    rows=[]
    for w in trace['attention_windows']:
        t,l=w['step'],w['layer']
        s,e=w['source_post_gpu_ns'],w['target_pre_gpu_ns']
        f=forecasts[t,l]
        required=set(f['native_ids'])
        if not e>s or len(required)!=6:
            raise ValueError('Invalid physical window or native route')
        cs=copies[bisect_right(maxends,s):bisect_left(starts,e)]
        same=pref[t,l]
        others=[]; prev=[]
        for c in cs:
            interval=(c['gpu_start_ns'],c['gpu_end_ns'])
            if c['kind']=='prefetch' and (c['origin_step'],c['origin_layer'])==(t,l):
                continue
            others.append(interval)
            if c['kind']=='demand' and (c['step'],c['layer'])==(t,l-1):
                prev.append(interval)
        whole=[c for c in same if c['gpu_start_ns']>=s and c['gpu_end_ns']<=e]
        by_end=[c for c in same if c['gpu_end_ns']<=e]
        partial=[c for c in same if c['gpu_start_ns']<e<c['gpu_end_ns']]
        # Only copies of an eligible predicted expert that physically end by the
        # next attention are credited. No pre-existing slot hit counts as a copy.
        if len({c['expert'] for c in same})!=len(same) or not {c['expert'] for c in same}<=set(f['ranked_ids'][:5]):
            raise ValueError('Copy origin or physical Top-5 budget changed')
        measured=w['direct_elapsed_ns']
        rough=round(measured/tau,5)
        row=dict(request_id=trace['request_id'],step=t,target_layer=l,
                 window_ms=measured/1e6,copy_p50_ms=tau/1e6,copy_p90_ms=p90/1e6,
                 ideal_ratio=rough,ideal=int(measured//tau),ideal_p90=int(measured//p90),
                 prev_demand_ms=((e-s)-sum(complement(s,e,prev)))/1e6,
                 any_whole=sum(c['gpu_start_ns']>=s and c['gpu_end_ns']<=e for c in cs),
                 actual_whole=len(whole),true_whole=sum(c['expert'] in required for c in whole),
                 completed_by_end=len(by_end),actual_started_before_window=sum(c['gpu_start_ns']<s for c in same),
                 in_flight_at_end=len(partial),target_prefetch_total=len(same),
                 starts_after_end=sum(c['gpu_start_ns']>=e for c in same),
                 near_endpoint=sum(abs(c['gpu_end_ns']-e)<=8000 for c in same))
        for label,index in [('lo','id_ready_gpu_hi_ns'),('hi','id_ready_gpu_lo_ns')]:
            ready=w[index]
            rem=slack=n=n90=eligible=None
            if ready is not None:
                a=min(e,max(s,ready))
                rem=(e-a)/1e6
                free=complement(a,e,others)
                slack=sum(free)/1e6
                n=sum(int(g//tau) for g in free)
                n90=sum(int(g//p90) for g in free)
                eligible=min(5,n)
            row.update({f'id_remaining_{label}_ms':rem,f'usable_{label}_ms':slack,
                        f'usable_slots_{label}':n,f'usable_slots_p90_{label}':n90,
                        f'usable_slots_top5_{label}':eligible})
        rows.append(row)
    if len(rows)!=trace['decode_steps']*25:
        raise ValueError('Missing target windows')
    return rows


def aggregate(rows):
    fields=[k for k in rows[0] if k not in ('request_id','step','target_layer')]
    result={}
    for k in fields:
        v=sorted(r[k] for r in rows if r[k] is not None)
        result[k]=dict(n=len(v))
        if v:
            result[k].update(mean=statistics.fmean(v),p10=quantile(v,.1),p50=statistics.median(v),p90=quantile(v,.9))
    for k in ('actual_whole','true_whole','completed_by_end','in_flight_at_end','ideal','ideal_p90',
              'usable_slots_top5_lo','usable_slots_top5_hi'):
        result[k]['hist']=dict(sorted(Counter(r[k] for r in rows if r[k] is not None).items()))
    return result


def report(root):
    from .gap80_attention_window_control import budget
    paths=sorted((root/'diagnostic/requests').glob('*/trace.json.gz'))
    if len(paths)!=8:
        raise ValueError('Expected traces from eight fixed requests')
    rows=[]
    for p in paths:
        with gzip.open(p,'rt') as f:
            rows.extend(analyze(json.load(f)))
    by_request=defaultdict(list); by_layer=defaultdict(list)
    for r in rows:
        by_request[r['request_id']].append(r)
        by_layer[r['target_layer']].append(r)
    if len(by_request)!=8:
        raise ValueError('Duplicated request in worker output')
    out=root/'report'
    out.mkdir(exist_ok=True)
    budget(10<<20)
    with (out/'windows.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,list(rows[0]));wr.writeheader();wr.writerows(rows)
    all_rows=aggregate(rows)
    layer_stats={k:aggregate(v) for k,v in by_layer.items()}
    atomic_json(out/'summary.json',dict(windows=len(rows),all=all_rows,by_request={k:aggregate(v) for k,v in by_request.items()},
                                       by_layer=layer_stats))
    h=all_rows
    lines=['# 从上一层 attention 完成到下一层 attention 开始，能搬多少个专家','',
           f'WildChat 八类各一题，共 {len(rows):,} 个真实窗口，目标物理层 2–26。DeepSeek-V2-Lite，每份 BF16 路由专家 17,301,504 字节。'
           '在模型 CUDA 流上记录原生 self_attn 的出口和下一个 self_attn 的入口；复制起止使用同设备 H2D 流的事件。'
           '结果包括主模型等权重搬运时消耗的墙钟。这里测模块边界，无逐层同步。','',
           '| 数量或耗时 | 逐窗口均值 | P10 | P50 | P90 |','| --- | ---: | ---: | ---: | ---: |']
    labels={'window_ms':'attention 间隔（ms）','copy_p50_ms':'该题典型单专家复制（ms）','ideal':'通道独占时估算可完整搬运（个）',
            'ideal_p90':'使用 P90 单笔耗时的独占估算（个）','prev_demand_ms':'窗口内上一层按需复制占用（ms）',
            'id_remaining_lo_ms':'预测已交付后的剩余时间，下界（ms）','id_remaining_hi_ms':'同上，上界（ms）',
            'usable_lo_ms':'其余 H2D 保持原位时可调度的时间，下界（ms）','usable_hi_ms':'同上，上界（ms）',
            'usable_slots_top5_lo':'对应连续空档估算可容纳，最多 5 个，下界','usable_slots_top5_hi':'同上，上界',
            'any_whole':'实测在窗内起止的全部专家复制（含按需）','actual_whole':'实测窗内启动并完成的本层预取',
            'true_whole':'其中真实 Gate 会使用的专家','in_flight_at_end':'本层预取已经开始但窗口结束时仍在途'}
    for k,label in labels.items():
        d=h[k]
        vals=' | '.join(f'{d[q]:.3f}' for q in ('mean','p10','p50','p90')) if d['n'] else '未测 | 未测 | 未测 | 未测'
        lines.append(f'| {label} | {vals} |')
    lines+=['','全通道估算按每个窗口单独除以本题实际 decode 单次复制耗时的中位数，再向下取整。'
            '可调度空档估算从预测 ID 可供调度开始，保持其他物理复制的时间区间固定，移除本事件自己的预取，'
            '每段连续空档分别向下取整、相加，再限制为最多五个。下、上界反映 CPU ID 与 GPU 时钟对齐误差；'
            '单笔参考耗时、单在途唤醒、槽位与需求优先仍会影响实际利用。','',
            f"ID 对时可用 {h['usable_slots_lo']['n']:,}/{len(rows):,} 个窗口。实测完成数直接由 GPU 事件比较，包含所有窗口。",
            '', '| 本层实际完整预取个数 | 窗口数 | 比例 |','| ---: | ---: | ---: |']
    for k,n in h['actual_whole']['hist'].items():
        lines.append(f'| {k} | {n:,} | {100*n/len(rows):.3f}% |')
    lines+=['','[逐个窗口数值](windows.csv) · [全部物理层、各请求及分布](summary.json)']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
