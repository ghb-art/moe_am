"""Reconcile sixth-ranked expert transitions and measured preceding-layer H2D waits."""
import csv
from collections import Counter, defaultdict

from .common import atomic_json, read_json
from .gap80_rankcap_probe import paired_rank6


def _pct(n, total):
    return f'{n:,}/{total:,}（{100*n/total:.2f}%）' if total else '未测'


def _ms(lo, hi, n):
    return f'[{lo/n/1e6:.3f}, {hi/n/1e6:.3f}]' if n else '未测'


def summarize_backlog(work, out):
    data = read_json(work/'diagnostics.json')
    by_id = defaultdict(dict)
    totals = {key:Counter() for key in ('top6','top5')}
    host = {key:Counter() for key in totals}
    ready = {key:Counter() for key in totals}
    for row in data:
        v, rid, d = row['variant'],row['id'],row['backlog']
        if v not in totals or v in by_id[rid] or (rid,d['rank_cap']) != (d['request_id'],int(v[-1])):
            raise ValueError('Duplicate or mismatched diagnostic observation')
        by_id[rid][v] = row
        c = d['counts']
        if (c['target_events'] != len(d['events']) or
                c['target_events'] != sum(c.get('previous_outstanding_at_ready_'+q,0) for q in ('yes','no','unknown')) or
                c['first_prefetch_issued'] != sum(c.get('fifo_wait_'+q,0) for q in ('definite','possible_only','no','unknown'))):
            raise ValueError('Timing counters do not partition target events and first copies')
        totals[v].update(c)
        host[v].update(d['host_reasons'])
        for layer,counts in row['gate_pre_by_layer'].items():
            if int(layer) in range(2,27):
                ready[v].update({k:counts[k] for k in ('checks','ready','all6_ready','unknown')})
    cross = Counter()
    by_category = set()
    for r in by_id.values():
        if set(r)!=set(totals) or r['top6']['category']!=r['top5']['category']:
            raise ValueError('Unpaired readiness/backlog diagnostic')
        by_category.add(r['top6']['category'])
        cross.update(paired_rank6(r['top6']['backlog'],r['top5']['backlog']))
    if len(by_id)!=8 or len(by_category)!=8:
        raise ValueError('Expected one separate diagnostic request for each of the eight categories')

    with (work/'rank6_by_request.csv').open(newline='') as stream:
        actual = list(csv.DictReader(stream))
    if len(actual)!=80 or len({r['id'] for r in actual})!=80:
        raise ValueError('Missing paired formal rank-six records')
    keys=('events','selected','top6_prefetched','top6_demand','top5_demand','top6_prefetched_selected',
          'prefetch_to_demand','new_demand','avoided_demand')
    formal = {k:sum(int(r[k]) for r in actual) for k in keys}
    if formal['top5_demand']-formal['top6_demand'] != formal['new_demand']-formal['avoided_demand']:
        raise ValueError('Demand changes do not reconcile for the sixth-ranked expert')
    atomic_json(out/'backlog.json',dict(unit='decode token × target layers 2–26',diagnostic_requests=len(by_id),
        diagnostic=totals,diagnostic_host_calls=host,diagnostic_gate_ready=ready,
        paired_diagnostic_sixth=dict(cross),paired_formal_sixth=formal))

    lines = ['', '### 同一事件上的第六名去了哪里', '',
             f"80 题正式运行中，第六名实际被真实 Gate 选中 {formal['selected']:,}/{formal['events']:,} 次。"
             f"Top-6 对第六名真正发起了 {formal['top6_prefetched']:,} 笔预取，其中 {formal['top6_prefetched_selected']:,} 笔被该 Gate 选中。"
             f"同一个请求、Token、目标层和专家在 Top-6 下通过预取省掉了按需复制，在 Top-5 下改为按需复制的有 {formal['prefetch_to_demand']:,} 次。",
             '', f"第六名的按需复制合计从 {formal['top6_demand']:,} 次变为 {formal['top5_demand']:,} 次。"
             f"逐事件对齐后，仅 Top-5 按需的有 {formal['new_demand']:,} 次，仅 Top-6 按需的有 {formal['avoided_demand']:,} 次。"
             '整个请求的按需变化还包括其他排名与未预测专家。', '',
             '### 前一层需求是否堵住下一层预取', '',
             '以下是八类各一题的独立诊断。前一层指同一 Token 的紧邻物理层，每个目标层只观察其首笔实际发起的预取。',
             '', '| 观测 | Top-6 | Top-5 |','| --- | ---: | ---: |']
    def show(label, value):
        cols = [value(totals[v],ready[v]) for v in ('top6','top5')]
        lines.append('| ' + ' | '.join((label,*cols)) + ' |')
    show('预测 ID 到达时上一层至少一笔按需复制尚未完成',lambda c,_: _pct(c['previous_outstanding_at_ready_yes'],c['target_events']))
    show('上述时点仍无法判定是否有上一层积压（层事件数）',lambda c,_:f"{c['previous_outstanding_at_ready_unknown']:,}")
    show('在上一层按需提交窗口内，实际被按需优先规则拒绝的层事件',
         lambda c,_: _pct(c['previous_demand_priority_refused_targets'],c['host_probe_observed_targets']))
    show('首笔预取提交返回后，队首确有上一层按需复制仍占用同一 H2D 流',
         lambda c,_: _pct(c['fifo_wait_definite'],c['first_prefetch_issued']))
    show('上述占用可能有重叠但时钟不能定序／时间戳缺失（层事件数）',
         lambda c,_:f"{c['fifo_wait_possible_only']:,} / {c['fifo_wait_unknown']:,}")
    show('首笔预取提交返回至 GPU 开始的平均排队时间范围（ms）',
         lambda c,_: _ms(c['first_postsubmit_queue_lo_ns_sum'],c['first_postsubmit_queue_hi_ns_sum'],c['first_postsubmit_clock_known']))
    show('其中与上一层按需复制的流计时间隔重合的平均时间范围（ms）',
         lambda c,_: _ms(c['fifo_wait_lo_ns_sum'],c['fifo_wait_hi_ns_sum'],c['first_prefetch_issued']-c['fifo_wait_unknown']))
    show('Gate 前已完成且仍驻留的真实需求专家',lambda _,r:_pct(r['ready'],6*r['checks']))
    show('Gate 前六个真实专家全部就绪',lambda _,r:_pct(r['all6_ready'],r['checks']))
    lines += ['', '预测 ID 到达时的积压描述当时队列状态。提交后占用则进一步要求上一层的物理按需复制先进入同一流，'
              '且在本层首笔预取提交返回后仍有流计时间隔重合。时间范围反映 CPU/GPU 对时误差，分别在可判定的首笔复制上取均值；'
              '其中可包含 CUDA 提交与执行间隙。跨层区间有重叠，不能累加为可节省的请求时间。', '',
              '| 实际发起预取的预测排名 | Top-6 复制次数 | Top-5 复制次数 |','| ---: | ---: | ---: |']
    for rank in range(1,7):
        show(str(rank),lambda c,_,rank=rank:f"{c[f'prefetch_rank{rank}_copies']:,}")
    lines+=['',f"八题逐事件对齐后，第六名从预取改成新按需的有 {cross['top6_prefetch_to_new_top5_demand']:,} 次。"
            f"能够继续追到下一层首笔预取，并确认这笔第六名按需复制占用其等待窗口的有 {cross['newly_demanded_sixth_in_next_first_fifo_definite']:,} 次。"
            '最后一个物理层没有本 Token 的下一层；没有首笔预取或时钟区间不明确时，无法确认上述传递。', '',
            '[八题诊断计数与时钟边界](backlog.json) · [80 题第六名逐题对账](../benchmark/rank6_by_request.csv)']
    return lines
