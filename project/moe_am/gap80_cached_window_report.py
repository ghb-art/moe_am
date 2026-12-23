"""Reconcile routed experts, actual copies and deadlines on the resident-layer WildChat run."""
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import gzip
import json
import statistics

from .common import atomic_json
from .gap80_attention_window_report import analyze as attention_windows
from .gap80_rankcap_probe import fifo_overlap, outstanding

TARGETS = range(2, 27)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _key(row):
    return row['step'], row['layer']


def _actions(forecast):
    return {int(e): reason for e, reason in forecast['actions'].items()}


def classify(demand, physical, copies, resident=False, warm_drained=False):
    """Read native states if measured, otherwise report conservative physical-copy bounds.

    An earlier, deduplicated completed copy supplies a ready bound only when
    its expert was actually acquired without a new demand or newer prefetch.
    If no such backing was observed this request, only a verified fully drained
    warm start can establish inherited readiness without a new transfer.
    """
    ids = set(demand['ids'])
    _check(len(ids) == 6 and len(demand['ids']) == 6, 'Invalid native Top-6')
    new = {c['expert'] for c in physical}
    _check(len(new) == len(physical) and new <= ids, 'Demand not uniquely associated with native expert')
    observed = demand.get('states_at_native_demand')
    if observed is not None:
        states = {int(k): v for k, v in observed.items()}
        _check(set(states) == ids and set(states.values()) <= {'ready', 'inflight', 'missing', 'unknown'},
               'Invalid native readiness snapshot')
        return Counter(states.values()), 'native_snapshot'
    if resident:
        _check(not physical, 'Resident layer has a physical demand copy')
        return Counter(ready=6), 'permanently_resident'
    states = Counter()
    for e in ids:
        if e in new:
            states['missing'] += 1
            continue
        target = copies.get(e)
        if target is None:
            states['ready' if warm_drained else 'unknown'] += 1
        elif target['end_lo_ns'] is None or target['end_hi_ns'] is None:
            states['unknown'] += 1
        elif target['end_hi_ns'] < demand['ready_ns']:
            states['ready'] += 1
        elif target['end_lo_ns'] > demand['ready_ns']:
            states['inflight' if target['submitted_ns'] <= demand['ready_ns'] else 'unknown'] += 1
        else:
            states['unknown'] += 1
    return states, 'physical_copy_bounds'


def _sample_fields(rows):
    return {k: rows[k] for k in ('window_ms', 'ideal', 'actual_whole', 'target_prefetch_total', 'in_flight_at_end',
                                 'prev_demand_ms', 'id_remaining_lo_ms', 'id_remaining_hi_ms')}


def analyze(trace):
    _check(trace['rank_cap'] == 5, 'Expected Top-5 prefetch')
    _check(trace.get('origin')=='same-order Top-5, layer 1 resident, warm layered LRU',
           'Cache lifecycle does not establish drained warm inputs')
    # WarmPersistentExpertSlots._checked_snapshot rejects every pending H2D,
    # lease or fence. _restore_metadata reuses that same physical allocation.
    # All request-time physical copies, including prefill, are accounted above
    # in gap80_probe.resolve. A native expert actually acquired without any
    # transfer this request must therefore have come from drained warm storage.
    steps = trace['decode_steps']
    opts = {_key(w): w for w in trace['attention_windows']}
    forecasts = {_key(f): f for f in trace['forecasts']}
    demands = {_key(d): d for d in trace['demands']}
    _check(len(demands) == steps*26 and len(opts) == len(forecasts) == steps*25, 'Incomplete native layer trace')
    windows = {(w['step'], w['target_layer']): w for w in attention_windows(trace)}
    demand_copies = defaultdict(list)
    prefetches = defaultdict(list)
    latest = {}
    for c in trace['copies']:
        if c['phase'] != 'decode':
            latest[c['layer'], c['expert']] = c
            continue
        if c['kind'] == 'demand':
            demand_copies[_key(c)].append(c)
        elif c['kind'] == 'prefetch':
            prefetches[c['origin_step'], c['origin_layer']].append(c)
        else:
            raise ValueError('Unknown decode copy kind')
    all_pref = sorted((c for events in prefetches.values() for c in events), key=lambda c: c['submit_ns'])
    calls = [c['submit_ns'] for c in all_pref]
    ends = []
    for c in all_pref:
        ends.append(max(ends[-1] if ends else 0, c['end_hi_ns'] if c['end_hi_ns'] is not None else float('inf')))
    rows, first, examples = [], Counter(), []
    chain = []
    sample_copy_ms = min(c['gpu_ms'] for c in trace['copies'] if c['phase']=='decode' and c['gpu_ms']>0)
    for step in range(steps):
        first_layer = None
        example_pair = []
        for layer in range(1, 27):
            k = step, layer
            d = demands[k]
            phys, pref = demand_copies[k], prefetches[k]
            demand_ids = {c['expert'] for c in phys}
            if phys and first_layer is None:
                first_layer = layer
            for c in sorted(pref + phys, key=lambda x: x['copy_id']):
                latest[layer, c['expert']] = c
            states, evidence = classify(d, phys, {e: latest.get((layer, e)) for e in d['ids']},
                                        resident=layer == 1,warm_drained=True)
            row = dict(request_id=trace['request_id'], category=trace['category'], step=step, target_layer=layer,
                       demand_copies=len(phys), prefetch_copies=len(pref), ready=states['ready'], inflight=states['inflight'],
                       missing=states['missing'], unknown=states['unknown'], evidence=evidence,
                       inherited_warm_ready=sum(layer != 1 and (layer,e) not in latest for e in d['ids']),
                       all6_ready=int(states['ready'] == 6), all6_possible=int(states['ready'] + states['unknown'] == 6))
            if layer == 1:
                _check(not (phys or pref) and states['ready'] == 6, 'First resident layer lost physical residency')
                rows.append(row)
                continue
            f, w = forecasts[k], opts[k]
            true = set(d['ids'])
            ranked = f['ranked_ids']
            _check(true == set(f['native_ids']) and len(set(ranked)) == len(ranked) == 6, 'Expert ID mismatch')
            actions = _actions(f)
            chosen = set(ranked[:5])
            prev = demand_copies[step, layer-1]
            lo, hi = outstanding(prev, f['ready_ns'])
            previous_pref = [c for c in all_pref[bisect_right(ends,f['ready_ns']):bisect_right(calls,f['ready_ns'])]
                             if (c['origin_step'],c['origin_layer']) < k]
            plo, phi = outstanding(previous_pref, f['ready_ns'])
            first_pref = min(pref, key=lambda c: c['copy_id']) if pref else None
            fifo_lo, fifo_hi = fifo_overlap(first_pref, prev)
            expired_correct = [e for e in chosen & demand_ids if actions.get(e) == 'deadline_before_start']
            ready_late = f['ready_ns'] >= f['cutoff_ns']
            observed_missing = f.get('missing_ids')
            eligible_missing = None if observed_missing is None else len(chosen & set(observed_missing))
            raw_service = sum(c['gpu_ms'] for c in phys)
            row.update(_sample_fields(windows[k]))
            row.update(predicted_top6_hits=len(set(ranked) & true), eligible_top5_hits=len(chosen & true),
                       demand_correct_top5=len(chosen & demand_ids), demand_rank6=int(ranked[5] in demand_ids),
                       demand_missed_top6=len(demand_ids - set(ranked)),
                       demand_correct_deadline=len(expired_correct),
                       correct_top5_demand_late_ids=len(chosen & demand_ids) if ready_late else 0,
                       correct_top5_demand_timely_ids=len(chosen & demand_ids) if not ready_late else 0,
                       correct_top5_demand_missing_at_inspect=sum(
                           f['states_at_owner_ingest'].get(str(e),f['states_at_owner_ingest'].get(e))=='missing'
                           for e in chosen & demand_ids),
                       target_ids_after_cutoff=int(ready_late), earlier_pref_pending_min=plo, earlier_pref_pending_max=phi,
                       id_ready_ns=f['ready_ns'], cutoff_ns=f['cutoff_ns'], native_ids_ns=d['ready_ns'],
                       id_to_cutoff_ms=(f['cutoff_ns']-f['ready_ns'])/1e6,
                       id_to_native_ids_ms=(d['ready_ns']-f['ready_ns'])/1e6,
                       median_copy_ms=windows[k]['copy_p50_ms'], min_measured_copy_ms=sample_copy_ms,
                       eligible_missing_at_ingest=eligible_missing,
                       # Last copy need only be submitted by cutoff. Only the
                       # previous N-1 copies need to finish to free the one credit.
                       estimated_service_before_last_issue_ms=None if eligible_missing is None else
                           windows[k]['copy_p50_ms']*max(0,eligible_missing-1),
                       demand_service_floor_est_ms=sample_copy_ms*len(phys), demand_service_measured_ms=raw_service,
                       correct_missing_no_start_service_est_ms=windows[k]['copy_p50_ms']*len(expired_correct),
                       true_prefetch=len(true & {c['expert'] for c in pref}),
                       source_post_gpu_ns=w['source_post_gpu_ns'], target_pre_gpu_ns=w['target_pre_gpu_ns'],
                       prev_demand_count=len(prev), pending_prev_min=lo, pending_prev_max=hi,
                       first_pref_submit_ns=None if first_pref is None else first_pref['submitted_ns'],
                       first_pref_gpu_start_ns=None if first_pref is None else first_pref['gpu_start_ns'],
                       first_pref_gpu_end_ns=None if first_pref is None else first_pref['gpu_end_ns'],
                       fifo_prev_after_submit_min_ms=None if fifo_lo is None else fifo_lo/1e6,
                       fifo_prev_after_submit_max_ms=None if fifo_hi is None else fifo_hi/1e6)
            rows.append(row)
            if layer in (2, 3):
                example_pair.append(dict(row, ranked_ids=ranked, native_ids=d['ids'], demand_ids=sorted(demand_ids),
                                         prefetch_ids=[c['expert'] for c in pref], actions=f['actions']))
                if layer==3:
                    if step==0:
                        examples = example_pair
                    # First chronological occurrence of the two adjacent, directly measured events.
                    if not chain and example_pair[0]['demand_copies'] and (fifo_lo or 0)>0:
                        chain = example_pair
        first[first_layer if first_layer is not None else 'none'] += 1
    return rows, first, examples, chain


def summarize(rows):
    totals = Counter()
    for row in rows:
        for k in ('ready','inflight','missing','unknown','all6_ready','all6_possible','demand_copies','prefetch_copies',
                  'predicted_top6_hits','eligible_top5_hits','demand_correct_top5','demand_correct_deadline','inherited_warm_ready',
                  'demand_rank6','demand_missed_top6','actual_whole','in_flight_at_end','true_prefetch','correct_top5_demand_late_ids',
                  'correct_top5_demand_timely_ids','correct_top5_demand_missing_at_inspect','target_ids_after_cutoff'):
            totals[k] += row.get(k, 0)
    fields = ('window_ms','ideal','prev_demand_ms','fifo_prev_after_submit_min_ms','fifo_prev_after_submit_max_ms',
              'id_to_cutoff_ms','id_to_native_ids_ms','median_copy_ms','min_measured_copy_ms','demand_service_floor_est_ms',
              'demand_service_measured_ms','correct_missing_no_start_service_est_ms')
    p50 = {}
    for name in fields:
        values = [r[name] for r in rows if r.get(name) is not None]
        p50[name] = statistics.median(values) if values else None
    def count(pred):
        return sum(pred(r) for r in rows if r['target_layer'] >= 2)
    totals.update(events=len(rows),native_uses=len(rows)*6,
                  prev_definitely_pending_at_id=count(lambda r:r['pending_prev_min'] > 0),
                  prev_possibly_only_at_id=count(lambda r:r['pending_prev_min'] == 0 < r['pending_prev_max']),
                  prev_definitely_not_pending_at_id=count(lambda r:r['pending_prev_max'] == 0),
                  earlier_pref_definitely_pending_at_id=count(lambda r: r['earlier_pref_pending_min']>0),
                  earlier_pref_possibly_only_at_id=count(lambda r: r['earlier_pref_pending_min']==0<r['earlier_pref_pending_max']),
                  timely_correct_demand_with_some_prefetch=count(lambda r:r.get('correct_top5_demand_timely_ids',0)>0 and r.get('prefetch_copies',0)>0),
                  first_prefetch_submitted=count(lambda r:r['first_pref_submit_ns'] is not None),
                  prev_definite_fifo_window=count(lambda r:(r['fifo_prev_after_submit_min_ms'] or 0) > 0),
                  prev_possible_only_fifo_window=count(lambda r:r['fifo_prev_after_submit_min_ms'] == 0
                                                        and (r['fifo_prev_after_submit_max_ms'] or 0) > 0),
                  prev_unknown_fifo_window=count(lambda r:r['first_pref_submit_ns'] is not None
                                                  and r['fifo_prev_after_submit_min_ms'] is None))
    return dict(counts=dict(totals), median=p50, readiness_evidence=dict(Counter(r['evidence'] for r in rows)),
                demand_count_histogram=dict(sorted(Counter(r['demand_copies'] for r in rows).items())))


def report(root, budget=None):
    if budget is None:
        from .gap80_cached_window_control import budget
    out = root/'report'
    out.mkdir(exist_ok=True)
    paths = sorted((root/'diagnostic/requests').glob('*/trace.json.gz'))
    _check(len(paths)==8, 'Expected eight separate diagnostic traces')
    rows, example, chain, first, local_first = [], [], [], Counter(), {}
    request_stats = {}
    for p in paths:
        with gzip.open(p,'rt') as stream:
            trace = json.load(stream)
        batch, each_first, each_example, observed_chain = analyze(trace)
        _check(trace['request_id'] not in local_first, 'Repeated request')
        local_first[trace['request_id']] = {str(k):v for k,v in each_first.items()}
        request_stats[trace['request_id']] = dict(category=trace['category'],
            nonresident=summarize([r for r in batch if r['target_layer']>=2]))
        first.update(each_first)
        rows.extend(batch)
        if not example:
            example = each_example
        if not chain and observed_chain:
            chain = observed_chain
    _check(len({r['category'] for r in rows})==8, 'Incomplete category coverage')
    layers=defaultdict(list)
    for r in rows: layers[r['target_layer']].append(r)
    summary=dict(requests=len(paths), tokens=sum(first.values()), by_layer={str(l):summarize(b) for l,b in layers.items()},
                 first_demand_layer={str(k):v for k,v in first.items()}, first_demand_by_request=local_first,
                 nonresident=summarize([r for r in rows if r['target_layer']>=2]), example=example,
                 first_chain=chain, by_request=request_stats)
    budget(8<<20)
    with (out/'windows.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(out/'summary.json', summary)
    (out/'summary.md').write_text(render(summary)+'\n')


def render(s):
    h = s['nonresident']['counts']
    lines = ['# 第1层常驻、保留分层 LRU 时的跨层专家搬运',
             '', f"WildChat 八类各一题，共 {s['tokens']:,} 个真实 decode 步。CPU 提前一层预测 Top-6，前五名有预取资格。"
             f"第 2–26 层共有 {h['events']:,} 个预测窗口。第 1 层已在初始化加载全部专家，decode 实测 {s['by_layer']['1']['counts']['demand_copies']} 次按需复制。",
             '', '| 目标物理层 | 层事件 | 原生专家使用次数 | 需求时就绪 | 在途 | 缺失 | 未确定 | Top-6 全就绪 | 按需复制 | 预取复制 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label, record in [(k, s['by_layer'][k]) for k in ('1','2','3')] + [('2–26',s['nonresident'])]:
        t = record['counts']
        keys=('events','native_uses','ready','inflight','missing','unknown','all6_ready','demand_copies','prefetch_copies')
        lines.append('| '+label+' | '+' | '.join(f"{t[k]:,}" for k in keys)+' |')
    lines += ['', '需求时点取真实六个专家 ID 已可供调度、尚未开始获取本批专家。'
              '按实际获得的专家副本和物理 H2D 对时核对就绪。请求开始时暖槽已排空验证；若某个真实专家本请求从 prefill 到本次使用都未搬过，且此次也没有发起复制，则它复用了已就绪的暖槽。'
              '复制完成跨越对时误差界的计入未确定。'
              '全就绪按层事件计数，只在六个专家都确定已就绪时计入。',
              '', '## 哪一层先出现按需搬运', '',
              '每步第一次按需复制的物理层分布为 '+ '；'.join(f"第 {l} 层 {n:,} 步" if l!='none' else f"整步无按需 {n:,} 步"
                  for l,n in sorted(s['first_demand_layer'].items(),key=lambda kv:int(kv[0]) if kv[0]!='none' else 99))+'。',
              '', f"第 2–26 层共 {h['demand_copies']:,} 笔按需复制。其中 {h['demand_correct_top5']:,} 笔已经排在预测前五，"
              f"这部分有 {h['demand_correct_deadline']:,} 笔明确记录为截止前未发起。另有 {h['demand_rank6']:,} 笔排第六，"
              f"{h['demand_missed_top6']:,} 笔未进入预测前六。", '',
              '## 上一层按需是否占用了下一层的传输窗口', '',
              f"ID 可供调度时，上层已提交且尚未完成的按需复制在 {h['prev_definitely_pending_at_id']:,} 个窗口确定存在，"
              f"{h['prev_possibly_only_at_id']:,} 个由于时钟误差只能判为可能，{h['prev_definitely_not_pending_at_id']:,} 个确定不存在。",
              '', f"有 {h['first_prefetch_submitted']:,} 个窗口实际提交过该目标层预取。其中 {h['prev_definite_fifo_window']:,} 个，"
              f"在首笔预取提交返回之后、GPU 开始该预取之前，仍可确定与上一层更早入队的按需 H2D 区间重叠。"
              f"另有 {h['prev_possible_only_fifo_window']:,} 个仅可能重叠、{h['prev_unknown_fifo_window']:,} 个无法对时。"
              "此处只采用同一步上一物理层、且复制序号早于该预取的真实复制，CPU/GPU 时钟对齐使用上下界。重叠量不等于端到端损失。",
              '']
    layer2 = s['by_layer']['2']['counts']
    lines += [
        "## 第 2 层的首批缺口", "",
        f"这一层共 {layer2['demand_copies']:,} 笔按需复制。前五名已预测对但仍需按需的有 {layer2['demand_correct_top5']:,} 笔，"
        f"其中 {layer2['correct_top5_demand_missing_at_inspect']:,} 笔在调度器检查时确实缺失，"
        f"{layer2['demand_correct_deadline']:,} 笔动作标签为截止前未启动。"
        f"按 ID 交付时间区分，截止前交付的正确前五名仍有 {layer2['correct_top5_demand_timely_ids']:,} 笔按需，"
        f"截止时或之后交付的有 {layer2['correct_top5_demand_late_ids']:,} 笔。"
        f"另有 {layer2['demand_rank6']:,} 笔排第六，{layer2['demand_missed_top6']:,} 笔不在预测前六。", "",
        f"其中有 {layer2['timely_correct_demand_with_some_prefetch']:,} 个层事件同时出现预测及时、已经为该层发起预取、"
        "正确前五名里仍有专家需要按需加载。在单在途设置下，要提交第 N 个缺失专家，先前 N−1 笔必须已经释放在途配额。", "",
        f"预测 ID 就绪时，可确定更早目标的预取仍在途的窗口有 {layer2['earlier_pref_definitely_pending_at_id']:,} 个，"
        f"另外 {layer2['earlier_pref_possibly_only_at_id']:,} 个受时钟误差影响，只能判为可能。", ""]
    l2_median=s['by_layer']['2']['median']
    l3_median=s['by_layer']['3']['median']
    lines += ['| 层 | ID 交付至停止新增预取（ms） | ID 交付至原生 Gate 确定 ID（ms） | 单专家复制（ms） | 实际按需 H2D 总服务（ms） |',
                   '|---|---:|---:|---:|---:|']
    for layer, med in ((2,l2_median),(3,l3_median)):
        times=(med['id_to_cutoff_ms'],med['id_to_native_ids_ms'],med['median_copy_ms'],med['demand_service_measured_ms'])
        lines.append('| '+str(layer)+' | '+' | '.join(f'{v:.3f}' for v in times)+' |')
    lines += ['', '上表均为层事件中位数。ID、截止、原生 ID 使用同一 CPU 单调时钟；负数表示预测已晚。'
                  '单笔与按需服务使用 GPU 事件，服务计入每笔实际复制时长，只计物理复制。'
                  'CSV 中另给每笔按该题最短实测耗时换算的服务估计。直接观察到的最短耗时不能当作硬件下界。','']
    selection=s['first_chain'] or s['example']
    lines.append('## 第一条观察到第 2 层按需排在第 3 层已提交预取之前的记录'
               if s['first_chain'] else '## 固定首题首步示例（全样本中未找到确定的第 2→3 层排队实例）')
    lines.append('')
    for row in selection:
        lines.append(f"- {row['request_id']}，decode 第 {row['step']} 步，物理层 {row['target_layer']}。预测排序 {row['ranked_ids']}，真实选择 {row['native_ids']}。"
                     f"实际预取 {row['prefetch_ids']}，实际按需 {row['demand_ids']}。")
    if s['first_chain']:
        last = selection[1]
        lines += ['', f"其中第 3 层首笔预取已返回提交后，第 2 层按需 H2D 仍占用通道"
                  f" {last['fifo_prev_after_submit_min_ms']:.3f}–{last['fifo_prev_after_submit_max_ms']:.3f} ms。"
                  f"此事件的预测 ID 在该层截止前 {last['id_to_cutoff_ms']:.3f} ms 已交付。"]
    lines+=['','逐层、逐步的需求与窗口见 [windows.csv](windows.csv)，分层汇总和带原始时钟的示例见 [summary.json](summary.json)。']
    return '\n'.join(lines)
