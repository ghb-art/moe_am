"""Attribute instrumented repeat70 delays to observed intervals, retaining unknown causes."""
from __future__ import annotations

from collections import Counter
import gzip
import json
from pathlib import Path

from .common import atomic_json, read_json, sha_file
from .gap80_analysis import _classify, _origin, _timelines, _write_rows, summarize_request as gap_audit
from .gap80_crosscheck import free_segments, union_length

FOCUS = (31, 3)
LONG_NS = 100_000_000
TARGET_ID = 'wildchat:sample-0004'
OLD = Path('/opt/moe/data/results/deepseek_wildchat_h2d_gap80_v1')


def overlap(intervals, start, end):
    return union_length((max(start, a), min(end, b)) for a, b in intervals)


def describe_event(row, copies, timelines, median, p90):
    key = row['step'], row['layer']
    outcome, _ = _classify(row, copies, timelines, median, p90)
    missing = row['missing_ids']
    ready, cutoff = row['ready_ns'], row['cutoff_ns']
    host_ns = cutoff-ready if ready is not None and cutoff is not None else None
    first = copies.get((*key,missing[0])) if missing else None
    second = copies.get((*key,missing[1])) if missing and len(missing) >= 2 else None
    result = dict(step=key[0], layer=key[1], gate_minus_id_ns=host_ns, original_second_outcome=outcome,
                  first_expert=missing[0] if missing else None, second_expert=missing[1] if missing and len(missing)>=2 else None,
                  first_issued=first is not None, second_issued=second is not None,
                  first_gpu_duration_ns=round(first['gpu_ms']*1e6) if first is not None else None,
                  gate_minus_first_finish_lo_ns=None, gate_minus_first_finish_hi_ns=None,
                  submitted_prefix=0, next_unissued_rank=None, next_selected=None, screened_gap_ns=None,
                  same_gap_mechanism=False, same_100ms_stall=False)
    if missing:
        for e in missing:
            if (*key,e) not in copies:
                break
            result['submitted_prefix']+=1
    if result['submitted_prefix'] and timelines and cutoff is not None:
        result.update(gate_minus_first_finish_lo_ns=cutoff-first['end_hi_ns'],
                      gate_minus_first_finish_hi_ns=cutoff-first['end_lo_ns'])
    if (not missing or not result['submitted_prefix'] or result['submitted_prefix']==len(missing)
            or not timelines or not median or host_ns is None or host_ns <= 0
            or row['ingest_ns'] is None or row['inspect_end_ns'] is None):
        return result, None
    k = result['submitted_prefix']
    if any((*key,e) in copies for e in missing[k+1:]):
        result['noncontiguous_issue_order']=True
        return result, None
    lower = max(ready, row['ingest_ns'], row['inspect_end_ns'], *(copies[(*key,e)]['end_hi_ns'] for e in missing[:k]))
    best = max(free_segments(timelines[2], lower, cutoff), key=lambda pair: pair[1]-pair[0], default=None)
    span = 0 if best is None else best[1]-best[0]
    expert = missing[k]
    disposition = (row.get('actions') or {}).get(str(expert),(row.get('actions') or {}).get(expert))
    result.update(next_unissued_rank=k+1, next_expert=expert, next_selected=expert in row['native_ids'],
                  screened_gap_ns=span, next_disposition=disposition)
    # Match the original phenomenon: a physical first copy completed, its next
    # known-missing candidate never started and expired, and one entire extra
    # copy could fit before Gate. A long ID-to-Gate interval alone is insufficient.
    same = (k == 1 and outcome == 'screened_opening' and disposition=='deadline_before_start')
    result.update(same_gap_mechanism=same,same_100ms_stall=same and span>=LONG_NS)
    return result, best


def _sum_up(payload, measured):
    copies = {_origin(c):c for c in payload['copies'] if c['kind']=='prefetch' and c['phase']=='decode'}
    audit = gap_audit(payload)
    median, p90 = audit['copy_median_ns'], audit['copy_p90_ns']
    timelines = _timelines(payload) if audit['clock_valid'] else None
    by_submit = {c['submit_ns']:c for c in payload['copies']} if measured and timelines else {}
    if by_submit and len(by_submit)!=len(payload['copies']):
        raise ValueError('Physical submit timestamps are not unique')
    counts = Counter(events=len(payload['forecasts']))
    events=[]
    for row in payload['forecasts']:
        event, best = describe_event(row, copies, timelines, median, p90)
        at_focus = (row['step'],row['layer']) == FOCUS
        host = event['gate_minus_id_ns']
        long_host = host is not None and host>=LONG_NS
        qualifying = event['screened_gap_ns'] is not None and median is not None and event['screened_gap_ns']>=median
        counts['long_host_windows'] += int(long_host)
        counts['same_gap_mechanism'] += int(event['same_gap_mechanism'])
        counts['same_100ms_stall'] += int(event['same_100ms_stall'])
        counts['later_rank_qualifying_gap'] += int(qualifying and event['next_unissued_rank'] > 2)
        if not (at_focus or long_host or qualifying):
            continue
        event.update(target=at_focus, long_host=long_host)
        # Attribute the physically screened gap only when it exists and is
        # long enough. A separate host window can diagnose a different stall.
        active = (best if qualifying else (row['ready_ns'],row['cutoff_ns']))
        event['evidence_window'] = 'screened_copy_gap' if qualifying else 'id_to_gate'
        if active and None not in active and active[1]>=active[0]:
            event['window_start_ns'],event['window_end_ns']=active
            if measured:
                event['evidence']=runtime_evidence(payload['stall'], active, by_submit)
        events.append(event)
    return dict(request_id=payload['request_id'],decode_steps=payload['decode_steps'],
                clock_valid=audit['clock_valid'],clock_reason=audit['clock_failure_reason'],
                median_copy_ns=median,p90_copy_ns=p90,counts=dict(counts),events=events)


def summarize_request(payload):
    result = _sum_up(payload, measured=True)
    if len([r for r in result['events'] if r['target']]) != 1:
        raise ValueError('Target step/layer missing from replay')
    return result


def runtime_evidence(stall, active, by_submit):
    """Distinct evidence classes may overlap. Never sum nested scopes to attribute wall time."""
    left, right = active
    gc = []
    for start, end, generation, tid, collected, uncollectable in stall['gc']:
        if end < start:
            raise ValueError('Inverted GC callback interval')
        if end > left and start < right:
            gc.append(dict(start_ns=start,end_ns=end,generation=generation,thread=tid,collected=collected,
                           uncollectable=uncollectable,overlap_ns=min(end,right)-max(start,left)))
    spans={}
    details=Counter()
    longest=None
    after_done=[]
    unknown_wait_ref=0
    for start,end,thread_cpu,kind,step,layer,expert,detail,token_submit in stall['events']:
        if end < start:
            raise ValueError('Inverted scheduler interval')
        if end <= left or start >= right:
            continue
        a,b=max(left,start),min(right,end)
        spans.setdefault(kind,[]).append((a,b))
        details[(kind,detail)] += 1
        confirmed_done=None
        if kind=='copy_completion_wait':
            physical = by_submit.get(token_submit)
            if physical is None or physical['end_hi_ns'] is None:
                unknown_wait_ref+=1
            else:
                confirmed_done=physical['end_hi_ns']
                if max(a,confirmed_done)<b:
                    after_done.append((max(a,confirmed_done),b))
        if longest is None or longest['overlap_ns'] < b-a:
            longest=dict(kind=kind,detail=detail,start_ns=start,end_ns=end,
                         thread_cpu_ns=thread_cpu,step=step,layer=layer,expert=expert,
                         overlap_ns=b-a,token_submit_ns=token_submit, physical_complete_hi_ns=confirmed_done)
    scope = {kind:union_length(ab) for kind,ab in spans.items()}
    all_sched=[p for ab in spans.values() for p in ab]
    gc_spans=[(r['start_ns'],r['end_ns']) for r in gc]
    observed=all_sched+[(max(left,a),min(right,b)) for a,b in gc_spans]
    return dict(gc_complete=stall['gc_complete'],scheduler_complete=stall['scheduler_complete'],
                gc=gc,gc_overlap_ns=overlap(gc_spans,left,right),
                sched_ns=scope, scheduler_union_ns=union_length(all_sched),
                gc_or_scheduler_union_ns=union_length(observed),
                unobserved_ns=right-left-union_length(observed),longest_scheduler=longest,
                wait_after_confirmed_gpu_completion_ns=union_length(after_done),wait_unknown_copy=unknown_wait_ref,
                dispositions=[dict(kind=k,detail=d,count=n) for (k,d),n in sorted(details.items())])


def ms(ns):
    return '未测' if ns is None else f'{ns/1e6:.3f}'


def _old_short_reference():
    root = OLD
    proof = read_json(root/'complete.json')
    stage = root/'diagnostic/complete.json'
    if (not proof['passed'] or proof['completed']!=80 or proof['diagnostic_sha256']!=sha_file(stage)
            or proof['report_sha256']!=sha_file(root/'report/summary.md')):
        raise ValueError('Original 80-subject result identity differs')
    primary = read_json(stage)
    stream = Path(primary['stream_path'])
    counts=Counter()
    long_by_prefetch=Counter()
    original=None
    longest=None
    for name, digest in sorted(primary['ledger'].items()):
        receipt=stream/name
        if sha_file(receipt)!=digest:
            raise ValueError('Original block changed')
        hashes=read_json(receipt)['files']
        for rel in sorted(k for k in hashes if k.endswith('/timeline.json.gz')):
            path=receipt.parent/rel
            if sha_file(path)!=hashes[rel]:
                raise ValueError('Old timeline changed')
            with gzip.open(path,'rt') as fh:
                payload=json.load(fh)
            counts['requests']+=1
            counts['events']+=len(payload['forecasts'])
            pref=Counter((r['origin_step'],r['origin_layer']) for r in payload['copies']
                         if r['kind']=='prefetch' and r['phase']=='decode')
            for f in payload['forecasts']:
                if None in (f['ready_ns'],f['cutoff_ns']):
                    continue
                span=f['cutoff_ns']-f['ready_ns']
                if longest is None or span>longest['ns']:
                    longest=dict(ns=span,request_id=payload['request_id'],step=f['step'],layer=f['layer'])
                if span>=LONG_NS:
                    counts['long_host_windows']+=1
                    long_by_prefetch[pref[(f['step'],f['layer'])]]+=1
                    if payload['request_id']!=TARGET_ID:
                        counts['long_host_other_requests']+=1
            if payload['request_id']==TARGET_ID:
                summary=_sum_up(payload,measured=False)
                original=next(x for x in summary['events'] if x['target'])
    if counts['requests']!=80 or not original or not original['same_100ms_stall']:
        raise ValueError('Could not match historical 151-ms event')
    return dict(receipt_sha256=sha_file(root/'complete.json'), counts=dict(counts),longest_host=longest,
                long_host_by_issues=dict(long_by_prefetch),original=original)


def report(root):
    root=Path(root)
    stage=root/'diagnostic'
    receipt=read_json(stage/'complete.json')
    if receipt['completed']!=3 or not receipt['passed']:
        raise ValueError('Expected three sealed repetitions')
    iterations=[]
    for i in range(1,4):
        files={}
        for file in ('summary.json','timeline.json.gz'):
            name=f'repeat-{i}/{file}'
            path=stage/name
            if sha_file(path)!=receipt['files'][name]:
                raise ValueError('Retained repeat file changed: '+name)
            files[file]=path
        summary=read_json(files['summary.json'])
        with gzip.open(files['timeline.json.gz'],'rt') as fh:
            payload=json.load(fh)
        if summary['repeat']!=i or summary['request_id']!=TARGET_ID or payload['request_id']!=TARGET_ID:
            raise ValueError('Unexpected target request')
        calc=summarize_request(payload)
        if summary['analysis']!=calc:
            raise ValueError('Post-release readback differs from worker analysis')
        counters={str(k):v for k,v in Counter(row[2] for row in payload['stall']['gc']).items()}
        max_gc=max((r[1]-r[0] for r in payload['stall']['gc']),default=0)
        iterations.append(dict(repeat=i,result=calc,gc_generations=counters,max_gc_ns=max_gc,
                               probe_control={k:v for k,v in payload['stall'].items() if k not in ('events','gc')}))
    original=_old_short_reference()
    out=root/'report'
    out.mkdir(exist_ok=True)
    totals=Counter()
    rows=[]; focus=[]
    for repeat in iterations:
        calc=repeat['result']
        totals.update(calc['counts'])
        for ev in calc['events']:
            evidence=ev.get('evidence') or {}
            longest=evidence.get('longest_scheduler') or {}
            rows.append(dict(repeat=repeat['repeat'],step=ev['step'],layer=ev['layer'],
                             at_original_coordinate=ev['target'],long_host=ev['long_host'],
                             gate_minus_id_ms=ms(ev['gate_minus_id_ns']),physical_prefetch_prefix=ev['submitted_prefix'],
                             gate_minus_first_finish_lo_ms=ms(ev['gate_minus_first_finish_lo_ns']),
                             gate_minus_first_finish_hi_ms=ms(ev['gate_minus_first_finish_hi_ns']),
                             next_rank=ev['next_unissued_rank'],next_expert=ev.get('next_expert'),
                             next_selected=ev['next_selected'],screened_gap_ms=ms(ev['screened_gap_ns']),
                             original_second_outcome=ev['original_second_outcome'],evidence_window=ev['evidence_window'],
                             gc_overlap_ms=ms(evidence.get('gc_overlap_ns')), scheduler_union_ms=ms(evidence.get('scheduler_union_ns')),
                             unknown_ms=ms(evidence.get('unobserved_ns')),wait_after_gpu_done_ms=ms(evidence.get('wait_after_confirmed_gpu_completion_ns')),longest_scheduler_kind=longest.get('kind'),
                             longest_scheduler_detail=longest.get('detail'),longest_scheduler_overlap_ms=ms(longest.get('overlap_ns')),
                             same_100ms_stall=ev['same_100ms_stall']))
            if ev['target']:
                focus.append(ev)
    atomic_json(out/'summary.json',dict(stage_sha256=sha_file(stage/'complete.json'),original=original,
                                        repeats=iterations,counts=dict(totals)))
    _write_rows(out/'events.csv',rows)
    original_gap_ms=ms(original['original']['screened_gap_ns'])
    same_target=sum(f['same_100ms_stall'] for f in focus)
    elsewhere=totals['same_100ms_stall']-same_target
    valid=sum(r['result']['clock_valid'] and bool(r['result']['median_copy_ns']) for r in iterations)
    lines=['# WildChat 第 70 题预取停顿复测','',
           f'同一请求复测 3 次。原位置为 decode 步 31、物理第 3 层。原始记录的连续空档为 {original_gap_ms} ms。'
           f'本轮 {valid}/3 轮时钟及搬运参照可用；在该坐标观测到同类百毫秒空档 {same_target} 次，在其他坐标观测到 {elsewhere} 次。','',
           '| 轮次 | ID→Gate ms | 第一个缺失专家 | 连续实际发起笔数 | Gate 减首笔确定完成 ms | 下一笔未发的连续空档 ms |',
           '|---|---:|---:|---:|---:|---:|']
    for repeat,f in zip(iterations,focus):
        lines.append(f"| {repeat['repeat']} | {ms(f['gate_minus_id_ns'])} | {f['first_expert']} | {f['submitted_prefix']} | "
                     f"{ms(f['gate_minus_first_finish_lo_ns'])} | {ms(f['screened_gap_ns'])} |")
    lines+=['',f"三轮合计 {totals['events']:,} 个目标层预测。仅按预测交付至 Gate 的时间，≥100 ms 有 {totals['long_host_windows']} 次。"
            f"同时要求第一笔完成、第二位缺失候选到期未发，扣除全流已提交工作及需求优先区间后，足容本轮复制 P50 的事件有 "
            f"{totals['same_gap_mechanism']} 次，其中持续至少 100 ms 的有 {totals['same_100ms_stall']} 次。",'',
            '| 复测轮次 | GC 回调对数 | 请求最长一次 GC 区间 ms | 原坐标观察窗口 | 该窗口 GC 重叠 ms | 调度区间主要状态 | 该状态重叠 ms |',
            '|---|---:|---:|---|---:|---|---:|']
    for repeat,f in zip(iterations,focus):
        ev=f.get('evidence') or {}
        longest=ev.get('longest_scheduler') or {}
        mode={'id_to_gate':'预测交付至 Gate','screened_copy_gap':'已筛选连续空档'}[f['evidence_window']]
        lines.append(f"| {repeat['repeat']} | {sum(repeat['gc_generations'].values())} | {ms(repeat['max_gc_ns'])} | "
                     f"{mode} | {ms(ev.get('gc_overlap_ns'))} | {longest.get('kind','无')} | {ms(longest.get('overlap_ns'))} |")
    gc_complete=sum(r['probe_control']['gc_complete'] for r in iterations)
    sched_complete=sum(r['probe_control']['scheduler_complete'] for r in iterations)
    long_events=[(repeat['repeat'],e) for repeat in iterations for e in repeat['result']['events']
                 if e['long_host'] or e['same_100ms_stall']]
    gc_long=sum((e.get('evidence') or {}).get('gc_overlap_ns',0)>0 for _,e in long_events)
    cache_rejections=Counter()
    for _,e in long_events:
        for d in (e.get('evidence') or {}).get('dispositions',[]):
            if d['kind']=='cache_admission' and d['detail']!='issued':
                cache_rejections[d['detail']]+=d['count']
    lines+=['',f'完整记录 GC 回调 {gc_complete}/3 轮，完整记录调度线程事件 {sched_complete}/3 轮。'
            f'共 {len(long_events)} 个百毫秒预测窗口或同类空档，其中 {gc_long} 个与 GC 回调有时间交集。'
            f'这些窗口中记录到的缓存准入拒绝为 {dict(cache_rejections) if cache_rejections else "0 次"}。']
    if long_events:
        lines+=['','| 轮次／步／层 | ID→Gate ms | 与原事件同类的百毫秒空档 | 观察窗口 | GC 重叠 ms | 最长调度调用及原因 | 重叠 ms | GPU 确定完成后仍在完成等待中 ms |',
                '|---|---:|---|---|---:|---|---:|---:|']
        for i,e in long_events:
            ev=e.get('evidence') or {}
            longest=ev.get('longest_scheduler') or {}
            lines.append(f"| {i}／{e['step']}／{e['layer']} | {ms(e['gate_minus_id_ns'])} | "
                         f"{'是' if e['same_100ms_stall'] else '否'} | "
                         f"{'已筛选连续空档' if e['evidence_window']=='screened_copy_gap' else 'ID→Gate'} | "
                         f"{ms(ev.get('gc_overlap_ns'))} | {longest.get('kind','无')} {longest.get('detail','')} | "
                         f"{ms(longest.get('overlap_ns'))} | {ms(ev.get('wait_after_confirmed_gpu_completion_ns'))} |")
    if totals['same_100ms_stall']:
        for repeat,e in long_events:
            if not e['same_100ms_stall']:
                continue
            ev=e['evidence']
            lines+=['',f"第 {repeat} 轮步 {e['step']} 第 {e['layer']} 层：确定空档 {ms(e['screened_gap_ns'])} ms，"
                    f"GC 回调在内 {ms(ev['gc_overlap_ns'])} ms，复制线程在所等物理专家已确认搬完之后仍处在等待函数内 "
                    f"{ms(ev['wait_after_confirmed_gpu_completion_ns'])} ms；未被 GC 或调度调用覆盖 "
                    f"{ms(ev['unobserved_ns'])} ms。"]
    else:
        lines+=['','三轮均未观测到原来的百毫秒搬运空档。其他位置长窗口及 GC 的同时出现可用于描述本轮停顿，'
                '原位置缺少同型事件上的线程和 GC 证据，原因尚未确认。']
    lines += ['', '原 80 题复核', '',
              f"原数据共 {original['counts']['events']:,} 个目标层事件，其中 {original['counts']['long_host_windows']} 次预测交付至 Gate ≥100 ms，"
              f"另 79 个请求贡献 {original['counts'].get('long_host_other_requests',0)} 次。最长预测窗口为 "
              f"{ms(original['longest_host']['ns'])} ms。原探针没有记录 GC 回调区间或调度线程状态。"
              '原始异常的线程停顿原因无法追溯确认。','',
              '调度区间与 GC 可能重合。调度线程处于 CUDA 完成等待或条件变量等待，只能说明调用尚未返回；'
              'GPU 何时完成由独立复制事件界定。缓存拒绝依据实际准入调用返回的原因，次数是尝试次数，不能乘以窗口总时长。'
              '既未落入已观测回调也未落入已捕获调用的时间保留为未知。诊断探针会改变时序。','',
              '[逐事件观测](events.csv) · [各轮明细、时钟与原始基准](summary.json)','']
    (out/'summary.md').write_text('\n'.join(lines),encoding='utf8')
    return out/'summary.md'
