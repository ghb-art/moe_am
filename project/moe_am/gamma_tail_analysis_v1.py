"""Stdlib-only analysis of completed, immutable gamma tail diagnostics.

No model, Torch, CUDA, Docker, or platform interaction is performed here.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path('/opt/moe/data/results/gamma_tail_diagnosis_v1')
MODES = ('A-default', 'B-default', 'B-managed')
REQUESTS = ('gsm8k:test:642', 'gsm8k:test:426')
THRESHOLD_NS = 10_000_000


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fp:
        for block in iter(lambda: fp.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_rows(path):
    with gzip.open(path, 'rt', encoding='utf-8') as fp:
        return [json.loads(line) for line in fp if line.strip()]


def quantile(values, q):
    if not values:
        return None
    values = sorted(values)
    index = (len(values)-1)*q
    lo = int(index)
    return values[lo] + (values[min(lo+1, len(values)-1)]-values[lo])*(index-lo)


def intersection(a, b, c, d):
    return max(0, min(b, d)-max(a, c))


def union_length(intervals):
    total, end = 0, None
    for lo, hi in sorted(intervals):
        if hi <= lo:
            continue
        total += max(0, hi-max(lo, end if end is not None else lo))
        end = max(hi, end) if end is not None else hi
    return total


def resource_delta(samples, start, end):
    """Bracket an event; deltas include the explicitly reported wider window."""
    earlier = [r for r in samples if r['at_ns'] <= start]
    later = [r for r in samples if r['at_ns'] >= end]
    if not earlier or not later:
        return {'resource_bracket_available': False}
    a, b = max(earlier, key=lambda r:r['at_ns']), min(later, key=lambda r:r['at_ns'])
    out = {'resource_bracket_available': True, 'resource_start_ns': a['at_ns'],
           'resource_end_ns': b['at_ns'], 'resource_window_ms': (b['at_ns']-a['at_ns'])/1e6,
           'resource_leading_ms': (start-a['at_ns'])/1e6,
           'resource_trailing_ms': (b['at_ns']-end)/1e6}
    for key in ('main_runtime_ns', 'main_runqueue_wait_ns', 'main_timeslices'):
        out[key+'_delta'] = b[key]-a[key]
    for key in sorted(a['cpu_stat'].keys() & b['cpu_stat'].keys()):
        out['cgroup_'+key+'_delta'] = b['cpu_stat'][key]-a['cpu_stat'][key]
    return out


def diagnose_event(event, spans, collections, samples):
    key = (event['decode_step'], event['target_layer'])
    matching = [s for s in spans if tuple(s.get('event') or ()) == key]
    outer = [s for s in matching if s['name'] == 'e0_to_cpu_ready']
    if len(outer) != 1:
        raise ValueError('Expected exactly one outer span for '+str(key))
    outer = outer[0]
    start, end = outer['start_ns'], outer['end_ns']
    overlapping = [g for g in collections if intersection(start, end, g['start_ns'], g['end_ns'])]
    gc_intervals = [(max(start,g['start_ns']), min(end,g['end_ns'])) for g in overlapping]
    row = {'decode_step':key[0], 'target_layer':key[1],
           'wall_ms':(end-start)/1e6, 'thread_cpu_ms':outer['thread_cpu_ns']/1e6,
           'thread_cpu_wall_ratio':outer['thread_cpu_ns']/(end-start) if end > start else None,
           'cpu_submit_to_ready_ms':(event['cpu_id_ready_ns']-event['cpu_e0_submit_ns'])/1e6,
           'gpu_e0_to_start_ms':(event['gpu_prediction_start_offset_ns']-event['gpu_e0_offset_ns'])/1e6,
           'gpu_start_to_done_ms':(event['gpu_prediction_done_offset_ns']-event['gpu_prediction_start_offset_ns'])/1e6,
           'gc_overlap_ms':union_length(gc_intervals)/1e6,
           'gc_generations':','.join(str(x) for x in sorted({g['generation'] for g in overlapping})),
           'gc_main_thread':any(g['tid']==outer['tid'] for g in overlapping),
           'gc_collected':sum(g['collected'] for g in overlapping),
           'gc_overlap_count':len(overlapping), 'long_pause':end-start > THRESHOLD_NS}
    for label in ('cuda_event_record','online_stage','branch_reveal','set_packet',
                  'cuda_stream_wait_event','graph_first_and_delivery','id_delivery'):
        selected = [s for s in matching if s['name']==label]
        row[label+'_union_ms'] = union_length([(s['start_ns'],s['end_ns']) for s in selected])/1e6
        row[label+'_gc_overlap_ms'] = union_length([
            (max(s['start_ns'],g['start_ns']),min(s['end_ns'],g['end_ns']))
            for s in selected for g in overlapping if intersection(s['start_ns'],s['end_ns'],g['start_ns'],g['end_ns'])])/1e6
        row[label+'_max_ms'] = max((s['wall_ns']/1e6 for s in selected), default=0)
    # Labels are nested and MUST NOT be summed as an independent decomposition.
    row.update(resource_delta(samples, start, end))
    return row


def diagnose_collection(collection, spans, samples):
    """Keep all collections, including automatic pauses outside prediction."""
    start,end=collection['start_ns'],collection['end_ns']
    outer=[s for s in spans if s['name']=='e0_to_cpu_ready']
    overlap=[s for s in outer if intersection(start,end,s['start_ns'],s['end_ns'])]
    maintenance=[s for s in spans if s['name'] in ('explicit_gc_before','explicit_gc_after')
                 and intersection(start,end,s['start_ns'],s['end_ns'])]
    previous=[s for s in outer if s['end_ns']<=start]
    following=[s for s in outer if s['start_ns']>=end]
    before=max(previous,key=lambda s:s['end_ns']) if previous else None
    after=min(following,key=lambda s:s['start_ns']) if following else None
    if maintenance:
        location=','.join(sorted({s['name'] for s in maintenance}))
    elif overlap:
        location='overlaps_prediction'
    elif not outer:
        location='no_prediction_spans'
    elif start<min(s['start_ns'] for s in outer):
        location='before_first_prediction_uninstrumented'
    elif start>max(s['end_ns'] for s in outer):
        location='after_last_prediction_uninstrumented'
    else:
        location='between_predictions_uninstrumented'
    row={**collection,'duration_ms':(end-start)/1e6,
         'thread_cpu_ms':collection['thread_cpu_ns']/1e6,
         'thread_cpu_wall_ratio':collection['thread_cpu_ns']/(end-start) if end>start else None,
         'location':location,'overlapping_prediction_count':len(overlap),
         'prediction_overlap_ms':union_length([(max(start,s['start_ns']),min(end,s['end_ns'])) for s in overlap])/1e6,
         'previous_prediction':json.dumps(before['event']) if before else None,
         'previous_prediction_gap_ms':(start-before['end_ns'])/1e6 if before else None,
         'next_prediction':json.dumps(after['event']) if after else None,
         'next_prediction_gap_ms':(after['start_ns']-end)/1e6 if after else None,
         'overlapping_prediction_keys':json.dumps([s['event'] for s in overlap])}
    row.update(resource_delta(samples,start,end))
    return row


def summarize_spans(identity, spans, collections):
    rows=[]
    for label in sorted({s['name'] for s in spans}):
        selected=[s for s in spans if s['name']==label]
        walls=[s['wall_ns']/1e6 for s in selected]
        gc_intersections=[intersection(s['start_ns'],s['end_ns'],g['start_ns'],g['end_ns'])
                          for s in selected for g in collections]
        rows.append({**identity,'name':label,'count':len(selected),
            'mean_ms':statistics.mean(walls),'p99_ms':quantile(walls,.99),'max_ms':max(walls),
            'total_thread_cpu_ms':sum(s['thread_cpu_ns'] for s in selected)/1e6,
            'total_wall_ms':sum(s['wall_ns'] for s in selected)/1e6,
            'sum_gc_intersections_ms':sum(gc_intersections)/1e6,
            'spans_overlapping_gc':sum(any(intersection(s['start_ns'],s['end_ns'],g['start_ns'],g['end_ns'])
                                         for g in collections) for s in selected),
            'scope':'CPU-facing Python/API span; nested labels are not additive GPU kernel time'})
    return rows


def verified_attempt(root):
    root = Path(root).resolve()
    marker_path = root/'diagnose/complete.json'
    marker = read_json(marker_path)
    if marker.get('passed') is not True or marker.get('stage') != 'diagnose':
        raise ValueError('Diagnostic stage is not complete')
    attempt = (root/marker['attempt']).resolve()
    if root not in attempt.parents or attempt.parent != root/'diagnose/attempts':
        raise ValueError('Unexpected attempt path')
    digests = {}
    for relative, digest in marker['outputs'].items():
        path = (root/relative).resolve()
        if attempt not in path.parents or not path.is_file() or sha(path) != digest:
            raise ValueError('Diagnostic SHA mismatch: '+relative)
        digests[relative] = digest
    dirs = sorted(p for p in attempt.glob('trial_*') if p.is_dir())
    keys = []
    for directory in dirs:
        for name in ('trial.json','events.jsonl.gz','event_diagnosis.jsonl.gz',
                     'spans.jsonl.gz','gc.jsonl.gz','resources.jsonl.gz'):
            if str((directory/name).relative_to(root)) not in digests:
                raise ValueError('Unbound trial file: '+str(directory/name))
        trial = read_json(directory/'trial.json')
        keys.append((trial['request_id'], trial['mode'], trial['round']))
    expected = {(r,m,n) for r in REQUESTS for m in MODES for n in range(3)}
    if len(keys)!=18 or set(keys)!=expected:
        raise ValueError('Need exactly 18 unique complete diagnostic trials')
    summary = read_json(attempt/'summary.json')
    if summary.get('passed') is not True or summary.get('trials') != 18:
        raise ValueError('Attempt summary is incomplete')
    return marker, attempt, dirs, digests


def write_csv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', encoding='utf-8', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def summary_rows(event_rows, trials):
    out=[]
    for row in trials:
        selected=[e for e in event_rows if all(e[k]==row[k] for k in ('request_id','mode','round'))]
        walls=[e['wall_ms'] for e in selected]
        out.append({**row, 'events':len(selected),'event_mean_ms':statistics.mean(walls) if walls else None,
            'event_p99_ms':quantile(walls,.99),'event_max_ms':max(walls) if walls else None,
            'pauses_gt_10ms':sum(e['long_pause'] for e in selected),
            'long_with_gc':sum(e['long_pause'] and e['gc_overlap_ms']>0 for e in selected),
            'long_with_gen2':sum(e['long_pause'] and '2' in e['gc_generations'].split(',') for e in selected)})
    return out


def run(root=ROOT, output=None):
    root=Path(root).resolve()
    marker, attempt, directories, bound = verified_attempt(root)
    output=Path(output or root/'analysis_v1').resolve()
    if output != root/'analysis_v1':
        raise ValueError('Derived output must be this run\'s analysis_v1 directory')
    output.mkdir(exist_ok=False)
    events_out=[]; trials_out=[]; gc_out=[]; span_summary=[]
    for directory in directories:
        data=read_json(directory/'trial.json'); trial=data['trial']
        identity={k:data[k] for k in ('request_id','mode','round')}
        events=read_rows(directory/'events.jsonl.gz')
        spans=read_rows(directory/'spans.jsonl.gz')
        collections=read_rows(directory/'gc.jsonl.gz')
        resources=read_rows(directory/'resources.jsonl.gz')
        spans_by_event={}
        for span in spans:
            key=tuple(span.get('event') or ())
            spans_by_event.setdefault(key,[]).append(span)
        if len(events)!=trial['decode_forwards']*25:
            raise ValueError('Decode event coverage differs')
        for event in events:
            key=(event['decode_step'],event['target_layer'])
            events_out.append({**identity,**diagnose_event(event,spans_by_event.get(key,[]),collections,resources)})
        maintenance=data['gc_policy']; memory=trial['memory']
        row={**identity,'request_complete_ms':trial['request_complete_ms'],
             'decode_ms':trial['decode_ms'],'inclusive_wrapper_ms':data['inclusive_wrapper_ms'],
             'before_collect_ms':maintenance['before_collect_ms'],
             'after_collect_ms':maintenance['after_collect_ms'],
             'explicit_gc_total_ms':maintenance['before_collect_ms']+maintenance['after_collect_ms'],
             'gc_enabled_restored':maintenance['enabled_restored'],
             'gc_collections':len(collections),**memory}
        trials_out.append(row)
        gc_out.extend({**identity,**diagnose_collection(g,spans,resources)} for g in collections)
        span_summary.extend(summarize_spans(identity,spans,collections))
    summaries=summary_rows(events_out,trials_out)
    pauses=[e for e in events_out if e['long_pause']]
    paired=[]
    for rid in REQUESTS:
        for rnd in range(3):
            a=next(t for t in summaries if t['request_id']==rid and t['round']==rnd and t['mode']=='B-default')
            b=next(t for t in summaries if t['request_id']==rid and t['round']==rnd and t['mode']=='B-managed')
            delta={'request_id':rid,'round':rnd}
            for key in ('request_complete_ms','inclusive_wrapper_ms','event_max_ms','event_p99_ms',
                        'cpu_rss_bytes','cpu_pss_bytes','cpu_sampled_peak_rss_bytes','gpu_allocated_bytes',
                        'gpu_reserved_bytes','gpu_peak_allocated_bytes','gpu_peak_reserved_bytes'):
                delta[key+'_managed_minus_default']=None if a.get(key) is None or b.get(key) is None else b[key]-a[key]
            paired.append(delta)
    for name, rows in [('events.csv',events_out),('pauses_gt_10ms.csv',pauses),
                       ('trials.csv',summaries),('gc_collections.csv',gc_out),('managed_pairs.csv',paired),
                       ('cpu_api_spans.csv',span_summary)]:
        write_csv(output/name,rows)
    lines=['# gamma 长等待：独立诊断分析','',
        '只分析本轮两请求×三模式×三轮，共18次真实请求；仪器会改变分配时机。旧三次未插桩长尾仅作参考，本轮不能追溯证明其根因。',
        '以下>10ms依据带插桩的E0至CPU-ready外层span；旧CPU提交边界及GPU事件边界另存，不混为同一指标。','',
        '| 模式 | 事件数 | >10ms | 其中重叠GC | 其中重叠第2代GC | 最大事件 ms | 请求均值 ms | 含维护诊断边界均值 ms |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    mode_summary={}
    for mode in MODES:
        ss=[t for t in summaries if t['mode']==mode]; ee=[e for e in events_out if e['mode']==mode]
        m={'events':len(ee),'pauses':sum(e['long_pause'] for e in ee),
           'long_with_gc':sum(e['long_pause'] and e['gc_overlap_ms']>0 for e in ee),
           'long_with_gen2':sum(e['long_pause'] and '2' in e['gc_generations'].split(',') for e in ee),
           'max_event_ms':max(e['wall_ms'] for e in ee),
           'request_mean_ms':statistics.mean(s['request_complete_ms'] for s in ss),
           'inclusive_mean_ms':statistics.mean(s['inclusive_wrapper_ms'] for s in ss),
           'explicit_gc_mean_ms':statistics.mean(s['explicit_gc_total_ms'] for s in ss)}
        mode_summary[mode]=m
        lines.append(f"| {mode} | {m['events']} | {m['pauses']} | {m['long_with_gc']} | {m['long_with_gen2']} | {m['max_event_ms']:.3f} | {m['request_mean_ms']:.3f} | {m['inclusive_mean_ms']:.3f} |")
    lines.extend(['','全部第2代GC（包括预测外）：','',
        '| 模式 | 次数 | 合计 ms | 与预测重叠次数 | 显式维护次数 | 未被预测span覆盖次数 |',
        '|---|---:|---:|---:|---:|---:|'])
    for mode in MODES:
        selected=[g for g in gc_out if g['mode']==mode and g['generation']==2]
        lines.append(f"| {mode} | {len(selected)} | {sum(g['duration_ms'] for g in selected):.3f} | "
                     f"{sum(g['overlapping_prediction_count']>0 for g in selected)} | "
                     f"{sum(g['location'].startswith('explicit_gc_') for g in selected)} | "
                     f"{sum(g['overlapping_prediction_count']==0 for g in selected)} |")
    if not pauses:
        lines.extend(['','**本轮没有捕获E0至CPU-ready超过10ms的预测暂停。** 即使捕获到预测外长GC，也不能据此把旧三次未插桩事件归因于GC。'])
    elif not any(e['gc_overlap_ms']>0 for e in pauses):
        lines.extend(['','本轮捕获的>10ms预测暂停没有GC时间重叠；预测外GC另列，不能拿它解释这些暂停。'])
    lines.extend(['','解读边界：',
        '- GC重叠定位本轮暂停所处的回收区间；主线程CPU/墙钟比及GC线程ID辅助区分计算回收与失去CPU执行机会，单独比例不构成根因证明。',
        '- GC回调event=None不直接等于没有预测重叠，本分析按绝对时间对齐全部预测span。预测外GC标记最近前后事件；未覆盖的原生模型/审计函数没有细粒度span，精确调用位置未测。',
        '- resources.jsonl.gz原始采样位于trial文件夹。本分析的资源差值取包围事件的前后样本，窗口可能宽于事件，尤其GC占有GIL时采样线程会延迟。节流或runqueue增长只说明这个窗口内存在等待。',
        '- cuda_event_record、online_stage等span互相嵌套，不能把各自时长相加；长span中发生GC也不能据函数名认定CUDA API本身慢。',
        '- B-managed禁用请求内部自动GC并在请求前后显式回收；显式回收未消失，before/after均单列。inclusive_wrapper包含旧trial之外的审计和冷LRU包装，是诊断边界，不能替代生产请求延迟。',
        '- 内存比较使用旧trial边界结束时RSS/PSS和本轮采样/allocator峰值。没有显式GC前后成对内存快照，所以GC本身释放的CPU/GPU字节数为未测。',
        '- 本分析验证源文件SHA及完整性；候选/回退/Top6、生成和原生路由一致性由冻结worker验收，不由本工具重新运行模型。','',
        '详细数据：trials.csv、pauses_gt_10ms.csv、gc_collections.csv、events.csv、managed_pairs.csv、cpu_api_spans.csv。'])
    (output/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    provenance={'passed':True,'source_identity':marker['identity'],'source_attempt':marker['attempt'],
                'verified_source_outputs':len(bound),'source_complete_sha256':sha(root/'diagnose/complete.json'),
                'analyzer_sha256':sha(__file__),'trials':18,'events':len(events_out),'mode_summary':mode_summary,
                'old_outliers_scope':'uncaptured historical reference; no retrospective causal assignment',
                'outputs':{p.name:sha(p) for p in output.iterdir() if p.is_file()}}
    (output/'complete.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return provenance


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args(); print(json.dumps(run(args.root,args.output),ensure_ascii=False))


if __name__=='__main__':
    main()
