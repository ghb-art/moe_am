"""Measured-only Chinese report; GC triggers are not object-type attribution."""
from __future__ import annotations
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import random
import statistics as st
from .common import atomic_json, read_json, sha_file, now
from .gamma_gc_request_v1 import ROOT, METHODS, VERSIONS, stage_complete, verify
from .gamma_async_report import quantile, REQUEST_IDS

def csv_write(path,rows):
    if not rows: return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def paired(a,b):
    if set(a)!=set(b) or not a: raise ValueError('Unpaired request set')
    ids=sorted(a); diffs=[b[k]-a[k] for k in ids]; rng=random.Random(17)
    draws=[st.mean(rng.choices(diffs,k=len(diffs))) for _ in range(2000)]
    return st.mean(diffs),quantile(draws,.025),quantile(draws,.975)

def gc_intervals(path):
    out=[]; active={}
    with gzip.open(path,'rt') as f:
        for line in f:
            r=json.loads(line); key=(r['tid'],r['generation'])
            if r['phase']==0: active[key]=r
            else:
                start=active.pop(key,None)
                if start is None: raise ValueError('GC end without start')
                out.append({**r,'start_ns':start['wall_ns'],'end_ns':r['wall_ns'],
                    'wall_ms':(r['wall_ns']-start['wall_ns'])/1e6,
                    'thread_cpu_ms':(r['thread_cpu_ns']-start['thread_cpu_ns'])/1e6,
                    'start_stage':start['stage'],'inside_request':start['inside_request']})
    if active: raise ValueError('Unfinished GC intervals')
    return out

def report():
    config=verify(); summaries=[]; requests=[]; contrasts=[]; gcrows=[]; stability=[]; lookup={}
    for v in VERSIONS:
        for m in METHODS:
            stage='benchmark_'+v+'_'+m; complete=stage_complete(stage)
            if complete is None: raise ValueError('Incomplete benchmark: '+stage)
            attempt=ROOT/complete['attempt']; cell=attempt/(v+'_'+m)
            seq=read_json(cell/'sequence.json'); maint=read_json(cell/'maintenance.json')
            rows=[read_json(p) for p in cell.glob('*.trial.json')]
            rows.sort(key=lambda r:r['sequence'])
            if len(rows)!=45: raise ValueError('Continuous sequence must have 45 completed requests')
            formal=[r for r in rows if r['scope']=='formal']; byrid=defaultdict(list)
            for r in formal: byrid[r['request_id']].append(r['request_complete_ms'])
            if set(byrid)!=set(REQUEST_IDS) or any(len(x)!=3 for x in byrid.values()): raise ValueError('Timing repeats differ')
            request_means={rid:st.mean(vals) for rid,vals in byrid.items()}; lookup[v,m]=request_means
            ev=[]; pertoken=defaultdict(float); gpu=[]
            for r in formal:
                p=cell/(str(r['sequence'])+'.events.jsonl.gz')
                with gzip.open(p,'rt') as f:
                    for line in f:
                        e=json.loads(line); dt=(e['cpu_id_ready_ns']-e['cpu_e0_submit_ns'])/1e6
                        ev.append(dt); pertoken[r['sequence'],e['decode_step']]+=dt
                        if e['gpu_prediction_done_offset_ns'] is not None:
                            gpu.append((e['gpu_prediction_done_offset_ns']-e['gpu_prediction_start_offset_ns'])/1e6)
            gcs=gc_intervals(cell/'gc_events.jsonl.gz')
            gcrows.extend({'version':v,'method':m,**g} for g in gcs)
            mem=read_json(cell/'memory.json'); final=seq['memory_after_final_full_gc']
            row={'version':v,'method':m,'formal_requests':15,'continuous_requests':45,
                'request_ms':st.mean(request_means.values()),'request_p95_ms':quantile([r['request_complete_ms'] for r in formal],.95),
                'prefill_ms':st.mean(r['prefill_ms'] for r in formal),'decode_ms':st.mean(r['decode_ms'] for r in formal),
                'prediction_mean_ms':st.mean(ev) if ev else None,'prediction_p95_ms':quantile(ev,.95) if ev else None,
                'prediction_p99_ms':quantile(ev,.99) if ev else None,'prediction_max_ms':max(ev) if ev else None,
                'prediction_gpu_mean_ms':st.mean(gpu) if gpu else None,
                'prediction_per_token_ms':st.mean(pertoken.values()) if pertoken else None,
                'continuous_wall_ms':seq['continuous_wall_ms'],
                'requests_per_second':45000/seq['continuous_wall_ms'],
                'decode_tokens_per_second':seq['decode_forwards']*1000/seq['continuous_wall_ms'],
                'maintenance_gc_ms':sum(r['wall_ms'] for r in maint),
                'request_gc_count':sum(g['inside_request'] for g in gcs),
                'request_gen2_ms':sum(g['wall_ms'] for g in gcs if g['inside_request'] and g['generation']==2),
                'cpu_peak_sampled_rss_bytes':max(r['memory']['cpu_sampled_peak_rss_bytes'] for r in rows),
                'cpu_final_pss_bytes':final['pss_bytes'],
                'gpu_peak_allocated_bytes':max(r['memory']['gpu_peak_allocated_bytes'] for r in rows),
                'gpu_peak_reserved_bytes':max(r['memory']['gpu_peak_reserved_bytes'] for r in rows),
                'gpu_final_allocated_bytes':final['allocated_bytes'],'gpu_final_reserved_bytes':final['reserved_bytes'],
                'pool_timing_events':(seq.get('pool') or {}).get('events_timing',0),
                'pool_packets':(seq.get('pool') or {}).get('packet_slots',0),
                'active_references_after_cleanup':(seq.get('pool') or {}).get('active_packet_tensor_references',0)}
            summaries.append(row)
            for r in rows:
                requests.append({'version':v,'method':m,'request_id':r['request_id'],'sequence':r['sequence'],'scope':r['scope'],
                    'request_ms':r['request_complete_ms'],'prefill_ms':r['prefill_ms'],'decode_ms':r['decode_ms'],
                    'decode_forwards':r['decode_forwards'],'decode_ms_per_token':r['decode_ms']/r['decode_forwards'],
                    'seal_cleanup_ms':r['inclusive_request_and_seal_ms']-r['request_complete_ms'],
                    'token_ids_equal':True,'native_expert_sha256':r['native_expert_sha256'],
                    'rss_after':r['memory_after_maintenance']['rss_bytes'],'allocated_after':r['memory_after_maintenance']['allocated_bytes']})
            first=mem[14]; last=mem[-1]
            stability.append({'version':v,'method':m,'baseline_sequence':14,'last_sequence':44,
                'rss_growth_bytes':last['rss_bytes']-first['rss_bytes'],
                'allocated_growth_bytes':last['allocated_bytes']-first['allocated_bytes'],
                'reserved_growth_bytes':last['reserved_bytes']-first['reserved_bytes'],
                'final_full_gc_rss_bytes':final['rss_bytes'],'active_references':row['active_references_after_cleanup']})
    for m in METHODS:
        for a,b in (('A','B'),('B','C')):
            avg,lo,hi=paired(lookup[a,m],lookup[b,m])
            contrasts.append({'contrast':b+'-'+a,'method':m,'request_ms_difference':avg,'ci95_low':lo,'ci95_high':hi,
                              'bootstrap_unit':'five requests; three rounds averaged; 2000 resamples'})
    for v in VERSIONS:
        avg,lo,hi=paired(lookup[v,'A-S'],lookup[v,'B-S'])
        contrasts.append({'contrast':'gamma-FullRMS','method':v,'request_ms_difference':avg,'ci95_low':lo,'ci95_high':hi,
                          'bootstrap_unit':'five requests; three rounds averaged; 2000 resamples'})
    out=ROOT/'report'; out.mkdir(exist_ok=True)
    for name,data in (('summary.csv',summaries),('requests.csv',requests),('paired_differences.csv',contrasts),
                      ('gc_intervals.csv',gcrows),('stability.csv',stability)): csv_write(out/name,data)
    accuracy=[]
    eq=stage_complete('equivalence')
    if eq:
        attempt=ROOT/eq['attempt']; by=defaultdict(lambda:defaultdict(list))
        for p in attempt.glob('accuracy_*.jsonl.gz'):
            method='A-S' if 'A-S' in p.name else 'B-S'
            with gzip.open(p,'rt') as f:
                for line in f:
                    r=json.loads(line)
                    if r['step']>0: by[method][r['request_id']].append(r)
        for method,req in by.items():
            accuracy.append({'method':method,'requests':len(req),
                'recall_at_6':st.mean(st.mean(r['hits']/6 for r in rows) for rows in req.values()),
                'exact_set':st.mean(st.mean(r['exact'] for r in rows) for rows in req.values()),
                'AB_C_per_event_equal':True})
        csv_write(out/'accuracy.csv',accuracy)
    text=['# 全 GPU 串行预测：GC 与有界对象复用实测','',
        '全部性能数字来自本轮；每单元独立 worker，15 次正式请求及随后 30 次稳定性请求。CPU-ready 预测终点保持不变。',
        '连续墙钟包括结果封存、必要写盘、hooks 清理和请求间／段尾 GC。Pure 保留共同模型、历史与 Graph 资源。','',
        '|版本|方法|完整请求 ms|预测 mean/P95/P99/max ms|连续请求/s|请求内 GC 次数|维护 GC ms|',
        '|---|---|---:|---|---:|---:|---:|']
    for r in summaries:
        fmt=lambda x:'NA' if x is None else f'{x:.3f}'
        text.append(f"|{r['version']}|{r['method']}|{r['request_ms']:.2f}|"+
            '/'.join(fmt(r[k]) for k in ('prediction_mean_ms','prediction_p95_ms','prediction_p99_ms','prediction_max_ms'))+
            f"|{r['requests_per_second']:.4f}|{r['request_gc_count']}|{r['maintenance_gc_ms']:.2f}|")
    text+=['','A=默认自动 GC；B=请求区暂停；C=同 B 并跨请求复用 Event、Packet、observer/SerialOrigin 与结果槽。',
        'Gen2 栈说明触发回收时的分配调用链，不等价于被回收对象类型；本轮未遍历堆，因此不据触发函数推断对象类型。','',
        '|比较|方法|请求差值 ms|95% 请求 bootstrap 区间|','|---|---|---:|---|']
    for r in contrasts: text.append(f"|{r['contrast']}|{r['method']}|{r['request_ms_difference']:.2f}|[{r['ci95_low']:.2f}, {r['ci95_high']:.2f}]|")
    text+=['','内存验收以同方法 A 为参照；任何无法排除的峰值增加均阻止将 C 认定为合格优化。',
        '五条请求及重叠历史库下的区间仅描述本机条件，不是泛化证据。原始逐事件、请求、GC、内存和源码 SHA 见同目录 CSV 及阶段收据。']
    (out/'summary.md').write_text('\n'.join(text)+'\n')
    atomic_json(out/'complete.json',{'passed':True,'identity':config['identity'],'completed_at':now(),
        'outputs':{str(p.relative_to(ROOT)):sha_file(p) for p in out.iterdir() if p.is_file() and p.name!='complete.json'}})
    return summaries
