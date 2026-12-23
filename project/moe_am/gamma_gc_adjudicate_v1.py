"""Additional measured-only acceptance audit, independent of frozen workers.

This reader changes no experimental input, method or frozen worker. Its own SHA
and every consumed input are recorded with its output.
"""
from __future__ import annotations
from collections import defaultdict
import gzip
import json
from pathlib import Path
import statistics as st
import time
from datetime import datetime,timezone
from .common import atomic_json, now, read_json, sha_file
from .gamma_gc_request_v1 import ROOT, METHODS, VERSIONS, verify, stage_complete
from .gamma_gc_report_v1 import csv_write, paired, gc_intervals
from .gamma_async_report import quantile

def analyze():
    report_started=time.perf_counter_ns()
    config=verify(); inputs={}; cells={}; stack_rows=[]; all_gcs=[]
    def read(path):
        inputs[str(path)]=sha_file(path); return read_json(path)
    for v in VERSIONS:
        for m in METHODS:
            stage='benchmark_'+v+'_'+m; done=stage_complete(stage)
            if not done: raise ValueError('Missing complete cell: '+stage)
            p=ROOT/done['attempt']/(v+'_'+m)
            seq=read(p/'sequence.json'); memories=read(p/'memory.json'); maintenance=read(p/'maintenance.json')
            trials=[read(x) for x in sorted(p.glob('*.trial.json'))]
            formal=[t for t in trials if t['scope']=='formal']; byrid=defaultdict(list)
            for t in formal: byrid[t['request_id']].append(t)
            pred=defaultdict(list); by_layer=defaultdict(list); gcdata=gc_intervals(p/'gc_events.jsonl.gz')
            inputs[str(p/'gc_events.jsonl.gz')]=sha_file(p/'gc_events.jsonl.gz')
            all_gcs.extend({'version':v,'method':m,**g} for g in gcdata)
            for t in formal:
                path=p/(str(t['sequence'])+'.events.jsonl.gz'); inputs[str(path)]=sha_file(path)
                with gzip.open(path,'rt') as f:
                    for line in f:
                        e=json.loads(line); dt=(e['cpu_id_ready_ns']-e['cpu_e0_submit_ns'])/1e6
                        pred[t['request_id']].append(dt)
                        by_layer[e['target_layer']].append(dt)
            # Exact storage accounting is source-derived (C creates zero torch
            # storages) plus observed allocated/reserved after full GC.
            final=seq['memory_after_final_full_gc']
            cells[v,m]={'seq':seq,'memory':memories,'trials':trials,'formal':formal,'gcs':gcdata,
                'maintenance':maintenance,'request':{r:st.mean(x['request_complete_ms'] for x in ts) for r,ts in byrid.items()},
                'prediction':{r:st.mean(x) for r,x in pred.items()},'layers':by_layer,
                'max_rss':max(t['memory']['cpu_sampled_peak_rss_bytes'] for t in trials),
                'max_alloc':max(t['memory']['gpu_peak_allocated_bytes'] for t in trials),
                'max_reserved':max(t['memory']['gpu_peak_reserved_bytes'] for t in trials),
                'final':final}
    comparisons=[]; acceptance=[]; layers=[]; setup_rows=[]
    for (v,m),cell in cells.items():
        done=stage_complete('benchmark_'+v+'_'+m); attempt=ROOT/done['attempt']
        setup=read(attempt/'setup.json'); summary=read(attempt/'summary.json')
        setup_rows.append({'version':v,'method':m,'model_load_ms':setup['model_load_ms'],
            'history_build_ms':setup['history_build_ms'],'graph_capture_ms':setup['graph_capture_ms'],
            'full_build_ms':setup['build_wall_ms'],'pool_init_ms':cell['seq']['pool_init_ms'],
            'post_warmup_initial_gc_ms':sum(g['wall_ms'] for g in cell['maintenance'] if g['reason']=='post_warmup_initial'),
            'continuous_maintenance_gc_ms':sum(g['wall_ms'] for g in cell['maintenance'] if g['reason']!='post_warmup_initial'),
            'worker_wall_ms':summary['worker_wall_ms'],
            'model_unload_cleanup_ms':summary['model_unload_and_final_cleanup_ms'],
            'warmup_decode_tokens':sum(x['decode'] for x in cell['seq']['warmup']),
            'warmup_independent_wall_ms':None,
            'warmup_wall_reason':'not independently retained; included in worker total; not estimated by subtraction',
            'gpu_history_index_bytes':setup['gpu_history_index_bytes'],
            'cpu_history_vectors_bytes':setup['cpu_history_vectors_bytes'],
            'cpu_history_key_arrays_bytes':setup['cpu_history_key_arrays_bytes'],
            'gpu_snapshot_arena_bytes':setup['gpu_snapshot_arena_bytes'],
            'pinned_input_arena_bytes':setup['pinned_input_arena_bytes'],
            'pinned_id_arena_bytes':setup['pinned_id_arena_bytes'],
            'fixed_storage_after_sequence_equal':cell['seq']['storage_before_pool']==cell['seq']['storage_after_sequence']})
    for m in METHODS:
        for a,b in (('A','B'),('B','C')):
            for metric in ('request','prediction'):
                av=cells[a,m][metric]; bv=cells[b,m][metric]
                if not av and not bv: continue
                mean,lo,hi=paired(av,bv)
                comparisons.append({'method':m,'comparison':b+'-'+a,'metric':metric+'_ms',
                    'difference':mean,'ci95_low':lo,'ci95_high':hi,'bootstrap_requests':5,'bootstrap_draws':2000})
        for v in ('B','C'):
            base=cells['A',m]; candidate=cells[v,m]
            rss_delta=candidate['max_rss']-base['max_rss']
            alloc_delta=candidate['max_alloc']-base['max_alloc']; reserved_delta=candidate['max_reserved']-base['max_reserved']
            active=(candidate['seq'].get('pool') or {}).get('active_packet_tensor_references',0)
            steady_same=(candidate['final']['allocated_bytes']==base['final']['allocated_bytes'] and
                         candidate['final']['reserved_bytes']==base['final']['reserved_bytes'])
            # Sampling cannot certify an absolute CPU peak. Positive observed
            # increases fail; absent positive evidence remains conservative.
            observed_memory_pass=rss_delta<=0 and alloc_delta<=0 and reserved_delta<=0 and steady_same and active==0
            stable_gpu=(candidate['memory'][-1]['allocated_bytes']==candidate['memory'][14]['allocated_bytes'] and
                        candidate['memory'][-1]['reserved_bytes']==candidate['memory'][14]['reserved_bytes'])
            mean,lo,hi=paired(base['request'],candidate['request'])
            acceptance.append({'method':m,'version':v,'rss_peak_delta_bytes':rss_delta,
                'gpu_allocated_peak_delta_bytes':alloc_delta,'gpu_reserved_peak_delta_bytes':reserved_delta,
                'steady_allocated_reserved_equal':steady_same,'no_active_packet_references':active==0,
                'gpu_storage_stability_observed':stable_gpu,'observed_memory_gate_passed':observed_memory_pass,
                'request_difference_ms':mean,'ci95_low':lo,'ci95_high':hi,
                'performance_direction_supported':hi<0,
                'default_enabled':False,
                'decision':('retain_as_mechanism_control' if not observed_memory_pass else
                    'measured_improvement_only; absolute sampled peak remains uncertified' if hi<0 else
                    'retain_reference; speed evidence insufficient'),
                'peak_limit':'RSS sampled 100ms; non-PyTorch driver/Event allocations not high-water instrumented'})
        for v in VERSIONS:
            for layer,vals in sorted(cells[v,m]['layers'].items()):
                layers.append({'version':v,'method':m,'target_layer':layer,'mean_ms':st.mean(vals),
                    'p95_ms':quantile(vals,.95),'p99_ms':quantile(vals,.99),'max_ms':max(vals)})
    for v in VERSIONS:
        for metric in ('request','prediction'):
            mean,lo,hi=paired(cells[v,'B-S'][metric],cells[v,'A-S'][metric])
            comparisons.append({'method':v,'comparison':'FullRMS-gamma','metric':metric+'_ms',
                'difference':mean,'ci95_low':lo,'ci95_high':hi,'bootstrap_requests':5,'bootstrap_draws':2000})
    trace=stage_complete('trace')
    if trace:
        attempt=ROOT/trace['attempt']
        for path in attempt.glob('*/gc_trace.json'):
            r=read(path); names={v:k for k,v in r['stages'].items()}
            for s in r['gen2_stacks']:
                stack_rows.append({'method':path.parent.name,'request_sequence':s['request'],
                    'at_ns':s['at_ns'],'stage':names[s['stage']],
                    'trigger_stack':s['stack'],'collected_object_types':'unmeasured; no heap traversal'})
    out=ROOT/'acceptance_audit'; out.mkdir(exist_ok=True)
    csv_write(out/'memory_and_acceptance.csv',acceptance)
    csv_write(out/'paired_metrics.csv',comparisons)
    csv_write(out/'prediction_by_layer.csv',layers)
    csv_write(out/'setup_and_memory.csv',setup_rows)
    # Accuracy is reused from this run's verified serial replay, not historical
    # summary percentages. All three object/GC versions matched each event.
    eq=stage_complete('equivalence'); acc=defaultdict(lambda:[0,0,0])
    for path in (ROOT/eq['attempt']).glob('accuracy_*.jsonl.gz'):
        method='A-S' if 'A-S' in path.name else 'B-S'; inputs[str(path)]=sha_file(path)
        with gzip.open(path,'rt') as f:
            for line in f:
                r=json.loads(line); scope='cold_start' if r['step']==0 else 'main'
                cell=acc[method,r['request_id'],r['layer'],scope]
                cell[0]+=r['hits']; cell[1]+=int(r['exact']); cell[2]+=1
    req_acc=defaultdict(list); layer_acc=defaultdict(list)
    for (method,rid,layer,scope),(hits,exact,n) in acc.items():
        vals={'recall':hits/(6*n),'exact':exact/n,'events':n}
        req_acc[method,rid,scope].append(vals); layer_acc[method,layer,scope].append(vals)
    request_rows=[]
    for (method,rid,scope),vals in sorted(req_acc.items()):
        request_rows.append({'method':method,'request_id':rid,'scope':scope,
            'recall_at_6':st.mean(x['recall'] for x in vals),'exact_set':st.mean(x['exact'] for x in vals),
            'events':sum(x['events'] for x in vals),'target_layers':len(vals),'A_B_C_equal':True})
    layer_rows=[]
    for (method,layer,scope),vals in sorted(layer_acc.items()):
        layer_rows.append({'method':method,'target_layer':layer,'scope':scope,
            'recall_at_6':st.mean(x['recall'] for x in vals),'exact_set':st.mean(x['exact'] for x in vals),
            'requests':len(vals),'events':sum(x['events'] for x in vals),'A_B_C_equal':True})
    csv_write(out/'accuracy_by_request.csv',request_rows)
    csv_write(out/'accuracy_by_layer.csv',layer_rows)
    atomic_json(out/'gc_trigger_stacks.json',stack_rows)
    atomic_json(out/'source_and_inputs.json',{'analysis_source':str(Path(__file__).resolve()),'analysis_source_sha256':sha_file(__file__),
        'worker_identity':config['identity'],'inputs':inputs,'created_at':now(),
        'not_a_new_model_run':True,'scope':'independent conservative result interpretation; no frozen source changed'})
    text=['# 补充验收与触发栈审计','',
        '本报告不修改冻结的实验方法。各方法的 A/B/C 候选、回退、预测状态与 Top-6 全量一致性由 equivalence 收据约束。',
        '只有同方法比较 A/B/C；FullRMS 与 gamma 的专家集合本来允许不同。','',
        '|方法|版本|CPU 采样峰值差 MiB|GPU allocated 峰值差 MiB|GPU reserved 峰值差 MiB|请求差值 ms [95% CI]|结论|',
        '|---|---|---:|---:|---:|---|---|']
    for r in acceptance:
        text.append(f"|{r['method']}|{r['version']}|{r['rss_peak_delta_bytes']/2**20:.2f}|"
            f"{r['gpu_allocated_peak_delta_bytes']/2**20:.2f}|{r['gpu_reserved_peak_delta_bytes']/2**20:.2f}|"
            f"{r['request_difference_ms']:.2f} [{r['ci95_low']:.2f}, {r['ci95_high']:.2f}]|{r['decision']}|")
    text+=['','内存限制：RSS 为 100 ms 采样下界，CUDA allocated/reserved 为 PyTorch allocator 高水位，CUDA Event/driver 内存没有独立高水位。',
        '因此不能仅据 allocator 相同就宣称总峰值严格不增。任何已观测增峰的候选不作为合格优化；旧默认路径保留。',
        '固定池不增加任何 GPU/pinned 张量存储，但允许稳态 Python 对象量变化。已完成请求之后的 Packet 张量引用数必须为零。','',
        'Gen2 触发栈仅描述触发分配。回收对象类型未测，不能称为该触发函数创建的所有对象；trace 模式额外 hooks 也会改变分配时序。',
        '旧 FullRMS 152.69 ms 发生在首次 decode 之前的具体函数，无法从旧记录恢复；本轮捕获了新的 Triton 维护、原生 MoE 与结果整理触发栈，不把它们冒称为同一次历史事件。',
        '预热的独立墙钟在 worker 中未单独保留，标为未测；其成本已包含 worker 总墙钟，不用残差推算冒充单独实测。']
    (out/'summary.md').write_text('\n'.join(text)+'\n')
    finished=datetime.now(timezone.utc)
    first=datetime.fromisoformat(config['created_at'])
    recovery_path=Path('/opt/moe/data/execution/gamma_gc_request_v1/preflight_recovery.json')
    if recovery_path.exists():
        recovery=read(recovery_path); archived=read(Path(recovery['archived_results'])/'system_config.json')
        first=min(first,datetime.fromisoformat(archived['created_at']))
    atomic_json(out/'whole_campaign_wall.json',{'start_config_time':first.isoformat(),'finished_at':finished.isoformat(),
        'wall_seconds_including_idle_preflight_and_recovery':(finished-first).total_seconds(),
        'new_frozen_identity_start_time':config['created_at'],
        'all_nine_worker_wall_ms':sum(x['worker_wall_ms'] for x in setup_rows),
        'this_additional_report_wall_ms':(time.perf_counter_ns()-report_started)/1e6,
        'independent_warmup_wall_ms':None,'code_editing_time_not_measured':True})
    atomic_json(out/'source_and_inputs.json',{'analysis_source':str(Path(__file__).resolve()),'analysis_source_sha256':sha_file(__file__),
        'worker_identity':config['identity'],'inputs':inputs,'created_at':now(),
        'not_a_new_model_run':True,'scope':'independent conservative result interpretation; no frozen source changed'})
    atomic_json(out/'complete.json',{'passed':True,'identity':config['identity'],'outputs':{
        str(p.relative_to(ROOT)):sha_file(p) for p in out.iterdir() if p.is_file() and p.name!='complete.json'},'completed_at':now()})
    return acceptance

if __name__=='__main__': print(json.dumps(analyze(),ensure_ascii=False))
