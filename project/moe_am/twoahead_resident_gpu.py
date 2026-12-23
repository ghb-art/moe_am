"""Same310-slot model across three arms; formal and diagnosis in separate workers."""
from contextlib import nullcontext
from pathlib import Path
import csv,gzip,json,random,shutil,statistics,time
from .common import atomic_json,read_json,sha_file,digest,now,check_lease
from .twoahead_resident import ROOT,EX,MODEL,PARENT,ARMS,budget,save,prediction_reference,config as parent_config


def config():
    paths=[Path(__file__),Path(__file__).with_name('twoahead_resident_diag.py'),Path(__file__).with_name('shared_during_copy.py')]
    value=dict(parent_identity=parent_config()['identity'],sources={str(p):sha_file(p) for p in paths},
        source0_accuracy_sha256=sha_file(ROOT/'accuracy/summary.json'),resident_slots=310,
        observed_retry_spans='Repeated identical observed rejection reason,not proven continuous hardware stall',
        formal=45,diagnostic=15,warmup_decode=8)
    value['identity']=digest(value);p=ROOT/'gpu_config.json'
    if p.exists():
        if read_json(p)!=value:raise ValueError('Frozen GPU source changed')
    else:
        atomic_json(p,value)
        for source in paths:
            dest=EX/'gpu_source'/value['identity']/source.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
    return value


def run(phase,lease):
    import os
    from . import twoahead_resident_cache as cache_module
    # The CPU-frozen helper's newly added allocation path needs this standard
    # library binding. Keep its CPU accuracy source/receipts unchanged.
    cache_module.os=os
    import torch
    from . import cpu_pooled_fences as pooled
    pooled.MAX_SLOTS=310
    initialize=cache_module.initialize_persistent_slots
    def initialize_resident(*args,**kwargs):
        with torch.inference_mode():return initialize(*args,**kwargs)
    cache_module.initialize_persistent_slots=initialize_resident
    from .cache_ablation_gpu import _apply_precision
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .cache_transfer_probe import enforce_device_limit
    from .rolling_shared_observation import gpu_snapshot
    from .layer_ahead_13g import execution
    from .cpu_shared_completion import installed as shared
    from .cpu_background_model import build
    from .cache_ablation_live import run_request,boundary_scope
    from .cpu_background_live import run as original_run
    from .cpu_executor_system import native_counter_capture
    from .cpu_incremental_live_audit import installed as evaluator
    from .five_core_evaluation import load_request_record
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .local_prediction_current import prepare_context
    from .shared_during_copy import cache_binding,SharedDuringCopies
    from .twoahead_resident_cache import installed as resident
    from .twoahead_resident_live import installed as two
    from .twoahead_resident_diag import installed as diagnosis
    from .prefetch_ready_probe import installed as readiness
    cfg=config();_apply_precision(torch);dest=ROOT/phase
    def sample():
        value=gpu_snapshot(lease)
        path=dest/'device_samples.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('a') as f:f.write(json.dumps(dict(at=now(),sample=value),separators=(',',':'))+'\n')
        return value
    samples=DeviceSamples(sample,maximum=500000)
    guard=SampledMemoryGuard(samples,enforce_device_limit,lease,fault_path=dest/'memory_fault.json').start();ctx=None
    with resident(),cache_binding():
        try:
            started=time.perf_counter()
            with execution('l1',torch),shared():
                ctx,layout,plan,cap,move,records,prepared,setup=build(dict(model_path=str(MODEL),mode='background',lease_path=lease),guard)
            ctx.layout,ctx.records,ctx.prepared=layout,records,prepared;prepare_context(ctx)
            setup.update(actual_memory_plan=vars(plan),resident_initialization=ctx.resident_initialization,
                setup_wall_seconds=time.perf_counter()-started,resident_layer=1,actual_slot_count=310)
            atomic_json(dest/'setup.json',setup)
            items=read_json(PARENT/'inputs.json')['requests'];refs={arm:{i['id']:prediction_reference(arm,i['id']) for i in items} for arm in ARMS}
            engine=SharedDuringCopies(torch,ctx.model,ctx.modules,ctx.model_stream)
            def one(item,arm,maximum=65,audit=False,diagnostic=False):
                check_lease(lease);guard();record,metadata=prepared[item['id']];record=load_request_record(record)
                with native_counter_capture(),execution('demand' if arm=='demand' else 'l1',torch),shared():
                    with (diagnosis(torch,ctx) if diagnostic else nullcontext()) as probe:
                        with (readiness(ctx) if diagnostic and arm!='demand' else nullcontext()) as ready:
                            with engine.installed(audit=audit):
                                if arm=='demand':
                                    r=run_request(ctx,layout,plan,cap,move,guard,record,metadata,arm='lru_demand',maximum=maximum,audit=audit)
                                else:
                                    ctx.resident_audit_record=record if audit and arm=='two' else None
                                    try:
                                        with (two(ctx) if arm=='two' else evaluator(record,enabled=audit)),boundary_scope(ctx,no_reuse=False) as boundary:
                                            r=original_run(ctx,layout,plan,cap,move,guard,record,metadata,mode='background',
                                                maximum=maximum,reference=refs[arm][item['id']],audit=audit)
                                            r['cache_boundaries']=boundary.summary(r['decode_steps'])
                                    finally:ctx.resident_audit_record=None
                            r['shared_copy']=engine.validate(r['decode_steps'])
                            if ready is not None:r['all_prefetch_readiness']=ready.finish(r['decode_steps'])
                    if probe is not None:r['diagnostic']=probe.result
                if any(t['layer']==1 for t in r['transfers']):raise ValueError('Resident layer1 was transferred during request')
                for row in r['prediction_events']:
                    want=refs[arm][item['id']][row['step'],row['layer']]
                    if row['candidate']!=want['candidate'] or row['fallback_reason']!=want['fallback_reason'] or set(row['ids'])!=set(want['predicted_experts']):
                        raise ValueError('Prediction differs from own frozen CPU reference')
                if len(r['prediction_events'])!=(0 if arm=='demand' else 25*r['decode_steps']):raise ValueError('Wrong forecast coverage')
                if any(t.get('completion_event_count')!=2 for t in r['transfers']):raise ValueError('Copy-event implementation changed')
                r.update(id=item['id'],method=arm,resident_layer1=True,expert_slots=310)
                return r
            if phase=='smoke':
                for item in items[:2]:
                    for arm in ARMS:
                        p=dest/(item['id'].split(':')[-1]+'_'+arm+'.json.gz')
                        if not p.exists():save(p,one(item,arm,9,True))
                        print(json.dumps(dict(stage=phase,id=item['id'],arm=arm,passed=True)),flush=True)
                count=6
            else:
                for arm in ARMS:save(dest/'warmup'/(arm+'_'+str(int(time.time()))+'.json.gz'),one(items[0],arm,9,audit=True))
                order=list(ARMS);random.Random(17).shuffle(order)
                rounds=3 if phase=='timing' else 1;count=rounds*15
                for n in range(rounds):
                    for j,item in enumerate(items):
                        shift=(n+j)%3
                        for arm in order[shift:]+order[:shift]:
                            p=dest/'requests'/f'{n}_{item["id"].split(":")[-1]}_{arm}.json.gz'
                            if p.exists():continue
                            budget(3<<20);guard();torch.cuda.reset_peak_memory_stats()
                            value=one(item,arm,diagnostic=phase=='diagnose');value['round']=n;save(p,value)
                            done=len(list((dest/'requests').glob('*.json.gz')))
                            atomic_json(ROOT/'progress.json',dict(stage=phase,complete=done,total=count,at=now()))
                            print(json.dumps(dict(stage=phase,complete=done,total=count,arm=arm,request_ms=value['request_ms'])),flush=True)
            assert config()==cfg
            return dict(passed=True,requests=count,resident_layer1=True,slots=310)
        finally:
            try:
                if ctx is not None:close_persistent_slots(ctx)
            finally:guard.stop();atomic_json(dest/'memory.json',dict(sampled_peak=guard.max_device_used_bytes,samples=samples.samples))


def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def report():
    config();trials=[];native={};checks=0;diagnostics=[];copy_rows=[];backlog=[];retry=[];ready_rows=[]
    for p in sorted((ROOT/'timing/requests').glob('*.json.gz')):
        with gzip.open(p,'rt') as f:r=json.load(f)
        assert r['decode_steps']==64
        native.setdefault(r['id'],set()).add((tuple(r['generated_token_ids']),r['stop_reason'],r['native_expert_sha256']))
        copies=[x for x in r['transfers'] if x['phase']=='decode']
        checks+=len(r['prediction_events'])
        trials.append(dict(id=r['id'],round=r['round'],method=r['method'],request_ms=r['request_ms'],
            decode_ms_per_token=r['decode_ms']/r['decode_steps'],prefill_ms=r['prefill_ms'],tail_ms=r['tail_drain_ms'],
            copies=len(copies),demand=sum(x['kind']=='demand' for x in copies),prefetch=sum(x['kind']=='prefetch' for x in copies),
            gpu_peak_allocated=r['gpu_peak_allocated_bytes'],gpu_peak_reserved=r['gpu_peak_reserved_bytes']))
    assert len(trials)==45 and all(len(v)==1 for v in native.values()) and checks==48000
    by_request=[]
    for arm in ARMS:
        for rid in sorted(native):
            part=[r for r in trials if r['id']==rid and r['method']==arm];assert len(part)==3
            by_request.append(dict(id=rid,method=arm,**{k:statistics.mean(r[k] for r in part) for k in trials[0] if k not in ('id','round','method')}))
    summary=[dict(method=arm,**{k:statistics.mean(r[k] for r in by_request if r['method']==arm) for k in by_request[0] if k not in ('id','method')}) for arm in ARMS]
    paired=[]
    for a,b in [('one','demand'),('two','demand'),('two','one')]:
        for metric in ('request_ms','decode_ms_per_token','copies'):
            diffs=[next(r[metric] for r in by_request if r['id']==rid and r['method']==a)-next(r[metric] for r in by_request if r['id']==rid and r['method']==b) for rid in sorted(native)]
            rng=random.Random(17);draws=sorted(statistics.mean(rng.choices(diffs,k=5)) for _ in range(2000))
            paired.append(dict(candidate=a,reference=b,metric=metric,difference=statistics.mean(diffs),low=draws[49],high=draws[1949]))
    for p in sorted((ROOT/'diagnose/requests').glob('*.json.gz')):
        with gzip.open(p,'rt') as f:r=json.load(f)
        d=r['diagnostic'];arm=r['method'];rid=r['id'];ready=r.get('all_prefetch_readiness')
        rows=d['copies'];demands=[x for x in rows if x['kind']=='demand']
        for x in rows:
            out=dict(id=rid,method=arm,**x)
            if x['kind']=='prefetch':
                lo=x.get('gpu_start_cpu_low_ns');hi=x.get('gpu_start_cpu_high_ns')
                out.update(submit_to_gpu_start_low_ms=None if lo is None else (lo-x['submit_ns'])/1e6,
                    submit_to_gpu_start_high_ms=None if hi is None else (hi-x['submit_ns'])/1e6)
                # Same-stream measured intersections show preceding demand
                # activity in the queue; CUDA start/end brackets are not pure DMA.
                if hi is not None:
                    origin=d['clock']['origin_low_ns'];submit_offset=x['submit_ns']-origin
                    occupied=sum(max(0,min(x['gpu_start_offset_ns'],y['gpu_end_offset_ns'])-max(submit_offset,y['gpu_start_offset_ns'])) for y in demands)
                    out['queued_demand_event_brackets_ms']=occupied/1e6
            copy_rows.append(out)
        backlog.extend(dict(id=rid,method=arm,**x) for x in d['prediction_backlog'])
        retry.extend(dict(id=rid,method=arm,observed_retry_span_ms=(x['end_ns']-x['start_ns'])/1e6,**x) for x in d['admission_block_intervals'])
        if ready:
            physical=sum(x['kind']=='prefetch' for x in r['transfers']);assert ready['total']==physical
            ready_rows.extend(dict(id=rid,method=arm,**x) for x in ready['events'])
        diagnostics.append(dict(id=rid,method=arm,physical_copies=len(rows),clock_valid=d['clock']['valid'],
            clock_width_ns=d['clock']['origin_high_ns']-d['clock']['origin_low_ns'],
            predictions_with_demand_inflight=sum(x['unfinished_demand_count']>0 for x in d['prediction_backlog']),
            predictions=len(d['prediction_backlog']),ready=None if ready is None else ready['ready'],
            not_ready=None if ready is None else ready['not_ready']))
    assert len(diagnostics)==15
    for name,rows in [('timing_trials',trials),('timing_by_request',by_request),('timing_summary',summary),('paired',paired),('diagnostic_by_request',diagnostics)]:write(ROOT/'report'/(name+'.csv'),rows)
    # The heterogeneous full copy table uses explicit common columns.
    if copy_rows:
        fields=sorted(set().union(*(r.keys() for r in copy_rows)))
        write(ROOT/'report/copy_timeline.csv',[{k:r.get(k) for k in fields} for r in copy_rows])
    for name,rows in [('prediction_demand_backlog',backlog),('admission_retries',retry),('all_prefetch_readiness',ready_rows)]:
        if rows:write(ROOT/'report'/(name+'.csv'),rows)
    quality=read_json(ROOT/'accuracy/summary.json')['results']
    text=['首层常驻：LRU／提前一层／提前两层','',
        '物理0 dense与物理1全部64专家常驻；总310槽、其余层10/9槽不减。共享计算前移优化应用于全部组。',
        '准确率50题；正式计时固定5题各3轮。旧时间不用于加速率。',
        '方法 | 完整请求ms | decode ms/Token | 按需复制 | 预取复制 | 总复制']
    text += [f"{r['method']} | {r['request_ms']:.3f} | {r['decode_ms_per_token']:.3f} | {r['demand']:.3f} | {r['prefetch']:.3f} | {r['copies']:.3f}" for r in summary]
    text += ['',f"主集2–26：一层Recall {quality['main']['oneahead_recall']:.8%}/exact {quality['main']['oneahead_exact']:.8%}；两层Recall {quality['main']['twoahead_recall']:.8%}/exact {quality['main']['twoahead_exact']:.8%}。",'']
    text += [f"{r['candidate']}-{r['reference']} {r['metric']}: {r['difference']:+.6f},95%CI[{r['low']:+.6f},{r['high']:+.6f}]" for r in paired]
    text += ['', '诊断与正式计时分开：readiness不按Top6选中过滤；CPU Gate前截止和真实Top6 CPU-ready为不同时间点。',
        'admission_retries记录真实失败分支的重试及观察跨度，不是精确连续阻塞墙钟。copy_timeline的GPU Event括号不是纯DMA时间。时钟不可靠时相关字段留空。',
        '初始64专家搬运在setup中单列，不计每请求复制；常驻首层的预热收益与两层预测收益不混用。']
    (ROOT/'report/summary.txt').write_text('\n'.join(text)+'\n')
    return dict(passed=True,formal=45,diagnostic=15,prediction_reference_checks=checks,summary=summary,quality=quality)
