"""Small 2x2 trial of shared compute between native H2D submit and waits."""
from pathlib import Path
from contextlib import contextmanager,nullcontext
import argparse,csv,gzip,json,random,shutil,statistics,time,unittest
from .common import atomic_json,read_json,sha_file,digest,now,check_lease,BusinessBusy

BASE=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/deepseek_shared_copy_overlap_v1')
EX=Path('/opt/moe/data/execution/deepseek_shared_copy_overlap_v1')
MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
PARENT=ROOT.parent/'deepseek_speculating_experts_v1'
FIRST=ROOT.parent/'deepseek_first_layer_prefetch_v1'
ARMS=('lru_serial','lru_overlap','local_serial','local_overlap')
FILES=('moe_am/shared_copy_overlap.py','moe_am/shared_during_copy.py','tests/test_shared_during_copy.py')


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    size=tree_bytes(ROOT)+tree_bytes(EX);total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    if size+additional>128<<20 or total+additional>36<<30 or free-additional<20<<30:
        raise RuntimeError('128MiB/new,36GiB/global,20GiB/free limit reached')
    return dict(new_bytes=size,global_bytes=total,free_bytes=free)


def config():
    parent=read_json(FIRST/'config.json')
    for p,h in parent['sources'].items():
        if sha_file(p)!=h:raise ValueError('Frozen parent changed: '+p)
    value=dict(sources={str(BASE/p):sha_file(BASE/p) for p in FILES},retained_sources=parent['sources'],
        inputs_sha256=sha_file(PARENT/'inputs.json'),revision='604d5664dddd88a0433dbae533b7fe9472482de0',
        arms=ARMS,timing_requests=5,rounds=3,formal=60,seed=17,threads=1,cpu_quota=4,
        method='Current CPU local1..26,unchanged joint retrieval/gamma-only/single prediction',
        change='Native actual expert copies submitted first;shared MLP before compute-stream waits;original expert accumulation/final addition',
        all_ready='Keep native shared position if no actual transfer is outstanding',
        streams=dict(compute=1,H2D=1),slots=256,prefetch_inflight=1,
        gpu_sample_target=13000000000,allocator_limit=11000000000,
        prefill='unchanged',prefetch_cutoff='unchanged CPU Gate-pre-hook',
        status_caveat='New cache acquire snapshots occur at preparation;not identical use-time readiness probes',
        artifact_limit=128<<20,global_limit=36<<30,disk_reserve=20<<30)
    value=json.loads(json.dumps(value));value['identity']=digest(value);p=ROOT/'config.json'
    if p.exists():
        if read_json(p)!=value:raise ValueError('Frozen new trial changed')
    else:
        budget();atomic_json(p,value)
        for name in FILES:
            dest=EX/'source'/value['identity']/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(BASE/name,dest)
    return value


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    old=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with shared.guarded() as guard:guard.RUN_LIMIT=128<<20;yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=old


def save(path,value):
    from .fate_paper_run import save as original
    original(path,value)


def compact(prof,path):
    """No large plaintext Chrome temporary, and no synthetic kernel ranges."""
    import torch
    raw=prof.profiler.kineto_results;events=raw.events();base=raw.trace_start_ns()
    gpu=[e for e in events if e.device_type()==torch.autograd.DeviceType.CUDA]
    linked={e.linked_correlation_id() for e in gpu};rows=[]
    for e in events:
        name=e.name();is_gpu=e.device_type()==torch.autograd.DeviceType.CUDA
        marker=name.startswith('copy_overlap_shared_layer_')
        if not (is_gpu or marker or e.correlation_id() in linked):continue
        if is_gpu:
            cat=('gpu_annotation' if marker else
                 'gpu_memcpy' if name.startswith('Memcpy') else 'gpu_memset' if name.startswith('Memset') else 'kernel')
            pid,tid=0,e.device_resource_id();args={'External id':e.linked_correlation_id(),'stream':tid,'device':e.device_index()}
        else:cat='user_annotation' if marker else 'cpu_op';pid,tid=1,e.start_thread_id();args={'External id':e.correlation_id()}
        rows.append(dict(ph='X',cat=cat,name=name,pid=pid,tid=tid,ts=(e.start_ns()-base)/1000,dur=(e.end_ns()-e.start_ns())/1000,args=args))
    path.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(path,'wt',compresslevel=6) as f:json.dump(dict(traceEvents=rows,compact_export=True),f,separators=(',',':'))
    return dict(raw_events=len(events),retained=len(rows),gpu_events=len(gpu),annotations=sum(r['cat']=='user_annotation' for r in rows))


def measure(lease):
    import torch
    from .cache_ablation_gpu import _apply_precision,load_reference
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .cache_transfer_probe import enforce_device_limit
    from .rolling_shared_observation import gpu_snapshot
    from .layer_ahead_13g import execution
    from .cpu_shared_completion import installed as shared
    from .cpu_background_model import build
    from .cache_ablation_live import run_request,boundary_scope
    from .cpu_executor_system import native_counter_capture
    from .local_prediction_current import prepare_context,installed as current
    from .first_layer_prefetch import first_reference
    from .first_layer_prefetch_live import run as extended_run
    from .cpu_incremental_live_audit import installed as evaluator
    from .five_core_evaluation import load_request_record
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .shared_during_copy import cache_binding,SharedDuringCopies
    _apply_precision(torch)
    sample_file=ROOT/'device_samples.jsonl'
    def sample():
        value=gpu_snapshot(lease)
        with sample_file.open('a') as f:f.write(json.dumps(dict(at=now(),sample=value),separators=(',',':'))+'\n')
        return value
    samples=DeviceSamples(sample,maximum=500000)
    guard=SampledMemoryGuard(samples,enforce_device_limit,lease,fault_path=ROOT/'memory_fault.json').start()
    ctx=None
    with cache_binding():
        try:
            start=time.perf_counter()
            with execution('l1',torch),shared():
                ctx,layout,plan,cap,move,records,prepared,setup=build(dict(model_path=str(MODEL),mode='background',lease_path=lease),guard)
            ctx.layout,ctx.records,ctx.prepared=layout,records,prepared;prepare_context(ctx)
            setup.update(model_history_setup_seconds=time.perf_counter()-start,extra_compute_streams=0,extra_expert_slots=0)
            atomic_json(ROOT/'setup.json',setup)
            items=read_json(PARENT/'inputs.json')['requests'];refs={i['id']:{**load_reference(i),**first_reference(i['id'])} for i in items}
            engine=SharedDuringCopies(torch,ctx.model,ctx.modules,ctx.model_stream)
            def one(item,arm,maximum=65,audit=False,profile=False):
                check_lease(lease);guard();rid=item['id'];record,metadata=prepared[rid];record=load_request_record(record)
                local=arm.startswith('local');overlap=arm.endswith('overlap')
                with native_counter_capture(),execution('l1' if local else 'demand',torch),shared():
                    with (engine.installed(audit=audit,profile=profile) if overlap else nullcontext()):
                        if local:
                            with current(ctx),evaluator(record,enabled=audit),boundary_scope(ctx,no_reuse=False) as tracker:
                                ctx.first_audit_record=record if audit else None
                                try:r=extended_run(ctx,layout,plan,cap,move,guard,record,metadata,mode='background',maximum=maximum,reference=refs[rid],audit=audit)
                                finally:ctx.first_audit_record=None
                                r['cache_reuse_audit']=tracker.summary(r['decode_steps'])
                        else:r=run_request(ctx,layout,plan,cap,move,guard,record,metadata,arm='lru_demand',maximum=maximum,audit=audit)
                r['shared_overlap']=engine.validate(r['decode_steps']) if overlap else dict(enabled=False)
                if local:
                    for row in r['prediction_events']:
                        want=refs[rid][row['step'],row['layer']]
                        if row['candidate']!=want['candidate'] or row['fallback_reason']!=want['fallback_reason'] or set(row['ids'])!=set(want['predicted_experts']):raise ValueError('Original CPU prediction changed')
                    if len(r['prediction_events'])!=r['decode_steps']*26:raise ValueError('Prediction count changed')
                r.update(id=rid,method=arm);return r
            for item in items[:2]:
                for arm in ARMS:
                    p=ROOT/'smoke'/f'{item["id"].split(":")[-1]}_{arm}.json.gz'
                    if not p.exists():save(p,one(item,arm,9,True))
                    print(json.dumps(dict(stage='smoke',id=item['id'],method=arm,passed=True)),flush=True)
            for arm in ARMS:save(ROOT/'warmup'/f'{arm}_{int(time.time())}.json.gz',one(items[0],arm,9))
            order=list(ARMS);random.Random(17).shuffle(order)
            trials=[(n,item,arm) for n in range(3) for j,item in enumerate(items) for arm in order[(j+n)%4:]+order[:(j+n)%4]]
            for index,(n,item,arm) in enumerate(trials):
                p=ROOT/'timing'/f'{n}_{item["id"].split(":")[-1]}_{arm}.json.gz'
                if p.exists():continue
                budget(3<<20);guard();torch.cuda.reset_peak_memory_stats()
                r=one(item,arm);r.update(round=n,index=index);save(p,r)
                atomic_json(ROOT/'progress.json',dict(stage='timing',complete=index+1,total=60,at=now()))
                print(json.dumps(dict(stage='timing',complete=index+1,total=60,method=arm,request_ms=r['request_ms'])),flush=True)
            for arm in ('local_serial','local_overlap'):
                p=ROOT/'profile'/(arm+'.json.gz')
                if p.exists():continue
                budget(8<<20)
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:r=one(items[0],arm,9,profile=True)
                export=compact(prof,p);save(ROOT/'profile'/(arm+'_request.json.gz'),r)
                atomic_json(ROOT/'profile'/(arm+'_export.json'),export)
            return dict(passed=True,formal=60,smokes=8,profile_requests=2)
        finally:
            try:
                if ctx is not None:close_persistent_slots(ctx)
            finally:
                guard.stop();atomic_json(ROOT/'memory.json',dict(sampled_peak=guard.max_device_used_bytes,samples=samples.samples))


def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def report():
    rows=[]
    for p in sorted((ROOT/'timing').glob('*.json.gz')):
        with gzip.open(p,'rt') as f:r=json.load(f)
        copies=[e for e in r['transfers'] if e['phase']=='decode'];stats=r['shared_overlap']
        rows.append(dict(id=r['id'],round=r['round'],method=r['method'],request_ms=r['request_ms'],
            decode_ms_per_token=r['decode_ms']/r['decode_steps'],prefill_ms=r['prefill_ms'],tail_ms=r['tail_drain_ms'],
            copies=len(copies),demand=sum(e['kind']=='demand' for e in copies),prefetch=sum(e['kind']=='prefetch' for e in copies),
            early_shared_calls=stats.get('shared_moved_before_wait',0),GPU_peak=r['gpu_peak_allocated_bytes'],GPU_allocated=r['gpu_allocated_bytes'],GPU_reserved=r['gpu_reserved_bytes']))
    if len(rows)!=60:raise ValueError('Incomplete formal2x2')
    per=[]
    for arm in ARMS:
        for rid in sorted({r['id'] for r in rows}):
            part=[r for r in rows if r['method']==arm and r['id']==rid]
            if len(part)!=3:raise ValueError('Unbalanced rounds')
            per.append(dict(id=rid,method=arm,**{k:statistics.mean(r[k] for r in part) for k in rows[0] if k not in ('id','round','method')}))
    summaries=[dict(method=arm,**{k:statistics.mean(r[k] for r in per if r['method']==arm) for k in per[0] if k not in ('id','method')}) for arm in ARMS]
    paired=[]
    for a,b in [('lru_overlap','lru_serial'),('local_overlap','local_serial'),('local_overlap','lru_overlap'),('local_overlap','lru_serial')]:
        for metric in ('request_ms','decode_ms_per_token','copies'):
            ds=[next(r[metric] for r in per if r['id']==rid and r['method']==a)-next(r[metric] for r in per if r['id']==rid and r['method']==b) for rid in sorted({r['id'] for r in per})]
            rng=random.Random(17);bs=sorted(statistics.mean(rng.choices(ds,k=5)) for _ in range(2000))
            paired.append(dict(candidate=a,reference=b,metric=metric,difference=statistics.mean(ds),low=bs[49],high=bs[1949]))
    for name,data in [('trials',rows),('by_request',per),('summary',summaries),('paired',paired)]:write(ROOT/'report'/(name+'.csv'),data)
    text=['先提交真实专家复制，再计算共享分支：小规模同轮2x2','',
        'DeepSeek/BF16/固定5题各3轮/当前CPU local1..26/256分层LRU/13GB采样目标。',
        '只有一个模型计算流和一个H2D流；预取和截止规则不变。真实Top6缺失权重先提交，再计算一次共享分支，再逐专家等待并执行；全ready保持原共享计算时点。',
        '方法 | 请求ms | decode ms/Token | 总复制 | 按需 | 预取 | 前移共享/请求']
    text += [f"{r['method']} | {r['request_ms']:.3f} | {r['decode_ms_per_token']:.3f} | {r['copies']:.3f} | {r['demand']:.3f} | {r['prefetch']:.3f} | {r['early_shared_calls']:.1f}" for r in summaries]
    text += ['','配对差值与95%请求bootstrap区间，2000次/seed17：']
    text += [f"{r['candidate']} - {r['reference']} {r['metric']}: {r['difference']:+.6f} [{r['low']:+.6f},{r['high']:+.6f}]" for r in paired]
    text += ['','同一请求先平均3轮，再5题等权。区间只描述本机固定5题，不是15题独立样本。',
        'cache acquire提前，所以ready/inflight状态不是与旧版完全相同的使用时点；物理复制与完整请求可比较。',
        '诊断trace单独采集，不混入正式耗时。显存、源码、阶段退出与释放收据均保留。',
        '查看：python3 -m moe_am.shared_copy_overlap status；当前完成目录不重跑科学请求。']
    (ROOT/'report/summary.txt').write_text('\n'.join(text)+'\n')
    return dict(passed=True,formal=60,summary=summaries)


def worker(phase,lease):
    import torch
    torch.set_num_threads(1);cfg=config();check_lease(lease)
    if phase=='prepare':
        tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_shared_during_copy'))
        if not tests.wasSuccessful() or tests.skipped or torch.cuda.is_initialized():raise RuntimeError('CPU contracts failed')
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            with torch.profiler.record_function('copy_overlap_shared_layer_1'):torch.arange(4).sum()
        export=compact(prof,ROOT/'CPU_export_contract.json.gz')
        if export['annotations']!=1 or torch.cuda.is_initialized():raise RuntimeError('Compact trace contract failed')
        value=dict(passed=True,tests=tests.testsRun,cuda_initialized=False,resources=budget())
    elif phase=='measure':value=measure(lease)
    else:value=report()
    if config()!=cfg:raise ValueError('Source changed during stage')
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=value,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .qwen36_exit_control import exit_race_control
    from .speculating_experts import usable
    cfg=config();gpu=phase=='measure';out=ROOT/'phases'/(phase+'.json');seal=ROOT/'receipts'/(phase+'.json')
    if seal.exists():return
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL);argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.shared_copy_overlap',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                previous=set((EX/'guard/attempts').glob('shared-copy-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_race_control():attempt=guard.run_gpu_container(monitor,argv,label='shared-copy-'+phase)
                    else:attempt=run_cpu_container(monitor,argv,label='shared-copy-'+phase)
                    break
                except (BusinessBusy,RuntimeError) as error:
                    new=set((EX/'guard/attempts').glob('shared-copy-'+phase+'_*'))-previous
                    accepted=[p for p in new if out.exists() and usable(p,gpu)]
                    if len(accepted)==1:attempt=accepted[0];break
                    if isinstance(error,BusinessBusy):monitor.rearm();continue
                    raise
    if not usable(attempt,gpu):raise RuntimeError('Worker release is unverified')
    atomic_json(seal,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),output_sha256=sha_file(out)))


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','measure','report','run','status'));p.add_argument('--worker',action='store_true');p.add_argument('--lease-path');a=p.parse_args()
    if a.worker:worker(a.command,a.lease_path)
    elif a.command=='status' or (a.command=='run' and (ROOT/'complete.json').exists()):
        path=ROOT/'complete.json' if (ROOT/'complete.json').exists() else ROOT/'progress.json'
        print(json.dumps(read_json(path) if path.exists() else dict(phase='not_started')))
    elif a.command=='run':
        for phase in ('prepare','measure','report'):launch(phase)
        atomic_json(ROOT/'complete.json',dict(passed=True,identity=config()['identity'],resources=budget(),automatic_resume=False,at=now()))
    else:launch(a.command)


if __name__=='__main__':main()
