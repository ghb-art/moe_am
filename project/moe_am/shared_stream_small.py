"""Three-arm, same-round pilot: LRU, serial local1..26, dual-stream local."""
from pathlib import Path
from contextlib import contextmanager
import argparse, csv, gzip, json, random, shutil, statistics, time, unittest
from .common import atomic_json, read_json, sha_file, digest, now, check_lease, BusinessBusy

BASE=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/deepseek_shared_stream_small_v1')
EX=Path('/opt/moe/data/execution/deepseek_shared_stream_small_v1')
MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
PARENT=ROOT.parent/'deepseek_speculating_experts_v1'
FIRST=ROOT.parent/'deepseek_first_layer_prefetch_v1'
ARMS=('lru','local_serial','local_dual_stream')
FILES=('moe_am/shared_stream_small.py','moe_am/shared_branch_stream.py','tests/test_shared_branch_stream.py')


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    size=tree_bytes(ROOT)+tree_bytes(EX)
    total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    if size+additional>128<<20 or total+additional>36<<30 or free-additional<20<<30:
        raise RuntimeError('128MiB/new,36GiB/global,20GiB/free storage limit reached')
    return dict(new_bytes=size,global_bytes=total,free_bytes=free)


def config():
    parent=read_json(FIRST/'config.json')
    for p,h in parent['sources'].items():
        if sha_file(p)!=h:raise ValueError('Retained first-layer source changed: '+p)
    cfg=dict(sources={str(BASE/p):sha_file(BASE/p) for p in FILES},
        retained_sources=parent['sources'], canonical_source_sha256=sha_file(BASE/'moe_am/local_prediction_current.py'),
        parent_first_config_sha256=sha_file(FIRST/'config.json'),
        first_accuracy_sha256=sha_file(FIRST/'accuracy/complete.json'),
        inputs_sha256=sha_file(PARENT/'inputs.json'),
        revision='604d5664dddd88a0433dbae533b7fe9472482de0',
        arms=ARMS,requests=5,rounds=3,formal=45,seed=17,threads=1,cpu_quota=4,
        precision='retained BF16/native/eager and TF32/reduction flags',
        predictor='unchanged current CPU local1..26, joint,gamma-only,single forecast',
        only_change='shared MLP runs on auxiliary compute stream; native forward and final addition unchanged',
        prefill='native serial; auxiliary stream only real decode',
        slots=256,gpu_sample_limit=13000000000,allocator_limit=11000000000,
        H2D_streams=1,prefetch_inflight_limit=1,cutoff='unchanged retained CPU Gate-pre-hook',
        artifact_limit=128<<20,global_limit=36<<30,disk_reserve=20<<30,
        common_resources='one same worker, same persistent slots/history/event pool; serial controls not minimum-memory deployment')
    cfg=json.loads(json.dumps(cfg));cfg['identity']=digest(cfg)
    path=ROOT/'config.json'
    if path.exists():
        if read_json(path)!=cfg:raise ValueError('Pilot frozen source changed')
    else:
        budget();ROOT.mkdir(parents=True,exist_ok=True);EX.mkdir(parents=True,exist_ok=True)
        for name in FILES:
            dest=EX/'source'/cfg['identity']/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(BASE/name,dest)
        atomic_json(path,cfg)
    return cfg


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    old=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with shared.guarded() as guard:guard.RUN_LIMIT=128<<20;yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=old


def save(path,data):
    from .fate_paper_run import save as original
    original(path,data)


def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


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
    from .cpu_incremental_live_audit import installed as audit_scope
    from .five_core_evaluation import load_request_record
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .shared_branch_stream import SharedBranchStream
    _apply_precision(torch)
    samples=DeviceSamples(lambda:gpu_snapshot(lease),maximum=500000)
    guard=SampledMemoryGuard(samples,enforce_device_limit,lease,fault_path=ROOT/'memory_fault.json').start()
    ctx=engine=None
    try:
        started=time.perf_counter()
        with execution('l1',torch),shared():
            ctx,layout,plan,cap,move,records,prepared,setup=build(dict(model_path=str(MODEL),mode='background',lease_path=lease),guard)
        ctx.layout,ctx.records,ctx.prepared=layout,records,prepared
        prepare_context(ctx)
        engine=SharedBranchStream(torch,ctx.model,ctx.modules,ctx.model_stream)
        setup.update(model_history_pool_setup_seconds=time.perf_counter()-started,
            shared_stream=int(engine.S.cuda_stream),model_stream=int(ctx.model_stream.cuda_stream),
            first_index_bytes=ctx.first_history.storage_bytes(),extra_shared_event_capacity=3328)
        atomic_json(ROOT/'setup.json',setup)
        items=read_json(PARENT/'inputs.json')['requests']
        references={item['id']:{**load_reference(item),**first_reference(item['id'])} for item in items}

        def one(item,arm,maximum=65,audit=False,profile=False):
            check_lease(lease);guard()
            rid=item['id'];record,metadata=prepared[rid];record=load_request_record(record)
            transition=time.perf_counter_ns()
            engine.begin(arm=='local_dual_stream',audit=audit,profile=profile)
            transition_ms=(time.perf_counter_ns()-transition)/1e6
            with native_counter_capture(),execution('demand' if arm=='lru' else 'l1',torch),shared():
                if arm=='lru':
                    result=run_request(ctx,layout,plan,cap,move,guard,record,metadata,arm='lru_demand',maximum=maximum,audit=audit)
                else:
                    with current(ctx),audit_scope(record,enabled=audit),boundary_scope(ctx,no_reuse=False) as tracker:
                        ctx.first_audit_record=record if audit else None
                        try:
                            result=extended_run(ctx,layout,plan,cap,move,guard,record,metadata,
                                mode='background',maximum=maximum,reference=references[rid],audit=audit)
                        finally:ctx.first_audit_record=None
                        result['cache_reuse_audit']=tracker.summary(result['decode_steps'])
            result['shared_stream']=engine.finish(result['decode_steps'])
            result.update(id=rid,method=arm,method_transition_ms=transition_ms)
            # Every actual shared GPU output is joined into M before the
            # unchanged MoE sum; normal request M.synchronize includes it.
            if arm!='lru':
                for row in result['prediction_events']:
                    wanted=references[rid][row['step'],row['layer']]
                    if (row['candidate']!=wanted['candidate'] or row['fallback_reason']!=wanted['fallback_reason']
                            or set(row['ids'])!=set(wanted['predicted_experts'])):
                        raise ValueError('Stream change altered CPU prediction')
                if len(result['prediction_events'])!=result['decode_steps']*26:
                    raise ValueError('Incorrect current-method forecast count')
            if audit and arm=='local_dual_stream' and engine.checks!=result['decode_steps']*26:
                raise ValueError('Incomplete direct shared-output bitwise check')
            return result

        for item in items[:2]:
            for arm in ARMS:
                path=ROOT/'smoke'/f'{item["id"].split(":")[-1]}_{arm}.json.gz'
                if not path.exists():save(path,one(item,arm,9,True))
                print(json.dumps(dict(stage='smoke',id=item['id'],method=arm,passed=True)),flush=True)
        for arm in ARMS:
            # Always rewarm in every fresh worker; old committed trials are
            # reused but never assumed to warm a new process.
            warm=one(items[0],arm,9)
            save(ROOT/'warmup'/f'{arm}_{int(time.time())}.json.gz',warm)
        order=list(ARMS);random.Random(17).shuffle(order)
        trials=[(n,item,arm) for n in range(3) for j,item in enumerate(items)
                for arm in order[(j+n)%3:]+order[:(j+n)%3]]
        for i,(n,item,arm) in enumerate(trials):
            path=ROOT/'timing'/f'{n}_{item["id"].split(":")[-1]}_{arm}.json.gz'
            if path.exists():continue
            budget(3<<20);guard();torch.cuda.reset_peak_memory_stats()
            result=one(item,arm);result.update(round=n,index=i)
            save(path,result);atomic_json(ROOT/'progress.json',dict(stage='timing',complete=i+1,total=45,at=now()))
            print(json.dumps(dict(stage='timing',complete=i+1,total=45,method=arm,request_ms=result['request_ms'])),flush=True)
        for arm in ('local_serial','local_dual_stream'):
            path=ROOT/'profile'/(arm+'.json.gz')
            if path.exists():continue
            budget(24<<20);path.parent.mkdir(parents=True,exist_ok=True)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                diagnostic=one(items[0],arm,9,profile=True)
            temporary=path.with_suffix('.partial.json');prof.export_chrome_trace(str(temporary))
            with temporary.open('rb') as src,gzip.open(path,'wb') as dest:shutil.copyfileobj(src,dest)
            temporary.unlink();save(ROOT/'profile'/(arm+'_request.json.gz'),diagnostic)
        return dict(passed=True,formal=45,smokes=6,profile_requests=2)
    finally:
        try:
            if engine is not None:engine.close()
            if ctx is not None:close_persistent_slots(ctx)
        finally:
            guard.stop();atomic_json(ROOT/'memory.json',dict(sampled_peak=guard.max_device_used_bytes,samples=samples.samples))


def report():
    rows=[]
    for p in sorted((ROOT/'timing').glob('*.json.gz')):
        with gzip.open(p,'rt') as f:r=json.load(f)
        copies=[x for x in r['transfers'] if x['phase']=='decode']
        rows.append(dict(id=r['id'],round=r['round'],method=r['method'],request_ms=r['request_ms'],
            decode_ms_per_token=r['decode_ms']/r['decode_steps'],prefill_ms=r['prefill_ms'],
            tail_ms=r['tail_drain_ms'],copies=len(copies),demand=sum(x['kind']=='demand' for x in copies),
            prefetch=sum(x['kind']=='prefetch' for x in copies),decode_steps=r['decode_steps'],
            shared_calls=r['shared_stream']['shared_decode_calls'],
            GPU_allocated=r['gpu_allocated_bytes'],GPU_reserved=r['gpu_reserved_bytes'],GPU_peak=r['gpu_peak_allocated_bytes']))
    if len(rows)!=45:raise ValueError('Incomplete formal pilot')
    by_request=[]
    for arm in ARMS:
        for rid in sorted({r['id'] for r in rows}):
            part=[r for r in rows if r['method']==arm and r['id']==rid]
            if len(part)!=3:raise ValueError('Unbalanced request rounds')
            by_request.append(dict(id=rid,method=arm,**{k:statistics.mean(r[k] for r in part) for k in rows[0] if k not in ('id','method','round')}))
    summary=[dict(method=arm,**{k:statistics.mean(r[k] for r in by_request if r['method']==arm) for k in by_request[0] if k not in ('id','method')}) for arm in ARMS]
    paired=[]
    for a,b in [('local_dual_stream','local_serial'),('local_dual_stream','lru'),('local_serial','lru')]:
        for metric in ('request_ms','decode_ms_per_token','copies'):
            diffs=[next(r[metric] for r in by_request if r['id']==rid and r['method']==a)-next(r[metric] for r in by_request if r['id']==rid and r['method']==b) for rid in sorted({r['id'] for r in by_request})]
            rng=random.Random(17);boot=sorted(statistics.mean(rng.choices(diffs,k=5)) for _ in range(2000))
            paired.append(dict(candidate=a,reference=b,metric=metric,difference=statistics.mean(diffs),low=boot[49],high=boot[1949],requests=5,bootstrap=2000))
    write(ROOT/'report/trials.csv',rows);write(ROOT/'report/by_request.csv',by_request)
    write(ROOT/'report/summary.csv',summary);write(ROOT/'report/paired.csv',paired)
    text=['共享与路由分支双GPU计算流：同轮小规模实验','',
        '固定DeepSeek-V2-Lite/BF16/13GB采样目标/256分层LRU槽/CPU local1..26。5题各3轮，共45次；不是15道独立题。',
        '仅decode共享MLP改用单独计算流；原生forward、路由、专家累加和最终相加顺序不变。H2D、预取限额与CPU Gate-pre-hook截止均未修改。',
        '所有组同worker、同资源；模式切换/建库/池初始化在请求计时外，单列；请求计时包含所有分支GPU工作及原有尾排空。','',
        '方法 | 请求ms | decode ms/Token | 总复制 | 按需 | 预取']
    text += [f"{r['method']} | {r['request_ms']:.3f} | {r['decode_ms_per_token']:.3f} | {r['copies']:.3f} | {r['demand']:.3f} | {r['prefetch']:.3f}" for r in summary]
    text += ['','配对差值，正数为更慢；整请求2000次bootstrap/seed17：']
    text += [f"{r['candidate']} - {r['reference']} {r['metric']}: {r['difference']:.6f} [{r['low']:.6f},{r['high']:.6f}]" for r in paired]
    text += ['','profile为独立8decode诊断，不能替代正式耗时。共享分支在独立流提交，并不自动证明实际计算kernel重叠；需核对trace。',
        '显存、初始化与源码收据见memory.json/setup.json/config.json。当前36GiB结果预算和20GiB空闲保护保持不变。',
        '复现：python3 -m moe_am.shared_stream_small run；已提交请求按收据复用。']
    (ROOT/'report/summary.txt').write_text('\n'.join(text)+'\n')
    return dict(passed=True,trials=45,summary=summary)


def worker(phase,lease):
    import torch
    torch.set_num_threads(1);cfg=config();check_lease(lease)
    if phase=='prepare':
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_shared_branch_stream'))
        if not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized():raise RuntimeError('CPU dependency contracts failed')
        value=dict(passed=True,tests=result.testsRun,cuda_initialized=False,resources=budget())
    elif phase=='measure':value=measure(lease)
    else:value=report()
    if config()!=cfg:raise ValueError('Frozen pilot changed')
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=value,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .qwen36_exit_control import exit_race_control
    from .speculating_experts import usable
    cfg=config();out=ROOT/'phases'/(phase+'.json');seal=ROOT/'receipts'/(phase+'.json');gpu=phase=='measure'
    if seal.exists():
        if read_json(seal)['output_sha256']!=sha_file(out):raise ValueError('Pilot stage seal mismatch')
        return
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.shared_stream_small',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                atomic_json(ROOT/'status.json',dict(phase='waiting_'+phase,at=now(),automatic_resume=False))
                previous=set((EX/'guard/attempts').glob('shared-stream-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_race_control():attempt=guard.run_gpu_container(monitor,argv,label='shared-stream-'+phase)
                    else:attempt=run_cpu_container(monitor,argv,label='shared-stream-'+phase)
                    break
                except (BusinessBusy,RuntimeError) as error:
                    created=set((EX/'guard/attempts').glob('shared-stream-'+phase+'_*'))-previous
                    accepted=[p for p in created if out.exists() and usable(p,gpu)]
                    if len(accepted)==1:attempt=accepted[0];break
                    if isinstance(error,BusinessBusy):monitor.rearm();continue
                    raise
    if not usable(attempt,gpu):raise RuntimeError('Worker release not verified')
    atomic_json(seal,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),output_sha256=sha_file(out),terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json')))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','measure','report','run','status'))
    parser.add_argument('--worker',action='store_true');parser.add_argument('--lease-path');args=parser.parse_args()
    if args.worker:worker(args.command,args.lease_path)
    elif args.command=='status':
        print(json.dumps(read_json(ROOT/'progress.json') if (ROOT/'progress.json').exists() else read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else dict(phase='not_started')))
    elif args.command=='run':
        for phase in ('prepare','measure','report'):launch(phase)
        atomic_json(ROOT/'complete.json',dict(passed=True,identity=config()['identity'],resources=budget(),automatic_resume=False,at=now()))
        atomic_json(ROOT/'status.json',dict(phase='complete',automatic_resume=False,at=now()))
    else:launch(args.command)


if __name__=='__main__':main()
