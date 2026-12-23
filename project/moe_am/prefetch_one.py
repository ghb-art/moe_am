"""Fixed-five, demand/original/one-copy comparison; diagnostics separate."""
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import argparse,csv,gzip,json,random,shutil,statistics,unittest
from .common import atomic_json,read_json,sha_file,digest,check_lease,now,BusinessBusy

BASE=Path('/opt/moe/project');ROOT=Path('/opt/moe/data/results/deepseek_prefetch_one_v1')
EX=Path('/opt/moe/data/execution/deepseek_prefetch_one_v1')
OLD=ROOT.parent/'deepseek_cache_reuse_ablation_v1'
DIAG=ROOT.parent/'deepseek_prefetch_readiness_v1'
MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
ARMS=('lru_demand','lru_prefetch','limited_prefetch')
PHASES=('prepare','timing','diagnostic','report');CAP=128<<20


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    size=tree_bytes(ROOT)+tree_bytes(EX);total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage(ROOT if ROOT.exists()else ROOT.parent).free
    if size+additional>CAP or total+additional>36<<30 or free-additional<20<<30:raise RuntimeError('One-copy experiment storage reserve reached')
    return dict(new_bytes=size,global_bytes=total,free_bytes=free)


def freeze():
    from .cache_ablation import freeze as parent
    from .prefetch_readiness import freeze as diag_parent
    p,d=parent(),diag_parent()
    files=[BASE/'moe_am'/('prefetch_one'+s+'.py')for s in ('','_policy','_report')]+[BASE/'tests/test_prefetch_one.py']
    value=dict(sources={str(x):sha_file(x)for x in files},parent_identity=p['identity'],diagnostic_identity=d['identity'],
        old_complete_sha256=sha_file(OLD/'final_complete.json'),diagnostic_complete_sha256=sha_file(DIAG/'final_complete.json'),
        model_revision='604d5664dddd88a0433dbae533b7fe9472482de0',arms=list(ARMS),requests=5,rounds=3,
        prediction='Original single-layer CPU joint retrieval, gamma-only, unchanged full50 history',
        priority='Original arbiter expert-ID ascending; skip ready/inflight before first missing',
        limit='At most one successful speculative copy per actual decode token and target layer',
        demand_first=True,expert_slots=256,GPU_sample_target_bytes=13000000000,threads=1,
        timing_trials=45,diagnostic_trials=30,diagnostic_separate=True,seed=17,
        warmup='Each arm8decode audited, then cold logical cache for formal requests',
        retention='Lower paired mean decode than demand LRU and95%request-bootstrap upper bound below0')
    value['identity']=digest(value);p=ROOT/'config.json'
    if p.exists():
        if read_json(p)!=value:raise RuntimeError('Frozen one-copy source identity changed')
    else:
        ROOT.mkdir(parents=True,exist_ok=True);EX.mkdir(parents=True,exist_ok=True)
        for x in files:
            out=EX/'source'/value['identity']/x.relative_to(BASE);out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(x,out)
        atomic_json(p,value)
    return value


def quantile(values,p):
    x=sorted(values);s=(len(x)-1)*p;i=int(s)
    return x[i]+(x[min(i+1,len(x)-1)]-x[i])*(s-i)


def precheck(lease):
    out=ROOT/'precheck';out.mkdir(exist_ok=True);inputs={};inventories=[];copy_ids=set()
    with gzip.open(out/'copy_inventory.csv.gz','wt')as stream:
        writer=csv.writer(stream);writer.writerow(('campaign','trial','copy_id','physical_ordinal','step','layer','expert'))
        for root,label in ((OLD,'timing'),(DIAG,'readiness_diagnostic')):
            identity=read_json(root/'config.json')['identity'];total=0;per=[]
            for p in sorted((root/'gpu/pilot').glob('round*/lru_prefetch/*/events.json.gz')):
                check_lease(lease);raw=read_json(p.parent/'trial.json');proof=read_json(p.parent/'complete.json')
                h=sha_file(p)
                if h!=proof['events_sha256'] or sha_file(p.parent/'trial.json')!=proof['trial_sha256']:raise RuntimeError('Precheck source changed')
                inputs[str(p)]=h;detail=json.load(gzip.open(p,'rt'));n=0
                for index,t in enumerate(detail['transfers']):
                    if t['kind']!='prefetch' or t['phase']!='decode':continue
                    uid=digest((identity,h,index));assert uid not in copy_ids;copy_ids.add(uid)
                    writer.writerow((label,str(p),uid,index,t['step'],t['layer'],t['expert']));n+=1
                starts=sum(a=='started'for e in detail['gate_events']for a in e['actions'].values())
                if starts!=n:raise RuntimeError('Physical/logical start reconciliation failed')
                per.append(dict(request_id=raw['request_id'],round=raw['round'],copies=n));total+=n
            if len(per)!=15:raise RuntimeError('Expected15 prior runs in each independent batch')
            phase='pilot'if root==OLD else'measure';receipt=read_json(root/'receipts'/(phase+'.json'))
            terminal=read_json(Path(receipt['attempt'])/'terminal.json')
            inventories.append(dict(campaign=label,identity=identity,trials=15,total_copies=total,
                copies_per_request=total/15,started_at=terminal['StartedAt'],finished_at=terminal['FinishedAt'],by_request_round=per))
    if inventories[0]['identity']==inventories[1]['identity']:raise RuntimeError('Expected distinct actual campaigns')
    reference_path=ROOT.parent/'deepseek_13gb_transfer_probe_v1/h2d_transfer_probe/summary.json'
    reference=read_json(reference_path);inputs[str(reference_path)]=sha_file(reference_path)
    if not reference['passed']or reference['expert_bytes']!=17301504:raise RuntimeError('Invalid isolated transfer reference')
    baseline=next(x for x in reference['warm_summary']if x['memory']=='pinned'and x['mode']=='one_expert')
    by_ready={True:[],False:[]};headroom=[];never_started=0
    for p in sorted((DIAG/'gpu/pilot').glob('round*/lru_prefetch/*/trial.json')):
        check_lease(lease);raw=read_json(p);detail=json.load(gzip.open(p.parent/'events.json.gz','rt'))
        copies={(t['step'],t['layer'],t['expert']):t for t in detail['transfers']if t['kind']=='prefetch'and t['phase']=='decode'}
        never_started+=sum(a=='deadline_before_start'for e in detail['gate_events']for a in e['actions'].values())
        for e in raw['readiness']['events']:
            t=copies[e['step'],e['layer'],e['expert']];remaining=(e['checkpoint_ns']-t['submit_ns'])/1e6
            by_ready[e['ready']].append(remaining)
            headroom.append(dict(request_id=raw['request_id'],round=raw['round'],step=e['step'],layer=e['layer'],expert=e['expert'],
                ready=e['ready'],submit_to_need_ms=remaining,actual_GPU_copy_start_ms=None))
    with (out/'headroom.csv').open('w',newline='')as stream:
        writer=csv.DictWriter(stream,fieldnames=list(headroom[0]));writer.writeheader();writer.writerows(headroom)
    distributions={str(k):dict(n=len(v),mean=statistics.mean(v),p50=statistics.median(v),p95=quantile(v,.95),
        fraction_below_historical_idle_GPU_p50=sum(t<baseline['gpu_ms']['p50']for t in v)/len(v))for k,v in by_ready.items()}
    result=dict(passed=True,at=now(),inventories=inventories,net_difference=inventories[0]['total_copies']-inventories[1]['total_copies'],
        distinct_batches_not_missing_copies=True,physical_copy_ids=len(copy_ids),never_started_intentions_separate=never_started,
        headroom=distributions,historical_idle_reference=baseline,reference_geometry=reference['transfer_geometry'],
        limitations='Historical reference is same payload/device but not identical real two-tensor geometry. Submit-to-demand is not actual DMA start-to-end. No forced queue/DMA decomposition.',inputs=inputs)
    atomic_json(out/'complete.json',result);return result


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    old=shared.ROOT,shared.EXECUTION,shared.space;shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with shared.guarded()as guard:guard.RUN_LIMIT=CAP;yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=old


def gpu_measure(job,guard):
    from contextlib import nullcontext
    from . import cache_ablation_gpu as gpu,cache_ablation_live as live
    from .prefetch_one_policy import installed as cap
    from .prefetch_ready_probe import installed as probe
    phase=job['phase'];arms=ARMS if phase=='timing'else ARMS[1:]
    saved=(gpu.ROOT,gpu.ARMS,gpu.plan,live.ARMS,live.run_request)
    old_live=live.run_request
    def plan(ids,stage):
        order=list(arms);random.Random(17).shuffle(order)
        return [(n,rid,a)for n in range(3)for i,rid in enumerate(ids)
                for a in order[(i+n)%len(order):]+order[:(i+n)%len(order)]]
    def run_request(ctx,*args,**kwargs):
        warm=kwargs['maximum']==9
        if warm:kwargs['audit']=True
        observation=None
        with cap(kwargs['arm']=='limited_prefetch'):
            with probe(ctx)if phase=='diagnostic'else nullcontext()as recorder:
                result=old_live(ctx,*args,**kwargs)
                if recorder is not None:observation=recorder.finish(result['decode_steps'])
        if observation is not None:
            copies=[t for t in result['transfers']if t['kind']=='prefetch'and t['phase']=='decode']
            if len(copies)!=observation['total']or {(t['step'],t['layer'],t['expert'])for t in copies}!={(e['step'],e['layer'],e['expert'])for e in observation['events']}:
                raise RuntimeError('Diagnostic denominator differs from physical copies')
            result['readiness']=observation
        copies=Counter((t['step'],t['layer'])for t in result['transfers']if t['kind']=='prefetch'and t['phase']=='decode')
        if kwargs['arm']=='limited_prefetch'and any(n>1 for n in copies.values()):raise RuntimeError('One-copy cap violated')
        result['policy_cap']=1 if kwargs['arm']=='limited_prefetch'else None
        result['measurement_kind']=phase
        if warm:atomic_json(ROOT/phase/('warmup_'+kwargs['arm']+'.json'),dict(passed=True,decode_steps=result['decode_steps'],
            prediction_state_checks=result['audit_checks'],native_generation_verified=result['native_generation_verified']))
        return result
    gpu.ROOT,gpu.ARMS,gpu.plan,live.ARMS,live.run_request=ROOT/phase,arms,plan,ARMS,run_request
    try:return gpu.run(dict(job,stage='pilot'),guard)
    finally:gpu.ROOT,gpu.ARMS,gpu.plan,live.ARMS,live.run_request=saved


def worker(phase,lease):
    import torch
    torch.set_num_threads(1);cfg=freeze();check_lease(lease);budget(8<<20)
    if phase=='prepare':
        tested=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_prefetch_one'))
        if not tested.wasSuccessful()or tested.skipped:raise RuntimeError('One-copy policy contracts failed')
        result=precheck(lease);result['contracts']=tested.testsRun
        for p in (ROOT,ROOT/'timing',ROOT/'diagnostic'):
            p.mkdir(exist_ok=True);shutil.copyfile(OLD/'inputs.json',p/'inputs.json')
    elif phase in ('timing','diagnostic'):
        from .cache_transfer_probe import enforce_device_limit
        from .deepseek_13gb_lru_timing_v4 import DeviceSamples
        from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
        from .rolling_shared_observation import gpu_snapshot
        samples=DeviceSamples(lambda:gpu_snapshot(lease),maximum=500000)
        guard=SampledMemoryGuard(samples,enforce_device_limit,lease,fault_path=ROOT/'memory_fault.json').start()
        try:result=gpu_measure(dict(phase=phase,model_path=str(MODEL),lease_path=str(lease),identity=cfg['identity']),guard)
        finally:guard.stop()
    else:
        from .prefetch_one_report import report
        result=report()
    if not result['passed']or freeze()!=cfg:raise RuntimeError('Result or source identity changed')
    if phase not in ('timing','diagnostic')and torch.cuda.is_initialized():raise RuntimeError('CPU phase initialized CUDA')
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,phase=phase,identity=cfg['identity'],result=result,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .qwen36_exit_control import exit_race_control
    cfg=freeze();budget(8<<20);seal=ROOT/'receipts'/(phase+'.json');out=ROOT/'phases'/(phase+'.json')
    if seal.exists():
        old=read_json(seal)
        if old['identity']!=cfg['identity']or old['output_sha256']!=sha_file(out):raise RuntimeError('Sealed phase changed')
        return
    gpu=phase in ('timing','diagnostic')
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded()as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1)as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.prefetch_one',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                atomic_json(ROOT/'status.json',dict(phase='waiting_'+phase,at=now(),automatic_resume=False))
                previous=set((EX/'guard/attempts').glob('one-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_race_control()as observations:
                            try:attempt=guard.run_gpu_container(monitor,argv,label='one-'+phase)
                            finally:atomic_json(EX/(phase+'_exit.json'),observations)
                    else:attempt=run_cpu_container(monitor,argv,label='one-'+phase)
                    break
                except BusinessBusy:monitor.rearm()
                except RuntimeError as error:
                    if not gpu or error.args!=('Container root PID is not in its cgroup',):raise
                    created=set((EX/'guard/attempts').glob('one-'+phase+'_*'))-previous
                    if len(created)!=1 or not out.exists():raise
                    attempt=created.pop();atomic_json(EX/(phase+'_exit_warning.json'),dict(attempt=str(attempt),warning=repr(error)));break
    terminal,release=read_json(attempt/'terminal.json'),read_json(attempt/'release.json')
    if (terminal['ExitCode']!=0 or terminal['Running']or terminal['Pid']!=0 or terminal['OOMKilled']or not release['released']
            or gpu and not release.get('gpu_release',{}).get('verified')or read_json(out)['identity']!=cfg['identity']or freeze()!=cfg):
        raise RuntimeError('Result or resource release failed')
    atomic_json(seal,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),output_sha256=sha_file(out),
        terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json')))


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=(*PHASES,'run','status'));p.add_argument('--worker',action='store_true');p.add_argument('--lease-path');a=p.parse_args()
    if a.worker:worker(a.command,a.lease_path)
    elif a.command=='status':print(json.dumps(read_json(ROOT/'status.json')if(ROOT/'status.json').exists()else{'phase':'not_started'}))
    elif a.command=='run':
        for phase in PHASES:launch(phase)
        atomic_json(ROOT/'complete.json',dict(passed=True,identity=freeze()['identity'],automatic_resume=False,at=now(),resources=budget()))
        atomic_json(ROOT/'status.json',dict(phase='complete',at=now(),automatic_resume=False))
    else:launch(a.command)


if __name__=='__main__':main()
