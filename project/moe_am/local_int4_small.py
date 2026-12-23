"""Same-round256-slot INT4 demand-LRU/local-prefetch small experiment."""
from pathlib import Path
from contextlib import contextmanager
import argparse,gzip,json,random,shutil,statistics,unittest
from .common import atomic_json,read_json,sha_file,digest,check_lease,now,BusinessBusy

BASE=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/deepseek_local_int4_small_v1')
EX=Path('/opt/moe/data/execution/deepseek_local_int4_small_v1')
OLD=ROOT.parent/'deepseek_cache_reuse_ablation_v1'
MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
ARMS=('lru_demand','local_prefetch')
PHASES=('prepare','measure','report')
CAP=256<<20


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    size=tree_bytes(ROOT)+tree_bytes(EX);total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage(ROOT if ROOT.exists() else ROOT.parent).free
    if size+additional>CAP or total+additional>36<<30 or free-additional<20<<30:raise RuntimeError('Result/disk budget reached')
    return dict(new_bytes=size,global_bytes=total,free_bytes=free)


def freeze():
    from .fate_paper import freeze as parent
    prior=parent()
    files=[BASE/'moe_am'/n for n in ('local_int4_small.py','local_int4_runtime.py','local_int4_report.py')]
    files.append(BASE/'tests/test_local_int4_small.py')
    cfg=dict(sources={str(p):sha_file(p) for p in files},quantized_parent_identity=prior['identity'],
        old_inputs_sha256=sha_file(OLD/'inputs.json'),revision='604d5664dddd88a0433dbae533b7fe9472482de0',
        arms=ARMS,requests=5,rounds=3,formal_trials=30,slots=256,
        INT4='official HQQ0.2.8.post1 optimize=True/axis0/group64/BF16 metadata and dequantized compute',
        prediction='retained CPU joint local gamma-only, one-ahead, Top6, targets2..26, full50 BF16 history',
        cache='per-layer plain LRU,cold logical reset before every request,prefill naturally fills',
        shape_scope='only expert storage/transfer changes; no INT2/ARC/p75/extra predicted IDs or slot expansion',
        GPU_sample_target_bytes=13000000000,threads=1,seed=17,
        artifact_limit=CAP,global_limit=36<<30,disk_reserve=20<<30)
    cfg['identity']=digest(cfg)
    if (ROOT/'config.json').exists():
        # JSON tuple/list normalization is intentional.
        if read_json(ROOT/'config.json')!=json.loads(json.dumps(cfg)):raise RuntimeError('Frozen INT4 sources changed')
    else:
        ROOT.mkdir(parents=True,exist_ok=True);EX.mkdir(parents=True,exist_ok=True)
        for p in files:
            dest=EX/'source'/cfg['identity']/p.relative_to(BASE);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
        atomic_json(ROOT/'config.json',cfg)
    return json.loads(json.dumps(cfg))


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    old=shared.ROOT,shared.EXECUTION,shared.space;shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with shared.guarded() as guard:guard.RUN_LIMIT=CAP;yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=old


def save(path,obj):
    from .fate_paper_run import save as write
    write(path,obj)


def read(path):
    with gzip.open(path,'rt') as f:return json.load(f)


def _verify(result,wanted,refs=None):
    d=result['decode_steps'];k=len(result['generated_token_ids'])
    if (result['generated_token_ids']!=wanted['generated_token_ids'][:k]
            or result['truth']!=wanted['truth'][:len(result['truth'])]):
        raise ValueError('INT4 native generation/routes differ between cache arms')
    if refs is not None:
        if len(result['predictions'])!=d*25:raise ValueError('Missing local predictions')
        for row in result['predictions']:
            ref=refs[row['step'],row['layer']]
            if row['ids']!=ref['ids'] or row['candidate']!=ref['candidate'] or row['fallback_reason']!=ref['fallback_reason']:
                raise ValueError('Local live prediction differs from same-INT4-input serial reference')


def measure(job,guard):
    import torch
    from safetensors.torch import save_file
    from .local_int4_runtime import build,Live,reference,predictor_scope
    from .fate_paper_run import request
    cfg=freeze();items=read_json(ROOT/'inputs.json')['requests'];reference_rows={};native={}
    with predictor_scope():
        ctx=build(job,guard);atomic_json(ROOT/'setup.json',ctx.setup)
        prior=read_json(ROOT.parent/'deepseek_fate_paper_v1/gpu/setup.json') if (ROOT.parent/'deepseek_fate_paper_v1/gpu/setup.json').exists() else None
        # Quantized values have a different true trajectory from BF16. Create
        # five reusable INT4 references outside all formal request clocks.
        for item in items:
            check_lease(ctx.lease);rid=item['id'];key=rid.split(':')[-1];p=ROOT/'reference'/(key+'.json.gz')
            trace_path=p.with_suffix('').with_suffix('.safetensors');refs_path=p.with_suffix('').with_suffix('.predictions.json.gz')
            if not p.exists():
                run=Live(ctx,item,'lru_demand',capture=True).install()
                try:
                    value=request(ctx,run,item)
                    trace={k:torch.stack([torch.stack(x) for x in rows]).cpu().contiguous() for k,rows in run.trace.items()}
                finally:run.close()
                refs=reference(ctx,trace,rid);trace_path.parent.mkdir(exist_ok=True,parents=True);budget(24<<20)
                save_file(trace,str(trace_path));save(refs_path,[dict(step=t,layer=l,**v) for (t,l),v in refs.items()])
                save(p,value)
                del trace
            rows=read(refs_path);reference_rows[rid]={(r['step'],r['layer']):{k:v for k,v in r.items() if k not in ('step','layer')} for r in rows}
            native[rid]=read(p)
        atomic_json(ROOT/'reference/complete.json',dict(passed=True,requests=5,
            true_model='INT4 routed experts; BF16 common branches and native Gate',
            events=sum(len(r) for r in reference_rows.values()),
            files={str(p):sha_file(p) for p in (ROOT/'reference').glob('*') if p.name!='complete.json'}))
        # Separate numerical/native smoke: independent dequant reference and
        # live same-input state hashes. Diagnostic work is absent in timing.
        for item in items[:2]:
            for arm in ARMS:
                path=ROOT/'smoke'/(item['id'].split(':')[-1]+'_'+arm+'.json.gz')
                if path.exists():continue
                run=Live(ctx,item,arm,audit=True);run.reference=reference_rows[item['id']];run.install()
                try:value=request(ctx,run,item,maximum=9,audit=True)
                finally:run.close()
                _verify(value,native[item['id']],reference_rows[item['id']] if arm=='local_prefetch' else None)
                value['source_residual_checks']=run.source_checks;value['prediction_state_checks']=run.prediction_checks
                save(path,value);print(json.dumps(dict(stage='smoke',id=item['id'],arm=arm,passed=True)),flush=True)
        for arm in ARMS:
            path=ROOT/'warmup'/(arm+'.json.gz')
            if not path.exists():
                run=Live(ctx,items[0],arm).install()
                try:value=request(ctx,run,items[0],maximum=9)
                finally:run.close()
                _verify(value,native[items[0]['id']],reference_rows[items[0]['id']] if arm=='local_prefetch' else None);save(path,value)
        order=list(ARMS);random.Random(17).shuffle(order)
        plan=[(n,item,arm) for n in range(3) for i,item in enumerate(items) for arm in order[(i+n)%2:]+order[:(i+n)%2]]
        for index,(n,item,arm) in enumerate(plan):
            path=ROOT/'timing'/f'{n}_{item["id"].split(":")[-1]}_{arm}.json.gz'
            if path.exists():continue
            budget(3<<20);guard();run=Live(ctx,item,arm).install()
            try:value=request(ctx,run,item)
            finally:run.close()
            _verify(value,native[item['id']],reference_rows[item['id']] if arm=='local_prefetch' else None)
            value.update(round=n,index=index,native_generation_verified=True,native_routes_verified=True,
                prediction_reference_checks=len(value['predictions']),prefetch_events=run.prefetch_events,
                queue=run.queue_stats,source='fresh INT4 same-round; not old BF16 timing')
            save(path,value);atomic_json(ROOT/'progress.json',dict(stage='timing',complete=index+1,total=30,at=now()))
            print(json.dumps(dict(stage='timing',complete=index+1,total=30,arm=arm,id=item['id'],request_ms=value['request_ms'])),flush=True)
        atomic_json(ROOT/'GPU_memory.json',dict(sample_count=guard.samples,sampled_device_peak=guard.max_device_used_bytes,
            allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),
            peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
            target=13000000000,sampled_target_not_instant_hard_limit=True))
    return dict(passed=True,formal_trials=30,smoke_trials=4,reference_requests=5)


def worker(phase,lease):
    import torch
    torch.set_num_threads(1);cfg=freeze();check_lease(lease);budget(8<<20)
    if phase=='prepare':
        tested=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_local_int4_small'))
        if not tested.wasSuccessful() or tested.skipped:raise RuntimeError('INT4 CPU contracts failed')
        inputs=read_json(OLD/'inputs.json')
        for row in inputs['requests']:
            for p,s in [('trace_path','trace_sha256'),('metadata_path','metadata_sha256')]:
                check_lease(lease)
                if sha_file(row[p])!=row[s]:raise RuntimeError('Protected source changed')
        atomic_json(ROOT/'inputs.json',inputs);result=dict(passed=True,tests=tested.testsRun)
    elif phase=='measure':
        from .cache_transfer_probe import enforce_device_limit
        from .deepseek_13gb_lru_timing_v4 import DeviceSamples
        from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
        from .rolling_shared_observation import gpu_snapshot
        samples=DeviceSamples(lambda:gpu_snapshot(lease),maximum=500000)
        guard=SampledMemoryGuard(samples,enforce_device_limit,lease,fault_path=ROOT/'memory_fault.json').start()
        try:result=measure(dict(model_path=str(MODEL),lease_path=str(lease),identity=cfg['identity']),guard)
        finally:
            guard.stop();atomic_json(ROOT/'device_samples.json',dict(samples=samples.samples))
    else:
        from .local_int4_report import report
        result=report()
    if not result['passed'] or freeze()!=cfg:raise RuntimeError('INT4 identity/result changed')
    if phase!='measure' and torch.cuda.is_initialized():raise RuntimeError('CPU phase initialized CUDA')
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=result,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .qwen36_exit_control import exit_race_control
    cfg=freeze();budget(8<<20);out=ROOT/'phases'/(phase+'.json');seal=ROOT/'receipts'/(phase+'.json')
    if seal.exists():
        r=read_json(seal)
        if r['identity']!=cfg['identity'] or r['output_sha256']!=sha_file(out):raise RuntimeError('Sealed INT4 phase changed')
        return
    gpu=phase=='measure'
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.local_int4_small',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                atomic_json(ROOT/'status.json',dict(phase='waiting_'+phase,at=now(),automatic_resume=False))
                previous=set((EX/'guard/attempts').glob('local-int4-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_race_control() as observations:
                            try:attempt=guard.run_gpu_container(monitor,argv,label='local-int4-'+phase)
                            finally:atomic_json(EX/(phase+'_exit.json'),observations)
                    else:attempt=run_cpu_container(monitor,argv,label='local-int4-'+phase)
                    break
                except BusinessBusy:monitor.rearm()
                except RuntimeError as e:
                    if not gpu or e.args!=('Container root PID is not in its cgroup',):raise
                    created=set((EX/'guard/attempts').glob('local-int4-'+phase+'_*'))-previous
                    if len(created)!=1 or not out.exists():raise
                    attempt=created.pop();atomic_json(EX/(phase+'_exit_warning.json'),dict(attempt=str(attempt),warning=repr(e)))
    terminal,release=read_json(attempt/'terminal.json'),read_json(attempt/'release.json')
    if terminal['ExitCode'] or terminal['Running'] or terminal['Pid'] or terminal['OOMKilled'] or not release['released'] or gpu and not release.get('gpu_release',{}).get('verified'):
        raise RuntimeError('INT4 phase/resource release failed')
    if freeze()!=cfg or read_json(out)['identity']!=cfg['identity']:raise RuntimeError('INT4 identity changed')
    atomic_json(seal,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),output_sha256=sha_file(out),
        terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json')))


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=(*PHASES,'run','status'));p.add_argument('--worker',action='store_true');p.add_argument('--lease-path');a=p.parse_args()
    if a.worker:worker(a.command,a.lease_path)
    elif a.command=='status':print(json.dumps(read_json(ROOT/'progress.json') if (ROOT/'progress.json').exists() else read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else dict(phase='not_started')))
    elif a.command=='run':
        for phase in PHASES:launch(phase)
        atomic_json(ROOT/'final_complete.json',dict(passed=True,identity=freeze()['identity'],resources=budget(),automatic_resume=False,at=now()))
        atomic_json(ROOT/'status.json',dict(phase='complete',at=now(),automatic_resume=False))
    else:launch(a.command)


if __name__=='__main__':main()
