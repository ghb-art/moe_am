"""Resource-guarded Speculating Experts reproduction/adaptation to DeepSeek."""
from pathlib import Path
from contextlib import contextmanager
import argparse,gzip,json,random,shutil,time,unittest
from .common import atomic_json,read_json,sha_file,digest,now,check_lease,BusinessBusy

BASE=Path('/opt/moe/project');ROOT=Path('/opt/moe/data/results/deepseek_speculating_experts_v1')
EX=Path('/opt/moe/data/execution/deepseek_speculating_experts_v1')
MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
OLD=ROOT.parent/'deepseek_cache_reuse_ablation_v1'
ARMS=('lru_demand','our_local','router_hint','paper_demand','router_spec','estimator_spec','hybrid_spec')
PHASES=('prepare','science','report');CAP=1<<30
UPSTREAM='b1970f7881129d92448e2f83b0702fea48644b92'


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    size=tree_bytes(ROOT)+tree_bytes(EX);total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage(ROOT if ROOT.exists() else ROOT.parent).free
    if size+additional>CAP or total+additional>36<<30 or free-additional<20<<30:raise RuntimeError('Experiment storage/reserve reached')
    return dict(new_bytes=size,global_bytes=total,free_bytes=free)


def freeze():
    from .fate_paper import freeze as parent
    prior=parent();files=[BASE/'moe_am'/n for n in ('speculating_experts.py','speculating_core.py','speculating_calibration.py','speculating_live.py','speculating_accuracy.py','speculating_report.py')]
    files.append(BASE/'tests/test_speculating_experts.py')
    # The fixed experiment image intentionally has no Git executable. Read
    # the clone's pinned metadata without installing/changing dependencies.
    gitdir=EX/'upstream/.git';head=(gitdir/'HEAD').read_text().strip()
    if head.startswith('ref: '):
        ref=head[5:];loose=gitdir/ref
        if loose.exists():head=loose.read_text().strip()
        else:head=next(line.split()[0] for line in (gitdir/'packed-refs').read_text().splitlines() if line.endswith(' '+ref))
    if head!=UPSTREAM:raise ValueError('Author code revision changed')
    cfg=dict(sources={str(p):sha_file(p) for p in files},parent_identity=prior['identity'],
        upstream_commit=UPSTREAM,upstream_sources={str(p):sha_file(p) for p in sorted((EX/'upstream').rglob('*.py'))},
        upstream_license_sha256=sha_file(EX/'upstream/LICENSE'),paper='https://arxiv.org/html/2603.19289v1',
        model_revision='604d5664dddd88a0433dbae533b7fe9472482de0',model='DeepSeek-V2-Lite, native Transformers5.14.1',
        precision='BF16 expert storage/compute, native RMSNorm/Gate; original TF32/reduction settings',
        GPU_sample_target=13000000000,allocator_limit=11000000000,slots=256,
        cache='LRU arms:256 per-layer slots; paper arms:2x64 expert-ID-indexed banks borrowed from same arena, no cross-layer reuse',
        arms=list(ARMS),requests=5,rounds=3,formal_trials=105,seed=17,
        source_norm_and_default='native source norm baseline; q=targetNorm(source residual+weighted expert defaults)',
        default_training='64 independent WildChat,16 heldout; unweighted per-routed-expert conditional means, FP64 sum/FP32 store',
        estimator='AppendixA adapter:2048->1024,layer embedding,1024->7168->1024 SiLU residual+LN,64head;20epochs KL pilot',
        hybrid_targets=[2,3],accuracy='existing50 GSM trajectories; teacher-forced routing and cold step separately',
        quality='existing MMLU-dev32 auxiliary quality audit; not the six original task suites',
        context_lengths=[1024,4096,16384,65536],context_generations=3,context_trials=3,context_max_new=32,
        context_capacity='eager-attention/expanded-KV precheck; unsupported points explicit, no lowering/replacement',
        original_hardware_not_replicated='paper Qwen/GLM/GPTOSS andA6000/A100/GH200 unavailable under retained model/storage budget',
        original_estimator_not_replicated='author branch has no training script/checkpoint; pilot unique tokens far below paper4-5M',
        inference_backend='existing eager/native C++ expert ATen submission; no YALIS FlashAttention/torch.compile/CUDA Graph transplant',
        input_sha256=sha_file(OLD/'inputs.json'),artifact_limit=CAP,global_limit=36<<30,disk_reserve=20<<30)
    cfg['identity']=digest(cfg);p=ROOT/'config.json'
    if p.exists():
        if read_json(p)!=cfg:raise RuntimeError('Frozen science changed')
    else:
        ROOT.mkdir(exist_ok=True,parents=True);EX.mkdir(exist_ok=True,parents=True)
        for f in files:
            dst=EX/'source'/cfg['identity']/f.relative_to(BASE);dst.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(f,dst)
        atomic_json(p,cfg)
    return cfg


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    old=shared.ROOT,shared.EXECUTION,shared.space;shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with shared.guarded() as guard:guard.RUN_LIMIT=CAP;yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=old


def save(path,value):
    from .fate_paper_run import save as write
    write(path,value)


def read(path):
    with gzip.open(path,'rt') as f:return json.load(f)


def verify_native(result,item,reference=None):
    if result['generated_token_ids']!=item['generated_token_ids'][:len(result['generated_token_ids'])]:raise ValueError('Native generation changed')
    if result['decode_steps']==64 and result['stop_reason']!=item['stop_reason']:raise ValueError('Native stop reason changed')
    if reference is not None:
        if len(result['predictions'])!=result['decode_steps']*25:raise ValueError('Missing local predictions')
        for r in result['predictions']:
            wanted=reference[r['step'],r['layer']]
            if set(r['ids'])!=set(wanted['predicted_experts']) or r['candidate']!=wanted['candidate'] or r['fallback_reason']!=wanted['fallback_reason']:
                raise ValueError('Our predictor changed')


def build(job,guard):
    import torch
    from .cpu_background_model import build as native_build
    from .cpu_native_expert import load
    from .gamma_async_experiment import PRIOR
    ctx,layout,plan,cap,move,records,prepared,setup=native_build(dict(job,mode='background'),guard)
    ctx.layout=layout;ctx.records=records;ctx.prepared=prepared;ctx.guard=guard;ctx.native=load();ctx.H=torch.cuda.Stream()
    ctx.all_items={r['id']:r for r in read_json(PRIOR/'source_manifest.json')['traces']}
    atomic_json(ROOT/'model_setup.json',dict(setup=setup,slot_payload=4429185024,
        note='All arms retain shared history/default/estimator resources; not a minimum-memory baseline'))
    return ctx


def science(job,guard):
    import torch
    from safetensors.torch import load_file
    from .layer_ahead_13g import execution
    from .cpu_shared_completion import installed as shared
    from .speculating_live import request,choice
    from .speculating_calibration import prepare,train
    from .speculating_core import estimator_class,curve_feasible
    from .cache_ablation_gpu import load_reference
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    started=time.perf_counter();items=read_json(ROOT/'inputs.json')['requests']
    with execution('l1',torch),shared():
        ctx=build(job,guard)
        try:
            calibration=ROOT/'calibration'
            if not (calibration/'complete.json').exists():prepare(ctx,calibration)
            ctx.defaults=load_file(str(calibration/'defaults.safetensors'))['defaults'].to(ctx.model_stream.device)
            if not (calibration/'training.json').exists():train(ctx,calibration)
            ctx.estimator=estimator_class()().to(ctx.model_stream.device)
            ctx.estimator.load_state_dict(load_file(str(calibration/'estimator_best.safetensors')));ctx.estimator.eval()
            # Smoke precedes all accuracy/performance publication.
            references={i['id']:load_reference(i) for i in items}
            for item in items[:2]:
                for arm in ARMS:
                    p=ROOT/'smoke'/(item['id'].split(':')[-1]+'_'+arm+'.json.gz')
                    if p.exists():continue
                    r=request(ctx,item,arm,maximum=9,audit=True)
                    if arm in ('lru_demand','our_local','router_hint','paper_demand'):
                        verify_native(r,item,references[item['id']] if arm=='our_local' else None)
                    else:
                        if r['speculated_layer_calls']!=(r['decode_steps']+1)*25:raise ValueError('Speculation did not execute every target')
                        if len(r['shadow_native'])!=r['decode_steps']*25:raise ValueError('Missing diagnostic shadow routes')
                    save(p,r);print(json.dumps(dict(stage='smoke',id=item['id'],method=arm,passed=True)),flush=True)
            if not (ROOT/'accuracy/complete.json').exists():
                from .speculating_accuracy import run
                run(ctx,ROOT)
            # Auxiliary quality: same fixed32 dev questions used in the Fate
            # study, never used to select default vectors or estimator weights.
            quality=ROOT/'quality';quality.mkdir(exist_ok=True)
            mmlu=read_json(ROOT.parent/'deepseek_fate_paper_v1/mmlu.json')['items']
            labels={k:ctx.tokenizer.encode(' '+k,add_special_tokens=False) for k in 'ABCD'}
            if any(len(v)!=1 for v in labels.values()):raise ValueError('Answer tokenizer changed')
            labels={k:v[0] for k,v in labels.items()}
            for method in ('paper_demand','router_spec','estimator_spec','hybrid_spec'):
                for item in mmlu:
                    p=quality/(method+'_'+digest(item['id'])[:16]+'.json')
                    if p.exists():continue
                    budget(2<<20);atomic_json(p,choice(ctx,item,method,labels))
                print(json.dumps(dict(stage='auxiliary_quality',method=method,requests=32)),flush=True)
            for arm in ARMS:
                p=ROOT/'warmup'/(arm+'.json.gz')
                if not p.exists():save(p,request(ctx,items[0],arm,maximum=9))
            order=list(ARMS);random.Random(17).shuffle(order)
            plan=[(n,i,a) for n in range(3) for index,i in enumerate(items) for a in order[(index+n)%7:]+order[:(index+n)%7]]
            for index,(n,item,arm) in enumerate(plan):
                p=ROOT/'timing'/f'{n}_{item["id"].split(":")[-1]}_{arm}.json.gz'
                if p.exists():continue
                budget(4<<20);guard();torch.cuda.reset_peak_memory_stats()
                r=request(ctx,item,arm)
                if arm in ('lru_demand','our_local','router_hint','paper_demand'):verify_native(r,item,references[item['id']] if arm=='our_local' else None)
                r.update(round=n,index=index,original_inputs=True)
                save(p,r);atomic_json(ROOT/'progress.json',dict(stage='timing',complete=index+1,total=105,at=now()))
                print(json.dumps(dict(stage='timing',complete=index+1,total=105,method=arm,request_ms=r['request_ms'])),flush=True)
            fixed=torch.cuda.memory_allocated()
            checks=[curve_feasible(k,fixed_bytes=fixed,budget=min(13_000_000_000,11_000_000_000)) for k in (1024,4096,16384,65536)]
            atomic_json(ROOT/'context_precheck.json',dict(points=checks,fixed_allocated=fixed,
                synthetic='repeat the original fixed input IDs deterministically; performance only, not task-quality prompts'))
            for c in checks:
                if not c['admitted']:continue
                length=c['length'];original=items[0]['input_ids'];ids=(original*((length+len(original)-1)//len(original)))[:length]
                item=dict(id='synthetic:'+str(length),prompt='',input_ids=ids,synthetic_fixed_ids=True)
                for trial in range(3):
                    for generation in range(3):
                        for method in (('paper_demand','router_spec') if (trial+generation)%2==0 else ('router_spec','paper_demand')):
                            p=ROOT/'contexts'/f'{length}_{trial}_{generation}_{method}.json.gz'
                            if p.exists():continue
                            budget(8<<20);r=request(ctx,item,method,maximum=32)
                            r.update(context_length=length,trial=trial,generation=generation);save(p,r)
                            print(json.dumps(dict(stage='context',length=length,trial=trial,generation=generation,method=method)),flush=True)
            # Profiling is a separate diagnostic, never substituted for timing.
            profile=ROOT/'profile';profile.mkdir(exist_ok=True)
            for method in ('paper_demand','router_spec'):
                path=profile/(method+'.json.gz')
                if path.exists():continue
                budget(220<<20)
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                    request(ctx,items[0],method,maximum=9)
                temporary=profile/(method+'.partial.json');prof.export_chrome_trace(str(temporary))
                with temporary.open('rb') as src,gzip.open(path,'wb') as dst:shutil.copyfileobj(src,dst)
                temporary.unlink()
        finally:close_persistent_slots(ctx)
    return dict(passed=True,formal=105,smokes=14,accuracy_requests=50,seconds=time.perf_counter()-started,
        context_files=len(list((ROOT/'contexts').glob('*.json.gz'))))


def worker(phase,lease):
    import torch
    torch.set_num_threads(1);cfg=freeze();check_lease(lease);budget(8<<20)
    if phase=='prepare':
        tested=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_speculating_experts'))
        if not tested.wasSuccessful() or tested.skipped:raise RuntimeError('CPU contracts failed')
        inputs=read_json(OLD/'inputs.json')
        for r in inputs['requests']:
            for p,s in [('trace_path','trace_sha256'),('metadata_path','metadata_sha256')]:
                check_lease(lease)
                if sha_file(r[p])!=r[s]:raise ValueError('Original asset changed')
        atomic_json(ROOT/'inputs.json',inputs)
        from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2Moe,DeepseekV2TopkRouter
        import inspect
        (EX/'native_forward.txt').write_text(inspect.getsource(DeepseekV2Moe.forward)+'\n'+inspect.getsource(DeepseekV2TopkRouter.forward))
        result=dict(passed=True,contracts=tested.testsRun,cuda_initialized=torch.cuda.is_initialized())
    elif phase=='science':
        from .cache_transfer_probe import enforce_device_limit
        from .deepseek_13gb_lru_timing_v4 import DeviceSamples
        from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
        from .rolling_shared_observation import gpu_snapshot
        from .cache_ablation_gpu import _apply_precision
        _apply_precision(torch);samples=DeviceSamples(lambda:gpu_snapshot(lease),maximum=500000)
        tag=now().replace(':','').replace('.','')
        guard=SampledMemoryGuard(samples,enforce_device_limit,lease,fault_path=ROOT/('memory_fault_'+tag+'.json')).start()
        try:result=science(dict(model_path=str(MODEL),lease_path=str(lease),identity=cfg['identity']),guard)
        finally:
            guard.stop();atomic_json(ROOT/'resources'/('samples_'+tag+'.json'),dict(samples=samples.samples,
                observed_peak=guard.max_device_used_bytes,scope='this exact worker attempt, including all phases'))
    else:
        from .speculating_report import report
        result=report()
    if not result['passed'] or freeze()!=cfg:raise RuntimeError('Source/result identity changed')
    if phase!='science' and torch.cuda.is_initialized():raise RuntimeError('CPU stage initialized CUDA')
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=result,at=now()))


def usable(attempt,gpu):
    try:
        t=read_json(attempt/'terminal.json');r=read_json(attempt/'release.json')
        return not t['ExitCode'] and not t['Running'] and not t['Pid'] and not t['OOMKilled'] and r['released'] and (not gpu or r.get('gpu_release',{}).get('verified'))
    except FileNotFoundError:return False


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .qwen36_exit_control import exit_race_control
    cfg=freeze();budget(8<<20);out=ROOT/'phases'/(phase+'.json');seal=ROOT/'receipts'/(phase+'.json');gpu=phase=='science'
    if seal.exists():
        value=read_json(seal)
        if value['identity']!=cfg['identity'] or value['output_sha256']!=sha_file(out):raise RuntimeError('Sealed stage changed')
        return
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.speculating_experts',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                atomic_json(ROOT/'status.json',dict(phase='waiting_'+phase,at=now(),automatic_resume=False))
                previous=set((EX/'guard/attempts').glob('speculating-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_race_control() as observations:
                            try:attempt=guard.run_gpu_container(monitor,argv,label='speculating-'+phase)
                            finally:atomic_json(EX/(phase+'_exit.json'),observations)
                    else:attempt=run_cpu_container(monitor,argv,label='speculating-'+phase)
                    break
                except (BusinessBusy,RuntimeError) as error:
                    created=set((EX/'guard/attempts').glob('speculating-'+phase+'_*'))-previous
                    # A completed worker plus verified release is enough to
                    # accept measurement despite the known outer exit race.
                    # Never reload a finished science stage or overwrite logs.
                    accepted=[p for p in created if out.exists() and usable(p,gpu)]
                    if len(accepted)==1:
                        attempt=accepted[0];atomic_json(EX/(phase+'_exit_warning.json'),dict(attempt=str(attempt),warning=repr(error)));break
                    if isinstance(error,BusinessBusy):monitor.rearm();continue
                    raise
    if not usable(attempt,gpu) or read_json(out)['identity']!=cfg['identity']:raise RuntimeError('Result/release verification failed')
    atomic_json(seal,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),output_sha256=sha_file(out),
        terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json')))


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=(*PHASES,'run','status'));p.add_argument('--worker',action='store_true');p.add_argument('--lease-path');a=p.parse_args()
    if a.worker:worker(a.command,a.lease_path)
    elif a.command=='status':
        path=ROOT/'status.json';print(json.dumps(read_json(path) if path.exists() else dict(phase='not_started')))
    elif a.command=='run':
        for phase in PHASES:launch(phase)
        atomic_json(ROOT/'final_complete.json',dict(passed=True,identity=freeze()['identity'],resources=budget(),at=now(),automatic_resume=False))
        atomic_json(ROOT/'status.json',dict(phase='complete',at=now(),automatic_resume=False))
    else:launch(a.command)


if __name__=='__main__':main()
