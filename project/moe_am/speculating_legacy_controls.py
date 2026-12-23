"""Same-worker retained optimized controls versus paper speculation.

No older source is changed. This supplement is needed because the common
simple cache in the first adaptation waits for H2D on the host, whereas our
retained optimized implementation passes that dependency to the GPU stream.
"""
from pathlib import Path
import argparse,json,random,shutil,time
from .common import atomic_json,read_json,sha_file,digest,check_lease,now,BusinessBusy
from .speculating_experts import ROOT,EX,MODEL,CAP,budget,guarded,read,save,usable

ARMS=('optimized_lru','optimized_local','router_spec')


def config():
    from .speculating_experts import freeze
    parent=freeze();files=[Path(__file__),Path(__file__).with_name('speculating_legacy_report.py')]
    cfg=dict(parent_identity=parent['identity'],sources={str(p):sha_file(p) for p in files},
        arms=ARMS,requests=5,rounds=3,trials=45,slots=256,seed=17,
        purpose='Retain actual original optimized GPU stream handoff/pooling/native executor for LRU and our local; same worker/resources as paper arm',
        paper_runtime_sha256=sha_file(Path(__file__).with_name('speculating_live.py')))
    cfg=json.loads(json.dumps(cfg));cfg['identity']=digest(cfg);p=ROOT/'optimized_controls/config.json'
    if p.exists():
        if read_json(p)!=cfg:raise ValueError('Supplement source changed')
    else:
        for f in files:
            dst=EX/'optimized_controls/source'/cfg['identity']/f.name;dst.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(f,dst)
        atomic_json(p,cfg)
    return cfg


def worker(phase,lease):
    import torch
    from .speculating_experts import verify_native
    torch.set_num_threads(1);cfg=config();check_lease(lease);folder=ROOT/'optimized_controls'
    if phase=='measure':
        from .cache_transfer_probe import enforce_device_limit
        from .deepseek_13gb_lru_timing_v4 import DeviceSamples
        from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
        from .rolling_shared_observation import gpu_snapshot
        from .cache_ablation_gpu import _apply_precision,load_reference
        from .layer_ahead_13g import execution
        from .cpu_shared_completion import installed as shared
        from .five_core_evaluation import load_request_record
        from .cache_ablation_live import run_request
        from .cpu_executor_system import native_counter_capture
        from .local_prefetch_13g_runtime_v2 import close_persistent_slots
        from .speculating_live import request
        from .speculating_core import estimator_class
        from safetensors.torch import load_file
        _apply_precision(torch);samples=DeviceSamples(lambda:gpu_snapshot(lease),maximum=500000)
        guard=SampledMemoryGuard(samples,enforce_device_limit,lease,fault_path=folder/'memory_fault.json').start()
        try:
            if True:
                from .cpu_background_model import build as native_build
                from .cpu_native_expert import load as native_module
                with execution('l1',torch),shared():
                    ctx,layout,plan,cap,move,records,prepared,setup=native_build(dict(model_path=str(MODEL),lease_path=str(lease),mode='background'),guard)
                ctx.guard=guard;ctx.layout=layout;ctx.prepared=prepared;ctx.native=native_module();ctx.H=torch.cuda.Stream()
                ctx.legacy_build=(layout,plan,cap,move)
                atomic_json(folder/'setup.json',setup)
                calibration=ROOT/'calibration';ctx.defaults=load_file(str(calibration/'defaults.safetensors'))['defaults'].to(ctx.model_stream.device)
                ctx.estimator=estimator_class()().to(ctx.model_stream.device)
                ctx.estimator.load_state_dict(load_file(str(calibration/'estimator_best.safetensors')));ctx.estimator.eval()
                items=read_json(ROOT/'inputs.json')['requests'];references={i['id']:load_reference(i) for i in items}
                from .gamma_13g_experiment_v2 import memory_plan
                # All five builder outputs are needed by the old real runner.
                layout,plan,cap,move=ctx.legacy_build
                def one(item,arm,maximum=65,audit=False):
                    if arm=='router_spec':return request(ctx,item,arm,maximum=maximum,audit=audit)
                    record,metadata=ctx.prepared[item['id']];record=load_request_record(record)
                    with native_counter_capture(),execution('l1' if arm=='optimized_local' else 'demand',torch),shared():
                        result=run_request(ctx,layout,plan,cap,move,guard,record,metadata,
                            arm='lru_prefetch' if arm=='optimized_local' else 'lru_demand',maximum=maximum,
                            reference=references[item['id']] if arm=='optimized_local' else None,audit=audit)
                    result.update(id=item['id'],method=arm)
                    result['tail_ms']=result['tail_drain_ms'];result['used_experts']=[]
                    result['predictions']=result.get('prediction_events',[])
                    return result
                try:
                    for arm in ARMS:
                        for item in items[:2]:
                            path=folder/'smoke'/(arm+'_'+item['id'].split(':')[-1]+'.json.gz')
                            if not path.exists():save(path,one(item,arm,9,True))
                        path=folder/'warmup'/(arm+'.json.gz')
                        if not path.exists():save(path,one(items[0],arm,9))
                    order=list(ARMS);random.Random(17).shuffle(order)
                    plan_order=[(n,item,a) for n in range(3) for j,item in enumerate(items) for a in order[(j+n)%3:]+order[:(j+n)%3]]
                    for index,(n,item,arm) in enumerate(plan_order):
                        path=folder/'timing'/f'{n}_{item["id"].split(":")[-1]}_{arm}.json.gz'
                        if path.exists():continue
                        budget(3<<20);r=one(item,arm);r.update(round=n,index=index)
                        save(path,r);atomic_json(folder/'progress.json',dict(complete=index+1,total=45,at=now()))
                        print(json.dumps(dict(stage='retained_optimized_controls',complete=index+1,total=45,method=arm,request_ms=r['request_ms'])),flush=True)
                    # Main worker's later4096 point hit its allocator cap;
                    # completed105 requests/1024 point are immutable prefixes.
                    # Finish the two missing diagnostics on this fresh worker
                    # BEFORE the capacity trial, so an OOM never loses them.
                    profile=ROOT/'profile';profile.mkdir(exist_ok=True)
                    for method in ('paper_demand','router_spec'):
                        path=profile/(method+'.json.gz')
                        if path.exists():continue
                        import gzip
                        budget(220<<20)
                        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                            request(ctx,items[0],method,maximum=9)
                        temporary=profile/(method+'.partial.json');prof.export_chrome_trace(str(temporary))
                        with temporary.open('rb') as src,gzip.open(path,'wb') as dst:shutil.copyfileobj(src,dst)
                        temporary.unlink()
                    # Same13GB sample target and11GB allocator. A new worker
                    # is necessary after OOM; no empty_cache/data migration.
                    length=4096;original=items[0]['input_ids'];ids=(original*((length+len(original)-1)//len(original)))[:length]
                    long_item=dict(id='synthetic:'+str(length),prompt='',input_ids=ids,synthetic_fixed_ids=True)
                    try:
                        for trial in range(3):
                            for generation in range(3):
                                for method in (('paper_demand','router_spec') if (trial+generation)%2==0 else ('router_spec','paper_demand')):
                                    path=ROOT/'contexts'/f'{length}_{trial}_{generation}_{method}.json.gz'
                                    if path.exists():continue
                                    budget(8<<20);r=request(ctx,long_item,method,maximum=32)
                                    r.update(context_length=length,trial=trial,generation=generation,initialization='fresh worker without estimator-training allocator history')
                                    save(path,r);print(json.dumps(dict(stage='fresh_context',length=length,trial=trial,generation=generation,method=method)),flush=True)
                    except torch.OutOfMemoryError as error:
                        atomic_json(folder/'context4096_capacity_failure.json',dict(completed=False,error=str(error),
                            reason='unchanged11GB allocator/13GB sampled target; no later model request in this worker',
                            committed=len(list((ROOT/'contexts').glob('4096_*.json.gz')))))
                finally:close_persistent_slots(ctx)
        finally:
            guard.stop();atomic_json(folder/'memory.json',dict(peak=guard.max_device_used_bytes,samples=samples.samples))
        result=dict(passed=True,trials=45,smokes=6)
    else:
        from .speculating_legacy_report import report
        from .speculating_report import report as main_report
        original=main_report();result=report();result['main_report_recovered']=original['passed']
    if config()!=cfg:raise ValueError('Supplement identity changed')
    atomic_json(folder/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=result,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .qwen36_exit_control import exit_race_control
    cfg=config();folder=ROOT/'optimized_controls';gpu=phase=='measure';out=folder/'phases'/(phase+'.json');seal=folder/'receipts'/(phase+'.json')
    if seal.exists():
        if read_json(seal)['output_sha256']!=sha_file(out):raise ValueError('Supplement seal changed')
        return
    with installed(evidence_path=EX/('optimized_controls_'+phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.speculating_legacy_controls',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                previous=set((EX/'guard/attempts').glob('speculating-optimized-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_race_control():attempt=guard.run_gpu_container(monitor,argv,label='speculating-optimized-'+phase)
                    else:attempt=run_cpu_container(monitor,argv,label='speculating-optimized-'+phase)
                    break
                except (BusinessBusy,RuntimeError) as error:
                    created=set((EX/'guard/attempts').glob('speculating-optimized-'+phase+'_*'))-previous
                    accepted=[p for p in created if out.exists() and usable(p,gpu)]
                    if len(accepted)==1:attempt=accepted[0];break
                    if isinstance(error,BusinessBusy):monitor.rearm();continue
                    raise
    if not usable(attempt,gpu):raise RuntimeError('Supplement release failed')
    atomic_json(seal,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),output_sha256=sha_file(out)))


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('measure','report','run','status'));p.add_argument('--worker',action='store_true');p.add_argument('--lease-path');a=p.parse_args()
    if a.worker:worker(a.command,a.lease_path)
    elif a.command=='status':
        q=ROOT/'optimized_controls/progress.json';print(json.dumps(read_json(q) if q.exists() else dict(phase='not_started')))
    elif a.command=='run':
        for phase in ('measure','report'):launch(phase)
        atomic_json(ROOT/'optimized_controls/complete.json',dict(passed=True,identity=config()['identity'],at=now()))
    else:launch(a.command)


if __name__=='__main__':main()
