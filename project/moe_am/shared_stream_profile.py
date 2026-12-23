"""Fill only the missing dual-stream diagnostic; preserve all45 formal trials.

Export actual Kineto GPU intervals and their linked CPU records directly to
gzip, avoiding the full uncompressed Chrome-trace temporary. No timing run is
repeated and the frozen scientific runtime is not modified.
"""
import argparse,gzip,json,shutil,time
from pathlib import Path
from .common import atomic_json,read_json,sha_file,digest,now,check_lease,BusinessBusy
from .shared_stream_small import ROOT,EX,FIRST,PARENT,MODEL,budget,guarded,save,config as parent_config


def config():
    prefix={str(p):sha_file(p) for p in sorted((ROOT/'timing').glob('*.json.gz'))}
    if len(prefix)!=45:raise ValueError('Formal45 prefix is not complete')
    value=dict(parent_identity=parent_config()['identity'],source_sha256=sha_file(Path(__file__)),
        prefix=prefix,change='Only missing8decode dual profile; compact Kineto export, no large temporary',
        export='actual GPU activities,linked CPU operations,shared annotations; no estimated timestamps',
        original_failure='128MiB new-artifact budget exceeded by full Chrome export; original failed receipt preserved')
    value['identity']=digest(value);path=ROOT/'profile_resume_config.json'
    if path.exists():
        if read_json(path)!=value:raise ValueError('Profile continuation identity changed')
    else:
        atomic_json(path,value);d=EX/'profile_resume_source'/value['identity'];d.mkdir(parents=True,exist_ok=True);shutil.copyfile(__file__,d/Path(__file__).name)
    return value


def compact_trace(prof,path):
    import torch
    raw=prof.profiler.kineto_results
    events=raw.events();base=raw.trace_start_ns()
    gpu=[e for e in events if e.device_type()==torch.autograd.DeviceType.CUDA]
    linked={e.linked_correlation_id() for e in gpu}
    rows=[]
    for e in events:
        name=e.name();is_gpu=e.device_type()==torch.autograd.DeviceType.CUDA
        annotation=name.startswith('dual_shared_layer_')
        if not (is_gpu or annotation or e.correlation_id() in linked):continue
        if is_gpu:
            category='gpu_memcpy' if name.startswith('Memcpy') else 'gpu_memset' if name.startswith('Memset') else 'kernel'
            args={'External id':e.linked_correlation_id(),'stream':e.device_resource_id(),'device':e.device_index()}
            pid,tid=0,e.device_resource_id()
        else:
            category='user_annotation' if annotation else 'cpu_op'
            args={'External id':e.correlation_id()};pid,tid=1,e.start_thread_id()
        rows.append(dict(ph='X',cat=category,name=name,pid=pid,tid=tid,
            ts=(e.start_ns()-base)/1000,dur=(e.end_ns()-e.start_ns())/1000,args=args))
    path.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(path,'wt',compresslevel=6) as f:
        json.dump(dict(traceEvents=rows,compact_export=True,
            original_kineto_events=len(events),retained_events=len(rows),
            scope='All actual GPU activities;only linked CPU events/shared annotations retained'),f,separators=(',',':'))
    return dict(raw_events=len(events),retained_events=len(rows),GPU_events=len(gpu),
                shared_annotations=sum(e['cat']=='user_annotation' for e in rows),compressed_bytes=path.stat().st_size)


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
    from .cache_ablation_live import boundary_scope
    from .local_prediction_current import prepare_context,installed as current
    from .first_layer_prefetch import first_reference
    from .first_layer_prefetch_live import run
    from .cpu_incremental_live_audit import installed as audit_scope
    from .five_core_evaluation import load_request_record
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .shared_branch_stream import SharedBranchStream
    _apply_precision(torch)
    samples=DeviceSamples(lambda:gpu_snapshot(lease),maximum=500000)
    guard=SampledMemoryGuard(samples,enforce_device_limit,lease,fault_path=ROOT/'profile_resume_memory_fault.json').start()
    ctx=engine=None
    try:
        with execution('l1',torch),shared():
            ctx,layout,plan,cap,move,records,prepared,setup=build(dict(model_path=str(MODEL),mode='background',lease_path=lease),guard)
        ctx.layout,ctx.records,ctx.prepared=layout,records,prepared;prepare_context(ctx)
        engine=SharedBranchStream(torch,ctx.model,ctx.modules,ctx.model_stream)
        atomic_json(ROOT/'diagnostic_resume/setup.json',setup)
        item=read_json(PARENT/'inputs.json')['requests'][0];rid=item['id']
        record,metadata=prepared[rid];record=load_request_record(record)
        refs={**load_reference(item),**first_reference(rid)}
        def one(audit=False,profile=False):
            check_lease(lease);engine.begin(True,audit=audit,profile=profile)
            with execution('l1',torch),shared(),current(ctx),audit_scope(record,enabled=audit),boundary_scope(ctx,no_reuse=False):
                ctx.first_audit_record=record if audit else None
                try:r=run(ctx,layout,plan,cap,move,guard,record,metadata,mode='background',maximum=9,reference=refs,audit=audit)
                finally:ctx.first_audit_record=None
            r['shared_stream']=engine.finish(r['decode_steps'])
            assert r['decode_steps']==8 and len(r['prediction_events'])==208
            for row in r['prediction_events']:
                want=refs[row['step'],row['layer']]
                assert row['candidate']==want['candidate'] and row['fallback_reason']==want['fallback_reason'] and set(row['ids'])==set(want['predicted_experts'])
            return r
        save(ROOT/'diagnostic_resume/warmup.json.gz',one(audit=True))
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
            result=one(profile=True)
        export=compact_trace(prof,ROOT/'profile/local_dual_stream.json.gz')
        assert export['GPU_events']>0 and export['shared_annotations']==208
        save(ROOT/'profile/local_dual_stream_request.json.gz',result)
        return dict(passed=True,export=export,formal_reruns=0,warmup_decode=8,profile_decode=8)
    finally:
        try:
            if engine is not None:engine.close()
            if ctx is not None:close_persistent_slots(ctx)
        finally:
            guard.stop();atomic_json(ROOT/'diagnostic_resume/memory.json',dict(sampled_peak=guard.max_device_used_bytes,samples=samples.samples,
                scope='Fresh diagnostic worker only; original45 formal full NVML series unavailable after artifact-budget interruption'))


def worker(phase,lease):
    import torch
    torch.set_num_threads(1);check_lease(lease);cfg=config()
    if phase=='prepare':
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as p:
            with torch.profiler.record_function('dual_shared_layer_1'):torch.arange(4).sum()
        result=compact_trace(p,ROOT/'diagnostic_resume/CPU_export_contract.json.gz')
        assert result['shared_annotations']==1 and not torch.cuda.is_initialized()
        result.update(passed=True,cuda_initialized=False)
    else:result=measure(lease)
    assert config()==cfg
    atomic_json(ROOT/'diagnostic_resume/phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=result,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .qwen36_exit_control import exit_race_control
    from .speculating_experts import usable
    cfg=config();gpu=phase=='measure';out=ROOT/'diagnostic_resume/phases'/(phase+'.json');seal=ROOT/'diagnostic_resume/receipts'/(phase+'.json')
    if seal.exists():return
    with installed(evidence_path=EX/('profile_'+phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.shared_stream_profile',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                previous=set((EX/'guard/attempts').glob('shared-profile-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_race_control():attempt=guard.run_gpu_container(monitor,argv,label='shared-profile-'+phase)
                    else:attempt=run_cpu_container(monitor,argv,label='shared-profile-'+phase)
                    break
                except (BusinessBusy,RuntimeError) as error:
                    created=set((EX/'guard/attempts').glob('shared-profile-'+phase+'_*'))-previous
                    accepted=[p for p in created if out.exists() and usable(p,gpu)]
                    if len(accepted)==1:attempt=accepted[0];break
                    if isinstance(error,BusinessBusy):monitor.rearm();continue
                    raise
    assert usable(attempt,gpu)
    atomic_json(seal,dict(passed=True,attempt=str(attempt),identity=cfg['identity'],output_sha256=sha_file(out)))


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','measure','run'));p.add_argument('--worker',action='store_true');p.add_argument('--lease-path');a=p.parse_args()
    if a.worker:worker(a.command,a.lease_path)
    elif a.command=='run':
        for phase in ('prepare','measure'):launch(phase)
        atomic_json(ROOT/'diagnostic_complete.json',dict(passed=True,identity=config()['identity'],at=now(),formal_reruns=0))
    else:launch(a.command)


if __name__=='__main__':main()
