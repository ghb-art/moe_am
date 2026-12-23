"""Old-GSM small2x2: expert reuse versus single-layer prefetch.

No coarse/fine history is used.  All commands operate in a new result tree;
the previously sealed code, measurements and platform services stay unchanged.
"""
from contextlib import contextmanager
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import shutil
import time
import unittest

from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file

BASE=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/deepseek_cache_reuse_ablation_v1')
EX=Path('/opt/moe/data/execution/deepseek_cache_reuse_ablation_v1')
MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
PARENT=ROOT.parent/'deepseek_layer_ahead_13g_v1'
ARMS=('lru_demand','lru_prefetch','one_shot_demand','one_shot_prefetch')
PHASES=('prepare','smoke','pilot','report')
CAP=256<<20


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    if type(additional) is not int or additional<0:raise ValueError('Invalid artifact allowance')
    total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    size=tree_bytes(ROOT)+tree_bytes(EX)
    # Inside the container /data itself is overlay; the result mount is the
    # actual experiment filesystem. Check that same filesystem on host too.
    filesystem=ROOT if ROOT.exists() else ROOT.parent
    free=shutil.disk_usage(filesystem).free
    if total+additional>36<<30 or free<(20<<30)+additional or size+additional>CAP:
        raise RuntimeError('Preserve results: ablation artifact/global/disk reserve reached')
    return dict(global_bytes=total,global_limit_bytes=36<<30,new_bytes=size,new_limit_bytes=CAP,
                free_bytes=free,reserve_bytes=20<<30)


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    old=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with shared.guarded() as guard:
            guard.RUN_LIMIT=CAP
            yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=old


def parent_binding():
    from . import layer_ahead_13g as prior
    from .cpu_specialized import source_path
    config=read_json(PARENT/'run_config.json')
    for name,s in config['sources'].items():
        if sha_file(source_path(name))!=s:raise RuntimeError('Old frozen source changed: '+name)
    if not read_json(PARENT/'campaign_complete.json').get('passed'):
        raise RuntimeError('Original small experiment must be complete')
    return dict(config_sha256=sha_file(PARENT/'run_config.json'),
        complete_sha256=sha_file(PARENT/'campaign_complete.json'),reference=prior.evidence())


def freeze():
    names=sorted((BASE/'moe_am').glob('cache_ablation*.py'))
    tests=sorted((BASE/'tests').glob('test_cache_ablation*.py'))
    required={'cache_ablation.py','cache_ablation_policy.py','cache_ablation_gpu.py',
              'cache_ablation_live.py','cache_ablation_report.py'}
    if not required.issubset({p.name for p in names}):raise RuntimeError('Ablation implementation incomplete')
    data=dict(sources={str(p):sha_file(p) for p in names+tests},parent=parent_binding(),
        checkpoint_revision='604d5664dddd88a0433dbae533b7fe9472482de0',
        arms=list(ARMS),requests=5,rounds=3,smoke_trials=8,pilot_trials=60,
        seed=17,max_new_tokens=65,batch=1,threads=1,expert_slots=256,
        expert_payload_bytes=4429185024,GPU_sample_target_bytes=13000000000,
        shared_transfer_completion_events=2,common_GPU_resources=True,
        cache_ablation='Decode only: prefill unchanged; one-shot weights invalid after theirToken/layer use; prediction history unchanged.',
        no_coarse_or_fine_bank=True,global_artifact_limit=36<<30,new_artifact_limit=CAP,disk_reserve=20<<30)
    config=dict(data,identity=digest(data));path=ROOT/'config.json'
    if path.exists():
        if read_json(path)!=config:raise RuntimeError('Frozen ablation identity changed')
    else:
        ROOT.mkdir(parents=True,exist_ok=True);EX.mkdir(parents=True,exist_ok=True)
        for name,s in config['sources'].items():
            dest=EX/'source'/config['identity']/Path(name).relative_to(BASE)
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(name,dest)
            if sha_file(dest)!=s:raise RuntimeError('Source snapshot mismatch')
        atomic_json(path,config)
    return config


def prepare(lease,binding):
    import torch
    from .cpu_background_inputs import load_inputs
    from .gamma_async_experiment import PRIOR
    from .gamma_async_report import REQUEST_IDS
    from .layer_ahead_13g import prediction_reference
    records,prepared,_,precision,reference=load_inputs(dict(model_path=str(MODEL),lease_path=lease))
    manifest_path=PRIOR/'source_manifest.json';manifest=read_json(manifest_path)
    items={r['id']:r for r in manifest['traces']}
    request_rows=[]
    for rid in REQUEST_IDS:
        check_lease(lease);record,meta=prepared[rid];item=items[rid]
        for key,hashkey in (('metadata_path','metadata_sha256'),('trace_path','trace_sha256')):
            if sha_file(item[key])!=item[hashkey]:raise RuntimeError('Original request asset changed')
        if len(meta['generated_token_ids'])!=65 or int(item['n_decode'])!=64:
            raise RuntimeError('The fixed original timing request no longer has64decode forwards')
        refs=prediction_reference('l1',rid)
        if set(refs)!={(t,l) for t in range(64) for l in range(2,27)}:
            raise RuntimeError('The original one-layer predictor reference is incomplete')
        path=ROOT/'reference'/(hashlib.sha256(rid.encode()).hexdigest()[:24]+'.jsonl.gz')
        path.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(path,'wt',compresslevel=6) as stream:
            for (step,target),value in sorted(refs.items()):
                stream.write(json.dumps(dict(decode_step=step,target_layer=target,**value),
                                        sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
        request_rows.append(dict(id=rid,prompt=record['prompt'],input_ids=meta['input_ids'],
            metadata_path=item['metadata_path'],metadata_sha256=item['metadata_sha256'],
            trace_path=item['trace_path'],trace_sha256=item['trace_sha256'],n_decode=64,
            generated_token_ids=meta['generated_token_ids'],stop_reason=meta['stop_reason'],
            reference_path=str(path),reference_sha256=sha_file(path)))
    result=dict(passed=True,at=now(),identity=binding['identity'],request_ids=list(REQUEST_IDS),
        requests=request_rows,history_requests=len(records),source_manifest=str(manifest_path),
        source_manifest_sha256=sha_file(manifest_path),precision=precision,
        reused_reference=reference,no_coarse_or_fine_bank=True,
        accuracy_reused_not_rerun=True,expected_C_decode_copies=9984)
    atomic_json(ROOT/'inputs.json',result)
    if torch.cuda.is_initialized():raise RuntimeError('Preparation initialized CUDA')
    return dict(passed=True,inputs_sha256=sha_file(ROOT/'inputs.json'),request_count=len(request_rows))


def worker(phase,lease):
    import torch
    torch.set_num_threads(1);before=freeze();check_lease(lease);budget(16<<20)
    started=time.perf_counter()
    if phase=='prepare':
        names=['tests.'+p.stem for p in sorted((BASE/'tests').glob('test_cache_ablation*.py'))]
        tested=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names))
        if not tested.wasSuccessful() or tested.skipped or not tested.testsRun:
            raise RuntimeError('Ablation CPU contracts failed or skipped')
        output=prepare(lease,before);output['contracts']=tested.testsRun
    elif phase in ('smoke','pilot'):
        from .cache_transfer_probe import enforce_device_limit
        from .deepseek_13gb_lru_timing_v4 import DeviceSamples
        from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
        from .rolling_shared_observation import gpu_snapshot
        from .cache_ablation_gpu import run
        samples=DeviceSamples(lambda:gpu_snapshot(lease),maximum=500000)
        guard=SampledMemoryGuard(samples,enforce_device_limit,lease,fault_path=ROOT/'memory_fault.json').start()
        try:output=run(dict(stage=phase,model_path=str(MODEL),lease_path=lease,identity=before['identity']),guard)
        finally:guard.stop()
    elif phase=='report':
        from .cache_ablation_report import report
        output=report(ROOT)
    else:raise ValueError(phase)
    if not output.get('passed') or freeze()!=before:raise RuntimeError('Ablation phase or identity differs')
    if phase in ('prepare','report') and torch.cuda.is_initialized():raise RuntimeError('CPU phase initialized CUDA')
    check_lease(lease);budget()
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=before['identity'],phase=phase,
        at=now(),wall_s=time.perf_counter()-started,result=output))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .qwen36_exit_control import exit_race_control
    from .fifo_capacity_gpu_control import installed as ownership
    before=freeze();budget(16<<20);seal=ROOT/'receipts'/(phase+'.json');out=ROOT/'phases'/(phase+'.json')
    if seal.exists():
        value=read_json(seal)
        if not value['passed'] or value['identity']!=before['identity'] or value['output_sha256']!=sha_file(out):
            raise RuntimeError('Completed ablation phase changed')
        return value
    gpu=phase in ('smoke','pilot')
    with ownership(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        monitor_type=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with monitor_type(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.cache_ablation',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                atomic_json(ROOT/'status.json',dict(phase='waiting_'+phase,at=now(),automatic_resume=False))
                existing=set((EX/'guard/attempts').glob('reuse-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_race_control() as observations:
                            try:attempt=guard.run_gpu_container(monitor,argv,label='reuse-'+phase)
                            finally:atomic_json(EX/(phase+'_exit.json'),observations)
                    else:attempt=run_cpu_container(monitor,argv,label='reuse-'+phase)
                    break
                except BusinessBusy:monitor.rearm()
                except RuntimeError as error:
                    if not gpu or type(error) is not RuntimeError or error.args!=('Container root PID is not in its cgroup',):raise
                    created=set((EX/'guard/attempts').glob('reuse-'+phase+'_*'))-existing
                    if len(created)!=1 or not out.exists():raise
                    attempt=created.pop();t,r=read_json(attempt/'terminal.json'),read_json(attempt/'release.json')
                    if (t.get('ExitCode')!=0 or t.get('Running') is not False or t.get('Pid')!=0
                            or t.get('OOMKilled') or r.get('released') is not True
                            or r.get('gpu_release',{}).get('verified') is not True):raise
                    atomic_json(EX/(phase+'_exit_warning.json'),dict(warning=repr(error),attempt=str(attempt)));break
    terminal,release=read_json(attempt/'terminal.json'),read_json(attempt/'release.json')
    if (terminal.get('ExitCode')!=0 or terminal.get('Running') is not False or terminal.get('Pid')!=0
            or terminal.get('OOMKilled') or release.get('released') is not True
            or (gpu and release.get('gpu_release',{}).get('verified') is not True)
            or read_json(out)['identity']!=before['identity'] or freeze()!=before):
        raise RuntimeError('Ablation phase or resource release failed')
    value=dict(passed=True,identity=before['identity'],output_sha256=sha_file(out),attempt=str(attempt),
        terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json'),at=now())
    atomic_json(seal,value);return value


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=(*PHASES,'run','status','audit'))
    p.add_argument('--worker',action='store_true');p.add_argument('--lease-path',type=Path);args=p.parse_args()
    if args.worker:worker(args.command,args.lease_path)
    elif args.command=='audit':print(json.dumps(budget()))
    elif args.command=='status':print(json.dumps(read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else {'phase':'not_started'}))
    elif args.command=='run':
        for phase in PHASES:launch(phase)
        atomic_json(ROOT/'complete.json',dict(passed=True,identity=freeze()['identity'],automatic_resume=False,
                                            at=now(),resources=budget()))
        atomic_json(ROOT/'status.json',dict(phase='complete',automatic_resume=False,at=now()))
    else:launch(args.command)


if __name__=='__main__':main()
