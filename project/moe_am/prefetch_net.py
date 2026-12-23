"""Small opt-in net-prefetch pilot. Reuses science; never resumes old jobs."""
from contextlib import contextmanager
from pathlib import Path
import argparse
import json
import shutil
import time
import unittest

from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file

BASE=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/deepseek_prefetch_net_small_v1')
EX=Path('/opt/moe/data/execution/deepseek_prefetch_net_small_v1')
MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
CAP=256<<20
PHASES=('prepare','smoke','pilot','report')
TESTS=('cache','match','data','eval','policy','runtime','report')


def budget(additional=0):
    from .fine_sim_lru_spec import budget as parent
    from .gamma_gc_budget_guard_v1 import tree_bytes
    value=parent(additional);size=tree_bytes(ROOT)+tree_bytes(EX)
    if size+additional>CAP:raise RuntimeError('Small pilot reached256MiB; retain outputs and stop')
    return dict(value,new_campaign_bytes=size,new_campaign_limit_bytes=CAP)


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    prior=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with shared.guarded() as guard:
            guard.RUN_LIMIT=CAP
            yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=prior


def freeze():
    sources=list((BASE/'moe_am').glob('prefetch_net*.py'))+list((BASE/'tests').glob('test_prefetch_net*.py'))
    required={BASE/'moe_am'/f'prefetch_net_{n}.py' for n in ('cache','match','data','eval','policy','gpu','live','report')}
    if not required.issubset(sources):raise RuntimeError('Pilot implementation is incomplete')
    parent=ROOT.parent/'deepseek_fifo_capacity_v1'
    if not read_json(parent/'final_complete.json')['passed']:raise RuntimeError('Prior campaign is not sealed')
    data=dict(sources={str(p):sha_file(p) for p in sorted(sources)},
        parent_complete_sha256=sha_file(parent/'final_complete.json'),
        model_revision='604d5664dddd88a0433dbae533b7fe9472482de0',
        variants=['demand','original','optimized','selective'],diagnostics=['shadow','oracle'],
        requests=16,panels=['wildchat','gsm8k'],rounds=1,seed_selection=1701,seed_order=1702,
        fine_capacity=64,fine_initial='empty_each_request',coarse_records=1024,
        expert_slots=256,gpu_sample_target=13000000000,active_selective_layers=8,
        new_artifact_limit=CAP,global_limit=36<<30,disk_reserve=20<<30,
        note='Exploratory small test. No claim of repeatability from one timing round; no old controllers launched.')
    value=dict(data,identity=digest(data));path=ROOT/'config.json'
    if path.exists():
        if read_json(path)!=value:raise RuntimeError('Frozen small-pilot identity changed')
    else:
        ROOT.mkdir(parents=True,exist_ok=True);EX.mkdir(parents=True,exist_ok=True)
        for name,s in value['sources'].items():
            dest=EX/'source'/value['identity']/Path(name).relative_to(BASE)
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(name,dest)
            if sha_file(dest)!=s:raise RuntimeError('Snapshot mismatch')
        atomic_json(path,value)
    return value


def worker(phase,lease):
    import torch
    torch.set_num_threads(1);before=freeze();check_lease(lease);budget(16<<20)
    started=time.perf_counter()
    if phase=='prepare':
        suite=unittest.defaultTestLoader.loadTestsFromNames(['tests.test_prefetch_net_'+n for n in TESTS])
        tested=unittest.TextTestRunner(verbosity=2).run(suite)
        if not tested.wasSuccessful() or tested.skipped:raise RuntimeError('Small-pilot CPU tests failed/skipped')
        from .prefetch_net_data import prepare
        from .prefetch_net_eval import evaluate
        from .prefetch_net_policy import choose_layers
        selection=prepare(root=ROOT,guard=lambda:check_lease(lease))
        layer=choose_layers(ROOT);atomic_json(ROOT/'inputs/layer_policy.json',layer)
        output=evaluate(root=ROOT,model_path=MODEL,guard=lambda:check_lease(lease),binding=before)
        output=dict(output,contracts=tested.testsRun,requests=selection['request_count'])
    elif phase in ('smoke','pilot'):
        from .deepseek_13gb_lru_timing_v4 import DeviceSamples
        from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
        from .rolling_shared_observation import gpu_snapshot
        from .cache_transfer_probe import enforce_device_limit
        from .prefetch_net_gpu import run
        samples=DeviceSamples(lambda:gpu_snapshot(lease),maximum=500000)
        guard=SampledMemoryGuard(samples,enforce_device_limit,lease,fault_path=ROOT/'memory_fault.json').start()
        try:output=run(dict(stage=phase,model_path=str(MODEL),lease_path=lease,identity=before['identity']),guard)
        finally:guard.stop()
    elif phase=='report':
        from .prefetch_net_report import report
        output=report(ROOT)
    else:raise ValueError(phase)
    if output.get('passed') is not True or freeze()!=before:raise RuntimeError('Pilot phase result/identity differs')
    if phase in ('prepare','report') and torch.cuda.is_initialized():raise RuntimeError('CPU phase initialized CUDA')
    check_lease(lease);budget()
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,at=now(),phase=phase,
        identity=before['identity'],result=output,wall_s=time.perf_counter()-started))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .qwen36_exit_control import exit_race_control
    from .fifo_capacity_gpu_control import installed as ownership
    cfg=freeze();budget(16<<20);done=ROOT/'receipts'/(phase+'.json');out=ROOT/'phases'/(phase+'.json')
    if done.exists():
        value=read_json(done)
        if not value['passed'] or value['identity']!=cfg['identity'] or value['output_sha256']!=sha_file(out):
            raise RuntimeError('Completed phase changed')
        return value
    gpu=phase in ('smoke','pilot')
    with ownership(evidence_path=EX/(phase+'_control.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.prefetch_net',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                atomic_json(ROOT/'status.json',dict(phase='waiting_'+phase,at=now(),automatic_resume=False))
                existing=set((EX/'guard/attempts').glob('net-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_race_control() as exit_observations:
                            try:attempt=guard.run_gpu_container(monitor,argv,label='net-'+phase)
                            finally:atomic_json(EX/(phase+'_exit.json'),exit_observations)
                    else:attempt=run_cpu_container(monitor,argv,label='net-'+phase)
                    break
                except BusinessBusy:monitor.rearm()
                except RuntimeError as error:
                    if (not gpu or type(error) is not RuntimeError
                            or error.args!=('Container root PID is not in its cgroup',)):raise
                    new=set((EX/'guard/attempts').glob('net-'+phase+'_*'))-existing
                    if len(new)!=1 or not out.exists():raise
                    attempt=new.pop();t,r=read_json(attempt/'terminal.json'),read_json(attempt/'release.json')
                    if (t.get('ExitCode')!=0 or t.get('Running') is not False or t.get('Pid')!=0
                            or t.get('OOMKilled') or r.get('released') is not True
                            or r.get('gpu_release',{}).get('verified') is not True):raise
                    atomic_json(EX/(phase+'_exit_warning.json'),dict(warning=repr(error),attempt=str(attempt)));break
    terminal,release=read_json(attempt/'terminal.json'),read_json(attempt/'release.json')
    if (terminal.get('Running') is not False or terminal.get('Pid')!=0 or terminal.get('ExitCode')!=0
            or terminal.get('OOMKilled') or release.get('released') is not True
            or (gpu and release.get('gpu_release',{}).get('verified') is not True)
            or read_json(out)['identity']!=cfg['identity'] or freeze()!=cfg):
        raise RuntimeError('Pilot phase/release did not verify')
    value=dict(passed=True,identity=cfg['identity'],output_sha256=sha_file(out),attempt=str(attempt),
        terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json'),at=now())
    atomic_json(done,value);return value


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=(*PHASES,'run','status','audit'))
    p.add_argument('--worker',action='store_true');p.add_argument('--lease-path',type=Path);args=p.parse_args()
    if args.worker:worker(args.command,args.lease_path)
    elif args.command=='status':print(json.dumps(read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else {'phase':'not_started'}))
    elif args.command=='audit':print(json.dumps(budget()))
    elif args.command=='run':
        for phase in PHASES:launch(phase)
        atomic_json(ROOT/'complete.json',dict(passed=True,automatic_resume=False,at=now(),identity=freeze()['identity']))
        atomic_json(ROOT/'status.json',dict(phase='complete',at=now(),automatic_resume=False))
    else:launch(args.command)


if __name__=='__main__':main()
