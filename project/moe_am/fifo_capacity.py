"""Small FIFO validation, held-out replay, then a three-arm live comparison.

This independent campaign reuses sealed data and runtimes; it never starts the
older controllers or writes their scientific outputs.
"""
from pathlib import Path
from contextlib import contextmanager
import argparse
import json
import shutil
import time
import unittest

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file

BASE = Path('/opt/moe/project')
ROOT = Path('/opt/moe/data/results/deepseek_fifo_capacity_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_fifo_capacity_v1')
PARENT = ROOT.parent/'deepseek_wildchat_fine_sim_lru_v1'
MODEL = Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
CAP = 512 << 20
PHASES = ('contracts','validation','test','benchmark','smoke','request','report')


def budget(additional=0):
    from .fine_sim_lru_spec import budget as old_budget
    from .gamma_gc_budget_guard_v1 import tree_bytes
    value = old_budget(additional)
    size = tree_bytes(ROOT)+tree_bytes(EXECUTION)
    if size+additional > CAP:
        raise RuntimeError('New capacity/live campaign would exceed512MiB; preserve data and stop')
    return dict(value, new_campaign_bytes=size, new_campaign_limit_bytes=CAP)


def binding(phase):
    parent = read_json(PARENT/'complete.json')
    if not parent.get('passed') or parent.get('requirements_verified')!=54:
        raise RuntimeError('The parent study must be sealed')
    for name,s in parent['source_hashes'].items():
        if sha_file(name)!=s:raise RuntimeError('Frozen parent source changed: '+name)
    names = ['fifo_capacity.py','fifo_capacity_replay.py']
    tests = ['test_fifo_capacity_replay.py']
    if phase in ('smoke','request'):
        names += ['fifo_capacity_core.py','fifo_capacity_live.py','fifo_capacity_gpu.py']
        tests += ['test_fifo_capacity_core.py','test_fifo_capacity_live.py']
    if phase=='report':names += ['fifo_capacity_report.py']
    paths = [BASE/'moe_am'/n for n in names]+[BASE/'tests'/n for n in tests]
    value = dict(parent_complete_sha256=sha_file(PARENT/'complete.json'),
        sources={str(p):sha_file(p) for p in paths},
        revision=parent['model_revision'],phase=phase,
        global_limit_bytes=36<<30,disk_reserve_bytes=20<<30,new_limit_bytes=CAP,
        fine_capacities=[64,256],expert_slots=256,gpu_sample_target_bytes=13000000000)
    if phase in ('test','benchmark','smoke','request','report'):
        value['selection_sha256']=sha_file(ROOT/'selection.json')
    return dict(value,identity=digest(value))


def status(phase, **values):
    atomic_json(ROOT/'status.json',dict(phase=phase,at=now(),automatic_resume=False,**values))


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    old=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=ROOT,EXECUTION,budget
    try:
        with shared.guarded() as guard:
            guard.RUN_LIMIT=CAP
            yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=old


def cpu_context():
    from .coarse_replay import context
    return context(MODEL)


def worker(phase,lease):
    import torch
    torch.set_num_threads(1)
    check_lease(lease);budget(32<<20)
    before=binding(phase);start=time.monotonic()
    if phase=='contracts':
        suite=unittest.defaultTestLoader.loadTestsFromNames(['tests.test_fifo_capacity_replay'])
        result=unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful() or result.skipped or not result.testsRun:
            raise RuntimeError('Capacity CPU contracts failed or skipped')
        output=dict(passed=True,tests=result.testsRun,skipped=0)
    elif phase in ('validation','test','benchmark'):
        from . import fifo_capacity_replay as replay
        output=getattr(replay,phase)(cpu_context(),root=ROOT,lease=lease,bindings=before)
    elif phase in ('smoke','request'):
        suite=unittest.defaultTestLoader.loadTestsFromNames(
            ['tests.test_fifo_capacity_core','tests.test_fifo_capacity_live'])
        result=unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful() or result.skipped:
            raise RuntimeError('Live capacity contracts failed or skipped')
        from .deepseek_13gb_lru_timing_v4 import DeviceSamples
        from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
        from .cache_transfer_probe import enforce_device_limit
        from .rolling_shared_observation import gpu_snapshot
        from .fifo_capacity_gpu import run
        samples=DeviceSamples(lambda:gpu_snapshot(lease),maximum=500000)
        guard=SampledMemoryGuard(samples,enforce_device_limit,lease,fault_path=ROOT/'memory_fault.json').start()
        try:
            selected=read_json(ROOT/'selection.json')['capacity']
            output=run(dict(stage=phase,capacity=selected,model_path=str(MODEL),
                            lease_path=lease,identity=before['identity']),guard)
        finally:guard.stop()
    elif phase=='report':
        from .fifo_capacity_report import report
        output=report(ROOT)
    else:raise ValueError(phase)
    if not isinstance(output,dict) or output.get('passed') is not True:
        raise RuntimeError('Phase did not complete: '+phase)
    if phase not in ('smoke','request') and torch.cuda.is_initialized():
        raise RuntimeError('CPU-only phase initialized CUDA')
    if binding(phase)!=before:raise RuntimeError('Phase source changed during execution')
    check_lease(lease);budget()
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,at=now(),binding=before,
        result=output,wall_seconds=time.monotonic()-start,CUDA_initialized=torch.cuda.is_initialized()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .qwen36_exit_control import exit_race_control
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    before=binding(phase);budget(32<<20)
    seal=ROOT/'receipts'/(phase+'.json');output=ROOT/'phases'/(phase+'.json')
    if seal.exists():
        proof=read_json(seal)
        if not proof.get('passed') or proof['binding']!=before or proof['output_sha256']!=sha_file(output):
            raise RuntimeError('Completed phase identity differs: '+phase)
        return proof
    for name,expected in before['sources'].items():
        dest=EXECUTION/'source'/before['identity']/Path(name).relative_to(BASE)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copyfile(name,dest)
        if sha_file(dest)!=expected:raise RuntimeError('Source snapshot differs')
    gpu=phase in ('smoke','request')
    with guarded() as adapter:
        monitor_type=adapter.GammaBudgetMonitor if gpu else cpu_monitor_type(adapter.GammaBudgetMonitor)
        with monitor_type(output=ROOT,execution=EXECUTION,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.fifo_capacity',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                status('waiting_gpu' if gpu else 'waiting_cpu',stage=phase)
                try:
                    if gpu:
                        with exit_race_control() as observations:
                            try:attempt=adapter.run_gpu_container(monitor,argv,label='fifo-capacity-'+phase)
                            finally:atomic_json(EXECUTION/(phase+'_exit.json'),observations)
                    else:attempt=run_cpu_container(monitor,argv,label='fifo-capacity-'+phase)
                    break
                except BusinessBusy:monitor.rearm()
    terminal,release=read_json(attempt/'terminal.json'),read_json(attempt/'release.json')
    if terminal.get('Running') is not False or terminal.get('Pid')!=0 or terminal.get('ExitCode')!=0 or terminal.get('OOMKilled') or release.get('released') is not True:
        raise RuntimeError('Worker or resource release failed: '+str(attempt))
    if gpu and release.get('gpu_release',{}).get('verified') is not True:
        raise RuntimeError('GPU release not confirmed')
    if read_json(output).get('binding')!=before or binding(phase)!=before:
        raise RuntimeError('Worker receipt identity differs')
    proof=dict(passed=True,binding=before,attempt=str(attempt),output_sha256=sha_file(output),
        terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json'),at=now())
    atomic_json(seal,proof);status('completed_'+phase)
    return proof


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=(*PHASES,'audit','select','run','status'))
    parser.add_argument('--worker',action='store_true');parser.add_argument('--lease-path',type=Path)
    parser.add_argument('--capacity',type=int,choices=(64,256));parser.add_argument('--reason')
    args=parser.parse_args()
    if args.worker:worker(args.command,args.lease_path)
    elif args.command=='audit':print(json.dumps(budget(),ensure_ascii=False,indent=2))
    elif args.command=='status':print(json.dumps(read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else {'phase':'not_started'},ensure_ascii=False))
    elif args.command=='select':
        if args.capacity is None or not args.reason:parser.error('select requires --capacity and --reason')
        from .fifo_capacity_replay import freeze_selection
        print(json.dumps(freeze_selection(args.capacity,args.reason,root=ROOT),ensure_ascii=False))
    elif args.command=='run':
        for phase in PHASES:
            if phase=='test' and not (ROOT/'selection.json').exists():
                status('validation_complete_capacity_selection_pending')
                print('Validation completed; freeze capacity from validation before held-out tests.');return
            launch(phase)
        status('complete');atomic_json(ROOT/'complete.json',dict(passed=True,at=now(),automatic_resume=False))
    else:launch(args.command)


if __name__=='__main__':main()
