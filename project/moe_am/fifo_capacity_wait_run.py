"""Independent GPU-dependency probe; sealed primary measurements are reused."""
from pathlib import Path
import argparse
import json
import shutil
import time
import unittest

from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file
from . import fifo_capacity as base

OUT=base.ROOT/'wait_probe'
EX=base.EXECUTION/'wait_probe'


def binding():
    primary=read_json(base.ROOT/'complete.json')
    report=read_json(base.ROOT/'report/complete.json')
    if not primary.get('passed') or not report.get('full_scope_complete'):
        raise RuntimeError('Finish primary45-request comparison first')
    gpu=read_json(base.ROOT/'receipts/request.json')['binding']
    for name,s in gpu['sources'].items():
        if sha_file(name)!=s:raise RuntimeError('Frozen primary source changed: '+name)
    paths=[Path(__file__),Path(__file__).with_name('fifo_capacity_wait_probe.py'),
        Path(__file__).with_name('fifo_capacity_gpu_control.py'),
        base.BASE/'tests/test_fifo_capacity_wait_probe.py']
    data=dict(primary_complete_sha256=sha_file(base.ROOT/'complete.json'),
        primary_report_sha256=sha_file(base.ROOT/'report/complete.json'),
        primary_request_sha256=sha_file(base.ROOT/'gpu/request/complete.json'),
        primary_45_unchanged=True,capacity=64,diagnostic_requests=15,
        sources={str(p):sha_file(p) for p in paths},
        scope='Separate dependency timing probes; not a remeasurement of primary45 performance')
    return dict(data,identity=digest(data))


def worker(lease):
    import torch
    torch.set_num_threads(1)
    before=binding();check_lease(lease);base.budget(16<<20)
    tests=unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromName('tests.test_fifo_capacity_wait_probe'))
    if not tests.wasSuccessful() or tests.skipped:raise RuntimeError('Probe contracts failed or skipped')
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .rolling_shared_observation import gpu_snapshot
    from .cache_transfer_probe import enforce_device_limit
    from .fifo_capacity_wait_probe import run
    samples=DeviceSamples(lambda:gpu_snapshot(lease),maximum=500000)
    guard=SampledMemoryGuard(samples,enforce_device_limit,lease,fault_path=OUT/'memory_fault.json').start()
    try:
        result=run(dict(model_path=str(base.MODEL),lease_path=lease,identity=before['identity'],
                        capacity=64,output_root=str(OUT)),guard)
    finally:guard.stop()
    if not result.get('passed') or binding()!=before:raise RuntimeError('Probe result/source differs')
    check_lease(lease);base.budget()
    atomic_json(OUT/'worker_complete.json',dict(passed=True,at=now(),binding=before,
        result=result,contracts=tests.testsRun,CUDA_initialized=torch.cuda.is_initialized()))


def run():
    from .history_prediction import configure
    from .qwen36_exit_control import exit_race_control
    from .fifo_capacity_gpu_control import installed
    OUT.mkdir(parents=True,exist_ok=True);EX.mkdir(parents=True,exist_ok=True)
    before=binding();base.budget(16<<20)
    seal=OUT/'release_complete.json'
    if seal.exists():
        value=read_json(seal)
        if not value['passed'] or value['binding']!=before:raise RuntimeError('Completed probe identity differs')
        return value
    for name,s in before['sources'].items():
        target=EX/'source'/before['identity']/Path(name).relative_to(base.BASE)
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copyfile(name,target)
        assert sha_file(target)==s
    atomic_json(OUT/'config.json',before)
    with installed(evidence_path=EX/'control_observations.json'),base.guarded() as adapter:
        with adapter.GammaBudgetMonitor(output=base.ROOT,execution=base.EXECUTION,poll=1) as monitor:
            configure(monitor,base.ROOT,base.MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
                'python3','-m','moe_am.fifo_capacity_wait_run','run','--worker','--lease-path',str(monitor.path)]
            while True:
                atomic_json(OUT/'status.json',dict(phase='waiting_gpu',at=now()))
                existing=set((base.EXECUTION/'guard/attempts').glob('fifo-wait-probe_*'))
                control_warning=None
                try:
                    with exit_race_control() as observations:
                        try:attempt=adapter.run_gpu_container(monitor,argv,label='fifo-wait-probe')
                        finally:atomic_json(EX/'exit_observations.json',observations)
                    break
                except BusinessBusy:monitor.rearm()
                except RuntimeError as error:
                    if type(error) is not RuntimeError or error.args!=('Container root PID is not in its cgroup',):
                        raise
                    created=set((base.EXECUTION/'guard/attempts').glob('fifo-wait-probe_*'))-existing
                    if len(created)!=1:raise
                    attempt=created.pop()
                    if not (OUT/'worker_complete.json').exists():raise
                    terminal,release=read_json(attempt/'terminal.json'),read_json(attempt/'release.json')
                    if (terminal.get('ExitCode')!=0 or terminal.get('Running') is not False
                            or terminal.get('Pid')!=0 or terminal.get('OOMKilled')
                            or release.get('released') is not True
                            or release.get('gpu_release',{}).get('verified') is not True):raise
                    control_warning=repr(error);break
    terminal,release=read_json(attempt/'terminal.json'),read_json(attempt/'release.json')
    proof=read_json(OUT/'worker_complete.json')
    if (terminal.get('ExitCode')!=0 or terminal.get('Running') is not False or terminal.get('Pid')!=0
            or terminal.get('OOMKilled') or release.get('released') is not True
            or release.get('gpu_release',{}).get('verified') is not True
            or not proof.get('passed') or proof['binding']!=before or binding()!=before):
        raise RuntimeError('Probe science or release verification failed')
    value=dict(passed=True,at=now(),binding=before,attempt=str(attempt),
        worker_sha256=sha_file(OUT/'worker_complete.json'),terminal_sha256=sha_file(attempt/'terminal.json'),
        release_sha256=sha_file(attempt/'release.json'),control_warning=control_warning)
    atomic_json(seal,value);atomic_json(OUT/'status.json',dict(phase='complete',at=now(),automatic_resume=False))
    print(json.dumps({'passed':True,'root':str(OUT)}));return value


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','status'))
    p.add_argument('--worker',action='store_true');p.add_argument('--lease-path',type=Path)
    args=p.parse_args()
    if args.worker:worker(args.lease_path)
    elif args.command=='run':run()
    else:print(json.dumps(read_json(OUT/'status.json') if (OUT/'status.json').exists() else {'phase':'not_started'}))


if __name__=='__main__':main()
