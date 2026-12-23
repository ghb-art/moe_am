"""CPU-only final report over sealed capacity, performance and wait evidence."""
from pathlib import Path
import argparse
import json
import shutil
import unittest

from .common import BusinessBusy,atomic_json,check_lease,now,read_json,sha_file,digest
from . import fifo_capacity as base

EX=base.EXECUTION/'wait_finalization'


def binding():
    release=read_json(base.ROOT/'wait_probe/release_complete.json')
    if release.get('passed') is not True:raise RuntimeError('Wait-probe resources must be verified first')
    paths=[Path(__file__),Path(__file__).with_name('fifo_capacity_wait_report.py'),
           base.BASE/'tests/test_fifo_capacity_wait_report.py']
    data=dict(sources={str(p):sha_file(p) for p in paths},
        primary_complete_sha256=sha_file(base.ROOT/'complete.json'),
        original_report_sha256=sha_file(base.ROOT/'report/complete.json'),
        probe_release_sha256=sha_file(base.ROOT/'wait_probe/release_complete.json'))
    return dict(data,identity=digest(data))


def worker(lease):
    import torch
    torch.set_num_threads(1);before=binding();check_lease(lease);base.budget(4<<20)
    tests=unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromName('tests.test_fifo_capacity_wait_report'))
    if not tests.wasSuccessful() or tests.skipped:raise RuntimeError('Final report tests failed or skipped')
    from .fifo_capacity_wait_report import report
    result=report(base.ROOT)
    if not result.get('passed') or not result.get('full_scope_complete'):
        raise RuntimeError('Final report has missing evidence')
    if binding()!=before or torch.cuda.is_initialized():raise RuntimeError('CPU finalization identity/CUDA changed')
    check_lease(lease);base.budget()
    atomic_json(EX/'worker_complete.json',dict(passed=True,at=now(),binding=before,contracts=tests.testsRun,
        report_sha256=sha_file(base.ROOT/'final_report/complete.json'),CUDA_initialized=False))


def run():
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    EX.mkdir(parents=True,exist_ok=True);before=binding();base.budget(4<<20)
    done=EX/'release_complete.json'
    if done.exists():
        value=read_json(done)
        if value['binding']!=before or not value['passed']:raise RuntimeError('Finalization seal changed')
        return value
    for name,s in before['sources'].items():
        p=EX/'source'/before['identity']/Path(name).relative_to(base.BASE);p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():shutil.copyfile(name,p)
        assert sha_file(p)==s
    with base.guarded() as guard:
        cls=cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=base.ROOT,execution=base.EXECUTION,poll=1) as monitor:
            configure(monitor,base.ROOT,base.MODEL)
            argv=['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
                'MKL_NUM_THREADS=1','python3','-m','moe_am.fifo_capacity_wait_finalize','run',
                '--worker','--lease-path',str(monitor.path)]
            while True:
                try:attempt=run_cpu_container(monitor,argv,label='fifo-wait-report');break
                except BusinessBusy:monitor.rearm()
    terminal,release=read_json(attempt/'terminal.json'),read_json(attempt/'release.json')
    proof=read_json(EX/'worker_complete.json')
    if (terminal.get('ExitCode')!=0 or terminal.get('Running') is not False or terminal.get('Pid')!=0
            or terminal.get('OOMKilled') or release.get('released') is not True
            or not proof.get('passed') or proof['binding']!=before or binding()!=before):
        raise RuntimeError('Final report or CPU release did not verify')
    result=dict(passed=True,at=now(),binding=before,attempt=str(attempt),worker_sha256=sha_file(EX/'worker_complete.json'),
        terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json'))
    atomic_json(done,result)
    atomic_json(base.ROOT/'final_complete.json',dict(passed=True,at=now(),automatic_resume=False,
        primary_science_reused=True,formal_requests=45,additional_diagnostic_requests=15,
        limitations=['Exact hardware semaphore stall was not measured; the additional15 trials report a qualified event envelope.',
            '64GiB cgroup limits were applied, but process RSS/PSS and cgroup charge are different accounting scopes; actual cgroup peak was not saved and the accounting difference remains unexplained.'],
        primary_complete_sha256=sha_file(base.ROOT/'complete.json'),
        probe_release_sha256=sha_file(base.ROOT/'wait_probe/release_complete.json'),
        final_report_sha256=sha_file(base.ROOT/'final_report/complete.json'),
        final_cpu_release_sha256=sha_file(done),resources=base.budget()))
    print(json.dumps({'passed':True,'report':str(base.ROOT/'final_report/summary.md')}));return result


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','status'))
    p.add_argument('--worker',action='store_true');p.add_argument('--lease-path',type=Path);args=p.parse_args()
    if args.worker:worker(args.lease_path)
    elif args.command=='run':run()
    else:print(json.dumps({'complete':(base.ROOT/'final_complete.json').exists()}))


if __name__=='__main__':main()
