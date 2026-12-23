"""CPU-only supplementary resource accounting over the sealed small pilot."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil

from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file
from . import prefetch_net as base

AUDIT=base.EX/'completion_audit/audit_resources.py'
OUT=base.EX/'finalization'


def binding():
    if not read_json(base.ROOT/'complete.json')['passed']:raise RuntimeError('Pilot must be sealed first')
    paths=(Path(__file__),AUDIT)
    d=dict(sources={str(p):sha_file(p) for p in paths},
        pilot_complete_sha256=sha_file(base.ROOT/'complete.json'),
        report_complete_sha256=sha_file(base.ROOT/'report/complete.json'))
    return dict(d,identity=digest(d))


def worker(lease):
    import subprocess,sys
    before=binding();check_lease(lease);base.budget(4<<20)
    # The standalone audit only reads sealed scientific data. Its nine fixture
    # tests and real run execute under the same2CPU/4GiB CPU container.
    for command in ('self-test','run'):
        argv=[sys.executable,str(AUDIT),command]
        result=subprocess.run(argv,check=False)
        if result.returncode:raise RuntimeError('Supplementary resource audit failed: '+command)
        check_lease(lease)
    if binding()!=before:raise RuntimeError('Finalization source changed')
    atomic_json(OUT/'worker_complete.json',dict(passed=True,at=now(),binding=before,
        resource_audit_sha256=sha_file(base.EX/'completion_audit/resource_complete.json')))


def run():
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    before=binding();OUT.mkdir(parents=True,exist_ok=True);done=OUT/'release_complete.json'
    if done.exists():
        value=read_json(done)
        if not value['passed'] or value['binding']!=before:raise RuntimeError('Final release identity differs')
        return value
    for name,s in before['sources'].items():
        path=OUT/'source'/before['identity']/Path(name).name;path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():shutil.copyfile(name,path)
        if sha_file(path)!=s:raise RuntimeError('Final source snapshot differs')
    with base.guarded() as guard:
        cls=cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=base.ROOT,execution=base.EX,poll=1) as monitor:
            configure(monitor,base.ROOT,base.MODEL)
            argv=['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
                'MKL_NUM_THREADS=1','python3','-m','moe_am.net_small_finalize','run',
                '--worker','--lease-path',str(monitor.path)]
            while True:
                try:attempt=run_cpu_container(monitor,argv,label='net-final-resources');break
                except BusinessBusy:monitor.rearm()
    terminal,release=read_json(attempt/'terminal.json'),read_json(attempt/'release.json')
    proof=read_json(OUT/'worker_complete.json')
    if (terminal.get('ExitCode')!=0 or terminal.get('Running') is not False or terminal.get('Pid')!=0
            or terminal.get('OOMKilled') or release.get('released') is not True or not proof['passed']
            or proof['binding']!=before or binding()!=before):raise RuntimeError('Final resources did not verify')
    final=dict(passed=True,at=now(),binding=before,attempt=str(attempt),
        worker_sha256=sha_file(OUT/'worker_complete.json'),terminal_sha256=sha_file(attempt/'terminal.json'),
        release_sha256=sha_file(attempt/'release.json'))
    atomic_json(done,final)
    atomic_json(base.ROOT/'final_complete.json',dict(passed=True,at=now(),automatic_resume=False,
        pilot_complete_sha256=sha_file(base.ROOT/'complete.json'),
        report_sha256=sha_file(base.ROOT/'report/complete.json'),
        resource_audit_sha256=sha_file(base.EX/'completion_audit/resource_complete.json'),
        CPU_final_release_sha256=sha_file(done),resources=base.budget()))
    print(json.dumps({'passed':True,'report':str(base.ROOT/'report/summary.md')}));return final


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','status'))
    p.add_argument('--worker',action='store_true');p.add_argument('--lease-path',type=Path);args=p.parse_args()
    if args.worker:worker(args.lease_path)
    elif args.command=='run':run()
    else:print(json.dumps({'complete':(base.ROOT/'final_complete.json').exists()}))


if __name__=='__main__':main()
