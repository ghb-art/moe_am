"""Guarded collection of the 40 independently reviewed real decode traces."""
from __future__ import annotations
import argparse
from pathlib import Path
import shutil

from .common import atomic_json, check_lease, now, read_json, sha_file
from . import coarse2500_prepare as prep

PROJECT=Path('/opt/moe/project')
FILES=('moe_am/wildchat_400_capture_control.py','moe_am/wildchat_400_collect.py',
       'tests/test_wildchat_400_collect.py','moe_am/wildchat_oneahead_collect.py',
       'moe_am/wildchat_oneahead_metadata.py',
       'moe_am/coarse_2500_bank.py','moe_am/coarse_2500_manifest.py',
       'moe_am/gamma_async_guard.py','moe_am/prefetch_exit.py')
CAP=640<<20


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    size=tree_bytes(prep.ROOT)+tree_bytes(prep.EX)
    total=tree_bytes(prep.ROOT.parent)+tree_bytes(prep.EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    if type(additional) is not int or additional<0 or size+additional>CAP or total+additional>36<<30 or free-additional<20<<30:
        raise RuntimeError('Study budget or 20 GiB free-space reserve reached')
    return {'new_bytes':size,'global_bytes':total,'free_bytes':free}


def sources():return {name:sha_file(PROJECT/name) for name in FILES}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contracts','collect','status'))
    phase=parser.parse_args().phase
    if phase=='status':
        root=prep.ROOT/'collection/new40/evaluation/requests'
        print({'budget':budget(),'completed_requests':len(list(root.glob('*/complete.json'))),
               'capture_complete':(prep.ROOT/'collection/new40/complete.json').exists()})
        return
    from . import cpu_fast_pipeline as shared
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    if not read_json(prep.EX/'review_complete.json')['passed'] or not read_json(prep.EX/'bank_audit.json')['passed']:
        raise ValueError('Reviewed inputs and the audited 2500-row bank are required')
    before=sources();budget((500<<20) if phase=='collect' else (4<<20))
    if phase=='collect' and read_json(prep.EX/'capture_contracts.json')['sources']!=before:
        raise ValueError('Capture source differs from verified CPU contracts')
    old=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=prep.ROOT,prep.EX,budget
    try:
        with installed(evidence_path=prep.EX/('capture_'+phase+'_ownership.json')),shared.guarded() as guard:
            guard.RUN_LIMIT=CAP
            kind=guard.GammaBudgetMonitor if phase=='collect' else cpu_monitor_type(guard.GammaBudgetMonitor)
            with kind(output=prep.ROOT,execution=prep.EX,poll=1) as monitor:
                configure(monitor,prep.ROOT,PROJECT/'models/DeepSeek-V2-Lite-604d5664')
                env=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MAX_JOBS=1']
                if phase=='contracts':
                    code=("import sys,unittest;sys.path.insert(0,'/opt/moe/project/tests');"
                          "suite=unittest.TestLoader().loadTestsFromName('test_wildchat_400_collect');"
                          "sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())")
                    argv=env+['CUDA_VISIBLE_DEVICES=','python3','-c',code]
                    attempt=run_cpu_container(monitor,argv,label='fresh40-capture-contracts')
                else:
                    argv=env+['python3','-m','moe_am.wildchat_400_collect','--lease',str(monitor.path)]
                    with exit_control(guard,prep.EX/'capture_exit.json',lambda:check_lease(monitor.path) or True):
                        attempt=guard.run_gpu_container(monitor,argv,label='fresh40-capture')
        if not usable(attempt,phase=='collect') or sources()!=before:
            raise RuntimeError('Capture worker, source or exact resource release not verified')
        if phase=='collect':
            result=read_json(prep.ROOT/'collection/new40/complete.json')
            if not result.get('passed') or result.get('request_count')!=40:
                raise ValueError('All 40 native trajectories must be committed')
        atomic_json(prep.EX/('capture_'+phase+'.json'),{'passed':True,'at':now(),'sources':before,
            'attempt':str(attempt),'worker_sha256':sha_file(attempt/'worker.log'),
            'release_sha256':sha_file(attempt/'release.json'),'budget':budget()})
    finally:
        shared.ROOT,shared.EXECUTION,shared.space=old


if __name__=='__main__':main()
