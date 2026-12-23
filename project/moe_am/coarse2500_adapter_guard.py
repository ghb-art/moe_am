"""Run the approved coarse-bank adapter checks in the existing CPU guard."""
from __future__ import annotations
import argparse
from pathlib import Path
from .common import atomic_json, check_lease, now, read_json, sha_file
from . import coarse2500_prepare as prep
from . import wildchat_400_capture_control as study

PROJECT=Path('/opt/moe/project')
FILES=('moe_am/coarse2500_adapter_guard.py','moe_am/coarse_2500_adapter.py',
       'tests/test_coarse_2500_adapter.py','moe_am/coarse_2500_bank.py',
       'moe_am/coarse_2500_manifest.py')

def sources():
    return {name:sha_file(PROJECT/name) for name in FILES}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contracts','prepare'))
    phase=parser.parse_args().phase
    from . import cpu_fast_pipeline as shared
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .speculating_experts import usable
    before=sources(); study.budget(4<<20)
    if phase=='prepare' and read_json(prep.EX/'adapter_contracts.json')['sources']!=before:
        raise ValueError('Adapter source differs from verified CPU contracts')
    old=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=prep.ROOT,prep.EX,study.budget
    try:
        with installed(evidence_path=prep.EX/('adapter_'+phase+'_ownership.json')),shared.guarded() as guard:
            guard.RUN_LIMIT=study.CAP
            with cpu_monitor_type(guard.GammaBudgetMonitor)(output=prep.ROOT,execution=prep.EX,poll=1) as monitor:
                configure(monitor,prep.ROOT,PROJECT/'models/DeepSeek-V2-Lite-604d5664')
                env=['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
                if phase=='contracts':
                    code=("import sys,unittest;sys.path.insert(0,'/opt/moe/project/tests');"
                          "suite=unittest.TestLoader().loadTestsFromName('test_coarse_2500_adapter');"
                          "sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())")
                    argv=env+['python3','-c',code]
                else:
                    argv=env+['python3','-m','moe_am.coarse_2500_adapter','prepare',
                              '--bank-dir',str(prep.ROOT/'bank'),'--lease',str(monitor.path)]
                attempt=run_cpu_container(monitor,argv,label='fine500-adapter-'+phase)
        if not usable(attempt,False) or sources()!=before:
            raise RuntimeError('Adapter worker, source or exact resource release not verified')
        atomic_json(prep.EX/('adapter_'+phase+'.json'),{'passed':True,'at':now(),'sources':before,
            'attempt':str(attempt),'worker_sha256':sha_file(attempt/'worker.log'),
            'release_sha256':sha_file(attempt/'release.json'),'budget':study.budget()})
    finally:
        shared.ROOT,shared.EXECUTION,shared.space=old

if __name__=='__main__':main()
