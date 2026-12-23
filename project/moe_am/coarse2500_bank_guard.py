"""Run the 2500-row bank audit using the user's explicitly approved limit."""
from __future__ import annotations
import argparse
from pathlib import Path

from .common import atomic_json,now,read_json,sha_file
from . import coarse2500_prepare as prep

PROJECT=Path('/opt/moe/project')
NAMES=('moe_am/coarse2500_bank_guard.py','moe_am/coarse_2500_bank.py',
       'tests/test_coarse_2500_bank.py','moe_am/coarse_2500_manifest.py',
       'moe_am/coarse_diverse_build.py','moe_am/wildchat_bank.py',
       'moe_am/fine_sim_lru_state.py')


def hashes():return {n:sha_file(PROJECT/n) for n in NAMES}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contracts','audit'))
    phase=parser.parse_args().phase
    from . import cpu_fast_pipeline as shared
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .speculating_experts import usable
    before=hashes();prep.budget(4<<20)
    auth=prep.EX/'coarse_limit_authorization.json'
    if read_json(auth).get('coarse_limit_bytes')!=600_000_000:
        raise ValueError('Explicit 600 MB coarse-data authorization is required')
    if phase=='audit':
        if read_json(prep.EX/'bank_contracts.json')['sources']!=before:
            raise ValueError('Bank source differs from tested version')
        if not read_json(prep.EX/'prepare_index.json')['passed']:
            raise ValueError('The source-bound 2500 coordinate index is required')
    old=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=prep.ROOT,prep.EX,prep.budget
    try:
        with installed(evidence_path=prep.EX/'bank_ownership.json'),shared.guarded() as guard:
            guard.RUN_LIMIT=32<<20
            with cpu_monitor_type(guard.GammaBudgetMonitor)(output=prep.ROOT,execution=prep.EX,poll=1) as monitor:
                configure(monitor,prep.ROOT,PROJECT/'models/DeepSeek-V2-Lite-604d5664')
                env=['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
                if phase=='contracts':
                    code=("import sys,unittest;sys.path.insert(0,'/opt/moe/project/tests');"
                          "suite=unittest.TestLoader().loadTestsFromName('test_coarse_2500_bank');"
                          "sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())")
                    argv=env+['python3','-c',code]
                else:
                    argv=env+['python3','-m','moe_am.coarse_2500_bank','--index',str(prep.ROOT/'selection.json'),
                              '--audit',str(prep.ROOT/'bank_audit.json'),'--lease',str(monitor.path),
                              '--coarse-limit-bytes','600000000']
                attempt=run_cpu_container(monitor,argv,label='fine500-bank-'+phase)
        if not usable(attempt,False) or hashes()!=before:
            raise RuntimeError('Bank worker, release or source identity failed')
        if phase=='audit' and not read_json(prep.ROOT/'bank_audit.json')['passed']:
            raise ValueError('Independent bank audit did not pass')
        atomic_json(prep.EX/('bank_'+phase+'.json'),{'passed':True,'at':now(),'sources':before,
            'authorization_sha256':sha_file(auth),'attempt':str(attempt),
            'worker_sha256':sha_file(attempt/'worker.log'),
            'release_sha256':sha_file(attempt/'release.json'),'budget':prep.budget()})
    finally:
        shared.ROOT,shared.EXECUTION,shared.space=old


if __name__=='__main__':main()
