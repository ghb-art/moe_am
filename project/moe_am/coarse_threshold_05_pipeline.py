"""CPU-only guarded controller for the coarse-bank 0.5 threshold study."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from .common import atomic_json, now, read_json, sha_file

ROOT = Path('/opt/moe/data/results/deepseek_coarse_threshold_05_v1')
EX = Path('/opt/moe/data/execution/deepseek_coarse_threshold_05_v1')
PROJECT = Path('/opt/moe/project')
FILES = ('moe_am/coarse_threshold_05_pipeline.py', 'moe_am/coarse_threshold_05.py',
         'tests/test_coarse_threshold_05.py', 'moe_am/coarse_maxdiv_select.py',
         'moe_am/coarse_diverse_select.py', 'moe_am/wildchat_bank.py',
         'moe_am/cpu_fast_pipeline.py', 'moe_am/c4_guarded_docker_v1.py',
         'moe_am/cpu_incremental_cpu_guard.py', 'moe_am/gamma_async_guard.py')


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    new=tree_bytes(ROOT)+tree_bytes(EX)
    total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    if new+additional>32<<20 or total+additional>36<<30 or free-additional<20<<30:
        raise RuntimeError('Result, global or 20 GiB reserve budget exceeded')
    return {'new_bytes':new,'global_bytes':total,'free_bytes':free}


def source_hashes():
    return {name:sha_file(PROJECT/name) for name in FILES}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contracts','run','status'))
    phase=parser.parse_args().phase
    if phase=='status':
        print({'budget':budget(),'result':(ROOT/'result.json').exists(),
               'checkpoint':(ROOT/'checkpoint.npz').exists()})
        return
    from . import cpu_fast_pipeline as shared
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .speculating_experts import usable
    before=source_hashes();budget(8<<20)
    ROOT.mkdir(parents=True,exist_ok=True);EX.mkdir(parents=True,exist_ok=True)
    if phase=='run':
        if read_json(EX/'contracts.json')['sources']!=before:
            raise ValueError('CPU contract source identity differs')
        if (ROOT/'result.json').exists():
            raise FileExistsError('Existing result is preserved')
    old=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with installed(evidence_path=EX/'ownership.json'),shared.guarded() as guard:
            guard.RUN_LIMIT=32<<20
            with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT,execution=EX,poll=1) as monitor:
                configure(monitor,ROOT,Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664'))
                env=['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
                     'OPENBLAS_NUM_THREADS=1']
                if phase=='contracts':
                    code=("import sys,unittest;sys.path.insert(0,'/opt/moe/project/tests');"
                          "suite=unittest.TestLoader().loadTestsFromName('test_coarse_threshold_05');"
                          "sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())")
                    argv=env+['python3','-c',code]
                else:
                    argv=env+['python3','-m','moe_am.coarse_threshold_05',
                              '--output',str(ROOT/'result.json'),'--checkpoint',str(ROOT/'checkpoint.npz'),
                              '--lease',str(monitor.path)]
                attempt=run_cpu_container(monitor,argv,label='threshold05-'+phase)
        if not usable(attempt,False) or source_hashes()!=before:
            raise RuntimeError('Worker release or source identity not verified')
        if phase=='run' and not read_json(ROOT/'result.json')['passed']:
            raise ValueError('Threshold calculation did not pass its audit')
        atomic_json(EX/(phase+'.json'),{'passed':True,'at':now(),'sources':before,
            'attempt':str(attempt),'worker_sha256':sha_file(attempt/'worker.log'),
            'release_sha256':sha_file(attempt/'release.json'),'budget':budget()})
    finally:
        shared.ROOT,shared.EXECUTION,shared.space=old


if __name__=='__main__':main()
