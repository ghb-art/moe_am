"""CPU-only guarded preparation for the 2500-coarse/500-fine experiment.

Preparation publishes only a coordinate index and pending-review inputs. It
does not load the 2500-row bank, start a GPU, or delete any prior result.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import shutil

from .common import atomic_json, now, read_json, sha_file

ROOT=Path('/opt/moe/data/results/deepseek_coarse2500_fifo500_v1')
EX=Path('/opt/moe/data/execution/deepseek_coarse2500_fifo500_v1')
PROJECT=Path('/opt/moe/project')
NAMES=('moe_am/coarse2500_prepare.py','moe_am/coarse_2500_manifest.py',
       'moe_am/wildchat_400_inputs.py','tests/test_coarse_2500_manifest.py',
       'tests/test_wildchat_400_inputs.py','moe_am/wildchat_oneahead_data.py',
       'moe_am/wildchat_data.py','moe_am/cpu_fast_pipeline.py',
       'moe_am/c4_guarded_docker_v1.py','moe_am/cpu_incremental_cpu_guard.py',
       'moe_am/gamma_async_guard.py')


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    size=tree_bytes(ROOT)+tree_bytes(EX)
    total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    if size+additional>32<<20 or total+additional>36<<30 or free-additional<20<<30:
        raise RuntimeError('Preparation space limit or 20 GiB reserve reached')
    return {'new_bytes':size,'global_bytes':total,'free_bytes':free}


def hashes():
    return {name:sha_file(PROJECT/name) for name in NAMES}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contracts','index','inputs','status'))
    phase=parser.parse_args().phase
    if phase=='status':
        print({'budget':budget(),'index':(ROOT/'selection.json').exists(),
               'inputs':(ROOT/'inputs/preparation.json').exists()})
        return
    from . import cpu_fast_pipeline as shared
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .speculating_experts import usable
    before=hashes();budget(8<<20)
    ROOT.mkdir(parents=True,exist_ok=True);EX.mkdir(parents=True,exist_ok=True)
    if phase!='contracts':
        if read_json(EX/'prepare_contracts.json')['sources']!=before:
            raise ValueError('Preparation source differs from tested version')
    old=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with installed(evidence_path=EX/'prepare_ownership.json'),shared.guarded() as guard:
            guard.RUN_LIMIT=32<<20
            with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT,execution=EX,poll=1) as monitor:
                configure(monitor,ROOT,Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664'))
                env=['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
                     'OPENBLAS_NUM_THREADS=1']
                if phase=='contracts':
                    code=("import sys,unittest;sys.path.insert(0,'/opt/moe/project/tests');"
                          "suite=unittest.TestLoader().loadTestsFromNames(['test_coarse_2500_manifest',"
                          "'test_wildchat_400_inputs']);"
                          "sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())")
                    argv=env+['python3','-c',code]
                elif phase=='index':
                    argv=env+['python3','-m','moe_am.coarse_2500_manifest',
                              '--output',str(ROOT/'selection.json'),'--lease',str(monitor.path)]
                else:
                    argv=env+['python3','-m','moe_am.wildchat_400_inputs',
                              '--output',str(ROOT/'inputs'),'--lease',str(monitor.path)]
                attempt=run_cpu_container(monitor,argv,label='fine500-prepare-'+phase)
        if not usable(attempt,False) or hashes()!=before:
            raise RuntimeError('Preparation worker, release or source identity failed')
        atomic_json(EX/('prepare_'+phase+'.json'),{'passed':True,'at':now(),
            'sources':before,'attempt':str(attempt),
            'worker_sha256':sha_file(attempt/'worker.log'),
            'release_sha256':sha_file(attempt/'release.json'),'budget':budget()})
    finally:
        shared.ROOT,shared.EXECUTION,shared.space=old


if __name__=='__main__':main()
