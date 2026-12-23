"""Guarded CPU controller for the independent diverse coarse-bank experiment."""
from pathlib import Path
import argparse
import shutil

from .common import atomic_json, now, read_json, sha_file

ROOT = Path('/opt/moe/data/results/deepseek_coarse_diverse_2000_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_coarse_diverse_2000_v1')
SOURCE = Path('/opt/moe/project')


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    current = tree_bytes(ROOT) + tree_bytes(EXECUTION)
    total = tree_bytes(ROOT.parent) + tree_bytes(EXECUTION.parent)
    free = shutil.disk_usage('/opt/moe/data').free
    if current + additional > 300 << 20 or total + additional > 36 << 30 or free - additional < 20 << 30:
        raise RuntimeError('Coarse-bank budget or 20 GiB disk reserve would be exceeded')
    return {'new_bytes': current, 'global_bytes': total, 'free_bytes': free}


def sources():
    names = ('moe_am/coarse_diverse_2000.py', 'moe_am/coarse_diverse_select.py',
             'moe_am/coarse_diverse_storage.py', 'tests/test_coarse_diverse_select.py',
             'tests/test_coarse_diverse_storage.py', 'moe_am/coarse_diverse_build.py',
             'moe_am/wildchat_bank.py', 'moe_am/fine_sim_lru_replay.py',
             'moe_am/fine_sim_lru_state.py', 'moe_am/history_bitwidth_codec.py',
             'moe_am/cpu_fast_pipeline.py', 'moe_am/c4_guarded_docker_v1.py',
             'moe_am/cpu_incremental_cpu_guard.py', 'moe_am/gamma_async_guard.py')
    return {n: sha_file(SOURCE / n) for n in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('contracts', 'select', 'build', 'status'))
    phase = parser.parse_args().phase
    if phase == 'status':
        print({'budget': budget(), 'selected': (ROOT / 'selection.json').exists(),
               'receipt': (EXECUTION / 'contracts.json').exists()})
        return
    from . import cpu_fast_pipeline as shared
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .speculating_experts import usable
    before = sources()
    budget(4 << 20)
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    if phase in ('select', 'build'):
        if read_json(EXECUTION / 'contracts.json')['sources'] != before:
            raise ValueError('Source differs from verified CPU contracts')
        if phase == 'select' and (ROOT / 'selection.json').exists():
            raise FileExistsError('Selection already exists; do not overwrite')
        if phase == 'build':
            budget(250 << 20)
            if not read_json(EXECUTION / 'select.json')['passed']:
                raise RuntimeError('Verified selection required before export')
    old = shared.ROOT, shared.EXECUTION, shared.space
    shared.ROOT, shared.EXECUTION, shared.space = ROOT, EXECUTION, budget
    try:
        with installed(evidence_path=EXECUTION/'ownership.json'), shared.guarded() as guard:
            guard.RUN_LIMIT = 300 << 20
            with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT, execution=EXECUTION, poll=1) as monitor:
                configure(monitor, ROOT, Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664'))
                env = ['env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
                       'OPENBLAS_NUM_THREADS=1']
                if phase == 'contracts':
                    argv = env + ['python3', '-c',
                        "import sys,unittest; sys.path.insert(0, '/opt/moe/project/tests'); "
                        "suite=unittest.TestLoader().loadTestsFromNames(['test_coarse_diverse_select', "
                        "'test_coarse_diverse_storage']); "
                        "sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())"]
                elif phase == 'select':
                    argv = env + ['python3', '-m', 'moe_am.coarse_diverse_select',
                                  '--output', str(ROOT/'selection.json'), '--lease', str(monitor.path)]
                else:
                    argv = env + ['python3', '-m', 'moe_am.coarse_diverse_build',
                                  '--lease', str(monitor.path)]
                attempt = run_cpu_container(monitor, argv, label='diverse-' + phase)
        if not usable(attempt, False) or sources() != before:
            raise RuntimeError('Container release or code identity not verified')
        if phase == 'select' and not read_json(ROOT/'selection.json')['passed']:
            raise RuntimeError('Selection failed its internal verification')
        if phase == 'build' and not read_json(ROOT/'build_report.json')['passed']:
            raise RuntimeError('Final stored bank verification failed')
        atomic_json(EXECUTION/(phase+'.json'), {'passed': True, 'sources': before,
                    'attempt': str(attempt), 'at': now(), 'budget': budget(),
                    'worker_sha256': sha_file(attempt/'worker.log'),
                    'release_sha256': sha_file(attempt/'release.json')})
    finally:
        shared.ROOT, shared.EXECUTION, shared.space = old


if __name__ == '__main__':
    main()
