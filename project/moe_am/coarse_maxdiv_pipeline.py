"""Guarded CPU-only controller for the 2000-record maximum-diversity bank."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from .common import atomic_json, digest, now, read_json, sha_file

ROOT = Path('/opt/moe/data/results/deepseek_coarse_maxdiv_2000_v1')
EX = Path('/opt/moe/data/execution/deepseek_coarse_maxdiv_2000_v1')
PROJECT = Path('/opt/moe/project')
NAMES = ('moe_am/coarse_maxdiv_pipeline.py', 'moe_am/coarse_maxdiv_select.py',
         'moe_am/coarse_maxdiv_bank.py', 'moe_am/coarse_maxdiv_eval.py',
         'tests/test_coarse_maxdiv_select.py', 'tests/test_coarse_maxdiv_bank.py',
         'tests/test_coarse_maxdiv_eval.py', 'moe_am/coarse_diverse_select.py',
         'moe_am/coarse_diverse_build.py', 'moe_am/coarse_diverse_storage.py',
         'moe_am/wildchat_bank.py', 'moe_am/fine_sim_lru_replay.py',
         'moe_am/fine_sim_lru_state.py', 'moe_am/wildchat_oneahead_replay.py',
         'moe_am/history_bitwidth_codec.py', 'moe_am/cpu_fast_pipeline.py',
         'moe_am/c4_guarded_docker_v1.py', 'moe_am/cpu_incremental_cpu_guard.py',
         'moe_am/gamma_async_guard.py')


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    new = tree_bytes(ROOT) + tree_bytes(EX)
    total = tree_bytes(ROOT.parent) + tree_bytes(EX.parent)
    free = shutil.disk_usage('/opt/moe/data').free
    if new + additional > 128 << 20 or total + additional > 36 << 30 or free - additional < 20 << 30:
        raise RuntimeError('Result budget, global budget or 20 GiB free reserve reached')
    return {'new_bytes': new, 'global_bytes': total, 'free_bytes': free}


def sources():
    return {name: sha_file(PROJECT/name) for name in NAMES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('contracts', 'select', 'build', 'evaluate', 'status'))
    args = parser.parse_args()
    if args.phase == 'status':
        print({'budget': budget(), 'selection': (ROOT/'selection.json').exists(),
               'bank': (ROOT/'bank'/'manifest.json').exists(),
               'eval': sorted(p.name for p in (ROOT/'validation').glob('*') if p.is_dir())})
        return
    from . import cpu_fast_pipeline as shared
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .speculating_experts import usable
    snapshot = sources()
    identity = digest(snapshot)
    budget(4 << 20)
    ROOT.mkdir(parents=True, exist_ok=True)
    EX.mkdir(parents=True, exist_ok=True)
    if args.phase != 'contracts':
        receipt = read_json(EX/'contracts.json')
        if not receipt.get('passed') or receipt['sources'] != snapshot:
            raise ValueError('Current frozen CPU contract receipt required')
    if args.phase == 'select' and (ROOT/'selection.json').exists():
        raise FileExistsError('Preserve existing completed selection')
    if args.phase in ('build', 'evaluate') and not read_json(EX/'select.json')['passed']:
        raise ValueError('Validated selection receipt required')
    if args.phase == 'evaluate' and not read_json(EX/'build.json')['passed']:
        raise ValueError('Validated bank receipt required')
    old = shared.ROOT, shared.EXECUTION, shared.space
    shared.ROOT, shared.EXECUTION, shared.space = ROOT, EX, budget
    attempts = []
    try:
        with installed(evidence_path=EX/'ownership.json'), shared.guarded() as guard:
            guard.RUN_LIMIT = 128 << 20
            with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT, execution=EX, poll=1) as monitor:
                configure(monitor, ROOT, Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664'))
                env = ['env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
                       'OPENBLAS_NUM_THREADS=1']
                if args.phase == 'contracts':
                    code = ("import sys,unittest; sys.path.insert(0,'/opt/moe/project/tests'); "
                            "suite=unittest.TestLoader().loadTestsFromNames(['test_coarse_maxdiv_select',"
                            "'test_coarse_maxdiv_bank','test_coarse_maxdiv_eval']); "
                            "sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())")
                    jobs = [('contracts', env+['python3', '-c', code])]
                elif args.phase == 'select':
                    jobs = [('select', env+['python3', '-m', 'moe_am.coarse_maxdiv_select',
                            '--output', str(ROOT/'selection.json'), '--checkpoint', str(ROOT/'checkpoint.npz'),
                            '--lease', str(monitor.path)])]
                elif args.phase == 'build':
                    jobs = [('build', env+['python3', '-m', 'moe_am.coarse_maxdiv_bank',
                            '--selection', str(ROOT/'selection.json'), '--output', str(ROOT/'bank'),
                            '--lease', str(monitor.path)])]
                else:
                    jobs = [('eval-'+bank+'-'+mode, env+['python3', '-m', 'moe_am.coarse_maxdiv_eval',
                            '--bank', bank, '--mode', mode, '--bank-path',
                            str(ROOT/'bank' if bank == 'spread' else Path('/opt/moe/data/results/deepseek_coarse_diverse_2000_v1/bank')),
                            '--output', str(ROOT/'validation'/(bank+'_'+mode)), '--lease', str(monitor.path)])
                            for bank in ('baseline', 'spread')
                            for mode in ('coarse_only', 'coarse_fifo64')]
                for label, argv in jobs:
                    attempt = run_cpu_container(monitor, argv, label=label)
                    if not usable(attempt, False) or sources() != snapshot:
                        raise RuntimeError('CPU job, release or source identity was not verified')
                    attempts.append({'name': label, 'path': str(attempt),
                        'log_sha256': sha_file(attempt/'worker.log'),
                        'release_sha256': sha_file(attempt/'release.json')})
        if args.phase == 'contracts':
            frozen = EX/'source'/identity
            for name in NAMES:
                dest = frozen/name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(PROJECT/name, dest)
                if sha_file(dest) != snapshot[name]:
                    raise ValueError('Source snapshot differs')
        if args.phase == 'select' and not read_json(ROOT/'selection.json')['passed']:
            raise RuntimeError('Selection verification failed')
        atomic_json(EX/(args.phase+'.json'), {'passed': True, 'sources': snapshot,
                    'identity': identity, 'attempts': attempts, 'at': now(), 'budget': budget()})
    finally:
        shared.ROOT, shared.EXECUTION, shared.space = old


if __name__ == '__main__':
    main()
