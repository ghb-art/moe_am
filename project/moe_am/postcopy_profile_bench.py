"""Explicit, bounded diagnostic for current OneEvent/Postcopy on request203.

Imports and status are inert. Completed accuracy/timing science is never run.
"""
from contextlib import contextmanager
from pathlib import Path
import argparse
import json
import shutil
import unittest

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from . import prefetch_postcopy_bench as previous

BASE = Path('/opt/moe/project')
ROOT = Path('/opt/moe/data/results/deepseek_postcopy_profile_v1')
EX = Path('/opt/moe/data/execution/deepseek_postcopy_profile_v1')
MODEL = previous.MODEL
CPU_ONE_EX, CPU_POST, CPU_POST_EX = previous.CPU_ONE_EX, previous.CPU_POST, previous.CPU_POST_EX
STABLE_EX, EVENT_BUILD = previous.STABLE_EX, previous.EVENT_BUILD
RID = 'gsm8k:test:203'
CAP = 64 << 20
METHODS = (dict(name='demand', lead=0, k=0, candidate=False),
           dict(name='one_event', lead=1, k=4, candidate=True),
           dict(name='postcopy_event', lead=1, k=4, candidate=True))
FILES = ('moe_am/postcopy_profile_bench.py', 'moe_am/postcopy_profile_contract.py',
         'moe_am/prefetch_postcopy_profile.py', 'tests/test_postcopy_profile_contract.py',
         'tests/test_prefetch_postcopy_profile.py')
TESTS = ('tests.test_postcopy_profile_contract', 'tests.test_prefetch_postcopy_profile')
require, save, prediction_reference = previous.require, previous.save, previous.prediction_reference


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    require(type(additional) is int and additional >= 0, 'Nonnegative artifact reservation required')
    used = tree_bytes(ROOT) + tree_bytes(EX)
    total = tree_bytes(ROOT.parent) + tree_bytes(EX.parent)
    free = shutil.disk_usage('/opt/moe/data').free
    require(used + additional <= CAP and total + additional <= (36 << 30)
            and free - additional >= (20 << 30), 'Profile64MiB/global36GiB/free20GiB limit reached')
    return dict(new_bytes=used, global_bytes=total, free_bytes=free)


def config():
    from .prefetch_first_complete import _merge
    final = read_json(previous.ROOT/'final_complete.json')
    prior = read_json(previous.ROOT/'config.json')
    require(final['passed'] and final['science_complete'] and not final['objective_complete']
            and final['identity'] == prior['identity']
            and all(sha_file(p) == wanted for p, wanted in final['files'].items()),
            'Independently sealed current Event/Postcopy experiment required')
    retained = _merge(prior['sources'], prior['retained'])
    fresh = read_json(previous.PILOT)
    require(sha_file(previous.PILOT) == prior['pilot_manifest_sha256']
            and sha_file(fresh['source_manifest_path']) == fresh['source_manifest_sha256'],
            'Full50 source and original fixed-ten identities changed')
    selected = [r for r in fresh['requests'] if r['id'] == RID]
    require(len(selected) == 1 and selected[0]['n_decode'] == 64, 'Fixed203 full64D source required')
    manifest = dict(fresh, request_ids=[RID], requests=selected, planned_rounds=1,
                    scope='Current Event/Postcopy diagnostic only; selected203 remains in all formal results',
                    source_confirmation_path=str(previous.PILOT),
                    source_confirmation_sha256=sha_file(previous.PILOT))
    input_path = ROOT/'inputs.json'
    if input_path.exists():
        require(read_json(input_path) == manifest, 'Fixed diagnostic input changed')
    else:
        budget(64 << 10)
        atomic_json(input_path, manifest)
    sources = {str(BASE/name): sha_file(BASE/name) for name in FILES}
    value = dict(sources=sources, retained=retained, revision=prior['revision'], seed=17, threads=1,
        input_manifest=str(input_path), input_sha256=sha_file(input_path), request_id=RID,
        prior_identity=prior['identity'], prior_final_sha256=sha_file(previous.ROOT/'final_complete.json'),
        CPU_post_complete_sha256=prior['CPU_post_complete_sha256'], methods=list(METHODS),
        scope='Independent diagnostic, not formal performance. Three complete64decode requests; only48..55 Kineto activity.',
        slots=310, resident_depth=1, GPU_sample_target=13000000000, allocator_limit=11000000000,
        gc_policy='original_auto_all', consumer='CPU expert IDs',
        capture=dict(wait=48, warmup=1, active=8, repeat=1, actual_decode_steps=list(range(48, 56)),
                     record_shapes=False, profile_memory=False, with_stack=False),
        worker_capture='Actual installed all-thread CPU contract decides support; no inferred worker ATen coverage',
        clocks='CPU monotonic numeric and Kineto clocks separate; logical thread IDs mapped by explicit OS-thread markers',
        export='Bounded compact gzip from original Kineto intervals, no full temporary Chrome JSON',
        new_limit=CAP, global_limit=36 << 30, disk_reserve=20 << 30)
    value['identity'] = digest(value)
    path = ROOT/'config.json'
    if path.exists():
        require(read_json(path) == value, 'Frozen current-path profile source changed')
    else:
        budget(2 << 20)
        atomic_json(path, value)
        for name in FILES:
            dest = EX/'source'/value['identity']/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(BASE/name, dest)
    return value


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    before = shared.ROOT, shared.EXECUTION, shared.space
    shared.ROOT, shared.EXECUTION, shared.space = ROOT, EX, budget
    try:
        with shared.guarded() as guard:
            guard.RUN_LIMIT = CAP
            yield guard
    finally:
        shared.ROOT, shared.EXECUTION, shared.space = before


def sealed_phase(phase, cfg):
    from .speculating_experts import usable
    proof = read_json(ROOT/'receipts'/(phase+'.json'))
    output = ROOT/'phases'/(phase+'.json')
    stage = read_json(output)
    attempt = Path(proof['attempt'])
    require(proof['passed'] and stage['passed'] and proof['identity'] == stage['identity'] == cfg['identity']
            and proof['output_sha256'] == sha_file(output)
            and proof['terminal_sha256'] == sha_file(attempt/'terminal.json')
            and proof['release_sha256'] == sha_file(attempt/'release.json')
            and usable(attempt, phase == 'profile'), 'Actual profile receipt/normal exit/release changed')
    return stage


def worker(phase, lease):
    import torch
    torch.set_num_threads(1)
    check_lease(lease)
    cfg = config()
    if phase == 'audit':
        tests = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
        require(tests.wasSuccessful() and not tests.skipped and not torch.cuda.is_initialized(),
                'Actual new CPU contracts required without CUDA')
        from .postcopy_profile_contract import run_cpu_contract
        result = dict(passed=True, tests=tests.testsRun, cuda_initialized=False,
            profiler_contract=run_cpu_contract(lease, root=ROOT/'cpu', execution=EX/'cpu', budget=budget))
    else:
        from .prefetch_postcopy_profile import measure
        contract = read_json(ROOT/'phases/audit.json')['result']['profiler_contract']
        result = measure(lease, experiment=__import__(__name__, fromlist=['config']), contract=contract)
    require(result['passed'] and config() == cfg, 'Frozen diagnostic source/result changed')
    budget()
    atomic_json(ROOT/'phases'/(phase+'.json'), dict(passed=True, identity=cfg['identity'], result=result, at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    require(phase in ('audit', 'profile'), 'Unknown diagnostic phase')
    cfg = config()
    output, seal = ROOT/'phases'/(phase+'.json'), ROOT/'receipts'/(phase+'.json')
    if seal.exists():
        return sealed_phase(phase, cfg)
    if phase == 'profile':
        sealed_phase('audit', cfg)
    gpu = phase == 'profile'
    with installed(evidence_path=EX/(phase+'_ownership.json')), guarded() as guard:
        cls = guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT, execution=EX, poll=1) as monitor:
            configure(monitor, ROOT, MODEL)
            argv = ['env', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1']
            if not gpu:
                argv.append('CUDA_VISIBLE_DEVICES=')
            argv += ['python3', '-m', 'moe_am.postcopy_profile_bench', phase,
                     '--worker', '--lease-path', str(monitor.path)]
            if gpu:
                with exit_control(guard, EX/(phase+'_exit.json'), lambda: check_lease(monitor.path) or True):
                    attempt = guard.run_gpu_container(monitor, argv, label='postcopy-profile-'+phase)
            else:
                attempt = run_cpu_container(monitor, argv, label='postcopy-profile-'+phase)
    stage = read_json(output)
    require(stage['passed'] and stage['identity'] == cfg['identity'] and usable(attempt, gpu),
            'Actual matching diagnostic output/normal exit/noOOM/release required')
    atomic_json(seal, dict(passed=True, identity=cfg['identity'], attempt=str(attempt), gpu=gpu,
        output_sha256=sha_file(output), terminal_sha256=sha_file(attempt/'terminal.json'),
        release_sha256=sha_file(attempt/'release.json')))
    return stage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('audit', 'profile', 'run', 'status'))
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--lease-path')
    args = parser.parse_args()
    if args.worker:
        return worker(args.command, args.lease_path)
    if args.command == 'status':
        path = ROOT/'campaign_complete.json'
        if not path.exists():
            path = ROOT/'progress.json'
        print(json.dumps(read_json(path) if path.exists() else dict(stage='prepared_not_started')))
        return
    if args.command != 'run':
        return launch(args.command)
    cfg = config()
    done = ROOT/'campaign_complete.json'
    if done.exists():
        require(read_json(done)['identity'] == cfg['identity'], 'Completed diagnostic identity changed')
        sealed_phase('audit', cfg)
        sealed_phase('profile', cfg)
        return
    for phase in ('audit', 'profile'):
        launch(phase)
    atomic_json(done, dict(passed=True, science_complete=True, objective_complete=False,
                          diagnostic_only=True, identity=cfg['identity'], at=now()))


if __name__ == '__main__':
    main()
