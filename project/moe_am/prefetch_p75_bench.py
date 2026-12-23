"""24 GB, three-layer strict-p75 prefetch versus matched Top6 and demand LRU."""
from contextlib import contextmanager
from pathlib import Path
import argparse
import json
import shutil
import unittest

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from . import direct_top6_readiness_bench as previous

BASE = Path('/opt/moe/project')
ROOT = Path('/opt/moe/data/results/deepseek_prefetch_p75_24g_v1')
EX = Path('/opt/moe/data/execution/deepseek_prefetch_p75_24g_v1')
MODEL, PILOT, REQUEST_IDS = previous.MODEL, previous.PILOT, previous.REQUEST_IDS
CPU_EX, CPU_COMPLETE_EX = previous.CPU_EX, previous.CPU_COMPLETE_EX
STABLE_EX, EVENT_BUILD = previous.STABLE_EX, previous.EVENT_BUILD
CAP = 128 << 20
PHASES = ('audit', 'timing', 'report')
FILES = ('moe_am/prefetch_p75_bench.py', 'moe_am/prefetch_p75_runtime.py',
    'moe_am/prefetch_p75_policy.py', 'moe_am/prefetch_p75_cache.py',
    'moe_am/prefetch_p75_report.py', 'moe_am/cpu_direct_p75.py', 'moe_am/cpu_direct_p75.cpp',
    'tests/test_prefetch_p75_bench.py', 'tests/test_prefetch_p75_policy.py',
    'tests/test_prefetch_p75_cache.py', 'tests/test_prefetch_p75_report.py',
    'tests/test_cpu_direct_p75.py', 'tests/test_cpu_direct_p75_torch.py')
TESTS = tuple(name[:-3].replace('/', '.') for name in FILES if name.startswith('tests/'))
require, save = previous.require, previous.save


def plan_for(phase='timing'):
    require(phase == 'timing', 'Only the fixed same-worker timing phase')
    return dict(depth=3, methods=[dict(name='demand', lead=0, k=0, candidate=False),
        dict(name='top6', lead=3, k=6, candidate=True),
        dict(name='p75', lead=3, k=16, candidate=True)], rounds=3,
        smokes=True, warmups=True, profile=False, diagnose=False)


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    require(type(additional) is int and additional >= 0, 'Nonnegative result reservation')
    used = tree_bytes(ROOT)+tree_bytes(EX)
    total = tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free = shutil.disk_usage('/opt/moe/data').free
    require(used+additional <= CAP and total+additional <= 36 << 30
            and free-additional >= 20 << 30, '128MiB/global36GiB/free20GiB protection reached')
    return dict(new_bytes=used, global_bytes=total, free_bytes=free)


def config():
    from .prefetch_first_complete import _merge
    prior = read_json(previous.ROOT/'config.json')
    seal = read_json(previous.ROOT/'final_complete.json')
    require(sha_file(previous.ROOT/'final_complete.json') ==
        '54d5f31aff602a9ecf4bbda238ee6cb272b2697be9e7041889b0daab8dafc6a5'
        and seal['passed'] and seal['science_complete']
        and all(sha_file(path) == wanted for path, wanted in seal['files'].items()),
        'Keep sealed current-day Direct science unchanged')
    sources = {str(BASE/name): sha_file(BASE/name) for name in FILES}
    from .prefetch_p75_cache import REFERENCES as cache_references
    extra = {str(BASE/'moe_am'/name): wanted for name, wanted in cache_references.items()}
    require(all(sha_file(path) == wanted for path, wanted in extra.items()), 'Cache reference source changed')
    retained = _merge(prior['sources'], prior['retained'], extra)
    fresh = read_json(PILOT)
    require(sha_file(PILOT) == prior['pilot_manifest_sha256'] and tuple(fresh['request_ids']) == REQUEST_IDS,
            'Reuse original fixed10 including203')
    value = dict(sources=sources, retained=retained, parent_identity=prior['identity'],
        parent_final_sha256=sha_file(previous.ROOT/'final_complete.json'), revision=prior['revision'],
        seed=17, threads=1, pilot_manifest=str(PILOT), pilot_manifest_sha256=sha_file(PILOT),
        request_ids=list(REQUEST_IDS), plan=plan_for(), plans=dict(timing=plan_for()),
        source_manifest_path=fresh['source_manifest_path'], source_manifest_sha256=fresh['source_manifest_sha256'],
        layout=dict(resident_depth=3, slots=560, nonresident_layer_slots=16),
        GPU_sample_target=24000000000, allocator_limit=22000000000,
        definition='Same Direct CPU joint single-search/gamma-only/lead3/full50 history. Top6 forecast and true model Top6 unchanged. p75 admits ALL scores strictly above linear75th percentile of64 FP32 probabilities, usually16; no time-budget clipping.',
        scope='6 real smoke8D +3 warm8D +90 formal10x3x3 in one GPU worker; fixed same560 slots, front3 resident, cold logical request reset, original autoGC, one H2D/pipeline2/demand priority.',
        limitation='This tests a p75 candidate rule on our BF16 predictor/cache, not the full Fate system. Readiness diagnostics are not included in formal timing.',
        new_limit=CAP, global_limit=36 << 30, disk_reserve=20 << 30)
    value['identity'] = digest(value)
    path = ROOT/'config.json'
    if path.exists():
        require(read_json(path) == value, 'Frozen p75 code/configuration changed')
    else:
        budget(2 << 20); atomic_json(path, value)
        for name in FILES:
            out = EX/'source'/value['identity']/name
            out.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(BASE/name, out)
    return value


def prediction_reference(depth, rid):
    require(depth == 3, 'Only current Direct three-layer references')
    return previous.prediction_reference(depth, rid)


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
    receipt = read_json(ROOT/'receipts'/(phase+'.json'))
    path = ROOT/'phases'/(phase+'.json'); value = read_json(path); attempt = Path(receipt['attempt'])
    require(receipt['passed'] and value['passed'] and receipt['identity'] == value['identity'] == cfg['identity']
        and receipt['output_sha256'] == sha_file(path) and usable(attempt, phase == 'timing')
        and receipt['terminal_sha256'] == sha_file(attempt/'terminal.json')
        and receipt['release_sha256'] == sha_file(attempt/'release.json'), 'Incomplete actual phase: '+phase)
    return value


def worker(phase, lease):
    import torch
    torch.set_num_threads(1); check_lease(lease); cfg = config()
    if phase == 'audit':
        from .cpu_direct_p75 import build
        build(EX/'native')
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
        require(result.wasSuccessful() and not result.skipped and not torch.cuda.is_initialized(), 'CPU p75 contracts failed')
        value = dict(passed=True, tests=result.testsRun, cuda_initialized=False,
                     build_sha256=sha_file(EX/'native/build.json'))
    elif phase == 'timing':
        from .prefetch_p75_runtime import run
        value = run(phase, lease, experiment=__import__(__name__, fromlist=['config']), plan=plan_for(), manifest=PILOT)
        require(value['requests'] == 99 and value['formal_requests'] == 90, 'Three-arm request count changed')
    else:
        from .prefetch_p75_report import report
        value = report(__import__(__name__, fromlist=['config']))
    require(value['passed'] and config() == cfg, 'p75 identity changed during phase')
    atomic_json(ROOT/'phases'/(phase+'.json'), dict(passed=True, identity=cfg['identity'], result=value, at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    require(phase in PHASES, 'Unknown phase'); cfg = config()
    if (ROOT/'receipts'/(phase+'.json')).exists():
        sealed_phase(phase, cfg); return
    gpu = phase == 'timing'; output = ROOT/'phases'/(phase+'.json')
    with installed(evidence_path=EX/(phase+'_ownership.json')), guarded() as guard:
        cls = guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT, execution=EX, poll=1) as monitor:
            configure(monitor, ROOT, MODEL)
            argv = ['env', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1', 'MAX_JOBS=1']
            if not gpu:
                argv.append('CUDA_VISIBLE_DEVICES=')
            argv += ['python3', '-m', 'moe_am.prefetch_p75_bench', phase, '--worker', '--lease-path', str(monitor.path)]
            before = set((EX/'guard/attempts').glob('p75-24g-'+phase+'_*'))
            try:
                if gpu:
                    with exit_control(guard, EX/(phase+'_exit.json'), lambda: check_lease(monitor.path) or True):
                        attempt = guard.run_gpu_container(monitor, argv, label='p75-24g-'+phase)
                else:
                    attempt = run_cpu_container(monitor, argv, label='p75-24g-'+phase)
            except (BusinessBusy, RuntimeError):
                made = set((EX/'guard/attempts').glob('p75-24g-'+phase+'_*'))-before
                accepted = [p for p in made if output.exists() and usable(p, gpu)]
                if len(accepted) != 1:
                    raise
                attempt = accepted[0]
    value = read_json(output)
    require(value['passed'] and value['identity'] == cfg['identity'] and usable(attempt, gpu), 'Normal exit/release required')
    atomic_json(ROOT/'receipts'/(phase+'.json'), dict(passed=True, identity=cfg['identity'], attempt=str(attempt), gpu=gpu,
        output_sha256=sha_file(output), terminal_sha256=sha_file(attempt/'terminal.json'), release_sha256=sha_file(attempt/'release.json')))


def main():
    p = argparse.ArgumentParser(); p.add_argument('command', choices=(*PHASES, 'run', 'status'))
    p.add_argument('--worker', action='store_true'); p.add_argument('--lease-path'); args = p.parse_args()
    if args.worker:
        worker(args.command, args.lease_path)
    elif args.command == 'run':
        for phase in PHASES:
            launch(phase)
        atomic_json(ROOT/'campaign_complete.json', dict(passed=True, identity=config()['identity'],
            science_complete=True, automatic_resume=False, at=now()))
    elif args.command == 'status':
        path = ROOT/'progress.json'
        print(json.dumps(read_json(path) if path.exists() else dict(stage='prepared_not_started')))
    else:
        launch(args.command)


if __name__ == '__main__':
    main()
