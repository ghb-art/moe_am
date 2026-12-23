"""Independent operation profiling after the sealed incremental timing run.

CPU compilation/tests may run first. GPU profiling starts only after all30
formal requests and their releases/report complete. The formal runtime stays
untouched. The reused worker's timing stage supplies one8-decode warmup;
its second request is capped at8decode and explicitly profile-only.
"""
import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
import time
import unittest

from .common import BusinessBusy, atomic_json, digest, now, read_json, sha_file
from . import cpu_specialized as campaign
from . import cpu_incremental_timing as main

ROOT = Path('/opt/moe/data/results/deepseek_cpu_incremental_profile_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_cpu_incremental_profile_v1')
MAIN_ROOT = Path('/opt/moe/data/results/deepseek_cpu_incremental_timing_v1')
MAIN_EXECUTION = Path('/opt/moe/data/execution/deepseek_cpu_incremental_timing_v1')
ARMS, MODES = main.ARMS, main.MODES
FILES = ('cpu_incremental_profile.py', 'cpu_incremental_profile_core.py',
         'cpu_incremental_profile_core.cpp', 'cpu_incremental_profile_runtime.py',
         'cpu_incremental_profile_report.py')
TESTS = ('tests.test_cpu_incremental_profile', 'tests.test_cpu_incremental_profile_core',
         'tests.test_cpu_incremental_profile_runtime', 'tests.test_cpu_incremental_profile_report')


def space(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    from .history_v2_budget import v2_budget
    if type(additional) is not int or additional < 0:
        raise ValueError('Invalid byte reservation')
    used = sum(tree_bytes(p) for p in (ROOT, EXECUTION, MAIN_ROOT, MAIN_EXECUTION))
    if used+additional > 512 << 20:
        raise RuntimeError('Combined timing/profile products reached512MiB')
    if shutil.disk_usage('/opt/moe/data').free < (20 << 30)+additional:
        raise RuntimeError('20GiB disk reserve reached')
    v2_budget(additional, limit_bytes=32 << 30)


def evidence():
    config_path = MAIN_ROOT/'run_config.json'
    config = read_json(config_path)
    if config.get('formal_trials') != 30 or config.get('mode_by_arm') != MODES:
        raise ValueError('Frozen30-trial main comparison required')
    for name, expected in config['sources'].items():
        if sha_file(campaign.source_path(name)) != expected:
            raise ValueError('Main performance source changed: '+name)
    return {'main_config_sha256': sha_file(config_path), 'main_identity': config['identity'],
            'incremental_accuracy': main.accuracy_evidence(),
            'reused_cuda_trace_source_sha256': sha_file(Path(__file__).with_name('cpu_dma_trace.py')),
            'scope': 'Separate intrusive8-decode diagnostic per arm after warmup; never formal latency.'}


def parent_completion():
    marker = MAIN_ROOT/'campaign_complete.json'
    if not marker.exists():
        return None
    done = read_json(marker)
    report_path = MAIN_ROOT/'report/summary.json'
    report = read_json(report_path)
    if (done.get('passed') is not True or done.get('identity') != evidence()['main_identity']
            or done.get('report_summary_sha256') != sha_file(report_path)
            or done.get('clock_sha256') != sha_file(MAIN_ROOT/'campaign_clock.json')
            or report.get('passed') is not True or not report.get('complete')
            or report.get('trials') != 30 or report.get('release_groups') != 6
            or not report.get('native_generation_and_routing_equal')):
        raise ValueError('Main actual timing/report/release has not passed')
    return {'campaign_complete_sha256': sha_file(marker), 'report_summary_sha256': sha_file(report_path),
            'main_identity': report['identity']}


def freeze():
    from .gamma_async_report import REQUEST_IDS
    from .cpu_incremental_profile_core import DEFAULT_BUILD
    content = {'sources': campaign.sources(), 'parent_evidence': evidence(),
               'arms': list(ARMS), 'mode_by_arm': MODES, 'request_id': REQUEST_IDS[0],
               'warmup_decode_steps': 8, 'profile_decode_steps': 8, 'threads': 1,
               'slots': 256, 'sample_limit': 13_000_000_000,
               'native_profile_build_sha256': sha_file(DEFAULT_BUILD/'build.json'),
               'profile_only': True, 'formal_performance_measurement': False}
    identity = digest(content); target = ROOT/'run_config.json'
    if target.exists():
        if read_json(target).get('identity') != identity:
            raise ValueError('Frozen operation-profile source changed')
    else:
        space(2 << 20); ROOT.mkdir(parents=True, exist_ok=True); EXECUTION.mkdir(parents=True, exist_ok=True)
        atomic_json(target, {'identity': identity, **content, 'at': now()})
        for name in (*FILES, *TESTS):
            path = EXECUTION/'source'/(name.replace('.', '_') if name.startswith('tests.') else name)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(campaign.source_path(name), path)
    return identity


def status(phase=None, **fields):
    path = ROOT/'status.json'
    if phase is not None:
        atomic_json(path, {'phase': phase, 'profile_only': True, 'at': now(), **fields})
    return read_json(path) if path.exists() else {'phase': 'not_started', 'profile_only': True}


@contextmanager
def capture_first(arm, nonce):
    from . import cpu_background_live as live, gamma_async_report as ids
    from .cpu_incremental_profile_runtime import instrument
    from .cpu_dma_trace import parse_trace
    original, original_ids, original_execution = live.run, ids.REQUEST_IDS, main.execution
    ids.REQUEST_IDS = original_ids[:1]
    path = ROOT/arm/'captures'/nonce
    calls, states, bound_model_id = 0, [], None
    @contextmanager
    def execution(selected_arm, torch):
        # Install probes after the retained execution has selected the actual
        # Actor/InputSlots/cache classes, but before it constructs the model.
        with original_execution(selected_arm, torch), instrument(path, MODES[arm]) as state:
            states.append(state)
            yield
    def trial(ctx, *args, **kwargs):
        nonlocal calls, bound_model_id
        calls += 1
        if len(states) != 1:
            raise ValueError('Exactly one owned profiling execution scope required')
        state = states[0]
        if calls == 1:
            state.bind_model(ctx.model, ctx.modules)
            bound_model_id = id(ctx.model)
        elif id(ctx.model) != bound_model_id:
            raise ValueError('Profile model changed after warmup')
        record = args[5] if len(args) > 5 else kwargs.get('record')
        if record is None or record['id'] != original_ids[0]:
            raise ValueError('Profile must use the original first fixed timing request')
        if calls == 1:
            if kwargs.get('maximum') != 9:
                raise ValueError('Eight-decode warmup must precede profiling')
            result = original(ctx, *args, **kwargs)
            if result['decode_steps'] != 8:
                raise ValueError('Warmup did not complete eight decode')
            return result
        if calls != 2:
            raise ValueError('Only one warmup and one independent profile request allowed')
        options = dict(kwargs, maximum=9)
        with state.capture():
            result = original(ctx, *args, **options)
        if result['decode_steps'] != 8:
            raise ValueError('Profile did not complete eight actual decode')
        state.write(result)
        parsed = parse_trace(path/'cuda/trace.json')
        if not parsed['passed']:
            raise ValueError('No actual CUDA activities captured')
        atomic_json(path/'activity.json', parsed)
        result.update(profile_only=True, formal_performance_measurement=False,
                      operation_profile_path=str(path),
                      runtime_profile_sha256=sha_file(path/'runtime_profile.json'),
                      operation_activity_sha256=sha_file(path/'activity.json'))
        return result
    live.run, main.execution = trial, execution
    try:
        yield
        if calls != 2:
            raise ValueError('Incomplete warmup/profile request pair')
    finally:
        live.run, ids.REQUEST_IDS, main.execution = original, original_ids, original_execution


def worker(job):
    if job.get('stage') != 'timing' or job.get('arm') not in ARMS or job.get('round') != 0:
        raise ValueError('Only two fixed profile-only worker jobs allowed')
    completion = parent_completion()
    if completion is None:
        raise RuntimeError('Formal main comparison must finish before GPU profiling')
    space(70 << 20)
    # main.worker owns native counters, the known model/cache/actor and cleanup.
    # Its source is frozen: redirect only its operational output/proof globals.
    old = main.ROOT, main.EXECUTION, main.space, main.evidence
    main.ROOT, main.EXECUTION, main.space, main.evidence = ROOT, EXECUTION, space, evidence
    try:
        with capture_first(job['arm'], job['attempt_nonce']):
            return main.worker(job)
    finally:
        main.ROOT, main.EXECUTION, main.space, main.evidence = old


@contextmanager
def scope():
    from . import gamma_async_guard as guard, c4_guarded_docker_v1 as docker, cpu_fast_pipeline as budget
    values = {'ROOT': ROOT, 'EXECUTION': EXECUTION, 'ARMS': ARMS, 'FILES': FILES,
              'TESTS': TESTS, 'mode_for': main.mode_for, 'space': space,
              'evidence': evidence, 'freeze': freeze, 'execution': main.execution,
              'decorate_trial': main.decorate_trial, 'status': status}
    old = {name: getattr(campaign, name) for name in values}
    gpu, cpu, old_space = guard.run_gpu_container, docker.run_cpu_container, budget.space
    def redirect(argv):
        return ['moe_am.cpu_incremental_profile' if v == 'moe_am.cpu_specialized' else v for v in argv]
    def gpu_run(monitor, argv, **kwargs): return gpu(monitor, redirect(argv), **kwargs)
    def cpu_run(monitor, argv, **kwargs): return cpu(monitor, redirect(argv), **kwargs)
    for name, value in values.items(): setattr(campaign, name, value)
    guard.run_gpu_container, docker.run_cpu_container, budget.space = gpu_run, cpu_run, space
    try:
        yield
    finally:
        for name, value in old.items(): setattr(campaign, name, value)
        guard.run_gpu_container, docker.run_cpu_container, budget.space = gpu, cpu, old_space


def cpu_stage(command, label):
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    ROOT.mkdir(parents=True, exist_ok=True); EXECUTION.mkdir(parents=True, exist_ok=True)
    with campaign.namespace() as base, base.guarded() as guard:
        with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT, execution=EXECUTION) as monitor:
            configure(monitor, ROOT, MODEL)
            while True:
                try:
                    return run_cpu_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=', 'MAX_JOBS=1',
                        'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1',
                        'python3', '-m', 'moe_am.cpu_incremental_profile', command,
                        '--lease-path', str(monitor.path)], label=label)
                except BusinessBusy: monitor.rearm()


def prepare_worker(lease_path):
    import torch
    torch.set_num_threads(1)
    if torch.__version__ != '2.11.0+cu130' or torch.cuda.is_initialized():
        raise ValueError('Fixed CPU-only runtime required')
    from .cpu_incremental_profile_core import build, load, DEFAULT_BUILD
    before, parent = campaign.sources(), evidence()
    start = time.monotonic()
    if (DEFAULT_BUILD/'build.json').exists(): load()
    else: build()
    built = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    if not result.wasSuccessful() or result.skipped:
        raise ValueError('Operation profiling contracts failed')
    from .cpu_incremental_profile_core import validate
    calibration = validate(lease_path)
    if (before != campaign.sources() or parent != evidence() or torch.cuda.is_initialized()
            or not calibration.get('passed')):
        raise ValueError('Native profiler calibration changed math or initialized CUDA')
    atomic_json(ROOT/'prepare.json', {'passed': True, 'sources': before, 'parent_evidence': parent,
        'tests': result.testsRun, 'build_seconds': built-start,
        'wall_seconds': time.monotonic()-start, 'native_calibration': calibration,
        'native_build_sha256': sha_file(DEFAULT_BUILD/'build.json'), 'cuda_initialized': False, 'at': now()})


def prepare():
    status('cpu_preparation')
    attempt = cpu_stage('prepare_worker', 'cpu-incremental-profile-contracts')
    proof = read_json(ROOT/'prepare.json')
    if proof['sources'] != campaign.sources() or proof['parent_evidence'] != evidence():
        raise ValueError('Profile tests no longer describe current source')
    atomic_json(ROOT/'tests.json', {**proof, 'attempt': str(attempt),
        'log_sha256': sha_file(attempt/'worker.log')})
    freeze()


def report_worker():
    from .cpu_incremental_profile_report import report
    report(ROOT)


def report():
    attempt = cpu_stage('report_worker', 'cpu-incremental-profile-report')
    summary = read_json(ROOT/'report/summary.json')
    if not summary.get('passed') or not summary.get('complete'):
        raise RuntimeError('Both independent profiles must complete')
    atomic_json(ROOT/'report/release_complete.json', {'passed': True, 'attempt': str(attempt),
        'summary_sha256': sha_file(ROOT/'report/summary.json'), 'at': now()})
    status('complete', automatic_resume=False)


def run():
    proof = read_json(ROOT/'tests.json') if (ROOT/'tests.json').exists() else {}
    if not proof.get('passed') or proof.get('sources') != campaign.sources(): prepare()
    while parent_completion() is None:
        parent_status = read_json(MAIN_ROOT/'status.json')
        if parent_status.get('phase') == 'failed':
            raise RuntimeError('Main comparison failed; diagnostic not started')
        status('waiting_main_timing', main_status=parent_status)
        time.sleep(15)
    campaign.launch([('timing', arm, 0) for arm in ARMS])
    report()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'prepare_worker', 'worker',
        'report_worker', 'report', 'run', 'status'))
    parser.add_argument('--job'); parser.add_argument('--lease-path')
    args = parser.parse_args()
    with scope():
        if args.command == 'worker': worker(read_json(args.job))
        elif args.command == 'prepare_worker': prepare_worker(args.lease_path)
        elif args.command == 'status':
            import json
            print(json.dumps(status(), ensure_ascii=False))
        else: globals()[args.command]()
