"""24GB prediction-K and one/two-layer lookahead comparison.

Native Top6 is unchanged. Validate four CPU prediction variants on the same
50 traces, then compare all four and LRU on fixed5 requests x3 rounds.
"""
import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path
import shutil
import time
import unittest

from .common import BusinessBusy, atomic_json, digest, now, read_json, sha_file
from . import cpu_executor_system as previous
from . import cpu_specialized as campaign

ROOT = Path('/opt/moe/data/results/deepseek_cpu_klook_24g_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_cpu_klook_24g_v1')
ARMS = ('demand', 'l1k6', 'l1k5', 'l2k6', 'l2k5')
MODES = {arm: 'demand' if arm == 'demand' else 'background' for arm in ARMS}
LABELS = {'demand': '按需LRU', 'l1k6': '一层Top6', 'l1k5': '一层Top5', 'l2k6': '两层Top6', 'l2k5': '两层Top5'}
COMPARISONS = tuple((arm, 'demand') for arm in ARMS[1:]) + (('l1k5', 'l1k6'), ('l2k6', 'l1k6'), ('l2k5', 'l2k6'), ('l2k5', 'l1k5'))
from .cpu_incremental_24g_capacity import LIMIT, SLOTS, EXPERT_BYTES, ALLOCATOR_LIMIT
FILES = ('cpu_klook_24g.py', 'cpu_klook_worker.py', 'cpu_klook_accuracy.py',
         'cpu_klook_core.py', 'cpu_klook_kernel.cpp', 'cpu_klook_runtime.py',
         'cpu_klook_report.py', 'cpu_incremental_24g_capacity.py',
         'cpu_incremental_live_audit.py', 'cpu_incremental_timing_recovery.py')
TESTS = ('tests.test_cpu_klook_24g', 'tests.test_cpu_klook_core',
         'tests.test_cpu_klook_runtime', 'tests.test_cpu_klook_report')


def parameters(arm):
    if arm == 'demand': return 0, 0
    if arm not in ARMS: raise ValueError('Unknown K/lookahead arm')
    return int(arm[1]), int(arm[3])


def mode_for(arm):
    if arm not in MODES:
        raise ValueError('Unknown incremental timing arm')
    return MODES[arm]


def space(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    from .history_v2_budget import v2_budget
    if type(additional) is not int or additional < 0:
        raise ValueError('Invalid byte reservation')
    if tree_bytes(ROOT)+tree_bytes(EXECUTION)+additional > 512 << 20:
        raise RuntimeError('New24GB timing artifacts reached512MiB')
    if shutil.disk_usage('/opt/moe/data').free < (20 << 30)+additional:
        raise RuntimeError('20GiB free disk reserve reached')
    v2_budget(additional, limit_bytes=32 << 30)


def evidence():
    from . import cpu_incremental_24g as prior, cpu_twoahead_iteration as two
    references = {}
    for label, root in [('one_layer_24g', prior.ROOT), ('two_layer_13g', two.ROOT)]:
        config = read_json(root/'run_config.json')
        summary = read_json(root/'report/summary.json')
        if not summary.get('passed') or not summary.get('complete'):
            raise ValueError('Missing accepted historical comparison: '+label)
        for name, expected in config['sources'].items():
            if sha_file(campaign.source_path(name)) != expected:
                raise ValueError('Frozen parent source changed: '+name)
        references[label] = {'config_sha256': sha_file(root/'run_config.json'),
                             'summary_sha256': sha_file(root/'report/summary.json')}
    two_proof = two.accuracy_evidence()
    return {'incremental_accuracy': prior.accuracy_evidence(), 'native_v5': previous.evidence(),
        'previous_sources': references, 'old_two_layer_accuracy': two_proof,
        'definition': 'Native modelTop6 unchanged; final predictionK5/6 and lookahead1/2 only. Boundarytarget2 remains one layer.',
        'capacity': {'expert_slots': SLOTS, 'expert_payload_bytes': SLOTS*EXPERT_BYTES,
                     'sample_limit': LIMIT, 'allocator_limit': ALLOCATOR_LIMIT,
                     'physical_input_vectors_per_token': 77, 'actual_D2H_vectors_per_token':53}}


def build_evidence():
    from .cpu_klook_core import DEFAULT_BUILD
    value = read_json(DEFAULT_BUILD/'build.json')
    if (not value.get('passed') or value['torch'] != '2.11.0+cu130'
            or value.get('cuda_initialized') is not False
            or value['source_sha256'] != sha_file(Path(__file__).with_name('cpu_klook_kernel.cpp'))
            or value['extension_sha256'] != sha_file(value['extension'])):
        raise ValueError('K-look native CPU build differs')
    return {'receipt_sha256':sha_file(DEFAULT_BUILD/'build.json'),
            'extension_sha256':value['extension_sha256']}


def accuracy_evidence():
    summary, actor = read_json(ROOT/'accuracy/summary.json'), read_json(ROOT/'async_replay/complete.json')
    identity = read_json(ROOT/'run_config.json')['identity']
    if (not summary.get('passed') or summary.get('identity') != identity
            or not actor.get('passed') or actor.get('identity') != identity
            or actor.get('serial_summary_sha256') != sha_file(ROOT/'accuracy/summary.json')):
        raise ValueError('K-look accuracy/actor comparison is not sealed')
    for arm in ARMS[1:]:
        if summary['arms'][arm]['requests'] != 50 or summary['arms'][arm]['events'] != 80000:
            raise ValueError('Every prediction arm must cover50 requests/80k events')
        if actor['arms'][arm]['events'] != 80000 or actor['arms'][arm]['mismatch_events'] != 0:
            raise ValueError('Actual actor must reproduce every serial prediction')
    return {'identity':identity,'accuracy_summary_sha256':sha_file(ROOT/'accuracy/summary.json'),
            'actor_summary_sha256':sha_file(ROOT/'async_replay/complete.json'),
            'native_build':build_evidence()}


def prediction_reference(arm, rid):
    from .cpu_klook_accuracy import reference
    return reference(arm, rid)


def freeze():
    from .gamma_async_report import REQUEST_IDS
    content = {'sources': campaign.sources(), 'parent_evidence': evidence(),
        'arms': list(ARMS), 'mode_by_arm': MODES, 'requests': 5,
        'request_ids': list(REQUEST_IDS), 'rounds': 3, 'formal_trials': 75,
        'smoke_trials': 10, 'seed': 17, 'threads': 1, 'slots': SLOTS,
        'sample_limit': LIMIT, 'allocator_limit': ALLOCATOR_LIMIT, 'stop_after_this_campaign': True,
        'accuracy_root': str(ROOT/'accuracy'), 'native_model_top_k':6, 'arm_parameters':{a:parameters(a) for a in ARMS}, 'native_build':build_evidence()}
    identity = digest(content)
    path = ROOT/'run_config.json'
    if path.exists():
        if read_json(path).get('identity') != identity:
            raise ValueError('Incremental timing source identity changed')
    else:
        space(2 << 20)
        ROOT.mkdir(parents=True, exist_ok=True); EXECUTION.mkdir(parents=True, exist_ok=True)
        atomic_json(path, {'identity': identity, **content, 'at': now()})
        for name in (*FILES, *TESTS):
            dest = EXECUTION/'source'/(name.replace('.', '_') if name.startswith('tests.') else name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(campaign.source_path(name), dest)
    return identity


@contextmanager
def execution(arm, torch):
    from .cpu_shared_completion import installed as shared
    from .cpu_incremental_live import installed as incremental
    from .cpu_klook_runtime import installed as prediction
    from . import cpu_prefetch_worker as references
    original = references.cpu_reference
    if arm != 'demand': references.cpu_reference = lambda rid: prediction_reference(arm, rid)
    try:
        with (shared() if arm == 'demand' else nullcontext()), \
                previous.execution('demand_native' if arm == 'demand' else 'specialized', torch):
            if arm == 'demand': yield
            else:
                distance,k = parameters(arm)
                with incremental(), prediction(distance,k): yield
    finally: references.cpu_reference = original


def decorate_trial(result, arm):
    mode = mode_for(arm)
    if result.get('mode') != mode:
        raise ValueError('Recorded native mode differs')
    if mode == 'background':
        stats, steps = result['queue']['inputs'], result['decode_steps']
        if (stats.get('d2h_packets') != 26*steps or stats.get('d2h_copy_calls') != 26*steps
                or stats.get('d2h_logical_vectors') != 53*steps
                or stats.get('d2h_input_bytes') != 217_088*steps
                or stats.get('d2h_fallback_packets') != 0):
            raise ValueError('Actual incremental D2H53 path differs')
    result['execution_arm'] = arm
    result['prediction_distance'], result['prediction_k'] = parameters(arm)
    result['incremental_real_z'] = mode == 'background'
    return result


def scientific_worker(job):
    from .local_single_thread_worker import configure_environment
    configure_environment(job)
    import gc
    import torch
    torch.set_num_threads(1)
    config = read_json(ROOT/'run_config.json')
    if (job['mode'] != mode_for(job['arm']) or config['sources'] != campaign.sources()
            or config['parent_evidence'] != evidence()):
        raise ValueError('Frozen timing dependencies changed')
    from . import cpu_klook_worker as worker_base, cpu_background_live as live
    worker_base.ROOT, worker_base.space = ROOT/job['arm'], space
    for rel in ('accuracy/summary.json', 'async_replay/complete.json'):
        source, target = ROOT/rel, worker_base.ROOT/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists(): shutil.copyfile(source, target)
        elif sha_file(source) != sha_file(target): raise ValueError('Referenced CPU proof changed')
    accuracy_evidence()
    original = live.run
    def measured(*args, **kwargs):
        result = decorate_trial(original(*args, **kwargs), job['arm'])
        if job['mode'] == 'background':
            audits = result['queue'].get('residual_audit_events')
            if audits != (25*result['decode_steps'] if kwargs.get('audit') else 0):
                raise ValueError('Source-z audit must run only in smoke')
        if job['arm'] == 'demand':
            if any(r.get('completion_event_count') != 2 for r in result['transfers']):
                raise ValueError('Selected demand completion implementation differs')
        elif any('completion_event_count' in r for r in result['transfers']):
            raise ValueError('Background completion implementation changed')
        return result
    live.run = measured
    try:
        with execution(job['arm'], torch): result = worker_base.run(job)
    finally:
        live.run = original
    gc.collect(); torch.cuda.synchronize()
    if result.get('resources_closed') is not True:
        raise RuntimeError('Scientific resources remain active')
    atomic_json(job['completion_hint'], {'nonce': job['attempt_nonce'], 'identity': job['identity'],
        'stage': job['stage'], 'resources_closed': True, 'at': now()})


@contextmanager
def smoke_audit_source(job):
    if job['arm'] == 'demand' or job['stage'] != 'smoke':
        yield; return
    from . import cpu_background_live as live
    from .cpu_incremental_live_audit import installed
    original = live.run
    def checked(ctx, *args, **kwargs):
        record = args[5] if len(args)>5 else kwargs.get('record')
        if kwargs.get('audit') is not True or record is None:
            raise ValueError('Native smoke must retain full evaluator record')
        with installed(record): return original(ctx,*args,**kwargs)
    live.run = checked
    try: yield
    finally: live.run = original


def worker(job):
    from .cpu_incremental_24g_capacity import installed
    
    with installed(), smoke_audit_source(job), previous.native_counter_capture() as active, \
            previous.original_execution.trial_wall(), previous.native_trial_records('specialized', active):
        return scientific_worker(job)


@contextmanager
def scope():
    from . import gamma_async_guard as guard, c4_guarded_docker_v1 as docker, cpu_fast_pipeline as budget
    values = {'ROOT': ROOT, 'EXECUTION': EXECUTION, 'ARMS': ARMS, 'FILES': FILES,
              'TESTS': TESTS, 'mode_for': mode_for, 'space': space, 'evidence': evidence,
              'freeze': freeze, 'execution': execution, 'decorate_trial': decorate_trial}
    old = {name: getattr(campaign, name) for name in values}
    gpu, cpu, old_space = guard.run_gpu_container, docker.run_cpu_container, budget.space
    def redirect(argv):
        return ['moe_am.cpu_klook_24g' if v == 'moe_am.cpu_specialized' else v for v in argv]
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
                    return run_cpu_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=',
                        'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1',
                        'python3', '-m', 'moe_am.cpu_klook_24g', command, '--lease-path', str(monitor.path)], label=label)
                except BusinessBusy: monitor.rearm()


def prepare_worker():
    import torch
    torch.set_num_threads(1)
    if torch.__version__ != '2.11.0+cu130' or torch.cuda.is_initialized():
        raise ValueError('Fixed CPU-only runtime required')
    before, parent = campaign.sources(), evidence()
    start = time.monotonic()
    from .cpu_klook_core import DEFAULT_BUILD, build, load
    if (DEFAULT_BUILD/'build.json').exists(): load()
    else: build()
    native_build = build_evidence()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    if (not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized()
            or before != campaign.sources() or parent != evidence()):
        raise ValueError('Timing contracts failed or changed')
    atomic_json(ROOT/'prepare.json', {'passed': True, 'tests': result.testsRun,
        'sources': before, 'parent_evidence': parent, 'native_build':native_build, 'wall_seconds': time.monotonic()-start,
        'cuda_initialized': False, 'at': now()})


def prepare():
    campaign.status('cpu_preparation')
    attempt = cpu_stage('prepare_worker', 'cpu-incremental-timing-contracts')
    proof = read_json(ROOT/'prepare.json')
    if proof['sources'] != campaign.sources() or proof['parent_evidence'] != evidence():
        raise ValueError('Timing tests no longer describe current source')
    atomic_json(ROOT/'tests.json', {**proof, 'attempt': str(attempt),
        'log_sha256': sha_file(attempt/'worker.log')})
    freeze()


def accuracy_worker(lease_path):
    from .cpu_klook_accuracy import run
    return run(lease_path)


def accuracy():
    freeze()
    seal = ROOT/'accuracy/release_complete.json'
    if seal.exists():
        accuracy_evidence(); return
    attempt = cpu_stage('accuracy_worker', 'cpu-klook-accuracy')
    proof = accuracy_evidence()
    atomic_json(seal, {'passed':True, 'attempt':str(attempt), **proof, 'at':now()})


def report_worker():
    from .cpu_klook_report import report
    report(ROOT)


def report():
    attempt = cpu_stage('report_worker', 'cpu-incremental-timing-report')
    summary = read_json(ROOT/'report/summary.json')
    if not summary.get('passed') or not summary.get('complete'):
        raise ValueError('All75 actual timing requests must be reported')
    publication = read_json(ROOT/'report/publication.json')
    for name, expected in publication['outputs'].items():
        if sha_file(ROOT/'report'/name) != expected:
            raise ValueError('Published timing output changed')
    atomic_json(ROOT/'report/release_complete.json', {'passed': True, 'attempt': str(attempt),
        'summary_sha256': sha_file(ROOT/'report/summary.json'), 'at': now()})
    campaign.status('complete', automatic_resume=False)


def run():
    ROOT.mkdir(parents=True, exist_ok=True)
    clock = ROOT/'campaign_clock.json'
    state = read_json(clock) if clock.exists() else {'started_at': now(), 'started_epoch': time.time(), 'stages': {}}
    atomic_json(clock, state)
    proof = read_json(ROOT/'tests.json') if (ROOT/'tests.json').exists() else {}
    stages = [('prepare', prepare)] if not proof.get('passed') or proof.get('sources') != campaign.sources() else []
    stages += [('accuracy', accuracy), ('smoke', campaign.smoke), ('timing', campaign.benchmark), ('report', report)]
    for name, action in stages:
        start = time.time(); action(); end = time.time()
        state['stages'][name] = {'started_epoch': start, 'finished_epoch': end, 'wall_seconds': end-start}
        state['elapsed_wall_seconds'] = end-state['started_epoch']
        atomic_json(clock, state)
    state.update(finished_at=now(), complete=True, elapsed_wall_seconds=time.time()-state['started_epoch'])
    atomic_json(clock, state)
    atomic_json(ROOT/'campaign_complete.json', {'passed': True, 'at': now(),
        'identity': read_json(ROOT/'run_config.json')['identity'],
        'elapsed_wall_seconds': state['elapsed_wall_seconds'],
        'clock_sha256': sha_file(clock), 'report_summary_sha256': sha_file(ROOT/'report/summary.json'),
        'scope': 'Controller start through report-worker exit and accepted report release, including actual platform waits and initialization.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'prepare_worker', 'smoke', 'benchmark',
        'worker', 'accuracy_worker', 'accuracy', 'report_worker', 'report', 'run', 'status'))
    parser.add_argument('--job'); parser.add_argument('--lease-path')
    args = parser.parse_args()
    with scope():
        if args.command == 'worker': worker(read_json(args.job))
        elif args.command == 'accuracy_worker': accuracy_worker(args.lease_path)
        elif args.command in ('smoke', 'benchmark', 'status'): getattr(campaign, args.command)()
        else: globals()[args.command]()
