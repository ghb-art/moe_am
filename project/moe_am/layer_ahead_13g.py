"""13GB per-layer LRU with no, one-layer and two-layer CPU prefetch.

Reuse sealed50-request accuracy; three same-round lookahead groups,
fixed5 requests x3 repeats. No old frozen source or result is overwritten.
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

ROOT = Path('/opt/moe/data/results/deepseek_layer_ahead_13g_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_layer_ahead_13g_v1')
ARMS = ('demand', 'l1', 'l2')
MODES = {'demand':'demand', 'l1':'background', 'l2':'background'}
LABELS = {'demand':'层内LRU按需', 'l1':'层内LRU＋提前1层Top6预取', 'l2':'层内LRU＋提前2层Top6预取'}
COMPARISONS = (('l1','demand'), ('l2','demand'), ('l2','l1'))
LIMIT, ALLOCATOR_LIMIT, SLOTS, EXPERT_BYTES = 13_000_000_000, 11_000_000_000, 256, 17_301_504
LAYER_COUNTS = {str(l): 10 if l <= 22 else 9 for l in range(1,27)}
FILES = ('layer_ahead_13g.py', 'layer_ahead_13g_worker.py', 'layer_ahead_13g_report.py',
         'layer_lru_13g_cache.py', 'cpu_incremental_live_audit.py', 'cpu_klook_runtime.py',
         'cpu_klook_core.py', 'cpu_klook_kernel.cpp')
TESTS = ('tests.test_layer_ahead_13g', 'tests.test_layer_ahead_13g_runtime',
         'tests.test_layer_ahead_13g_report')


def distance_for(arm):
    if arm not in ARMS: raise ValueError('Unknown layer lookahead arm')
    return 0 if arm == 'demand' else int(arm[-1])


def cache_policy(arm):
    distance_for(arm)
    return 'layer'


def prediction_reference(arm, rid):
    if mode_for(arm) != 'background': return {}
    from .cpu_klook_accuracy import reference
    return reference('l1k6' if arm == 'l1' else 'l2k6', rid)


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
        raise RuntimeError('New layer-ahead artifacts reached512MiB')
    if shutil.disk_usage('/opt/moe/data').free < (20 << 30)+additional:
        raise RuntimeError('20GiB free disk reserve reached')
    v2_budget(additional, limit_bytes=32 << 30)


def accuracy_evidence():
    from . import cpu_klook_24g as prior
    config = read_json(prior.ROOT/'run_config.json')
    for name, expected in config['sources'].items():
        if sha_file(campaign.source_path(name)) != expected:
            raise ValueError('Sealed Klook source differs: '+name)
    return {**prior.accuracy_evidence(), 'source_root': str(prior.ROOT),
        'config_sha256':sha_file(prior.ROOT/'run_config.json'),
        'arm_mapping':{'l1':'l1k6','l2':'l2k6'},
        'scope':'Reuse each50/80000 serial and actual53-vector CPU actor proof; no quality replay repeated.'}


def evidence():
    from . import layer_lru_13g as prior
    cfg = read_json(prior.ROOT/'run_config.json')
    for name, expected in cfg['sources'].items():
        if sha_file(campaign.source_path(name)) != expected:
            raise ValueError('Frozen layer cache source changed: '+name)
    done = read_json(prior.ROOT/'campaign_complete.json')
    summary = read_json(prior.ROOT/'report/summary.json')
    if not done.get('passed') or not summary.get('complete') or not summary.get('passed'):
        raise ValueError('Completed layer-LRU comparison required')
    return {'accuracy':accuracy_evidence(), 'native_v5':previous.evidence(),
        'layer_cache_reference':{'identity':cfg['identity'],
            'config_sha256':sha_file(prior.ROOT/'run_config.json'),
            'report_sha256':sha_file(prior.ROOT/'report/summary.json')},
        'physical_capacity':{'expert_slots':SLOTS, 'expert_payload_bytes':SLOTS*EXPERT_BYTES,
            'sample_limit':LIMIT, 'allocator_limit':ALLOCATOR_LIMIT,
            'snapshot_capacity_vectors_per_token':77},
        'layer_slot_counts':LAYER_COUNTS, 'slot_arena':'contiguous_single_arena',
        'scope':'Layer-local256slots, same13GB CPU incremental path; one/two-layer Top6 forecasts. Target2 keeps one-layer boundary.'}


def freeze():
    from .gamma_async_report import REQUEST_IDS
    content = {'sources': campaign.sources(), 'parent_evidence': evidence(),
        'arms': list(ARMS), 'mode_by_arm': MODES, 'requests': 5,
        'request_ids': list(REQUEST_IDS), 'rounds': 3, 'formal_trials': 45,
        'smoke_trials': 6, 'seed': 17, 'threads': 1, 'slots': SLOTS,
        'sample_limit': LIMIT, 'allocator_limit': ALLOCATOR_LIMIT, 'stop_after_this_campaign': True,
        'accuracy_root': accuracy_evidence()['source_root'], 'layer_slot_counts': LAYER_COUNTS,
        'slot_arena': 'contiguous_single_arena', 'prediction_top_k': 6, 'prediction_distance': {a:distance_for(a) for a in ARMS}}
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
    mode = mode_for(arm)
    from .cpu_shared_completion import installed as shared
    from .cpu_incremental_live import installed as incremental
    from .layer_lru_13g_cache import installed as cache_installed
    from .cpu_klook_runtime import installed as forecast
    from . import cpu_prefetch_worker as references
    old_reference = references.cpu_reference
    if mode == 'background': references.cpu_reference = lambda rid: prediction_reference(arm, rid)
    try:
        with (shared() if mode == 'demand' else nullcontext()), \
                previous.execution('demand_native' if mode == 'demand' else 'specialized', torch):
            with (incremental() if mode == 'background' else nullcontext()), \
                    (forecast(distance_for(arm), 6) if mode == 'background' else nullcontext()), \
                    cache_installed('layer', torch):
                yield
    finally:
        references.cpu_reference = old_reference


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
    result['prediction_distance'] = distance_for(arm)
    result['incremental_real_z'] = mode == 'background'
    result['prediction_k'] = 6 if mode == 'background' else 0
    if result.get('cache_layout', {}).get('policy') != cache_policy(arm):
        raise ValueError('Recorded cache policy differs from selected arm')
    return result


def record_completed_trial(result, ctx, arm):
    from .layer_lru_13g_cache import layout_metadata
    result['cache_layout'] = layout_metadata(ctx, cache_policy(arm))
    return decorate_trial(result, arm)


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
    from . import layer_ahead_13g_worker as worker_base, cpu_background_live as live
    worker_base.ROOT, worker_base.space = ROOT/job['arm'], space
    for rel in ('accuracy/summary.json', 'async_replay/complete.json'):
        source, target = Path(accuracy_evidence()['source_root'])/rel, worker_base.ROOT/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists(): shutil.copyfile(source, target)
        elif sha_file(source) != sha_file(target): raise ValueError('Referenced CPU proof changed')
    original = live.run
    def measured(*args, **kwargs):
        result = record_completed_trial(original(*args, **kwargs), args[0], job['arm'])
        if job['mode'] == 'background':
            audits = result['queue'].get('residual_audit_events')
            if audits != (25*result['decode_steps'] if kwargs.get('audit') else 0):
                raise ValueError('Source-z audit must run only in smoke')
        if job['mode'] == 'demand':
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
    if job['mode'] == 'demand' or job['stage'] != 'smoke':
        yield; return
    from . import cpu_background_live as live
    from .cpu_incremental_live_audit import installed
    original = live.run
    def checked(ctx, *args, **kwargs):
        record = args[5] if len(args)>5 else kwargs.get('record')
        if kwargs.get('audit') is not True or record is None:
            raise ValueError('Native smoke must retain the full evaluator record')
        with installed(record): return original(ctx,*args,**kwargs)
    live.run = checked
    try: yield
    finally: live.run = original


def worker(job):
    with smoke_audit_source(job), previous.native_counter_capture() as active, \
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
        return ['moe_am.layer_ahead_13g' if v == 'moe_am.cpu_specialized' else v for v in argv]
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
                        'python3', '-m', 'moe_am.layer_ahead_13g', command], label=label)
                except BusinessBusy: monitor.rearm()


def prepare_worker():
    import torch
    torch.set_num_threads(1)
    if torch.__version__ != '2.11.0+cu130' or torch.cuda.is_initialized():
        raise ValueError('Fixed CPU-only runtime required')
    before, parent = campaign.sources(), evidence()
    start = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    if (not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized()
            or before != campaign.sources() or parent != evidence()):
        raise ValueError('Timing contracts failed or changed')
    atomic_json(ROOT/'prepare.json', {'passed': True, 'tests': result.testsRun,
        'sources': before, 'parent_evidence': parent, 'wall_seconds': time.monotonic()-start,
        'cuda_initialized': False, 'at': now()})


def prepare():
    campaign.status('cpu_preparation')
    attempt = cpu_stage('prepare_worker', 'layer-ahead-contracts')
    proof = read_json(ROOT/'prepare.json')
    if proof['sources'] != campaign.sources() or proof['parent_evidence'] != evidence():
        raise ValueError('Timing tests no longer describe current source')
    atomic_json(ROOT/'tests.json', {**proof, 'attempt': str(attempt),
        'log_sha256': sha_file(attempt/'worker.log')})
    freeze()


def report_worker():
    from .layer_ahead_13g_report import report
    report(ROOT)


def report():
    attempt = cpu_stage('report_worker', 'layer-ahead-report')
    summary = read_json(ROOT/'report/summary.json')
    if not summary.get('passed') or not summary.get('complete'):
        raise ValueError('All45 actual timing requests must be reported')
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
    stages += [('smoke', campaign.smoke), ('timing', campaign.benchmark), ('report', report)]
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
        'worker', 'report_worker', 'report', 'run', 'status'))
    parser.add_argument('--job')
    args = parser.parse_args()
    with scope():
        if args.command == 'worker': worker(read_json(args.job))
        elif args.command in ('smoke', 'benchmark', 'status'): getattr(campaign, args.command)()
        else: globals()[args.command]()
