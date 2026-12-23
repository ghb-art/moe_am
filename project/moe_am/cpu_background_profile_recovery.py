"""Bounded, additive recovery of the independent eight-decode profile.

The scientific worker and its 45 formal timing receipts remain unchanged.  The
original Kineto JSON exporter exceeded its 128 MiB file limit.  This adapter
streams a compact gzip trace directly from the *actual* Kineto events, retaining
all CUDA kernel/copy intervals.  Repetitive CPU event-query calls are aggregated
rather than expanded into millions of trace records.
"""
from collections import Counter
from contextlib import contextmanager
import argparse
import gzip
import json
from pathlib import Path
import threading
import time

from .common import atomic_json, digest, now, read_json, sha_file

TRACE_LIMIT = 64 << 20


def _value(event, name, default=None):
    value = getattr(event, name, default)
    return value() if callable(value) else value


def write_trace(events, path, limit=TRACE_LIMIT):
    """Export exact Kineto intervals, with explicit CPU-detail filtering.

    CUDA stream/thread identifiers come from device_resource_id, not inferred
    from CPU launch order.  No host/GPU clock conversion is performed here.
    """
    if type(limit) is not int or limit <= 0:
        raise ValueError('Positive trace storage limit required')
    path = Path(path); partial = path.with_name(path.name+'.partial')
    counts = Counter(); totals = Counter(); kept = Counter(); first = True
    try:
        with partial.open('wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', compresslevel=3, mtime=0) as stream:
            stream.write(b'{"displayTimeUnit":"ms","traceEvents":[')
            for event in events:
                name = str(_value(event, 'name', ''))
                device = str(_value(event, 'device_type', ''))
                start = int(_value(event, 'start_ns'))
                duration = int(_value(event, 'duration_ns'))
                if start < 0 or duration < 0:
                    raise ValueError('Invalid profiler interval')
                gpu = device.endswith('CUDA')
                key = 'gpu:'+name if gpu else 'cpu:'+name
                counts[key] += 1; totals[key] += duration
                # Keep all CUDA work and meaningful CPU launch/wait scopes.
                keep = gpu or name == 'background_cpu_predict' or (
                    name.startswith(('cuda', 'cuLaunch')) and name != 'cudaEventQuery')
                if not keep:
                    continue
                resource = _value(event, 'device_resource_id')
                if resource is None:
                    raise ValueError('Installed Kineto event has no resource identity')
                category = ('gpu_memcpy' if 'memcpy' in name.lower() or 'memset' in name.lower()
                            else 'gpu_kernel') if gpu else 'cpu_runtime'
                row = {'ph':'X', 'cat':category, 'name':name,
                       'pid':(1000+int(_value(event, 'device_index', -1))) if gpu else 1,
                       'tid':int(resource), 'ts':start/1000, 'dur':duration/1000,
                       'args':{'correlation':int(_value(event, 'correlation_id', -1)),
                               'linked_correlation':int(_value(event, 'linked_correlation_id', -1))}}
                if not first:
                    stream.write(b',')
                stream.write(json.dumps(row, separators=(',',':'), allow_nan=False).encode())
                first = False; kept[category] += 1
                if sum(kept.values()) % 4096 == 0:
                    stream.flush()
                    if raw.tell() > limit:
                        raise RuntimeError('Compressed profile exceeds bounded trace storage')
            stream.write(b']}')
        if partial.stat().st_size > limit:
            raise RuntimeError('Compressed profile exceeds bounded trace storage')
        partial.replace(path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return {'format':'compact_chrome_kineto_intervals', 'compressed_bytes':path.stat().st_size,
            'trace_sha256':sha_file(path), 'kept_events':dict(kept),
            'operation_counts':dict(counts), 'operation_duration_ns':dict(totals),
            'filter':'All CUDA intervals retained; CPU cudaEventQuery/aten detail aggregated.',
            'clock':'Original Kineto start_ns and duration_ns; no inferred cross-clock ordering.'}


@contextmanager
def profile(path):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten
    from .cpu_prefetch_core import CpuRequest

    owner = threading.get_ident(); counts = Counter(); calls = []; original = CpuRequest.first
    class CpuOnly(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            for value in tree_flatten((args, kwargs))[0]:
                if isinstance(value, torch.Tensor) and value.device.type != 'cpu':
                    raise RuntimeError('CPU predictor received non-CPU arithmetic input')
            result = func(*args, **kwargs)
            for value in tree_flatten(result)[0]:
                if isinstance(value, torch.Tensor) and value.device.type != 'cpu':
                    raise RuntimeError('CPU predictor produced non-CPU arithmetic output')
            counts[str(func)] += 1
            return result
    def measured(self, layer, z):
        thread = threading.get_ident()
        if thread == owner:
            raise RuntimeError('Model thread executed the CPU predictor')
        started = time.perf_counter_ns()
        try:
            with CpuOnly(), torch.profiler.record_function('background_cpu_predict'):
                return original(self, layer, z)
        finally:
            calls.append({'started_ns':started, 'finished_ns':time.perf_counter_ns(), 'thread':thread})
    CpuRequest.first = measured; observed = {}
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as profiler:
            yield observed
        if len(calls) != 200:
            raise ValueError('Recovery must cover eight decode and 200 predictions')
        inner = getattr(profiler, 'profiler', None)
        kineto = getattr(inner, 'kineto_results', None)
        if kineto is None or not callable(getattr(kineto, 'events', None)):
            raise RuntimeError('Installed profiler does not expose raw Kineto intervals')
        path.mkdir(parents=True, exist_ok=True)
        trace = write_trace(kineto.events(), path/'trace.json.gz')
        if not trace['kept_events'].get('gpu_kernel'):
            raise ValueError('No actual CUDA kernel intervals captured')
        observed.update(passed=True, predictions=len(calls), cpu_math_device_check_passed=True,
            model_thread_never_called_predict=True,
            instrumented_cpu_prediction_ms_mean=sum(c['finished_ns']-c['started_ns'] for c in calls)/len(calls)/1e6,
            operation_counts=dict(counts), trace_sha256=trace['trace_sha256'],
            trace=trace, cpu_prediction_intervals=calls,
            scope='Independent eight-decode recovery; excluded from formal timing.',
            limitations=['CPU operator and event-query intervals are aggregated, not exported individually.',
                         'Manual CPU perf_counter intervals are separate from Kineto clock; no overlap inferred.'],
            recovery_source_sha256=sha_file(__file__))
        atomic_json(path/'profile.json', observed)
    finally:
        CpuRequest.first = original


def worker(job):
    from . import cpu_background_profile as original
    from .cpu_background import worker as execute
    prior = original.profile; original.profile = profile
    try:
        execute(job)
    finally:
        original.profile = prior


def launch():
    """Run only the failed independent profile under the existing GPU guard."""
    import shutil
    import uuid
    from .common import BusinessBusy
    from .cpu_background import EXECUTION, freeze, guarded, status
    from .cpu_background_accuracy import ROOT, space
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .rolling_exit import installed

    campaign = freeze()
    identity = digest({'campaign':campaign, 'recovery_source_sha256':sha_file(__file__),
                       'stage':'profile', 'mode':'background', 'round':0})
    base = ROOT/'profile/background/0'; seal = base/'release_complete.json'
    if seal.exists():
        old = read_json(seal)
        if old.get('identity') != identity or not old.get('passed'):
            raise ValueError('Independent profile recovery identity differs')
        return old
    space(96 << 20)
    snapshot = EXECUTION/'profile_recovery_source'/Path(__file__).name
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    if snapshot.exists():
        if sha_file(snapshot) != sha_file(__file__):
            raise ValueError('Profile recovery source snapshot changed')
    else:
        shutil.copy2(__file__, snapshot)
    config = {'identity':identity, 'campaign_identity':campaign,
              'source_sha256':sha_file(__file__), 'snapshot':str(snapshot),
              'compressed_trace_limit_bytes':TRACE_LIMIT,
              'scope':'Independent eight-decode/200-prediction profile only; formal45 reused'}
    config_path = ROOT/'profile_recovery_config.json'
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError('Recovery configuration changed')
    if not config_path.exists():
        atomic_json(config_path, config)
    for stage in ('smoke', 'timing'):
        expected = 3 if stage == 'smoke' else 9
        markers = list((ROOT/stage).glob('*/*/release_complete.json'))
        if len(markers) != expected or any(read_json(p).get('passed') is not True for p in markers):
            raise ValueError('Original smoke/timing groups incomplete')
    with guarded() as guard, guard.GammaBudgetMonitor(output=ROOT, execution=EXECUTION) as monitor:
        configure(monitor, ROOT, MODEL)
        while True:
            nonce = uuid.uuid4().hex; hint = EXECUTION/'tmp'/('profile_recovery_'+nonce+'.json')
            job = {'stage':'profile', 'mode':'background', 'round':0, 'identity':identity, 'threads':1,
                   'lease_path':str(monitor.path), 'model_path':str(MODEL), 'attempt_nonce':nonce,
                   'completion_hint':str(hint)}
            path = EXECUTION/'tmp'/('profile_recovery_job_'+nonce+'.json'); atomic_json(path, job)
            status('waiting_gpu', stage='profile_recovery', mode='background', round=0)
            try:
                with installed(guard, EXECUTION/('profile_recovery_exit_'+nonce+'.json'),
                    lambda:guard.guard.running_allowed(monitor.state), hint_path=hint,
                    nonce=nonce, identity=identity, stage='profile'):
                    attempt = guard.run_gpu_container(monitor,
                        ['python3','-m','moe_am.cpu_background_profile_recovery','worker','--job',str(path)],
                        label='cpu-background-profile-recovery')
                release = read_json(attempt/'release.json'); done = read_json(attempt/'complete.json')
                report = read_json(base/'complete.json')
                if (not release.get('released') or not release.get('gpu_release',{}).get('verified')
                        or not done.get('passed') or not report.get('passed') or report['identity'] != identity):
                    raise RuntimeError('Recovery completion or owned GPU release incomplete')
                result = {'passed':True, 'identity':identity, 'attempt':str(attempt),
                          'report_sha256':sha_file(base/'complete.json'), 'at':now()}
                atomic_json(seal, result)
                return result
            except BusinessBusy:
                monitor.rearm()
            except BaseException as error:
                status('failed', stage='profile_recovery', error=repr(error)); raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=('run','worker'))
    parser.add_argument('--job'); args = parser.parse_args()
    if args.command == 'worker':
        worker(read_json(args.job))
    else:
        launch()
