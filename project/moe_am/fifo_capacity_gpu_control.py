"""One operational scope: reuse platform GPU observation during a live worker.

The existing monitor still observes GPU service demand, foreign GPU processes
and freshness. This scope removes only the second periodic nvidia-smi call in
track_owned. Exact owned cgroup/PID/start-time recording remains, and the
original final NVML release query, timeout and failure behavior are unchanged.
No model/numeric source, service, container or process is changed on import.
"""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import re
import subprocess
import time
import traceback


def exception_detail(error):
    """Serialize bounded exception evidence; retain no live frame references."""
    def text(value):
        if isinstance(value,bytes):value=value.decode('utf-8','replace')
        return None if value is None else str(value)[:4096]
    result={'type':type(error).__name__,'message':text(error),
        'traceback':''.join(traceback.format_exception(type(error),error,error.__traceback__,limit=10))[-8192:]}
    if isinstance(error,subprocess.TimeoutExpired):
        cmd=error.cmd
        result.update(command=list(map(str,cmd)) if isinstance(cmd,(list,tuple)) else text(cmd),
            timeout_seconds=error.timeout,stdout=text(error.stdout),stderr=text(error.stderr))
    chain=[];cause=error.__cause__ or error.__context__;seen={id(error)}
    while cause is not None and len(chain)<4 and id(cause) not in seen:
        seen.add(id(cause))
        value={'type':type(cause).__name__,'message':text(cause)}
        if isinstance(cause,subprocess.TimeoutExpired):
            value.update(command=list(map(str,cause.cmd)) if isinstance(cause.cmd,(list,tuple)) else text(cause.cmd),
                         timeout_seconds=cause.timeout,stdout=text(cause.stdout),stderr=text(cause.stderr))
        chain.append(value);cause=cause.__cause__ or cause.__context__
    result['causes']=chain
    return result


def cgroup_track(guard, state, container_id, known, observed_gpu):
    """Retain exact historical ownership without claiming a GPU observation."""
    if re.fullmatch('[0-9a-f]{64}',container_id or '') is None:
        raise ValueError('Container identity not bound')
    for pid in guard.container_processes(state):
        identity=guard.process_identity(pid)
        if identity is None:
            # Same original per-PID transient-exit rule. The root-not-in-cgroup
            # check remains in container_processes and is not swallowed here.
            continue
        if container_id not in identity['cgroup']:
            raise RuntimeError('Enumerated process is not in bound container')
        known.setdefault(pid,set()).add(identity['start_time'])
    # Never mutate observed_gpu: cgroup membership is not an NVML GPU-use fact.


@contextmanager
def installed(evidence_path=None, *, guard_module=None):
    """Install outside the existing exact-terminal-exit race scope.

    The gpu_processes wrapper is diagnostics only: it invokes the original
    once, with identical arguments/deadlines, and rethrows every exception.
    It preserves command/timeout evidence before cleanup can replace failure.
    It neither authorizes continuation nor marks an attempt successful.
    """
    if guard_module is None:
        from . import gamma_async_guard as guard_module
    guard=guard_module
    original_track,original_query=guard.track_owned,guard.gpu_processes
    if getattr(original_track,'_fifo_cgroup_control',False):
        raise RuntimeError('FIFO operational tracker cannot be nested')
    stats={'scope':'live ownership uses cgroup only; original monitor and final NVML release unchanged',
        'running_track_calls':0,'query_calls':0,'query_successes':0,'first_exception':None,
        'exceptions':[],'running_NVML_GPU_observation_claimed':False,'started_monotonic':time.monotonic()}
    def publish():
        if evidence_path is not None:
            from .common import atomic_json
            value=dict(stats,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
            atomic_json(evidence_path,value)
    def record(error,where):
        detail=dict(where=where,monotonic=time.monotonic(),**exception_detail(error))
        if stats['first_exception'] is None:stats['first_exception']=detail
        if len(stats['exceptions'])<4:stats['exceptions'].append(detail)
        # Logging must never replace the actual operational exception.
        try:publish()
        except BaseException:pass
    def track(state,container_id,known,observed_gpu):
        stats['running_track_calls']+=1
        try:return cgroup_track(guard,state,container_id,known,observed_gpu)
        except BaseException as error:
            record(error,'track_owned');raise
    track._fifo_cgroup_control=True
    def query(*args,**kwargs):
        stats['query_calls']+=1
        try:
            value=original_query(*args,**kwargs)
        except BaseException as error:
            record(error,'original_gpu_processes');raise
        stats['query_successes']+=1
        return value
    guard.track_owned,guard.gpu_processes=track,query
    failed=False
    try:
        yield stats
    except BaseException as error:
        failed=True;record(error,'scope_exit');raise
    finally:
        guard.track_owned,guard.gpu_processes=original_track,original_query
        stats['restored']=True;stats['wall_seconds']=time.monotonic()-stats['started_monotonic']
        stats['scope_failed']=failed
        try:publish()
        except BaseException:
            if not failed:raise
