"""Bounded experiment shutdown without a second runtime NVML poll.

The platform observer remains authoritative while the worker is alive. A
per-attempt worker hint only starts a bounded drain; it is never a success
receipt. The original guard still requires worker exit, Docker release and
independent final NVML verification.
"""
from contextlib import contextmanager
from pathlib import Path
import subprocess
import time

from .common import atomic_json, now, read_json
from .prefetch_exit import installed as existing_exit


def valid_hint(path, *, nonce, identity, stage):
    path=Path(path)
    if not path.exists(): return False
    if path.is_symlink(): raise ValueError('Unsafe finalization hint')
    value=read_json(path)
    if value.get('nonce') != nonce:
        return False  # A previous attempt cannot start this attempt's drain.
    if (value.get('identity')!=identity or value.get('stage')!=stage
            or value.get('resources_closed') is not True):
        raise ValueError('Finalization hint does not match this attempt')
    return True


def check_release(guard, container_id, known, *, clock=time.monotonic,
                  sleep=time.sleep, query=None, total=10., per_query=2., attempts=3):
    """Retry only timed-out final NVML calls; unknown identities remain fatal."""
    start=clock(); deadline=start+total; observations=[]; query_count=[0]
    original=guard.gpu_processes
    def bounded_query():
        if query_count[0]>=attempts or deadline-clock() < per_query+.02:
            raise TimeoutError('Insufficient final NVML deadline')
        query_count[0]+=1
        if query is not None: return query(per_query)
        response=subprocess.run(['nvidia-smi','--query-compute-apps=pid',
            '--format=csv,noheader,nounits'],capture_output=True,text=True,
            timeout=per_query,check=True)
        lines=[line.strip() for line in response.stdout.splitlines() if line.strip()]
        if any(not x.isascii() or not x.isdigit() or int(x)<=0 for x in lines):
            raise RuntimeError('Malformed final GPU process list')
        return {int(x) for x in lines}
    try:
        guard.gpu_processes=bounded_query
        for index in range(attempts):
            if deadline-clock()<per_query+.02: break
            try:
                remaining=guard.remaining_owned_gpu(container_id,known)
                observations.append({'attempt':index+1,'remaining_owned_gpu':remaining})
                if not remaining:
                    return {'verified':True,'remaining_owned_gpu':[], 'checked_at':now(),
                            'queries':observations}
                raise RuntimeError('Owned GPU process remains after worker exit: '+repr(remaining))
            except subprocess.TimeoutExpired:
                observations.append({'attempt':index+1,'timeout':True})
            if index+1<attempts and deadline-clock()>=per_query+.27: sleep(.25)
    finally:
        guard.gpu_processes=original
    raise RuntimeError('Final GPU release not verified within the bounded attempts')


@contextmanager
def installed(guard, evidence, allowed, *, hint_path, nonce, identity, stage,
              clock=time.monotonic):
    """Scope operational changes to one experiment attempt and restore them."""
    original_track=guard.track_owned
    original_release=guard.wait_owned_gpu_release
    original_settle=guard.bounded_settle
    observations=[]
    state={'hint_at':None,'cleanup':False}

    def hinted():
        if valid_hint(hint_path,nonce=nonce,identity=identity,stage=stage):
            if state['hint_at'] is None:
                state['hint_at']=clock(); observations.append({'at':now(),'phase':'draining'})
            return True
        return False

    def cgroup_track(container_state, container_id, known, observed_gpu):
        if hinted(): return
        for pid in guard.container_processes(container_state):
            value=guard.process_identity(pid)
            if value is None: continue
            if container_id not in value['cgroup']:
                raise RuntimeError('Enumerated process is not in the bound container')
            known.setdefault(pid,set()).add(value['start_time'])

    def settle(*args, **kwargs):
        state['cleanup']=True
        try: return original_settle(*args,**kwargs)
        finally: state['cleanup']=False

    def release(container_id,known,**kwargs):
        return check_release(guard,container_id,known)

    guard.track_owned=cgroup_track
    guard.wait_owned_gpu_release=release
    guard.bounded_settle=settle
    try:
        with existing_exit(guard,Path(evidence).with_suffix('.exit.json'),allowed):
            parent=guard.BoundContainer
            class DrainBound(parent):
                def inspect(self,name):
                    result=super().inspect(name)
                    if not state['cleanup'] and hinted():
                        # Business permission is checked immediately before and
                        # after inspect by the original guard's main loop.
                        if clock()-state['hint_at']>guard.CLEANUP_TIMEOUT_S:
                            raise TimeoutError('Finalized worker did not terminate within 15 seconds')
                    return result
            guard.BoundContainer=DrainBound
            try: yield
            finally: guard.BoundContainer=parent
    finally:
        guard.track_owned=original_track
        guard.wait_owned_gpu_release=original_release
        guard.bounded_settle=original_settle
        atomic_json(evidence,{'observations':observations,'scope':
            'one platform GPU observer; finalization hint never implies success'})
