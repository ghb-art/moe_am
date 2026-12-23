"""GPU-priority monitor with independent, read-only platform NVML visibility."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import math
import re
import shutil
import subprocess
import threading
import time

from . import guard as legacy
from .common import atomic_json

POLICY = 'site_gpu_service_only_with_visibility_v2'
BUSINESS_CONTAINERS = ()  # Provided by the local operator.
UUID_PATTERN = re.compile(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}')
REMOTE_KILL_GRACE = 1.
REMOTE_TRANSPORT_GRACE = 2.


def _remote_client_timeout(timeout):
    return timeout+REMOTE_KILL_GRACE+REMOTE_TRANSPORT_GRACE


def _uuid_lines(stdout):
    lines=[line.strip() for line in stdout.splitlines() if line.strip()]
    if not lines or any(UUID_PATTERN.fullmatch(line) is None for line in lines):
        raise ValueError('NVML returned no valid GPU UUID list')
    return lines


def observe_gpu_visibility(*, timeout=2., containers=BUSINESS_CONTAINERS, stop_event=None):
    """Use NVML-only nvidia-smi; never create a CUDA context or load a model."""
    if not containers:
        raise RuntimeError("Site GPU observer not configured")
    started=time.time()
    result={'passed':False,'started_at':started,'host_gpu_uuid':None,
            'containers':{},'error':None}
    scope='host'
    try:
        timeout=float(timeout)
        if not math.isfinite(timeout) or timeout<=0:
            raise ValueError('Probe timeout must be finite and positive')
        def check_stop():
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError('Visibility observer is stopping')
        check_stop()
        query=['nvidia-smi','--query-gpu=uuid','--format=csv,noheader,nounits']
        host=subprocess.run(query+['--id=0'],capture_output=True,text=True,timeout=timeout,check=True)
        uuids=_uuid_lines(host.stdout)
        if len(uuids)!=1:
            raise ValueError('Expected exactly one experiment GPU at host index0')
        result['host_gpu_uuid']=uuids[0]
        for name in containers:
            scope=name
            check_stop()
            # Killing the Docker client alone does not bound its remote process.
            # GNU timeout runs inside the container, without --foreground, so its
            # TERM/KILL deadline also covers the nvidia-smi process group.
            command=['docker','exec',name,'timeout','--signal=TERM',
                     f'--kill-after={REMOTE_KILL_GRACE:g}s',f'{timeout:g}s',*query]
            response=subprocess.run(command,capture_output=True,text=True,
                                    timeout=_remote_client_timeout(timeout),check=True)
            visible=_uuid_lines(response.stdout)
            passed=uuids[0] in visible
            result['containers'][name]={'passed':passed,'visible_gpu_uuids':visible}
            if not passed:
                raise ValueError('Business container cannot see the experiment GPU UUID')
        check_stop()
        result['passed']=True
    except Exception as exc:
        # Do not serialize stderr, command text or the container environment.
        result['error']=type(exc).__name__
        result['failed_scope']=scope
    result['completed_at']=time.time()
    return result


def visibility_cache_state(result, observed_monotonic, *, at_monotonic=None, max_age=45.):
    at_monotonic=time.monotonic() if at_monotonic is None else at_monotonic
    if result is None or observed_monotonic is None:
        return {'passed':False,'status':'pending','age_seconds':None,'max_age_seconds':max_age}
    age=at_monotonic-observed_monotonic
    value=deepcopy(result)
    value.update(age_seconds=age,max_age_seconds=max_age)
    if not 0<=age<=max_age:
        value.update(passed=False,status='stale')
    elif not visibility_result_valid(result):
        value.update(passed=False,status='failed')
    else:
        value['status']='visible'
    return value


def visibility_result_valid(result):
    if not isinstance(result,dict) or result.get('passed') is not True:
        return False
    host=result.get('host_gpu_uuid')
    if not isinstance(host,str) or UUID_PATTERN.fullmatch(host) is None:
        return False
    containers=result.get('containers')
    if not isinstance(containers,dict):
        return False
    return all(isinstance(containers.get(name),dict) and containers[name].get('passed') is True
               and isinstance(containers[name].get('visible_gpu_uuids'),list)
               and host in containers[name]['visible_gpu_uuids'] for name in BUSINESS_CONTAINERS)


class Monitor(legacy.Monitor):
    """The original2s demand/preemption loop never waits for NVML probes."""
    def __init__(self, directory=legacy.DATA/'execution', *, poll=2,
                 visibility_poll=30.,visibility_max_age=45.,probe_timeout=2.,probe=None):
        if any(not math.isfinite(float(x)) or float(x)<=0
               for x in (poll,visibility_poll,visibility_max_age,probe_timeout)):
            raise ValueError('Monitor intervals must be finite and positive')
        super().__init__(directory,poll=poll)
        self.visibility_poll=float(visibility_poll)
        self.visibility_max_age=float(visibility_max_age)
        self.probe_timeout=float(probe_timeout)
        self._probe=probe or (lambda:observe_gpu_visibility(timeout=self.probe_timeout,stop_event=self.stop))
        self._visibility_lock=threading.Lock()
        self._visibility_result=None
        self._visibility_observed=None
        self._visibility_failures=0
        self._seen_visibility_failures=0
        self.visibility_thread=threading.Thread(target=self._visibility_loop,daemon=True)

    def _publish_visibility(self,result,observed_monotonic):
        with self._visibility_lock:
            self._visibility_result=deepcopy(result)
            self._visibility_observed=observed_monotonic
            if not visibility_result_valid(result):
                self._visibility_failures+=1

    def _visibility_loop(self):
        while not self.stop.is_set():
            observed=time.monotonic()
            try:result=self._probe()
            except Exception as exc:
                result={'passed':False,'error':type(exc).__name__,'failed_scope':'visibility_probe'}
            self._publish_visibility(result,observed)
            self.stop.wait(self.visibility_poll)

    def _combine_visibility(self,state,*,at_monotonic=None):
        value=deepcopy(state)
        with self._visibility_lock:
            visibility=visibility_cache_state(self._visibility_result,self._visibility_observed,
                at_monotonic=at_monotonic,max_age=self.visibility_max_age)
            failures=self._visibility_failures
        value['platform_gpu_visibility']=visibility
        value['business_idle_before_visibility']=state.get('idle',False)
        value['admission_policy']=POLICY
        if visibility['passed'] is not True:
            value['idle']=False
            blockers=list(value.get('gpu_service_blockers',[]))
            blockers.append('Business GPU visibility '+visibility['status'])
            value['gpu_service_blockers']=blockers
        if failures!=self._seen_visibility_failures:
            # Even if a failure/recovery happened between health observations,
            # no old continuous-idle period may authorize a new GPU launch.
            self.idle_since=None
            self._seen_visibility_failures=failures
            value['idle']=False
            value['gpu_service_blockers']=list(value.get('gpu_service_blockers',[]))+[
                'Business GPU visibility failure requires a fresh idle window']
        return value

    def _loop(self):
        while not self.stop.is_set():
            state=self._combine_visibility(legacy.snapshot())
            state['observed_at']=time.time()
            state['expires_at']=state['observed_at']+4
            visible=state['platform_gpu_visibility']
            if visible['passed']:
                remaining=max(0.,self.visibility_max_age-visible['age_seconds'])
                state['expires_at']=min(state['expires_at'],state['observed_at']+remaining)
            state['data_free_bytes']=shutil.disk_usage(legacy.DATA).free
            if legacy.running_allowed(state):
                self.idle_since=self.idle_since or time.monotonic()
            else:
                self.idle_since=None
            state['idle_seconds']=time.monotonic()-self.idle_since if self.idle_since else 0
            self.state=state
            atomic_json(self.path,state)
            atomic_json(self.directory/'latest_lease.json',dict(state,lease_path=str(self.path)))
            self.stop.wait(self.poll)

    def __enter__(self):
        self.visibility_thread.start()
        try:return super().__enter__()
        except BaseException:
            self.stop.set()
            self.visibility_thread.join(timeout=_remote_client_timeout(self.probe_timeout)+2)
            raise

    def __exit__(self,*args):
        self.stop.set()
        # Stop checks between commands leave at most the current bounded call.
        # Its Docker deadline covers the in-container TERM and KILL deadlines.
        self.visibility_thread.join(timeout=_remote_client_timeout(self.probe_timeout)+2)
        result=super().__exit__(*args)
        if self.visibility_thread.is_alive() or self.thread.is_alive():
            raise RuntimeError('GPU-priority observer thread did not stop; no automatic restart')
        return result
