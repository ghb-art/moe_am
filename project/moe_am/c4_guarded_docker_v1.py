"""CPU-only guarded Docker lifecycle for the C4 auxiliary replay.

The command uses create then start: neither child may outlive cleanup while it
could still create/start the specifically named experiment container. A signal
in Popen is deferred until the returned child has been stored under finally.
Unknown Docker status fails closed. This module never controls platform names.
"""
from __future__ import annotations
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import uuid

from . import guard
from .common import atomic_json, now, BusinessBusy


class DeferredSignals:
    def __init__(self):self.deferred=False;self.pending=None;self.old={}
    def _signal(self,sig,_frame):
        if self.deferred:
            if self.pending is None:self.pending=int(sig)
        else:
            self.deferred=True
            raise SystemExit(128+sig)
    def __enter__(self):
        self.old={s:signal.signal(s,self._signal) for s in (signal.SIGINT,signal.SIGTERM)}
        return self
    def __exit__(self,*_):
        for s,h in self.old.items():signal.signal(s,h)
    def spawn(self,argv,**kwargs):
        self.deferred=True
        return subprocess.Popen(argv,**kwargs)
    def accepted(self):
        self.deferred=False
        if self.pending is not None:
            sig=self.pending;self.deferred=True
            raise SystemExit(128+sig)


class BoundContainer:
    """Resolve once by name and secret attempt label; thereafter use its ID."""
    def __init__(self,name,tag,container_id=None):
        self.name=name;self.tag=tag;self.container_id=container_id
    def inspect(self,name):
        if name!=self.name:raise ValueError('Container name differs from bound attempt')
        query=self.container_id or self.name
        result=subprocess.run(['docker','inspect','--format',
            '{{json .Id}}|{{json .Name}}|{{json .State}}|{{json .Config.Labels}}|{{json .HostConfig}}',query],
            capture_output=True,text=True)
        if result.returncode:
            if 'no such object' in result.stderr.lower() or 'no such container' in result.stderr.lower():return None
            raise RuntimeError('Docker inspect failed; state unknown')
        cid,actual,state,labels,host=map(json.loads,result.stdout.strip().split('|'))
        if (actual!='/'+self.name or labels.get('moe-am-experiment')!='true'
            or labels.get('moe-am-c4-aux-attempt')!=self.tag or not isinstance(cid,str)
            or re.fullmatch('[0-9a-f]{64}',cid) is None
            or self.container_id is not None and cid!=self.container_id):
            raise RuntimeError('Container name, ID or attempt label differs; refuse action')
        self.container_id=cid
        return state,labels,host
    def stop(self,name):
        info=self.inspect(name)
        if info is None:raise RuntimeError('Bound container absent; state unknown')
        if info[0].get('Running'):
            subprocess.run(['docker','kill','--signal','TERM',self.container_id],capture_output=True,check=True)
            deadline=time.monotonic()+2
            while time.monotonic()<deadline:
                info=self.inspect(name)
                if info is not None and info[0].get('Running') is False:break
                time.sleep(.1)
            if info is None:raise RuntimeError('Bound container disappeared')
            if info[0].get('Running'):
                if self.inspect(name) is None:raise RuntimeError('Bound container disappeared before kill')
                subprocess.run(['docker','kill','--signal','KILL',self.container_id],capture_output=True,check=True)
        final=self.inspect(name)
        if final is None or final[0].get('Running') is not False:raise RuntimeError('Bound container not released')


def settle_creation(create_child,name,*,inspect,stop,sleep=time.sleep):
    """Wait for create to finish BEFORE inspecting the future container name."""
    if create_child is None:return {'released':False,'reason':'create_spawn_unknown'}
    while create_child.poll() is None:sleep(.1)
    if create_child.returncode!=0:
        # An RPC failure does not prove the daemon will never finish the create.
        return {'released':False,'reason':'create_failed_or_outcome_unknown'}
    info=inspect(name)
    if info is None:return {'released':False,'reason':'successful_create_missing_container'}
    stop(name)
    final=inspect(name)
    return {'released':bool(final is not None and final[0].get('Running') is False),
            'reason':'created_container_stopped'}


def settle_start(start_child,name,*,inspect,stop,sleep=time.sleep):
    """Do not trust an initial not-running state while start is in flight."""
    if start_child is None:return {'released':True,'reason':'never_started'}
    seen_running=False
    while start_child.poll() is None:
        try:
            info=inspect(name)
            if info is None:raise RuntimeError('Container identity disappeared during start')
            if info[0].get('Running') is True:
                seen_running=True;stop(name)
        except Exception as error:
            # Never abandon an in-flight Docker start on failed identity or
            # inspection. Do not act on an unverified container.
            while start_child.poll() is None:sleep(.1)
            return {'released':False,'reason':'start_inspect_or_stop_unknown','error':repr(error)}
        sleep(.1)
    # One final stop after the client has exited covers delayed state changes.
    info=inspect(name)
    if info is None:raise RuntimeError('Container identity disappeared after start')
    if info[0].get('Running') is True:seen_running=True
    stop(name);final=inspect(name)
    started=final[0].get('StartedAt') if final is not None else None
    known=(seen_running or start_child.returncode==0 or
           isinstance(started,str) and started not in ('','0001-01-01T00:00:00Z'))
    return {'released':bool(known and final is not None and final[0].get('Running') is False),
            'reason':'started_container_stopped' if known else 'start_failed_or_outcome_unknown'}


def settle_both(create_child,start_child,name,*,inspect,stop,sleep=time.sleep):
    """Attempt start-child drainage even if creation cleanup itself fails."""
    errors=[];created={'released':False};started={'released':start_child is None}
    try:
        try:created=settle_creation(create_child,name,inspect=inspect,stop=stop,sleep=sleep)
        except Exception as error:errors.append('create cleanup: '+repr(error))
    finally:
        if start_child is not None:
            try:started=settle_start(start_child,name,inspect=inspect,stop=stop,sleep=sleep)
            except Exception as error:
                errors.append('start cleanup: '+repr(error))
                while start_child.poll() is None:sleep(.1)
    return {'released':bool(created['released'] and started['released'] and not errors),
            'creation':created,'start':started,'errors':errors}


def run_cpu_container(monitor,argv,*,label):
    monitor.wait(gpu=False)
    token=time.strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    name='moe-am-'+token;attempt_tag=uuid.uuid4().hex;owner=BoundContainer(name,attempt_tag)
    attempt=monitor.directory/'attempts'/(label+'_'+token);attempt.mkdir(parents=True)
    Path('/opt/moe/project/data').mkdir(exist_ok=True)
    cmd=['docker','create','--name',name,'--label','moe-am-experiment=true',
         '--label','moe-am-c4-aux-attempt='+attempt_tag,
         '--network','host','--cpus','2','--cpu-shares','128','--memory','4g','--memory-swap','4g',
         '--pids-limit','256','--blkio-weight','100',
         '--mount','type=bind,src=/opt/moe/project,dst=/opt/moe/project,readonly',
         '--mount','type=bind,src=/opt/moe/data,dst=/opt/moe/data',
         '--mount','type=bind,src=/opt/moe/project/data,dst=/opt/moe/project/data',
         '--mount','type=bind,src='+str(Path('/opt/moe/project/models').resolve())+',dst='+str(Path('/opt/moe/project/models').resolve())+',readonly',
         '-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONUNBUFFERED=1','-e','OMP_NUM_THREADS=2',
         '-e','MKL_NUM_THREADS=2','-e','OPENBLAS_NUM_THREADS=2','-e','PYTHONPATH=/opt/moe/project:/opt/moe/data/runtime_deps']
    for key in ['HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','NO_PROXY','http_proxy','https_proxy','all_proxy','no_proxy']:
        if key in os.environ:cmd+=['-e',key]
    for device in guard.DEVICES:
        cmd+=['--device-read-bps',device+':'+str(128<<20),'--device-write-bps',device+':'+str(32<<20)]
    for source,target,readonly in monitor.extra_mounts:
        cmd+=['--mount',f'type=bind,src={source},dst={target}'+(',readonly' if readonly else '')]
    approval=attempt/'kernel_approved.json'
    cmd += [guard.BASE_IMAGE,'python','-m','moe_am.bootstrap','--approval',str(approval),
            '--token',token,'--lease',str(monitor.path),'--',*argv]
    atomic_json(attempt/'launch.json',{'argv':cmd,'gpu':False,'time':now(),'lifecycle':'create-then-start',
                'name':name,'attempt_tag':attempt_tag})
    create_child=None;start_child=None;revoked=False;release={'released':False,'reason':'not_started'}
    with (guard.DATA/'execution'/'gpu_experiment.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);monitor.wait(gpu=False)
        with (attempt/'worker.log').open('w') as log, DeferredSignals() as sig:
            try:
                create_child=sig.spawn(cmd,stdout=log,stderr=subprocess.STDOUT);sig.accepted()
                while create_child.poll() is None:
                    if not guard.running_allowed(monitor.state):revoked=True
                    time.sleep(.25)
                if create_child.returncode!=0:raise RuntimeError('Docker create failed; state must be reviewed')
                if revoked:raise BusinessBusy('Business active during container creation')
                if owner.inspect(name) is None:raise RuntimeError('Created container missing')
                monitor.wait(gpu=False)
                start_child=sig.spawn(['docker','start','--attach',owner.container_id],stdout=log,stderr=subprocess.STDOUT);sig.accepted()
                checked=False
                while start_child.poll() is None:
                    info=owner.inspect(name)
                    if info and not checked:
                        guard.verify_limits(info[2],False);atomic_json(attempt/'applied_limits.json',info[2])
                        if info[0].get('Running'):
                            atomic_json(attempt/'kernel_limits.json',guard.kernel_limits(info[0],False))
                            atomic_json(approval,{'token':token,'approved_at':now()});checked=True
                    if not guard.running_allowed(monitor.state):
                        revoked=True;break
                    time.sleep(.25)
            finally:
                sig.deferred=True
                release=settle_both(create_child,start_child,name,inspect=owner.inspect,stop=owner.stop)
                release.update({'name':name,'attempt_tag':attempt_tag,'container_id':owner.container_id})
                atomic_json(attempt/'release.json',release)
                if not release['released']:raise RuntimeError('Docker release unknown; prohibit retry')
            # A first signal may arrive during cleanup, after the operation
            # itself succeeded. Do not turn that request into a success.
            sig.accepted()
        info=owner.inspect(name)
        if info:atomic_json(attempt/'terminal.json',info[0])
        if info and info[0].get('OOMKilled'):raise RuntimeError('Experiment OOM; no retry')
        exit_code=start_child.returncode if start_child is not None else None
        receipt={'exit_code':exit_code,'business_revoked':revoked,'GPU':False,'container':name,
                 'passed':exit_code==0 and not revoked,'time':now()}
        atomic_json(attempt/'complete.json',receipt)
        if revoked:raise BusinessBusy('Business recovered; experiment released; explicit proof required')
        if not receipt['passed']:raise RuntimeError('Experiment failed: '+str(attempt/'worker.log'))
    return attempt
