"""Persistent, fail-closed identity ledger for two-container attempts.

No production supervisor uses this module yet. An unresolved ledger is never
removed automatically. All calls require the caller to hold the shared GPU
experiment lock and the caller is responsible for budget and platform checks.
"""
import json
import os
from pathlib import Path
import re
from . import gamma_async_guard as guard
from .common import atomic_json, now


def _fsync_directory(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


class DualIntent:
    def __init__(self, execution, *, identity, cpu_name, cpu_tag, gpu_name, gpu_tag):
        self.directory=Path(execution)
        if self.directory.is_symlink() or not self.directory.is_dir():
            raise ValueError('Attempt execution directory must already exist')
        if not isinstance(identity,str) or re.fullmatch('[0-9a-f]{64}',identity) is None:
            raise ValueError('Source identity must be SHA256')
        if any(not isinstance(t,str) or re.fullmatch('[0-9a-f]{32}',t) is None for t in (cpu_tag,gpu_tag)):
            raise ValueError('Owner tags must be 128-bit hex')
        if any(not isinstance(n,str) or re.fullmatch('moe-am-[A-Za-z0-9_-]{1,100}',n) is None for n in (cpu_name,gpu_name)):
            raise ValueError('Owner names invalid')
        if cpu_name==gpu_name or cpu_tag==gpu_tag:raise ValueError('Owner identities must differ')
        self.path=self.directory/guard.INFLIGHT_MARKER
        self.identity=identity
        self.owners={'cpu':{'name':cpu_name,'attempt_tag':cpu_tag},'gpu':{'name':gpu_name,'attempt_tag':gpu_tag}}
        self.started=False

    def begin(self):
        if self.started:raise RuntimeError('Intent already initialized')
        # O_EXCL leaves a durable barrier even if serialization or the parent dies.
        fd=os.open(self.path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'wb') as stream:
            stream.write(b'{"status":"initializing"}\n');stream.flush();os.fsync(stream.fileno())
        _fsync_directory(self.directory);self.started=True
        self._write()

    def _write(self):
        if not self.started or self.path.is_symlink() or not self.path.is_file():
            raise RuntimeError('Intent barrier absent or replaced')
        atomic_json(self.path,{'schema':'coarse1000-dual-intent-v1','identity':self.identity,
             'controller_pid':os.getpid(),'owners':self.owners,'updated_at':now(),
             'policy':'unknown state prohibits all later GPU startup'})
        _fsync_directory(self.directory)

    def record(self,owner,phase):
        if not self.started:raise RuntimeError('Attempt intent must precede Docker create')
        self.snapshot()
        kind='gpu' if owner.gpu else 'cpu';record=dict(self.owners[kind])
        if record['name']!=owner.name or record['attempt_tag']!=owner.tag:
            raise RuntimeError('Owner does not match durable attempt identity')
        cid=owner.bound.container_id
        if cid is not None and (not isinstance(cid,str) or re.fullmatch('[0-9a-f]{64}',cid) is None):
            raise RuntimeError('Malformed bound container ID')
        if record.get('container_id') is not None and cid!=record['container_id']:
            raise RuntimeError('Previously bound container identity changed')
        record['container_id']=cid;record['phase']=phase
        if phase.startswith('signal_'):
            if (phase not in ('signal_TERM_pending','signal_TERM_sent','signal_TERM_not_delivered',
                              'signal_KILL_pending','signal_KILL_sent','signal_KILL_not_delivered')
                    or cid is None):
                raise RuntimeError('Unknown signal audit phase or container')
            events=list(record.get('signal_events',[]))
            if len(events)>=16:raise RuntimeError('Signal audit capacity exhausted')
            events.append({'sequence':len(events),'phase':phase,'container_id':cid,
                           'reason':getattr(owner,'stop_reason',None),'at':now()})
            record['signal_events']=events
        if kind=='gpu':
            known=getattr(owner,'known',{})
            if not isinstance(known,dict):raise RuntimeError('GPU PID identity map malformed')
            encoded={}
            for pid,starts in known.items():
                if (type(pid) is not int or pid<=0 or not isinstance(starts,(set,list,tuple))
                        or any(type(start) is not int or start<0 for start in starts)):
                    raise RuntimeError('GPU PID/start identity malformed')
                encoded[str(pid)]=sorted(set(starts))
            previous=record.get('known_gpu_pids',{})
            if not isinstance(previous,dict) or any(not set(starts).issubset(encoded.get(pid,[]))
                                                   for pid,starts in previous.items()):
                raise RuntimeError('GPU PID ownership history cannot be dropped')
            record['known_gpu_pids']=encoded
        for attr,key in (('create_client','create_client'),('start_client','start_client')):
            child=getattr(owner,attr)
            if child is None:continue
            pid=getattr(child,'pid',None)
            if type(pid) is not int or pid<=0:raise RuntimeError('Docker client PID unknown')
            old=record.get(key)
            if old is not None and old['pid']!=pid:raise RuntimeError('Docker client identity changed')
            process=guard.process_identity(pid)
            if process is None and (old is None or old['identity'] is None):
                raise RuntimeError('Docker client identity unknown')
            if old is not None and old['identity'] is not None:
                if process is not None and process!=old['identity']:
                    raise RuntimeError('Docker client PID was reused')
                if process is None:process=old['identity']
            record[key]={'pid':pid,'identity':process,'returncode':child.poll()}
        self.owners[kind]=record
        self._write()

    def snapshot(self):
        if self.path.is_symlink() or not self.path.is_file():raise RuntimeError('Intent path is unsafe or missing')
        value=json.loads(self.path.read_text())
        if value.get('identity')!=self.identity or value.get('owners')!=self.owners:
            raise RuntimeError('Durable dual intent differs from owned state')
        return value
