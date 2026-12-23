"""Read-only reinspection callbacks for a future dual recovery entry point.

No action is executed on import. Until the supervisor persists authenticated
signal evidence and the full workflow is reviewed, production recovery remains
explicitly disabled in coarse1000_layer1_dual_recovery.
"""
from __future__ import annotations
import re
import subprocess
import hashlib
import json
from . import gamma_async_guard as original
from .coarse1000_layer1_docker_adapter import verify_cpu_devices


def verified_stop_digest(marker):
    """Hash bounded supervisor-signal events from the immutable intent marker."""
    identity=marker.get('identity');owners=marker.get('owners')
    if not isinstance(identity,str) or re.fullmatch('[0-9a-f]{64}',identity) is None or not isinstance(owners,dict):
        raise RuntimeError('Signal evidence intent identity is invalid')
    records={};confirmed=False
    for kind in ('cpu','gpu'):
        owner=owners.get(kind)
        if not isinstance(owner,dict):raise RuntimeError('Signal evidence owner missing')
        events=owner.get('signal_events',[])
        if not isinstance(events,list) or len(events)>16:raise RuntimeError('Signal evidence malformed')
        for index,event in enumerate(events):
            if (not isinstance(event,dict) or type(event.get('sequence')) is not int
                    or event['sequence']!=index or event.get('container_id')!=owner.get('container_id')
                    or event.get('phase') not in ('signal_TERM_pending','signal_TERM_sent',
                       'signal_TERM_not_delivered','signal_KILL_pending','signal_KILL_sent',
                       'signal_KILL_not_delivered')):
                raise RuntimeError('Signal evidence event is malformed')
            if (index and event.get('phase') in ('signal_TERM_sent','signal_KILL_sent')
                    and events[index-1].get('phase')==event['phase'].replace('_sent','_pending')
                    and event.get('reason')==events[index-1].get('reason')=='platform_unknown'):
                confirmed=True
        records[kind]={'name':owner.get('name'),'attempt_tag':owner.get('attempt_tag'),
                       'container_id':owner.get('container_id'),'events':events}
    if not confirmed:raise RuntimeError('No durable supervisor interruption signal recorded')
    payload=json.dumps({'identity':identity,'owners':records},sort_keys=True,separators=(',',':'),
                       allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def stop_proof_loader(marker):
    """Require matching recorded successful Docker signal and interruption cause."""
    digest=verified_stop_digest(marker)
    def load(kind,owner,terminal):
        code=terminal.get('ExitCode');signal='TERM' if code==143 else 'KILL' if code==137 else None
        if signal is None:raise RuntimeError('Unexpected nonzero exit code')
        events=owner.get('signal_events',[])
        for index in range(len(events)-1,0,-1):
            sent,previous=events[index],events[index-1]
            if (sent.get('phase')=='signal_'+signal+'_sent' and previous.get('phase')=='signal_'+signal+'_pending'
                    and sent.get('container_id')==previous.get('container_id')==owner.get('container_id')
                    and sent.get('reason')==previous.get('reason')=='platform_unknown'):
                return {'evidence_verified':True,'initiated_by_supervisor':True,'identity':marker['identity'],
                        'container_id':owner['container_id'],'signal':signal,'reason':'platform_unknown',
                        'evidence_sha256':digest}
        raise RuntimeError('No durable successful supervisor signal evidence')
    return load


def label_is_absent(tag):
    """Check no Docker object bears this exact per-attempt identity label."""
    if not isinstance(tag,str) or re.fullmatch('[0-9a-f]{32}',tag) is None:
        raise ValueError('Invalid attempt label')
    try:
        result=subprocess.run(['docker','ps','-a','--no-trunc','--filter',
            'label=moe-am-c4-aux-attempt='+tag,'--format','{{.ID}}'],
            capture_output=True,text=True,timeout=original.DOCKER_INSPECT_TIMEOUT_S)
    except (OSError,subprocess.TimeoutExpired) as exc:
        raise RuntimeError('Docker label query is unavailable') from exc
    if result.returncode!=0:raise RuntimeError('Docker label query failed')
    return not result.stdout.strip()


def _known_gpu(owner):
    value=owner.get('known_gpu_pids')
    if not isinstance(value,dict):raise RuntimeError('Persisted GPU PID/start history unavailable')
    result={}
    for pid,starts in value.items():
        if (not isinstance(pid,str) or not pid.isascii() or not pid.isdigit() or int(pid)<=0
                or not isinstance(starts,list) or len(set(starts))!=len(starts)
                or any(type(start) is not int or start<0 for start in starts)):
            raise RuntimeError('Persisted GPU PID/start history malformed')
        result[int(pid)]=set(starts)
    return result


def _drained_client(owner,key,*,create=False):
    client=owner.get(key)
    if (not isinstance(client,dict) or type(client.get('pid')) is not int or client['pid']<=0
            or type(client.get('returncode')) is not int or not isinstance(client.get('identity'),dict)
            or type(client['identity'].get('start_time')) is not int
            or not isinstance(client['identity'].get('cgroup'),str)):
        raise RuntimeError('Recorded Docker client identity/drain is incomplete')
    if create and client['returncode']!=0:raise RuntimeError('Create result is unknown or failed')
    current=original.process_identity(client['pid'])
    if current is not None and current.get('start_time')==client['identity']['start_time']:
        raise RuntimeError('Owned Docker client still exists')
    return True


class RecoveryProbe:
    """Recheck exact identities, clients and GPU context without mutations."""
    def __init__(self,*,marker,guard,stop_proof_loader=None,label_absent=label_is_absent):
        if not isinstance(marker,dict) or not callable(guard) or not callable(label_absent):
            raise ValueError('Marker and original live checks are required')
        if stop_proof_loader is not None and not callable(stop_proof_loader):
            raise ValueError('Stop evidence loader must be callable')
        self.marker,self.guard,self.stop_proof_loader,self.label_absent=marker,guard,stop_proof_loader,label_absent

    def __call__(self,expected):
        owners=self.marker.get('owners')
        if not isinstance(owners,dict) or set(owners)!={'cpu','gpu'}:
            raise RuntimeError('Dual intent owners missing')
        proof={}
        for kind in ('cpu','gpu'):
            self.guard();owner=owners[kind];want=expected[kind]
            if any(owner.get(k)!=want.get(k) for k in ('name','attempt_tag','container_id')):
                raise RuntimeError('Recovery owner identity differs from durable marker')
            cid=owner.get('container_id');bound=original.BoundContainer(owner['name'],owner['attempt_tag'],cid)
            if cid is None:
                if any(k in owner for k in ('phase','create_client','start_client')):
                    raise RuntimeError('Create may have been submitted; recovery is unknown')
                if bound.inspect(owner['name']) is not None or self.label_absent(owner['attempt_tag']) is not True:
                    raise RuntimeError('Exact uncreated owner absence not proven')
                release={k:True for k in ('released','terminal_verified','identity_verified',
                                           'create_client_drained','start_client_drained','gpu_release_verified')}
                proof[kind]={**want,'state':'never_created','exact_name_tag_absent':True,
                    'create_not_submitted':True,'start_not_submitted':True,'release':release}
                continue
            if owner.get('phase')!='released':raise RuntimeError('Owner final release was not durably recorded')
            _drained_client(owner,'create_client',create=True);_drained_client(owner,'start_client')
            current=bound.inspect(owner['name'])
            if current is None:raise RuntimeError('Bound terminal Docker object disappeared')
            terminal,_,host=current
            if kind=='cpu':verify_cpu_devices(host)
            else:original.validate_device_requests(host)
            if (not isinstance(terminal,dict) or terminal.get('Running') is not False
                    or type(terminal.get('Pid')) is not int or terminal['Pid']!=0
                    or type(terminal.get('ExitCode')) is not int or terminal.get('OOMKilled') is not False):
                raise RuntimeError('Docker terminal state is unknown or OOM')
            if kind=='gpu':
                gpu_release=original.wait_owned_gpu_release(cid,_known_gpu(owner))
                if gpu_release.get('verified') is not True:raise RuntimeError('GPU context not released')
            release={k:True for k in ('released','terminal_verified','identity_verified',
                                       'create_client_drained','start_client_drained','gpu_release_verified')}
            proof[kind]={**want,'terminal':terminal,'release':release}
            # This is consumed only by the separately audited recovery policy.
            # An absent/unverified stop proof makes nonzero exits fail closed.
            if terminal['ExitCode']!=0 and self.stop_proof_loader is not None:
                proof[kind]['supervised_stop']=self.stop_proof_loader(kind,owner,terminal)
        self.guard();return proof
