"""Fail-closed recovery of an experiment-owned two-container intent barrier.

This source is not enabled by the controller. It must be called with the exact
original global GPU lock held; current Docker/NVML observations must be supplied
by a separately audited callback. No Docker actions are performed here.
"""
from __future__ import annotations
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import uuid

from .gamma_async_guard import INFLIGHT_MARKER

RENAME_EXCHANGE=2
RECOVERY_PRODUCTION_READY=False


def _sync(directory):
    fd=os.open(directory,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:os.fsync(fd)
    finally:os.close(fd)


def _exchange(directory_fd,first,second):
    """Atomic exchange retains a blocking marker even across a parent crash."""
    libc=ctypes.CDLL(None,use_errno=True)
    call=getattr(libc,'renameat2',None)
    if call is None:raise RuntimeError('Atomic marker exchange unavailable')
    call.argtypes=(ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint)
    call.restype=ctypes.c_int
    if call(directory_fd,os.fsencode(first),directory_fd,os.fsencode(second),RENAME_EXCHANGE)!=0:
        errno=ctypes.get_errno();raise OSError(errno,os.strerror(errno))


def _snapshot(path):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd,'rb') as source:
        info=os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size>1<<20 or info.st_size<=0:
            raise RuntimeError('Intent barrier malformed')
        raw=source.read((1<<20)+1)
    return info,raw,hashlib.sha256(raw).hexdigest()


def _validate_owners(marker,identity,expected):
    owners=marker.get('owners')
    if (marker.get('schema')!='coarse1000-dual-intent-v1' or marker.get('identity')!=identity
            or not isinstance(owners,dict) or set(owners)!={'cpu','gpu'} or not isinstance(expected,dict)
            or set(expected)!={'cpu','gpu'}):raise RuntimeError('Original attempt identity differs')
    names=set();tags=set();ids=set()
    for kind in ('cpu','gpu'):
        item=owners[kind];want=expected[kind]
        if not isinstance(item,dict) or not isinstance(want,dict):raise RuntimeError('Owner proof malformed')
        name,tag,cid=item.get('name'),item.get('attempt_tag'),item.get('container_id')
        never_created = (cid is None and 'phase' not in item and 'create_client' not in item
                         and 'start_client' not in item)
        if (not isinstance(name,str) or re.fullmatch(r'moe-am-[A-Za-z0-9_-]{1,100}',name) is None
                or not isinstance(tag,str) or re.fullmatch(r'[0-9a-f]{32}',tag) is None
                or (not never_created and (not isinstance(cid,str) or re.fullmatch(r'[0-9a-f]{64}',cid) is None))
                or any(want.get(key)!=item.get(key) for key in ('name','attempt_tag','container_id'))):
            raise RuntimeError('Exact owner identity unavailable or changed')
        names.add(name);tags.add(tag)
        if cid is not None:ids.add(cid)
    expected_ids=sum(owners[k].get('container_id') is not None for k in ('cpu','gpu'))
    if len(names)!=2 or len(tags)!=2 or len(ids)!=expected_ids:raise RuntimeError('Owner identities not distinct')
    return owners


def _validate_live(proof,expected,*,mode,identity,stop_evidence_sha256):
    if not isinstance(proof,dict) or set(proof)!={'cpu','gpu'}:raise RuntimeError('Both live owner proofs required')
    for kind in ('cpu','gpu'):
        item=proof[kind];want=expected[kind]
        if (not isinstance(item,dict) or any(item.get(k)!=want.get(k) for k in ('name','attempt_tag','container_id'))):
            raise RuntimeError('Live owner identity differs')
        terminal=item.get('terminal');release=item.get('release')
        if want.get('container_id') is None:
            if (item.get('state')!='never_created' or item.get('exact_name_tag_absent') is not True
                    or item.get('create_not_submitted') is not True or item.get('start_not_submitted') is not True
                    or not isinstance(release,dict) or any(release.get(k) is not True for k in
                      ('released','terminal_verified','identity_verified','create_client_drained','start_client_drained'))
                    or (kind=='gpu' and release.get('gpu_release_verified') is not True)):
                raise RuntimeError('Uncreated owner or drained clients not independently verified')
            continue
        if (not isinstance(terminal,dict) or type(terminal.get('ExitCode')) is not int
                or terminal.get('Running') is not False
                or type(terminal.get('Pid')) is not int or terminal['Pid']!=0
                or terminal.get('OOMKilled') is not False or not isinstance(release,dict)
                or any(release.get(k) is not True for k in ('released','terminal_verified','identity_verified',
                       'create_client_drained','start_client_drained'))
                or (kind=='gpu' and release.get('gpu_release_verified') is not True)):
            raise RuntimeError('Live terminal or GPU release not verified')
        code=terminal['ExitCode']
        if code!=0:
            stopped=item.get('supervised_stop')
            if (mode!='supervised_interruption' or code not in (137,143)
                    or not isinstance(stopped,dict) or stopped.get('evidence_verified') is not True
                    or stopped.get('initiated_by_supervisor') is not True
                    or stopped.get('identity')!=identity or stopped.get('container_id')!=want['container_id']
                    or stopped.get('signal')!=('KILL' if code==137 else 'TERM')
                    or stopped.get('reason') not in ('business_gpu','platform_unknown','budget_exceeded','host_memory_low','user_cancelled')
                    or stopped.get('evidence_sha256')!=stop_evidence_sha256):
                raise RuntimeError('Nonzero exit is not a verified supervised interruption')
    return proof


def recover(**kwargs):
    if RECOVERY_PRODUCTION_READY is not True:
        raise RuntimeError('Dual intent recovery is not enabled for production')
    return _recover(**kwargs)


def _recover(*, execution, recovery_dir, identity, expected_owners, expected_marker_sha256,
             lock, allowed, budget, verify_current, mode='sealed_success',stop_evidence_sha256=None,
             verify_sealed=None, verify_interruption=None):
    """Archive an exact marker then remove only the owned replacement barrier.

    `lock` must be the existing global GPU experiment lock context. `allowed`,
    `budget`, and `verify_current` are independent live checks; absence or an
    ambiguous owner must leave the blocking marker in place. Recovery does not
    mark a science phase successful. Unexpected existing artifacts require a
    manual audit, never an automatic retry.
    """
    execution=Path(execution);recovery_dir=Path(recovery_dir)
    if (execution.is_symlink() or not execution.is_dir() or recovery_dir.is_symlink()
            or not recovery_dir.is_dir() or not recovery_dir.resolve().is_relative_to(execution.resolve())):
        raise ValueError('Recovery directory must be inside the execution namespace')
    if (not isinstance(identity,str) or re.fullmatch(r'[0-9a-f]{64}',identity) is None
            or not isinstance(expected_marker_sha256,str)
            or re.fullmatch(r'[0-9a-f]{64}',expected_marker_sha256) is None
            or not all(callable(x) for x in (allowed,budget,verify_current))):
        raise ValueError('Recovery input or required live checks invalid')
    if mode not in ('sealed_success','supervised_interruption'):
        raise ValueError('Unknown recovery mode')
    if (mode=='supervised_interruption' and (not isinstance(stop_evidence_sha256,str)
            or re.fullmatch(r'[0-9a-f]{64}',stop_evidence_sha256) is None)):
        raise ValueError('Supervised interruption requires an immutable stop evidence SHA')
    if mode=='sealed_success' and stop_evidence_sha256 is not None:
        raise ValueError('Successful recovery must not include interruption evidence')
    if mode=='sealed_success' and not callable(verify_sealed):
        raise ValueError('Successful recovery requires an independent scientific seal verifier')
    if mode=='supervised_interruption' and not callable(verify_interruption):
        raise ValueError('Interrupted recovery requires an independent stop evidence verifier')
    path=execution/INFLIGHT_MARKER
    with lock:
        def check():
            if allowed() is not True:raise RuntimeError('Platform state unknown or busy')
            budget()
        check()
        initial,raw,digest=_snapshot(path)
        if digest!=expected_marker_sha256:raise RuntimeError('Original intent SHA differs')
        original=json.loads(raw);_validate_owners(original,identity,expected_owners)
        def verify_basis():
            if mode=='sealed_success':
                if verify_sealed(identity,digest) is not True:
                    raise RuntimeError('Successful science seal could not be independently verified')
            elif verify_interruption(identity,stop_evidence_sha256) is not True:
                raise RuntimeError('Supervised interruption evidence could not be independently verified')
        verify_basis();check()
        validate=lambda proof:_validate_live(proof,expected_owners,mode=mode,identity=identity,
                                              stop_evidence_sha256=stop_evidence_sha256)
        first=validate(verify_current(expected_owners));check()
        latest,raw2,digest2=_snapshot(path)
        if (latest.st_dev,latest.st_ino,digest2)!=(initial.st_dev,initial.st_ino,digest):
            raise RuntimeError('Intent changed while checking owner state')
        validate(verify_current(expected_owners));check()
        pending='.'+INFLIGHT_MARKER+'.recovery-'+uuid.uuid4().hex
        pending_path=execution/pending
        replacement={'schema':'coarse1000-dual-recovery-barrier-v1','identity':identity,
                     'original_marker_sha256':digest,'policy':'do not start GPU while recovery remains'}
        payload=(json.dumps(replacement,sort_keys=True,separators=(',',':'))+'\n').encode()
        fd=os.open(pending_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        exchanged=False
        try:
            with os.fdopen(fd,'wb') as output:output.write(payload);output.flush();os.fsync(output.fileno())
            _sync(execution);check()
            fd=os.open(execution,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
            try:_exchange(fd,INFLIGHT_MARKER,pending)
            finally:os.close(fd)
            exchanged=True;_sync(execution)
            old,raw3,digest3=_snapshot(pending_path)
            if (old.st_dev,old.st_ino,digest3)!=(initial.st_dev,initial.st_ino,digest):
                raise RuntimeError('Intent changed at exchange; replacement barrier retained')
            last=validate(verify_current(expected_owners));check()
            archived=recovery_dir/('dual_intent_'+digest+'.json')
            evidence=recovery_dir/('dual_release_'+digest+'.json')
            os.link(pending_path,archived,follow_symlinks=False);_sync(recovery_dir)
            proof={'schema':'coarse1000-dual-recovery-proof-v1','identity':identity,'marker_sha256':digest,
                   'original_marker':str(archived),'owners':expected_owners,'mode':mode,
                   'stop_evidence_sha256':stop_evidence_sha256,'first_live':first,'final_live':last}
            proof_raw=(json.dumps(proof,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
            out=os.open(evidence,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
            with os.fdopen(out,'wb') as stream:stream.write(proof_raw);stream.flush();os.fsync(stream.fileno())
            _sync(recovery_dir);verify_basis();check()
            _,present,_=_snapshot(path)
            if present!=payload:raise RuntimeError('Recovery barrier changed; stop without clearing')
            # Cooperative contenders must hold the same global lock. Privileged
            # external tampering cannot be excluded by a pathname check alone.
            path.unlink();_sync(execution)
            pending_path.unlink();_sync(execution)
            return {'passed':True,'marker_sha256':digest,'archived':str(archived),'evidence':str(evidence)}
        finally:
            if not exchanged:
                pending_path.unlink(missing_ok=True)
