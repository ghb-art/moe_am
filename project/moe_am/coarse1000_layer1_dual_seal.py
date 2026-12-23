"""Durable finalizer for dual validation; no worker or Docker invocation.

This implementation is not yet wired into the production controller. Existing
partial files never get overwritten: an interrupted seal requires an audit.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import re
import tempfile
from .common import sha_file
from .coarse1000_layer1_dual_supervisor import verify_peer_metadata,verify_receipt_artifacts


def _publish(path,value,*,check):
    path=Path(path)
    if path.is_symlink() or path.exists():raise RuntimeError('Do not overwrite an existing seal artifact')
    path.parent.mkdir(parents=True,exist_ok=True)
    encoded=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    check(len(encoded)+4096)
    fd,name=tempfile.mkstemp(prefix='.dual-seal-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:stream.write(encoded);stream.flush();os.fsync(stream.fileno())
        os.link(name,path,follow_symlinks=False)
        directory=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:os.fsync(directory)
        finally:os.close(directory)
    finally:
        os.unlink(name)
    return sha_file(path)


def make_sealer(*, root,execution,attempt,owners,rows,manifest_sha256,check,snapshot,verify_final):
    """Return the supervisor callback; exact identity/output hashes are mandatory."""
    root=Path(root).resolve(strict=True);execution=Path(execution).resolve(strict=True)
    attempt=Path(attempt).resolve(strict=True)
    if (not attempt.is_relative_to(execution/'guard'/'attempts')
            or not isinstance(owners,dict) or set(owners)!={'cpu','gpu'}
            or not all(callable(x) for x in (check,snapshot,verify_final))):
        raise ValueError('Invalid owner namespace or required verification callback')
    def seal(identity,receipts,cleanup,events):
        check(65536)
        if snapshot(identity) is not True:raise RuntimeError('Frozen source identity differs at seal')
        if not isinstance(receipts,(tuple,list)) or len(receipts)!=2:raise RuntimeError('Peer receipt missing')
        cpu,gpu=receipts
        verify_peer_metadata(cpu,gpu,identity=identity,ids=[r['id'] for r in rows])
        verify_receipt_artifacts(cpu,gpu,root=root,rows=rows,identity=identity,
            manifest_sha256=manifest_sha256,nonce_sha256=gpu.get('nonce_sha256'),guard=lambda:check(0))
        if not isinstance(cleanup,dict) or set(cleanup)!={'cpu','gpu'}:
            raise RuntimeError('Both terminal/release proofs are mandatory')
        phase=root/'phases/validation_evaluate';marker=phase/'complete.json'
        receipt=execution/'receipts/validation_evaluate.json'
        if marker.exists() or receipt.exists() or marker.is_symlink() or receipt.is_symlink():
            raise RuntimeError('Existing partial/final seal requires recovery audit')
        peer={}
        for kind in ('cpu','gpu'):
            owner=owners[kind];release=cleanup[kind]
            if (not isinstance(release,dict) or any(release.get(k) is not True for k in
                    ('released','terminal_verified','identity_verified','create_client_drained','start_client_drained'))
                    or (kind=='gpu' and release.get('gpu_release_verified') is not True)):
                raise RuntimeError('Owner release is incomplete')
            terminal=release.get('terminal')
            if (not isinstance(terminal,dict) or type(terminal.get('ExitCode')) is not int
                    or terminal['ExitCode']!=0 or terminal.get('Running') is not False
                    or type(terminal.get('Pid')) is not int or terminal['Pid']!=0
                    or terminal.get('OOMKilled') is not False):
                raise RuntimeError('Owner terminal not normal')
            cid=owner.bound.container_id
            if (not isinstance(cid,str) or re.fullmatch('[0-9a-f]{64}',cid) is None
                    or not isinstance(owner.tag,str) or re.fullmatch('[0-9a-f]{32}',owner.tag) is None
                    or not isinstance(owner.name,str) or re.fullmatch('moe-am-[A-Za-z0-9_-]{1,100}',owner.name) is None):
                raise RuntimeError('Bound container identity missing')
            ownerdir=attempt/kind
            if ownerdir.exists() or ownerdir.is_symlink():raise RuntimeError('Partial owner proof exists')
            data=dict(name=owner.name,attempt_tag=owner.tag,container_id=cid,identity=identity,kind=kind)
            entry=dict(name=owner.name,attempt_tag=owner.tag,container_id=cid,attempt=str(ownerdir))
            for filename,value,key in (('owner.json',data,'owner_sha256'),('terminal.json',terminal,'terminal_sha256'),
                                       ('release.json',release,'release_sha256')):
                entry[key]=_publish(ownerdir/filename,value,check=check)
            peer[kind]=entry
        if any(peer['cpu'][k]==peer['gpu'][k] for k in ('container_id','attempt_tag','name')):
            raise RuntimeError('Dual owner IDs are not distinct')
        outputs=dict(cpu['outputs'])
        for relative in ('selection.json','coverage.json.gz','phases/validation_evaluate/cpu_complete.json',
                         'phases/validation_evaluate/gpu_complete.json','phases/validation_evaluate/setup.json'):
            path=root/relative
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
                raise RuntimeError('Required dual artifact missing or unsafe: '+relative)
            outputs[relative]=sha_file(path)
        for relative,value in (('phases/validation_evaluate/cpu_complete.json',cpu),
                               ('phases/validation_evaluate/gpu_complete.json',gpu)):
            if json.loads((root/relative).read_text())!=value:
                raise RuntimeError('Peer completion changed before seal')
        marker_sha=_publish(marker,dict(passed=True,stage='validation_evaluate',identity=identity,outputs=outputs),check=check)
        if snapshot(identity) is not True:raise RuntimeError('Frozen identity changed during seal')
        _publish(receipt,dict(schema='coarse1000-dual-stage-receipt-v1',passed=True,
            stage='validation_evaluate',identity=identity,marker_sha256=marker_sha,
            nonce_sha256=gpu['nonce_sha256'],owners=peer,events=events),check=check)
        if verify_final(identity) is not True:raise RuntimeError('Dual stage readback verification failed')
        return True
    return seal
