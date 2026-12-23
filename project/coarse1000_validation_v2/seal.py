"""Seal only checked peer results after both experimental owners are released."""
from __future__ import annotations
import json
import os
from pathlib import Path
import re
import tempfile

from moe_am.common import read_json, sha_file
from .supervisor import check_peers


def _require(ok, reason):
    if not ok: raise RuntimeError(reason)


def publish(path, value, *, budget, guard):
    path=Path(path)
    _require(not path.is_symlink() and not path.exists(), 'Existing proof requires recovery')
    data=(json.dumps(value, sort_keys=True, separators=(',',':'), allow_nan=False)+'\n').encode()
    guard();budget(len(data)+4096);path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.validation-proof-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as out:
            out.write(data);out.flush();os.fsync(out.fileno())
        guard();os.link(name,path,follow_symlinks=False)
        fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:os.unlink(name)
    return sha_file(path)


def verify_owner(kind, owner, result):
    _require(kind in ('cpu','gpu') and isinstance(result,dict) and
             all(result.get(k) is True for k in ('released','terminal_verified','identity_verified',
                 'create_client_drained','start_client_drained')) and
             (kind != 'gpu' or result.get('gpu_release_verified') is True), 'Owner release incomplete')
    terminal=result.get('terminal')
    _require(isinstance(terminal,dict) and type(terminal.get('ExitCode')) is int and
             terminal['ExitCode']==0 and terminal.get('Running') is False and
             type(terminal.get('Pid')) is int and terminal['Pid']==0 and terminal.get('OOMKilled') is False,
             'Owner terminal state differs')
    cid=owner.bound.container_id
    _require(isinstance(cid,str) and re.fullmatch('[0-9a-f]{64}',cid) is not None and
             isinstance(owner.tag,str) and re.fullmatch('[0-9a-f]{32}',owner.tag) is not None and
             isinstance(owner.name,str) and re.fullmatch('moe-am-[A-Za-z0-9_-]{1,100}',owner.name) is not None,
             'Owner identity unavailable')
    return {'container_id':cid,'attempt_tag':owner.tag,'name':owner.name,
            'terminal':terminal,'release':result}


def make_sealer(*, root, phase, identity, mode, ids, owners, ipc, snapshot, budget, guard):
    root=Path(root).resolve(strict=True);phase=Path(phase)
    _require(not phase.is_symlink() and phase.resolve().is_relative_to(root) and
             isinstance(owners,dict) and set(owners)=={'cpu','gpu'} and
             all(callable(x) for x in (snapshot,budget,guard)), 'Invalid validation seal inputs')
    def seal(candidate, receipts, cleanup, events):
        guard();budget(65536)
        _require(candidate==identity and snapshot(identity) is True and
                 isinstance(receipts,(list,tuple)) and len(receipts)==2 and
                 isinstance(cleanup,dict) and set(cleanup)=={'cpu','gpu'}, 'Seal inputs differ')
        cpu,gpu=receipts
        check_peers(cpu,gpu,identity=identity,mode=mode,ids=ids)
        _require(ipc.verify_outputs(cpu,gpu,identity,ids) is True, 'Peer output readback failed')
        peer={kind:verify_owner(kind,owners[kind],cleanup[kind]) for kind in ('cpu','gpu')}
        _require(all(peer['cpu'][key]!=peer['gpu'][key] for key in ('container_id','attempt_tag','name')),
                 'Owner identities are not distinct')
        hashes={}
        for role,proof in (('cpu',cpu),('gpu',gpu)):
            path=phase/(role+'_complete.json')
            _require(not path.is_symlink() and path.is_file() and path.resolve().is_relative_to(root) and
                     read_json(path)==proof, 'Peer proof changed before seal')
            hashes[role]=sha_file(path)
        marker=phase/'owner_complete.json'
        record={'schema':'coarse1000-validation-owner-v2','passed':True,'identity':identity,
                'mode':mode,'ordered_ids':ids,'peer_sha256':hashes,'owners':peer,
                'events':list(events),'gpu_release_verified':True}
        publish(marker,record,budget=budget,guard=guard)
        guard();_require(read_json(marker)==record and snapshot(identity) is True, 'Final seal readback differs')
        return True
    return seal
