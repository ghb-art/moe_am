"""Remove only the eight duplicate coarse-bank files explicitly approved.

This is intentionally separate from the experiment controller; it verifies
both byte-identical copies and live users before making any change.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess

from .common import atomic_json, now, sha_file

EX=Path('/opt/moe/data/execution/deepseek_coarse2500_fifo500_v1')
ORIGINAL=Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1/bank_1024/bank.safetensors')
SUPERSEDED=Path('/opt/moe/data/execution/deepseek_wildchat_coarse_v1/superseded/scope800_finalization_before_csv_numeric_fix_20261108T232509/results/bank_1024/bank.safetensors')
PARTS=Path('/opt/moe/data/execution/github_backup_20261108/repository/bank_backup/parts')
EXPECTED='94f031c4fe6639b2d7adada09828a43d903974b18e1443733237af81263908a2'
SIZE=231_237_120


def no_running_mount_overlap(paths):
    names=subprocess.run(['docker','ps','-q'],text=True,capture_output=True,check=True).stdout.splitlines()
    if not names:return
    raw=subprocess.run(['docker','inspect',*names],text=True,capture_output=True,check=True).stdout
    for container in json.loads(raw):
        for mount in container.get('Mounts',[]):
            source=mount.get('Source')
            if not source:continue
            root=Path(source).resolve()
            for target in paths:
                # Mounted parent or the target itself could expose this file.
                if target == root or target.is_relative_to(root):
                    raise RuntimeError('A running container mounts an ancestor of an approved duplicate')


def no_open_files(paths):
    result=subprocess.run(['fuser',*map(str,paths)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    if result.returncode not in (0,1):
        raise RuntimeError('Unable to check open files')
    if result.returncode==0 or result.stdout.strip():
        raise RuntimeError('At least one approved duplicate is open by a process')


def main():
    EX.mkdir(parents=True,exist_ok=True)
    receipt=EX/'duplicate_cleanup.json'
    if receipt.exists():raise FileExistsError('Preserve the existing cleanup receipt')
    paths=[SUPERSEDED]+[PARTS/f'bank.safetensors.part-{n:03d}' for n in range(7)]
    if sorted(PARTS.glob('bank.safetensors.part-*'))!=paths[1:]:
        raise ValueError('The approved seven-piece set is not exact')
    if sha_file(ORIGINAL)!=EXPECTED or sha_file(SUPERSEDED)!=EXPECTED:
        raise ValueError('The retained original or duplicate hash differs')
    h=hashlib.sha256();total=0;files=[]
    for path in paths:
        info=path.lstat()
        if not stat.S_ISREG(info.st_mode) or path.is_symlink():
            raise ValueError('Approved duplicate is not a regular file')
        if path!=SUPERSEDED:
            with path.open('rb') as stream:
                for block in iter(lambda:stream.read(1<<20),b''):
                    h.update(block);total+=len(block)
        files.append({'path':str(path),'bytes':info.st_size,'sha256':sha_file(path),
                      'device':info.st_dev,'inode':info.st_ino})
    if total!=SIZE or h.hexdigest()!=EXPECTED or sum(x['bytes'] for x in files)!=2*SIZE:
        raise ValueError('Backup parts do not reconstruct the retained original exactly')
    no_running_mount_overlap(paths);no_open_files(paths)
    evidence={'state':'verified_before_deletion','approved_count':8,'total_bytes':2*SIZE,
              'retained_original':str(ORIGINAL),'retained_sha256':EXPECTED,'files':files,
              'deleted':[],'scope':'only eight explicitly user-approved experiment duplicates',
              'user_authorization':'explicit answer: allow deletion of these 8 duplicates', 'at':now()}
    atomic_json(receipt,evidence)
    for path, expected in zip(paths,files):
        no_open_files([path])
        info=path.lstat()
        if (not stat.S_ISREG(info.st_mode) or (info.st_dev,info.st_ino,info.st_size)!=
                (expected['device'],expected['inode'],expected['bytes'])):
            raise RuntimeError('File identity changed before deletion')
        os.unlink(path)
        evidence['deleted'].append(str(path));atomic_json(receipt,evidence)
    if sha_file(ORIGINAL)!=EXPECTED or any(p.exists() for p in paths):
        raise RuntimeError('Post-deletion retained/removed files did not verify')
    evidence.update(state='completed',completed_at=now(),original_still_verified=True)
    atomic_json(receipt,evidence)
    print(json.dumps({'deleted':len(paths),'bytes':2*SIZE,'retained_original_verified':True}))


if __name__=='__main__':main()
