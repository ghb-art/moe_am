"""Only the explicitly authorized nineteen old experimental weight shards."""
import argparse
import errno
import json
import os
from pathlib import Path
import stat
import subprocess

from .common import atomic_json,now,sha_file
from .qwen36_spec import EXECUTION

TARGETS=((Path('/opt/moe/project/models/OLMoE-1B-7B-0924'),3),
 (Path('/opt/moe/project/models/Qwen3-30B-A3B-dali-20261019'),16))


def audit():
    rows=[];roots=[]
    for root,count in TARGETS:
        root=root.resolve();roots.append(root);index=root/'model.safetensors.index.json'
        names=sorted(set(json.loads(index.read_text())['weight_map'].values()))
        if len(names)!=count:raise ValueError('Old model index shard count differs')
        for name in names:
            if Path(name).name!=name or not name.endswith('.safetensors'):raise ValueError('Unsafe indexed filename')
            p=root/name;s=p.lstat()
            if not stat.S_ISREG(s.st_mode) or s.st_nlink!=1:raise ValueError('Shared or nonregular weight')
            rows.append({'path':str(p),'size':s.st_size,'allocated_bytes':s.st_blocks*512,
                'dev':s.st_dev,'inode':s.st_ino,'mtime_ns':s.st_mtime_ns,'index_sha256':sha_file(index)})
    names=subprocess.check_output(['docker','ps','-a','--format','{{.Names}}'],text=True).splitlines()
    mount_blockers=[]
    for name in names:
        v=json.loads(subprocess.check_output(['docker','inspect',name],text=True))[0]
        if not v['State'].get('Running') and 'site' not in name.lower():continue
        for m in v.get('Mounts',[]):
            source=Path(m['Source']).resolve()
            if any(root==source or root.is_relative_to(source) or source.is_relative_to(root) for root in roots):
                mount_blockers.append({'container':name,'mount_source':str(source)})
    paths={x['path'] for x in rows};usage=[];denied=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name)==os.getpid():continue
        try:
            for line in (proc/'maps').read_text().splitlines():
                if any(path in line for path in paths):usage.append({'pid':int(proc.name),'kind':'mapped'})
            for fd in (proc/'fd').iterdir():
                try:
                    value=os.readlink(fd)
                    if value in paths:usage.append({'pid':int(proc.name),'kind':'open_fd','path':value})
                except OSError as e:
                    if e.errno not in (errno.ENOENT,errno.ESRCH):raise
        except OSError as e:
            if e.errno not in (errno.ENOENT,errno.ESRCH):denied.append({'pid':int(proc.name),'errno':e.errno})
    return {'passed':not (mount_blockers or usage or denied),'files':rows,'shards':len(rows),
        'allocated_bytes':sum(x['allocated_bytes'] for x in rows),'mount_blockers':mount_blockers,
        'process_usage':usage,'unreadable_processes':denied,'at':now()}


def run(execute=False):
    EXECUTION.mkdir(parents=True,exist_ok=True)
    done=EXECUTION/'cleanup_complete.json'
    if done.exists():return json.loads(done.read_text())
    value=audit();atomic_json(EXECUTION/'cleanup_audit.json',value)
    if not execute:return value
    if not value['passed']:raise RuntimeError('Old experimental weights have shared or unknown references')
    before=__import__('shutil').disk_usage('/opt/moe/data').free
    for row in value['files']:
        p=Path(row['path']);s=p.lstat()
        if (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_nlink)!=(row['dev'],row['inode'],row['size'],row['mtime_ns'],1):
            raise RuntimeError('Weight identity changed before deletion')
        p.unlink()
    result={'passed':True,'deleted_files':value['files'],'deleted_shards':len(value['files']),
        'released_allocated_bytes':value['allocated_bytes'],'free_before':before,
        'free_after':__import__('shutil').disk_usage('/opt/moe/data').free,'at':now()}
    atomic_json(done,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');a=p.parse_args()
    result=run(a.execute)
    print(json.dumps({k:v for k,v in result.items() if k not in ('files','deleted_files')},ensure_ascii=False))
