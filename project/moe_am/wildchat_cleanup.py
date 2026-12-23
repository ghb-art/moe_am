"""One-time, explicitly authorized removal of 2,312 retired raw traces."""
from pathlib import Path
import hashlib
import json
import os
import resource
import shutil
import stat
import subprocess
import time

from .common import atomic_json, now, read_json, sha_file
from .wildchat_spec import ROOT, EXECUTION, MODEL


def _command(args):
    return subprocess.run(args, capture_output=True, text=True, check=True, timeout=30).stdout


def _platform():
    ids = _command(['docker','ps','-aq','--filter','name=site']).split()
    rows = json.loads(_command(['docker','inspect',*ids])) if ids else []
    return {r['Id']:{'name':r['Name'],'image':r['Image'],'status':r['State']['Status'],
        'pid':r['State']['Pid'],'started_at':r['State']['StartedAt'],
        'mounts':sorted(r['Mounts'],key=lambda m:json.dumps(m,sort_keys=True))} for r in rows}


def _stat(path):
    s = path.lstat()
    if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1 or path.resolve() != path:
        raise RuntimeError('Cleanup target is not an unshared plain file: '+str(path))
    return {'device':s.st_dev,'inode':s.st_ino,'bytes':s.st_size,
            'allocated':s.st_blocks*512,'mtime_ns':s.st_mtime_ns}


def _protected():
    result = {}
    for name, count in (('DeepSeek-V2-Lite-604d5664',4),('Qwen3.6-35B-A3B-995ad96e',26)):
        model = MODEL.parent.resolve()/name
        index = read_json(model/'model.safetensors.index.json')
        files = sorted(set(index['weight_map'].values()))
        if len(files)!=count:raise RuntimeError('Protected model shard count differs')
        for rel in files:
            result[str(model/rel)] = _stat(model/rel)
        for rel in ('config.json','model.safetensors.index.json','tokenizer_config.json','tokenizer.json'):
            p=model/rel;result[str(p)]={**_stat(p),'sha256':sha_file(p)}
    for directory in ('deepseek_history_prediction_v2','qwen36_local_prediction_v1',
                      'deepseek_temporal_similarity_100_v1'):
        base=ROOT.parent/directory
        for p in base.rglob('*'):
            if p.is_file() and p.suffix in ('.safetensors','.json','.svg','.md','.csv','.npz'):
                result[str(p)]=_stat(p)
    return result


def scopes():
    root=ROOT.parent
    out=[root/'run_qwen3_20261029_v2'/d/'qwen3/collect/requests' for d in ('c4','gsm8k','mbpp')]
    out += [root/'run_20261028_v1'/d/'qwen35/collect/requests' for d in ('c4','gsm8k')]
    return out+[root/'deepseek_rolling_prefetch_3000_v1/history/traces',
                root/'deepseek_rolling_prefetch_3000_v1/evaluation/audit']


def _references(targets, parents):
    found=[]
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            for fd in (proc/'fd').iterdir():
                try:name=os.readlink(fd).removesuffix(' (deleted)')
                except (FileNotFoundError,ProcessLookupError):continue
                if name in targets:found.append({'pid':proc.name,'fd':name})
            for line in (proc/'maps').read_text().splitlines():
                fields=line.split(maxsplit=5)
                if len(fields)==6 and fields[5].removesuffix(' (deleted)') in targets:
                    found.append({'pid':proc.name,'map':fields[5]})
        except (FileNotFoundError,ProcessLookupError):continue
    ids=_command(['docker','ps','-q']).split()
    for row in json.loads(_command(['docker','inspect',*ids])) if ids else []:
        for mount in row['Mounts']:
            source=Path(mount['Source']).resolve()
            if any(source==p or source in p.parents or p in source.parents for p in parents):
                found.append({'container':row['Name'],'active_mount':str(source)})
    return found


def cleanup():
    out=EXECUTION/'cleanup';out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():
        result=read_json(out/'complete.json')
        if not result.get('passed'):raise RuntimeError('Existing cleanup failed')
        return result
    if (out/'deleted.json').exists():
        raise RuntimeError('Interrupted cleanup needs inspection; do not regenerate target inventory')
    os.nice(10)
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2])
    resource.setrlimit(resource.RLIMIT_AS,(4<<30,4<<30))
    subprocess.run(['ionice','-c','2','-n','7','-p',str(os.getpid())],check=True)
    files=sorted(p for scope in scopes() for p in scope.rglob('*.safetensors'))
    before={str(p):_stat(p) for p in files}
    if len(files)!=2312 or sum(s['allocated'] for s in before.values())!=15_606_476_800:
        raise RuntimeError('Approved2312-file/15.606GB inventory differs; no removal performed')
    platform=_platform();models=_protected()
    references=_references(set(before),scopes())
    if references:
        atomic_json(out/'blocking_references.json',references)
        raise RuntimeError('Approved retired trajectories are referenced by a running process or container')
    atomic_json(out/'plan.json',{'at':now(),'authorized_by':'User approved WildChat implementation plan',
        'targets':before,'platform':platform,'protected':models,'disk_free_before':shutil.disk_usage('/data').free,
        'retirement':'raw vector replay unavailable; reports/metadata retained',
        'global_result_limit_bytes':36<<30,'new_limit_bytes':18<<30})
    # Cap read hashing at128MiB/s and preserve an exact SHA inventory before deletion.
    hashed={};read_bytes=0;started=time.monotonic()
    for i,p in enumerate(files):
        h=hashlib.sha256()
        with p.open('rb') as stream:
            for block in iter(lambda:stream.read(1<<20),b''):
                h.update(block);read_bytes+=len(block)
                due=read_bytes/(128<<20)-(time.monotonic()-started)
                if due>0:time.sleep(min(due,.1))
        hashed[str(p)]={**before[str(p)],'sha256':h.hexdigest()}
        if (i+1)%100==0:print(json.dumps({'phase':'cleanup_hash','files':i+1,'total':len(files)}),flush=True)
    atomic_json(out/'file_inventory.json',hashed)
    references=_references(set(before),scopes())
    if references:raise RuntimeError('Targets became referenced before deletion')
    deleted=[]
    for p in files:
        if _stat(p)!=before[str(p)]:raise RuntimeError('Approved target changed before removal: '+str(p))
        p.unlink();deleted.append(str(p))
    atomic_json(out/'deleted.json',deleted)
    after_platform=_platform();after_models=_protected()
    if platform!=after_platform or models!=after_models:
        atomic_json(out/'verification_failure.json',{'platform_unchanged':platform==after_platform,
                    'protected_unchanged':models==after_models})
        raise RuntimeError('Post-cleanup protected snapshot changed')
    result={'passed':True,'at':now(),'removed_files':len(deleted),
        'released_allocated_bytes':sum(s['allocated'] for s in before.values()),
        'disk_free_after':shutil.disk_usage('/data').free,'site_unchanged':True,
        'protected_models_and_current_results_unchanged':True,'file_inventory_sha256':sha_file(out/'file_inventory.json')}
    atomic_json(out/'complete.json',result)
    return result


if __name__=='__main__':print(json.dumps(cleanup(),ensure_ascii=False))
