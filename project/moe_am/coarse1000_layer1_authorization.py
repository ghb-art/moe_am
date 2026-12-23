"""Evidence-gated ordinary stages; never authorizes dual GPU/CPU validation."""
from __future__ import annotations
import os
import re
import stat
from pathlib import Path
from .common import read_json,sha_file


def _file(path,expected):
    path=Path(path)
    if (path.is_symlink() or not path.is_file() or not isinstance(expected,str)
            or len(expected)!=64 or sha_file(path)!=expected):
        raise RuntimeError('Independent CPU contract evidence missing or changed: '+str(path))
    return path


def _device_number(device, *, sys_class=Path('/sys/class/block')):
    """Resolve the same host block-device number without mapping /dev nodes.

    Docker's normal read-only sysfs describes the host block devices even when
    the corresponding /dev node is intentionally not passed into a worker.
    If both are visible they must agree; missing/malformed evidence fails closed.
    """
    path=Path(device)
    if path.parent != Path('/dev') or re.fullmatch(r'nvme[0-9]+n[0-9]+',path.name) is None:
        raise RuntimeError('Unexpected I/O device name')
    try:
        text=(Path(sys_class)/path.name/'dev').read_text().strip()
        if re.fullmatch(r'[0-9]+:[0-9]+',text) is None:raise ValueError('bad sysfs device')
        major,minor=(int(v) for v in text.split(':'))
        try:node=os.stat(path)
        except FileNotFoundError:node=None
        if node is not None and (not stat.S_ISBLK(node.st_mode) or
                                 (os.major(node.st_rdev),os.minor(node.st_rdev))!=(major,minor)):
            raise ValueError('device node and sysfs disagree')
        return f'{major}:{minor}'
    except (OSError,ValueError) as exc:
        raise RuntimeError('I/O device identity unavailable or inconsistent: '+str(path)) from exc


def _kernel(values,devices,*,gpu=False,sys_class=Path('/sys/class/block')):
    if not isinstance(values,dict):raise RuntimeError('Kernel contract evidence missing')
    try:
        quota,period=values['cpu.max'].split()
        if int(quota)!=(4 if gpu else 2)*int(period) or int(values['memory.max'])!=(64 if gpu else 4)<<30:raise ValueError('limits')
        io=values['io.max'].splitlines()
        for device in devices:
            prefix=_device_number(device,sys_class=sys_class)
            line=next(x for x in io if x.split()[0]==prefix)
            fields=dict(word.split('=',1) for word in line.split()[1:] if '=' in word)
            if fields.get('rbps')!='134217728' or fields.get('wbps')!='33554432':raise ValueError('I/O')
    except (OSError,ValueError,KeyError,TypeError,StopIteration) as exc:
        raise RuntimeError('Kernel CPU, memory or I/O proof invalid') from exc


def verify_contract_certificate():
    """Verify exact source/image, actual CPU owner exit, limits and proof hashes."""
    from . import coarse_1000_layer1 as study,coarse1000_layer1_contracts as contracts,guard
    from .spec import BASE_IMAGE
    if BASE_IMAGE!=study.IMAGE:raise RuntimeError('Contract image digest differs')
    sources=contracts.snapshot();identity=contracts.make_job(sources,'')['identity']
    receipt_path=study.EX/'independent_contracts'/(identity+'.json')
    if receipt_path.is_symlink() or not receipt_path.is_file():
        raise RuntimeError('Verified fixed-image CPU contract receipt is missing for current sources')
    receipt=read_json(receipt_path)
    if (receipt.get('schema')!=contracts.SCHEMA or receipt.get('identity')!=identity
            or receipt.get('passed') is not True or receipt.get('integration_complete') is not False
            or receipt.get('scientific_stage_complete') is not False):
        raise RuntimeError('Independent CPU contract receipt invalid')
    job_path=_file(study.EX/'jobs'/('independent_contracts_'+identity+'.json'),receipt.get('job_sha256'))
    job=read_json(job_path);contracts.verify_job(job)
    if job.get('identity')!=identity or job.get('image')!=study.IMAGE:raise RuntimeError('Contract job differs')
    proof_path=_file(study.ROOT/'independent_contracts'/(identity+'.json'),receipt.get('proof_sha256'))
    proof=read_json(proof_path)
    if (proof.get('schema')!=contracts.SCHEMA or proof.get('identity')!=identity or proof.get('passed') is not True
            or proof.get('cpu_only') is not True or proof.get('cuda_initialized') is not False
            or proof.get('integration_complete') is not False or proof.get('scientific_stage_complete') is not False
            or type(proof.get('tests_run')) is not int or proof['tests_run']<=0
            or proof.get('failures')!=0 or proof.get('errors')!=0 or proof.get('skipped')!=0
            or proof.get('test_modules')!=job.get('test_modules')):
        raise RuntimeError('Independent CPU contract proof invalid')
    attempt=Path(receipt.get('attempt',''))
    if (attempt.is_symlink() or not attempt.is_dir()
            or not attempt.resolve().is_relative_to((study.EX/'guard/attempts').resolve())):
        raise RuntimeError('Independent contract owner path is unsafe')
    files={}
    for name,key in (('terminal.json','terminal_sha256'),('release.json','release_sha256'),
                     ('worker.log','log_sha256'),('launch.json','launch_sha256'),
                     ('complete.json','complete_sha256'),('applied_limits.json','applied_limits_sha256'),
                     ('kernel_limits.json','kernel_limits_sha256'),('kernel_approved.json','approval_sha256')):
        files[name]=_file(attempt/name,receipt.get(key))
    terminal=read_json(files['terminal.json']);release=read_json(files['release.json'])
    complete=read_json(files['complete.json']);launch=read_json(files['launch.json'])
    if (type(terminal.get('ExitCode')) is not int or terminal['ExitCode']!=0
            or type(terminal.get('Pid')) is not int or terminal['Pid']!=0
            or terminal.get('Running') is not False or terminal.get('OOMKilled') is not False
            or release.get('released') is not True or complete.get('passed') is not True
            or complete.get('business_revoked') is not False or complete.get('GPU') is not False
            or launch.get('gpu') is not False):
        raise RuntimeError('Independent CPU owner terminal/release is not verified')
    if (not isinstance(launch.get('name'),str) or not re.fullmatch('moe-am-[A-Za-z0-9_-]+',launch['name'])
            or not isinstance(launch.get('attempt_tag'),str) or not re.fullmatch('[0-9a-f]{32}',launch['attempt_tag'])
            or release.get('name')!=launch['name'] or complete.get('container')!=launch['name']
            or release.get('attempt_tag')!=launch['attempt_tag']
            or not isinstance(release.get('container_id'),str)
            or not re.fullmatch('[0-9a-f]{64}',release['container_id'])
            or not isinstance(release.get('creation'),dict) or release['creation'].get('released') is not True
            or not isinstance(release.get('start'),dict) or release['start'].get('released') is not True):
        raise RuntimeError('Independent CPU container ownership is not verified')
    argv=launch.get('argv')
    if (not isinstance(argv,list) or study.IMAGE not in argv or '--gpus' in argv
            or 'CUDA_VISIBLE_DEVICES=' not in argv or 'moe_am.coarse1000_layer1_contracts' not in argv
            or str(job_path) not in argv or '--token' not in argv or '--approval' not in argv):
        raise RuntimeError('Independent CPU launch identity differs')
    try:
        token=argv[argv.index('--token')+1];approval=argv[argv.index('--approval')+1]
    except (ValueError,IndexError) as exc:raise RuntimeError('Contract bootstrap identity absent') from exc
    if approval!=str(files['kernel_approved.json']) or read_json(files['kernel_approved.json']).get('token')!=token:
        raise RuntimeError('Contract bootstrap approval differs')
    guard.verify_limits(read_json(files['applied_limits.json']),False)
    _kernel(read_json(files['kernel_limits.json']),guard.DEVICES)
    return {'identity':identity,'receipt_sha256':sha_file(receipt_path),'image':study.IMAGE}


def _live_cgroup_values():
    """Read current process limits from its unified cgroup namespace."""
    try:
        raw=Path('/proc/self/cgroup').read_text().splitlines()
        entries=[line.split('::',1)[1] for line in raw if line.startswith('0::')]
        if len(entries)!=1:raise ValueError('missing unified cgroup')
        relative=Path(entries[0])
        if not relative.is_absolute() or '..' in relative.parts:raise ValueError('bad cgroup path')
        base=Path('/sys/fs/cgroup') / str(relative).lstrip('/')
        values={name:(base/name).read_text().strip() for name in ('cpu.max','memory.max','io.max')}
    except (OSError,ValueError,IndexError) as exc:
        raise RuntimeError('Live kernel limits unavailable') from exc
    return values


def verify_worker_runtime(stage,job):
    """Fail closed before torch import if the live original kernel limits are absent."""
    from . import coarse_1000_layer1 as study,guard
    gpu=stage in study.GPU_STAGES
    if stage=='validation_evaluate':raise RuntimeError('Dual validation requires its separately gated supervisor')
    if not gpu and os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU stage must hide CUDA')
    if os.nice(0)<15:raise RuntimeError('Worker CPU priority differs from bootstrap')
    values=_live_cgroup_values()
    _kernel(values,guard.DEVICES,gpu=gpu)
    return True
