"""Explicit host-only, resource-bounded launcher for independent recovery.

Import has no side effects. A launched worker gets read-only Docker/NVML
access, no model/GPU compute, CPU 2, memory 4 GiB, nice 15 and bounded I/O.
The established CPU-only platform monitor owns its expiring lease.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time
import uuid

from .common import atomic_json, now, sha_file
from . import trajectory_expert_cache_live_bench as bench

READ_BPS=128<<20
WRITE_BPS=32<<20
MEMORY=4<<30
DEVICES=('/dev/disk/by-label/MOE_SYSTEM','/dev/disk/by-label/MOE_DATA')


def command(unit):
    if not isinstance(unit,str) or re.fullmatch(r'moe-trajectory-recovery-[0-9a-f]{12}',unit) is None:
        raise ValueError('Invalid uniquely named recovery unit')
    result=['systemd-run','--wait','--unit='+unit,
        '--description=Read-only scientific verification and recovery receipt; CPU-only',
        '--property=WorkingDirectory=/opt/moe/project','--property=CPUQuota=200%',
        '--property=MemoryMax=4G','--property=MemorySwapMax=0','--property=Nice=15',
        '--property=IOAccounting=yes','--property=IOWeight=100',
        '--property=KillMode=mixed','--property=TimeoutStopSec=15',
        '--setenv=CUDA_VISIBLE_DEVICES=', '--setenv=OMP_NUM_THREADS=2',
        '--setenv=MKL_NUM_THREADS=2','--setenv=OPENBLAS_NUM_THREADS=2',
        '--setenv=PYTHONPATH=/opt/moe/project:/opt/moe/data/runtime_deps']
    for device in DEVICES:
        result+=['--property=IOReadBandwidthMax='+device+' '+str(READ_BPS),
                 '--property=IOWriteBandwidthMax='+device+' '+str(WRITE_BPS)]
    return result+['/usr/bin/python3','-u','-m','moe_am.trajectory_cache_live_recovery_control','worker']


def validate_limits(cpu_max,memory_max,io_max,nice,device_numbers):
    try:
        quota,period=map(int,cpu_max.split());memory=int(memory_max)
    except (ValueError,TypeError):
        raise ValueError('CPU or memory cgroup limit is missing') from None
    if not (quota>0 and period>0 and quota<=2*period and 0<memory<=MEMORY and nice>=15):
        raise ValueError('Recovery worker CPU/memory/nice limit is not enforced')
    lines={}
    for line in io_max.splitlines():
        fields=line.split()
        if not fields:continue
        try:lines[fields[0]]=dict(item.split('=',1) for item in fields[1:])
        except ValueError:raise ValueError('Malformed cgroup I/O limit') from None
    for number in device_numbers:
        item=lines.get(number,{})
        try:read,write=int(item['rbps']),int(item['wbps'])
        except (KeyError,ValueError):raise ValueError('Missing bounded I/O device') from None
        if not (0<read<=READ_BPS and 0<write<=WRITE_BPS):
            raise ValueError('Recovery worker I/O limit is not enforced')
    return dict(cpu_max=cpu_max,memory_max=memory_max,io_max=io_max,nice=nice,
                devices=list(device_numbers),cpu_only=True)


def actual_limits():
    lines=Path('/proc/self/cgroup').read_text().splitlines()
    matches=[x.split('::',1)[1] for x in lines if x.startswith('0::')]
    if len(matches)!=1:raise RuntimeError('Cannot establish unique cgroup-v2 identity')
    root=Path('/sys/fs/cgroup').resolve();path=(root/matches[0].lstrip('/')).resolve()
    if not path.is_relative_to(root):raise RuntimeError('Invalid cgroup path')
    numbers=[]
    for device in DEVICES:
        st=os.stat(device);numbers.append(f'{os.major(st.st_rdev)}:{os.minor(st.st_rdev)}')
    evidence=validate_limits((path/'cpu.max').read_text().strip(),
        (path/'memory.max').read_text().strip(),(path/'io.max').read_text().strip(),
        os.getpriority(os.PRIO_PROCESS,0),numbers)
    return dict(evidence,cgroup=str(path),pid=os.getpid(),at=now())


def worker():
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .trajectory_cache_live_recovery import recover
    limits=actual_limits();bench.budget(2<<20)
    directory=bench.EX/'recovery/control';directory.mkdir(parents=True,exist_ok=True)
    token=uuid.uuid4().hex
    with bench.guarded() as guard:
        monitor_class=cpu_monitor_type(guard.GammaBudgetMonitor)
        with monitor_class(output=bench.ROOT,execution=bench.EX,poll=1) as monitor:
            configure(monitor,bench.ROOT,bench.MODEL)
            monitor.wait(gpu=False)
            atomic_json(directory/(token+'.json'),dict(status='admitted',limits=limits,
                source_sha256=sha_file(__file__),lease=str(monitor.path),started_at=now()))
            result=recover(str(monitor.path))
            after=actual_limits()
            atomic_json(directory/(token+'.complete.json'),dict(passed=True,limits_before=limits,
                limits_after=after,result=result,source_sha256=sha_file(__file__),completed_at=now()))
            return result


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('launch','worker'));args=p.parse_args()
    if args.command=='worker':
        print(json.dumps(worker(),ensure_ascii=False,sort_keys=True));return
    unit='moe-trajectory-recovery-'+uuid.uuid4().hex[:12]
    result=subprocess.run(command(unit),text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
    print(json.dumps(dict(unit=unit,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr),ensure_ascii=False))
    if result.returncode:raise SystemExit(result.returncode)


if __name__=='__main__':main()
