"""Run the upstream offload engine in an isolated, guarded GPU container."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import signal
from statistics import fmean
import subprocess
import sys
import time
from unittest.mock import patch

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from . import official_infinity_lru80 as ctl

STAGE = Path('/dev/shm/moe_inf_a306c25_1127')
OUT = ctl.ROOT/'official_engine'
STORE_REL = 'store-source/moe-store-b39cffc69e92132b52831398af4f3dc76e2a5640'


@contextmanager
def mounts():
    from . import gamma_async_guard as gpu
    original = gpu.build_gpu_command
    def build(*args, **kwargs):
        command = original(*args, **kwargs)
        i = command.index('--gpus')
        command[i:i] = ['--mount', f'type=bind,src={STAGE},dst=/work,readonly',
                         '--shm-size=36g', '-e', 'HF_HOME=/dev/shm/hfhome', '-e', 'HF_HUB_OFFLINE=1']
        return command
    with patch.object(gpu, 'build_gpu_command', build):
        yield


def run(preload_mmap=False, small_store=False, standalone=False):
    from .paper1600_run_control import require_controller_limits
    from .cache_followup_queue import stage_attempt
    from paper80_v2.resident import _derive
    import fcntl
    require_controller_limits()
    with (ctl.BUILD/'controller.lock').open('a') as l:
        fcntl.flock(l, fcntl.LOCK_EX)
        ctl.budget(8 << 20)
        libs=list((STAGE/'moe_infinity').glob('_store*.so'))
        if len(libs)!=1:
            raise RuntimeError('Pinned _store native extension is not available')
        cfg=dict(commit=ctl.REV, store_extension=sha_file(libs[0]),
                 overlay_manifest=sha_file(STAGE/'model-overlay-sources.json'),
                 model_input=sha_file(ctl.paired67.ROOT/'config.json'),
                 worker=sha_file(ctl.PROJECT/'moe_am/official_infinity_worker.py'),
                 runner=sha_file(Path(__file__)), gpu_limit_sampled=24_000_000_000,
                 mode='upstream Python offload engine with native C++ global eviction policy',
                 initialization='read-only mapped partition' if preload_mmap else 'read full partition',
                 store_partition_bytes=(1 << 30) if small_store else None, standalone=standalone)
        if (OUT/'config.json').exists():
            old=read_json(OUT/'config.json')
            atomic_json(OUT/('config_'+digest(old)[:16]+'.json'),old)
        atomic_json(OUT/'config.json',cfg)
        job=dict(stage='timing', arm='upstream_standalone' if standalone else 'upstream_engine',
                 policy='lru', round=0, binding=digest(cfg))
        entry='moe_am.official_infinity_engine_trial'
        attempt=_derive(stage_attempt,(("'moe_am.cache_followup_live'",repr(entry)),),
                        ROOT=ctl.ROOT,EXECUTION=ctl.BUILD,publish=ctl.publish,budget=ctl.budget)
        with mounts():
            label='upstream_engine_mmap' if preload_mmap else 'upstream_engine'
            if small_store:
                label+='_v2small'
            if standalone:
                label+='_independent'
            attempt(label,OUT/'complete.json',None,gpu=True,job=job)


def worker(path):
    import pynvml
    job=read_json(path)
    cfg=read_json(OUT/'config.json')
    if digest(cfg)!=job['binding']:
        raise RuntimeError('Upstream configuration changed')
    env = dict(os.environ)
    env.update(PYTHONPATH=':'.join(['/opt/moe/project','/work','/work/stage',f'/work/{STORE_REL}',
                                    '/opt/moe/data/runtime_deps',env.get('PYTHONPATH','')]),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    env['LD_LIBRARY_PATH']=':'.join(['/usr/local/lib/python3.12/site-packages/torch/lib',
                                     '/usr/local/lib/python3.12/site-packages/nvidia/cu13/lib',
                                     env.get('LD_LIBRARY_PATH','')])
    pynvml.nvmlInit()
    nv=pynvml.nvmlDeviceGetHandleByIndex(0)
    sequence=[('smoke',0),('smoke',1),('warm',0)]+[('formal',i) for i in range(80)]
    peak=0
    try:
        if cfg.get('store_partition_bytes'):
            check_lease(job['lease_path'])
            started=time.monotonic()
            log=OUT/f"convert_{job['attempt_nonce'][:8]}.log"
            with log.open('wb') as output:
                subprocess.run([sys.executable,'-B','-m','moe_store.cli','convert',
                                '/work/model-overlay','/dev/shm/official-store','--partition-size',
                                str(cfg['store_partition_bytes'])],env=env,stdout=output,
                               stderr=subprocess.STDOUT,check=True)
            files=list(Path('/dev/shm/official-store').glob('store_data_*'))
            if not files or max(p.stat().st_size for p in files)>cfg['store_partition_bytes']:
                raise RuntimeError('Unexpected official v2 store partitioning')
            atomic_json(OUT/f"convert_{job['attempt_nonce'][:8]}.json",dict(files=len(files),
                store_bytes=sum(p.stat().st_size for p in files),
                max_file_bytes=max(p.stat().st_size for p in files), seconds=time.monotonic()-started))
        for phase, index in sequence:
            check_lease(job['lease_path'])
            output=OUT/phase/f'{index:03d}.json'
            attempt=job['attempt_nonce']
            if output.exists() and read_json(output).get('passed'):
                continue
            output.parent.mkdir(parents=True,exist_ok=True)
            fresh=output.parent/f'.{index:03d}.{attempt}.json'
            command=[sys.executable,'-B','-m','moe_am.official_infinity_worker','--model','/work/model-overlay',
                     '--offload','/dev/shm/official-store','--index',str(index),'--lease',str(job['lease_path']),
                     '--output',str(fresh)]
            if phase!='formal':
                command.append('--smoke')
            if cfg.get('standalone'):
                command.append('--standalone')
            log=OUT/f'{phase}_{index:03d}_{attempt[:8]}.log'
            with log.open('wb') as f:
                proc=subprocess.Popen(command,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                try:
                    while proc.poll() is None:
                        peak=max(peak,int(pynvml.nvmlDeviceGetMemoryInfo(nv).used))
                        if peak>24_000_000_000:
                            raise RuntimeError(f'Device-memory sampled limit exceeded: {peak}')
                        check_lease(job['lease_path'])
                        time.sleep(.1)
                    if proc.returncode!=0:
                        if fresh.exists():
                            fresh.replace(output.with_suffix(f'.{attempt[:8]}.invalid.json'))
                        raise RuntimeError(f'Upstream worker returned {proc.returncode}, see {log}')
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid,signal.SIGTERM)
                        try:
                            proc.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid,signal.SIGKILL)
                            proc.wait()
            if read_json(fresh).get('passed') is not True:
                raise RuntimeError(f'Upstream receipt invalid for {phase} {index}')
            fresh.replace(output)
            atomic_json(OUT/'progress.json',dict(phase=phase,index=index,peak_device_bytes=peak,at=now()))
        rows=[read_json(OUT/'formal'/f'{i:03d}.json') for i in range(80)]
        atomic_json(OUT/'complete.json',dict(**{k:job[k] for k in ('stage','arm','round','policy','binding')},
            passed=True, requests=len(rows), decode_steps=sum(r['decode_steps'] for r in rows),
            mean_request_ms=fmean(r['request_ms'] for r in rows),
            decode_ms_per_token=fmean(r['decode_ms']/r['decode_steps'] for r in rows if r['decode_steps']),
            generated_matches=sum(r['generated_matches_reference'] for r in rows),
            stops_matching=sum(r['stop_matches_reference'] for r in rows),
            peak_device_bytes=peak, route_equality_required=not cfg.get('standalone',False),
            route_smoke_mismatches=[read_json(OUT/'smoke'/f'{i:03d}.json')['native_audit']['mismatches']
                                    for i in (0,1)]))
        atomic_json(job['completion_hint'],dict(nonce=job['attempt_nonce'],identity=job['identity'],
                    stage=job['hint_stage'],resources_closed=True,completed=80,at=now()))
    finally:
        pynvml.nvmlShutdown()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cmd',choices=('worker','run'))
    p.add_argument('--job',type=Path)
    p.add_argument('--preload-mmap', action='store_true')
    p.add_argument('--small-store', action='store_true')
    p.add_argument('--standalone', action='store_true')
    a=p.parse_args()
    if a.cmd=='worker' and read_json(a.job)['arm']=='upstream_standalone' or a.standalone:
        OUT=ctl.ROOT/'official_engine_standalone'
    worker(a.job) if a.cmd=='worker' else run(a.preload_mmap,a.small_store,a.standalone)
