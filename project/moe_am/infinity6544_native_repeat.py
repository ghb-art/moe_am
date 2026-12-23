"""Repeat the first 12 on-demand requests to check native engine reproducibility."""
import argparse
from pathlib import Path
import os
import sys
from time import monotonic
from unittest.mock import patch

from . import infinity6544 as trial
from .common import atomic_json, check_lease, digest, now, read_json, sha_file

ENTRY = 'moe_am.infinity6544_native_repeat'
COUNT = 12
OUT = trial.ROOT / 'native_lru_repeat'


def compare(cfg):
    differences = []
    for index in range(COUNT):
        name = f'{index:03d}.json'
        base = read_json(trial.ROOT/'formal/lru'/name)
        again = read_json(OUT/'requests'/name)
        if (base['id'] != again['id'] or again['id'] != cfg['full_ids'][index]
                or base['binding'] != again['binding'] or again['arm'] != 'lru'):
            raise ValueError('Repeated request identity differs')
        a, b = base['generated_ids'], again['generated_ids']
        if a != b:
            prefix = next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
            differences.append(dict(index=index, id=base['id'], identical_prefix_count=prefix,
                                    original_tokens=len(a), repeated_tokens=len(b)))
    return differences


def run():
    from .cache_followup_queue import stage_attempt
    from .paper1600_run_control import require_controller_limits
    from . import official_infinity_engine_trial as native
    from paper80_v2.resident import _derive
    import fcntl

    require_controller_limits()
    with (trial.EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trial.budget(4 << 20)
        OUT.mkdir(exist_ok=True)
        cfg = trial.ROOT/'config.json'
        run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=trial.ROOT, EXECUTION=trial.EXECUTION, publish=trial.publish, budget=trial.budget)
        job = dict(stage='timing', policy='lru', arm='infinity_6544_lru_repeat', round=0,
                   binding=digest(read_json(cfg)), source_sha256=sha_file(__file__))
        with patch.object(native,'STAGE',trial.STAGE), native.mounts():
            run_stage('infinity6544_native_repeat',OUT/'complete.json',None,gpu=True,job=job)


def worker(job_path):
    import pynvml

    job = read_json(job_path)
    cfg = trial.ROOT/'config.json'
    lease = job['lease_path']
    if digest(read_json(cfg)) != job['binding'] or job['source_sha256'] != sha_file(__file__):
        raise ValueError('Repeated trial input identity differs')
    check_lease(lease)
    env = dict(os.environ, PYTHONPATH=':'.join(['/opt/moe/project','/work','/work/stage',
                f'/work/{trial.STORE_REL}','/opt/moe/data/runtime_deps']))
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    env['LD_LIBRARY_PATH'] = ':'.join(['/usr/local/lib/python3.12/site-packages/torch/lib',
                                       '/usr/local/lib/python3.12/site-packages/nvidia/cu13/lib',
                                       env.get('LD_LIBRARY_PATH','')])
    attempt = OUT/'attempts'/job['attempt_nonce']
    entered = monotonic()
    pynvml.nvmlInit()
    device = pynvml.nvmlDeviceGetHandleByIndex(0)
    peak = 0

    def sample():
        nonlocal peak
        peak=max(peak,int(pynvml.nvmlDeviceGetMemoryInfo(device).used))
        if peak > trial.GPU_LIMIT:
            raise RuntimeError('Repeated run exceeded its GPU sampled limit')

    try:
        trial.child([sys.executable,'-B','-m','moe_store.cli','convert','/work/model-overlay',
                     '/dev/shm/official-store','--partition-size',str(1<<30)],
                    attempt/'convert.log',lease,env,sample)
        output = attempt/'raw'
        # Reuse the measured request worker with just the stream length changed.
        args = [sys.executable,'-B','-c',
               "from moe_am import infinity6544_stream as run; "
               "run.modes = lambda phase: (12, 65); run.main()",
               '--phase','formal','--arm','lru','--config',str(cfg),
               '--output',str(output),'--lease',lease]
        trial.child(args,attempt/'repeat.log',lease,env,sample)
        if read_json(output/'complete.json')['rows'] != COUNT:
            raise ValueError('Incomplete reproducibility stream')
        output.rename(OUT/'requests')
        differences = compare(read_json(cfg))
        files = {str(p.relative_to(OUT)):sha_file(p) for p in (OUT/'requests').glob('*.json')}
        atomic_json(OUT/'complete.json',dict(**{k:job[k] for k in ('stage','policy','arm','round','binding')},
            passed=True, requests=COUNT, generated_matches=COUNT-len(differences), differences=differences,
            files=files, peak_device_bytes=peak, elapsed_seconds=monotonic()-entered))
        atomic_json(job['completion_hint'],dict(nonce=job['attempt_nonce'],identity=job['identity'],
            stage=job['hint_stage'],resources_closed=True,completed=COUNT,at=now()))
    finally:
        pynvml.nvmlShutdown()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('run','worker'))
    p.add_argument('--job',type=Path)
    a=p.parse_args()
    run() if a.action=='run' else worker(a.job)
