"""Queue the real CPU-only old80 equivalence under the business guard."""
from __future__ import annotations

import json
from pathlib import Path

from .common import atomic_json, now, read_json, sha_file
from .guard import Monitor, retry_container
from .paper_wildchat_supervisor import EXECUTION, ROOT, budget


def run():
    out = EXECUTION/'old80_control_v3'; out.mkdir(parents=True, exist_ok=True)
    source_paths = [Path('/opt/moe/project/moe_am') / name for name in (
        'paper1600_old80.py', 'paper1600_sealed_bank.py', 'paper1600_local.py', 'coarse1000_layer1_eval.py',
        'fine_sim_lru_state.py', 'fine_replacement_policy.py', 'wildchat_ready_cpu.py')]
    source_paths += [Path('/opt/moe/project/coarse1000_lru64_v1')/name for name in ('runner.py','policy.py')]
    hashes = {str(path): sha_file(path) for path in source_paths}
    source_file = out/'sources.json'
    if source_file.exists():
        if read_json(source_file) != hashes: raise ValueError('Queued equivalence sources changed')
    else:
        budget(1 << 20);atomic_json(source_file, hashes)
    def status(phase, **extra):
        atomic_json(out/'status.json', dict(phase=phase, at=now(), **extra))
        print(json.dumps(dict(phase=phase, **extra), ensure_ascii=False), flush=True)
    try:
        status('waiting_cpu_admission')
        with Monitor(EXECUTION) as monitor:
            attempt = retry_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1',
                'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1', 'python', '-m',
                'moe_am.paper1600_old80', '--lease', str(monitor.path),
                '--source-snapshot', str(source_file)], gpu=False, label='paper1600-old80')
        result = ROOT/'old80_equivalence.json'
        value = read_json(result)
        if (value.get('passed') is not True or value.get('requests') != 80 or
                value.get('cuda_initialized') is not False):
            raise RuntimeError('Actual old80 equivalence receipt is incomplete')
        status('complete', attempt=str(attempt), result_sha256=sha_file(result), events=value['events'])
    except BaseException as error:
        status('failed', error=type(error).__name__, detail=str(error)[:1000]);raise


if __name__ == '__main__': run()
