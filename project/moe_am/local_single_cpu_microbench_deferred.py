"""Wait for the exact GPU campaign to finish before starting CPU microbench.

Waiting reads only small status files and systemd state; it does not scan the
results budget.  Run only as an operator-controlled, guarded follow-up.
"""
from __future__ import annotations
import json
from pathlib import Path
import subprocess
import time

from .common import read_json

UNIT='moe-local-single-cpp-two-thread-20261031-v1.service'
GPU_ROOT=Path('/opt/moe/data/results/local_single_cpp_two_thread_v1')
CPU_CONFIG=Path('/opt/moe/data/execution/local_single_cpu_microbench_v1/config.json')
STAGES=('cpp_two_thread_smoke','cpp_two_thread_benchmark')


def decision(state, status):
    """Unknown, failure or stopped-incomplete fails closed; live waits."""
    active=state.get('ActiveState'); sub=state.get('SubState'); result=state.get('Result')
    if active in ('active','activating','reloading','deactivating'):
        return 'wait'
    if active!='inactive' or sub!='dead' or result!='success':
        return 'failed'
    if status.get('phase')!='complete': return 'failed'
    return 'ready'


def observe():
    proc=subprocess.run(['systemctl','show',UNIT,'-p','ActiveState','-p','SubState','-p','Result'],
                        check=True,text=True,capture_output=True,timeout=10)
    state=dict(line.split('=',1) for line in proc.stdout.splitlines() if '=' in line)
    path=GPU_ROOT/'status.json'
    return state,(read_json(path) if path.is_file() else {})


def main():
    while True:
        state,status=observe(); action=decision(state,status)
        if action=='failed':
            raise RuntimeError('Two-thread GPU campaign failed or is incomplete; CPU run not started: '+json.dumps(state))
        if action=='ready': break
        time.sleep(10)
    # Verification is deliberately after controller exit: output inventory SHA
    # checks may read sizable files. No budget traversal occurred while waiting.
    from .local_single_pipeline import check_stage, run
    config=read_json(GPU_ROOT/'run_config.json'); identity=config['identity']
    if any(not check_stage(GPU_ROOT,stage,identity) for stage in STAGES):
        raise RuntimeError('Required GPU stage receipt missing or changed')
    run(read_json(CPU_CONFIG))


if __name__=='__main__':main()
