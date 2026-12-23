"""Guarded CPU-only contracts for the mechanism comparison under development."""
from __future__ import annotations

import json
from pathlib import Path

from .common import atomic_json, now, sha_file

ROOT=Path('/opt/moe/data/results/deepseek_mechanism_comparison_v1')
EXECUTION=Path('/opt/moe/data/execution/deepseek_mechanism_comparison_v1')


def main():
    from .dali_accuracy import guard_namespace
    from . import dali_accuracy
    from .history_prediction import configure
    from .c4_guarded_docker_v1 import run_cpu_container
    from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
    from .local_single_pipeline import MODEL
    from .common import read_json
    from . import gamma_async_guard

    assert_host_io_cap()
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    # Temporarily use our own budget namespace; never change platform guard code.
    old=dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT
    dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=ROOT,EXECUTION,512<<20
    try:
        with guard_namespace() as guard, guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL)
            guard.run_budget(output=ROOT,execution=EXECUTION,additional=4<<20)
            atomic_json(ROOT/'status.json',{'phase':'waiting_cpu_contracts','updated_at':now()})
            attempt=run_cpu_container(monitor,['python3','-m','unittest','-v','tests.test_mechanism_core'],label='mechanism-contracts')
            release=read_json(attempt/'release.json')
            if not release.get('released'):raise RuntimeError('CPU test container release unverified')
            receipt={'passed':True,'updated_at':now(),'attempt':str(attempt),
                'test_log_sha256':sha_file(attempt/'worker.log'),
                'release_sha256':sha_file(attempt/'release.json'),
                'sources':{str(p):sha_file(p) for p in [Path('/opt/moe/project/moe_am/mechanism_core.py'),
                            Path('/opt/moe/project/moe_am/mechanism_reference.py'),
                            Path('/opt/moe/project/moe_am/mechanism_metrics.py'),
                            Path('/opt/moe/project/tests/test_mechanism_core.py')]},
                'note':'Synthetic CPU contracts only; no real-data replay or performance result.'}
            atomic_json(ROOT/'cpu_contracts.json',receipt)
            atomic_json(ROOT/'status.json',{'phase':'cpu_contracts_passed','updated_at':now()})
            print(json.dumps(receipt,ensure_ascii=False),flush=True)
    except BaseException as exc:
        atomic_json(ROOT/'status.json',{'phase':'cpu_contracts_stopped','updated_at':now(),'error':repr(exc)})
        raise
    finally:dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=old


if __name__=='__main__':main()
