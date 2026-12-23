"""Run completed-event diagnostics under existing CPU and platform guard."""
from pathlib import Path

from .common import atomic_json,now,read_json,sha_file

ROOT=Path('/opt/moe/data/results/deepseek_mechanism_comparison_v1')
EXECUTION=Path('/opt/moe/data/execution/deepseek_mechanism_comparison_v1')


def main():
    from . import dali_accuracy
    from .history_prediction import configure
    from .c4_guarded_docker_v1 import run_cpu_container
    from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
    from .local_single_pipeline import MODEL
    assert_host_io_cap()
    previous=read_json(ROOT/'report/complete.json')
    if not previous.get('passed'):raise ValueError('Report not completed')
    old=dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT
    dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=ROOT,EXECUTION,512<<20
    try:
        with dali_accuracy.guard_namespace() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL);guard.run_budget(output=ROOT,execution=EXECUTION,additional=4<<20)
            attempt=run_cpu_container(monitor,['python3','-m','moe_am.mechanism_posthoc_diagnostics',
                '--lease',str(monitor.path)],label='mechanism-posthoc')
            release=read_json(attempt/'release.json');dest=ROOT/'posthoc_20261102/event_diagnostics.json';data=read_json(dest)
            if not release.get('released') or not data.get('passed'):raise RuntimeError('Posthoc audit incomplete')
            atomic_json(ROOT/'posthoc_20261102/complete.json',{'passed':True,'output_sha256':sha_file(dest),
                'release_sha256':sha_file(attempt/'release.json'),'attempt':str(attempt),'completed_at':now()})
    finally:dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=old


if __name__=='__main__':main()
