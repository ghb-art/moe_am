"""Publish completed CPU-predictor variants in their own guarded namespace."""
import argparse
from contextlib import contextmanager

from .common import BusinessBusy,atomic_json,now,read_json,sha_file


@contextmanager
def scope(kind):
    from . import cpu_native_live as native
    if kind=='native':
        with native.namespace() as base:yield base
    elif kind=='stream':
        from .cpu_stream_live import namespace
        with namespace() as selected,selected.namespace() as base:yield base
    else:raise ValueError('Unknown completed comparison')


def worker(kind):
    from .cpu_fast_report import report
    with scope(kind) as base:
        value=report(root=base.ROOT,variant='cache')
        if not value.get('complete') or not value.get('passed'):raise ValueError('Full30 timing required')
        value['execution_variant']=kind
        atomic_json(base.ROOT/'report/cache.json',value)


def run(kind):
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    with scope(kind) as base,base.guarded() as guard,guard.GammaBudgetMonitor(output=base.ROOT,execution=base.EXECUTION) as monitor:
        configure(monitor,base.ROOT,MODEL)
        while True:
            try:
                attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','python3','-m',
                    'moe_am.cpu_comparison_finalize','worker','--kind',kind],label='cpu-'+kind+'-report')
                break
            except BusinessBusy:monitor.rearm()
        value=read_json(base.ROOT/'report/cache.json')
        atomic_json(base.ROOT/'report/publication.json',{'passed':True,'attempt':str(attempt),
            'report_sha256':sha_file(base.ROOT/'report/cache.json'),'at':now()})
        atomic_json(base.ROOT/'status.json',{'phase':'timing_complete','execution_variant':kind,
            'faster_than_lru_with_ci':value['faster_than_lru_with_ci'],'at':now()})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('run','worker'))
    parser.add_argument('--kind',choices=('native','stream'),required=True)
    args=parser.parse_args();globals()[args.command](args.kind)
