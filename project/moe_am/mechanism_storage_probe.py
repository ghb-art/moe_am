"""CPU-only guarded test of a compact, exactly reversible event encoding."""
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
    receipts=list((ROOT/'accuracy/requests').glob('*/complete.json'))
    if len(receipts)!=1:raise ValueError('Expected exactly one completed preflight request')
    receipt=read_json(receipts[0]);source=receipts[0].parent/'events.jsonl.gz'
    if not receipt['passed'] or sha_file(source)!=receipt['events_sha256']:raise ValueError('Prior completed events changed')
    dest=ROOT/'storage_probe/events.parquet';old=dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT
    dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=ROOT,EXECUTION,512<<20
    try:
        with dali_accuracy.guard_namespace() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL);guard.run_budget(output=ROOT,execution=EXECUTION,additional=20<<20)
            atomic_json(ROOT/'status.json',{'phase':'waiting_storage_probe','updated_at':now()})
            argv=['python3','-m','moe_am.mechanism_storage_probe_worker','--input',str(source),
                  '--output',str(dest),'--lease',str(monitor.path)]
            attempt=run_cpu_container(monitor,argv,label='mechanism-storage-probe')
            release=read_json(attempt/'release.json');audit=read_json(dest.with_suffix('.audit.json'))
            if not release.get('released') or not audit.get('passed') or sha_file(dest)!=audit['output_sha256']:
                raise RuntimeError('Storage probe or release invalid')
            atomic_json(ROOT/'storage_probe/complete.json',{'passed':True,'audit_sha256':sha_file(dest.with_suffix('.audit.json')),
                'attempt':str(attempt),'release_sha256':sha_file(attempt/'release.json'),'completed_at':now()})
            atomic_json(ROOT/'status.json',{'phase':'storage_probe_complete','updated_at':now()})
    except BaseException as exc:
        atomic_json(ROOT/'status.json',{'phase':'storage_probe_stopped','updated_at':now(),'error':repr(exc)})
        raise
    finally:dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=old


if __name__=='__main__':main()
