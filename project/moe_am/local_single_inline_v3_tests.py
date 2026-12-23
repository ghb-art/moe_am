"""Guarded pinned-image CPU contracts; never accesses GPU."""
from pathlib import Path
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .joint_guard import Monitor

PROJECT=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/local_single_inline_v3_smoke_v1')
EXECUTION=Path('/opt/moe/data/execution/local_single_inline_v3_smoke_v1/tests')
SOURCES=('moe_am/local_single_inline_v3.py','moe_am/local_single_inline_v3_smoke.py','moe_am/local_single_inline_v3_probe.py','moe_am/local_single_inline_v3_trial.py',
         'moe_am/local_single_inline_v3_tests.py','moe_am/local_single_inline_v3_config.py',
         'tests/test_local_single_inline_v3.py','moe_am/local_single_cpu_packet.py',
         'moe_am/local_single_packet.py','moe_am/local_single_no_clone_v2.py',
         'moe_am/local_single_async.py','moe_am/local_single_cpu_benchmark.py')

def main():
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    before={str(PROJECT/name):sha_file(PROJECT/name) for name in SOURCES}
    with Monitor(directory=EXECUTION/'guard') as monitor:
        configure(monitor,ROOT,MODEL)
        attempt=retry_container(monitor,['python','-m','unittest',
            'tests.test_local_single_inline_v3','-v'],gpu=False,label='local-single-inline-v3-tests')
        log=attempt/'worker.log'
        if 'skipped=' in log.read_text():raise RuntimeError('Pinned source test was skipped')
        if before!={str(PROJECT/name):sha_file(PROJECT/name) for name in SOURCES}:
            raise RuntimeError('Inline sources changed during contracts')
        atomic_json(EXECUTION/'complete.json',{'passed':True,'completed_at':now(),
            'gpu_requested':False,'attempt':str(attempt),'worker_log_sha256':sha_file(log),
            'source_sha256':before})

if __name__=='__main__':main()
