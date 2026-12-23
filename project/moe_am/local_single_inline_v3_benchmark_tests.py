"""Fixed-image guarded CPU contracts for inline request benchmark."""
from pathlib import Path
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .joint_guard import Monitor
from .local_single_inline_v3_benchmark import EXTRA

ROOT=Path('/opt/moe/data/results/local_single_inline_v3_benchmark_v1')
EXECUTION=Path('/opt/moe/data/execution/local_single_inline_v3_benchmark_v1/tests')
PROJECT=Path('/opt/moe/project')
SOURCES=tuple(sorted(set(EXTRA)|{'moe_am/local_single_inline_v3_benchmark_tests.py',
                                'moe_am/local_single_inline_v3_benchmark_config.py'}))

def main():
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    before={str(PROJECT/name):sha_file(PROJECT/name) for name in SOURCES}
    with Monitor(directory=EXECUTION/'guard') as monitor:
        configure(monitor,ROOT,MODEL)
        attempt=retry_container(monitor,['python','-m','unittest','tests.test_local_single_inline_v3',
            'tests.test_local_single_inline_v3_benchmark','-v'],gpu=False,label='local-single-inline-v3-benchmark-tests')
        log=attempt/'worker.log'
        if 'skipped=' in log.read_text():raise RuntimeError('Pinned contracts skipped')
        if before!={str(PROJECT/name):sha_file(PROJECT/name) for name in SOURCES}:
            raise RuntimeError('Benchmark source changed during contracts')
        atomic_json(EXECUTION/'complete.json',{'passed':True,'completed_at':now(),'gpu_requested':False,
            'attempt':str(attempt),'worker_log_sha256':sha_file(log),'source_sha256':before})

if __name__=='__main__':main()
