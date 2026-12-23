"""Run pinned packet benchmark CPU contracts under shared platform guard."""
from pathlib import Path
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .local_single_cpu_pinned_packet_benchmark_cpu_worker import EXECUTION,PROJECT,NAMES
ROOT=Path('/opt/moe/data/results/local_single_cpu_pinned_packet_benchmark_v1')


def main():
    execution=EXECUTION/'tests';ROOT.mkdir(parents=True,exist_ok=True);execution.mkdir(parents=True,exist_ok=True)
    before={name:sha_file(PROJECT/name) for name in NAMES}
    with BudgetMonitor(directory=execution/'guard',execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        attempt=retry_container(monitor,['python','-m','moe_am.local_single_cpu_pinned_packet_benchmark_cpu_worker',
             '--lease',str(monitor.path)],gpu=False,label='local-single-cpu-pinned-packet-benchmark-cpu')
        if before!={name:sha_file(PROJECT/name) for name in NAMES}:raise RuntimeError('Benchmark sources changed')
        path=EXECUTION/'cpu_worker_complete.json';log=attempt/'worker.log'
        if not path.is_file():raise RuntimeError('Benchmark CPU receipt missing')
        atomic_json(execution/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
            'attempt':str(attempt),'worker_log_sha256':sha_file(log),'worker_receipt_sha256':sha_file(path),
            'source_sha256':before})


if __name__=='__main__':main()
