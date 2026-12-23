"""Queue host contracts under the existing shared experiment guard; CPU only."""
from pathlib import Path
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_cpu_blas_safe_live import ROOT
from .local_single_cpu_blas_safe_live_config import EXECUTION,NAMES
from .local_single_pipeline import BudgetMonitor

PROJECT=Path('/opt/moe/project')


def main():
    output=EXECUTION/'tests';output.mkdir(parents=True,exist_ok=True)
    before={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}
    with BudgetMonitor(directory=output/'guard',execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        argv=['env','OMP_NUM_THREADS=4','MKL_NUM_THREADS=4','OPENBLAS_NUM_THREADS=4',
              'python','-m','unittest','tests.test_local_single_cpu_blas_safe_live','-v']
        attempt=retry_container(monitor,argv,gpu=False,label='local-single-cpu-blas-safe-live-tests')
        log=attempt/'worker.log';text=log.read_text()
        if 'skipped=' in text or '\nOK\n' not in text:raise RuntimeError('Live worker host contracts failed or skipped')
        if before!={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}:
            raise RuntimeError('Source changed during guarded tests')
        atomic_json(output/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
            'attempt':str(attempt),'worker_log_sha256':sha_file(log),'source_sha256':before,
            'note':'Host contracts only; no real model, cached 80k replay or GPU.'})

if __name__=='__main__':main()
