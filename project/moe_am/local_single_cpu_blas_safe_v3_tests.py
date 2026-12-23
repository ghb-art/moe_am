"""Run the NumPy-policy contracts only in a guarded fixed CPU image."""
from pathlib import Path
from .common import atomic_json,now,read_json,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor

PROJECT=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/local_single_cpu_blas_safe_v3')
EXECUTION=Path('/opt/moe/data/execution/local_single_cpu_blas_safe_v3/tests')
PRIOR=Path('/opt/moe/data/results/local_single_cpu_blas80k_v5/receipts/cpu_blas80k_v5.json')
NAMES=('moe_am/local_single_cpu_blas_safe_v3.py','tests/test_local_single_cpu_blas_safe_v3.py',
       'moe_am/local_single_cpu_blas_safe_v3_tests.py','moe_am/local_single_cpu_blas_safe_v3_testworker.py',
       'moe_am/local_single_cpu_blas_cached.py','moe_am/native/local_single_cpu_blas_cached.cpp',
       'moe_am/native/local_single_cpu_blas_search.cpp','moe_am/local_single_cpu_blas_candidate.py',
       'moe_am/local_single_cpu_blas_search.py','moe_am/local_cross_layer_index.py')


def main():
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    before={str(PROJECT/n):sha_file(PROJECT/n) for n in NAMES}
    prior_sha=sha_file(PRIOR);prior=read_json(PRIOR)
    if prior.get('passed') is not True or prior.get('requests')!=50 or prior.get('events')!=80000:
        raise ValueError('Original all-ignore native 80k receipt not complete')
    with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION.parent) as monitor:
        configure(monitor,ROOT,MODEL)
        argv=['env','OMP_NUM_THREADS=4','MKL_NUM_THREADS=4','OPENBLAS_NUM_THREADS=4',
              'python','-m','moe_am.local_single_cpu_blas_safe_v3_testworker']
        attempt=retry_container(monitor,argv,gpu=False,label='local-single-cpu-blas-safe-v3-tests')
        log=attempt/'worker.log';text=log.read_text()
        if 'skipped=' in text or '\nOK\n' not in text:
            raise RuntimeError('Pinned CPU error-policy contracts failed or skipped')
        if before!={str(PROJECT/n):sha_file(PROJECT/n) for n in NAMES} or sha_file(PRIOR)!=prior_sha:
            raise RuntimeError('Audited sources or prior receipt changed')
        build=read_json(EXECUTION/'build/build.json')
        if sha_file(Path(build['library']))!=build['library_sha256']:raise RuntimeError('Built library changed')
        atomic_json(EXECUTION/'complete.json',{'build':build,'passed':True,'completed_at':now(),'gpu_requested':False,
            'attempt':str(attempt),'worker_log_sha256':sha_file(log),'source_sha256':before,
            'prior_80k_receipt_sha256':prior_sha,
            'note':'CPU dispatch contracts only; native path limited to all-ignore caller policy.'})


if __name__=='__main__':main()
