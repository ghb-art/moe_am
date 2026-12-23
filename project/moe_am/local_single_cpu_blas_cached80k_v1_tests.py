"""Run GPU-key audit's synthetic contracts in guarded fixed CPU image."""
from pathlib import Path
from .common import atomic_json,now,sha_file,read_json
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_cpu_blas_cached80k_v1 import PRIOR,PRIOR_RECEIPT,PRIOR_CONTRACTS,SAFE_RECEIPT,V5_RECEIPT,prior_gate
from .local_single_pipeline import BudgetMonitor

PROJECT=Path('/opt/moe/project');ROOT=Path('/opt/moe/data/results/local_single_cpu_blas_cached80k_v1')
EXECUTION=Path('/opt/moe/data/execution/local_single_cpu_blas_cached80k_v1/tests')
NAMES=('moe_am/local_single_cpu_blas_cached80k_v1.py','moe_am/local_single_cpu_blas_candidate.py',
       'moe_am/local_single_cpu_blas_safe_v3.py','moe_am/local_single_cpu_blas_cached.py',
       'moe_am/native/local_single_cpu_blas_cached.cpp',
       'moe_am/local_single_cpu_blas_cached80k_v1_tests.py','moe_am/local_single_cpu_blas_cached80k_v1_config.py',
       'moe_am/local_single_cpu_blas_search.py','moe_am/native/local_single_cpu_blas_search.cpp',
       'tests/test_local_single_cpu_blas_candidate.py','tests/test_local_single_cpu_blas_cached80k_v1.py',
       'moe_am/local_single_cpu_prestage.py','moe_am/local_single_reference.py',
       'moe_am/local_cross_layer_index.py','moe_am/local_single_cpu_core.py',
       'moe_am/history_evaluation.py','moe_am/local_single_cpu_score_equivalence.py')


def main():
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    before={str(PROJECT/n):sha_file(PROJECT/n) for n in NAMES}
    safe=read_json(SAFE_RECEIPT);cached=Path(safe['build']['library'])
    inputs={str(p):sha_file(p) for p in (PRIOR,PRIOR_RECEIPT,PRIOR_CONTRACTS,SAFE_RECEIPT,V5_RECEIPT,cached)}
    prior,library=prior_gate({'inputs':inputs});binary_sha=sha_file(library)
    with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION.parent) as monitor:
        configure(monitor,ROOT,MODEL)
        argv=['env','OMP_NUM_THREADS=4','MKL_NUM_THREADS=4','OPENBLAS_NUM_THREADS=4','python','-m','unittest',
              'tests.test_local_single_cpu_blas_candidate','tests.test_local_single_cpu_blas_cached80k_v1','-v']
        attempt=retry_container(monitor,argv,gpu=False,label='local-single-cpu-blas-cached80k-v1-tests')
        log=attempt/'worker.log';text=log.read_text()
        if 'skipped=' in text or '\nOK\n' not in text:
            raise RuntimeError('Pinned CPU audit contracts failed or skipped')
        if before!={str(PROJECT/n):sha_file(PROJECT/n) for n in NAMES} or sha_file(library)!=binary_sha:
            raise RuntimeError('Audited source or binary changed during tests')
        atomic_json(EXECUTION/'complete.json',{'passed':True,'completed_at':now(),'gpu_requested':False,
            'attempt':str(attempt),'worker_log_sha256':sha_file(log),'source_sha256':before,
            'prior_inputs':inputs,'binary_path':str(library),'binary_sha256':binary_sha,
            'note':'CPU contracts only; no GPU keys, model forward or full 80k replay.'})

if __name__=='__main__':main()
