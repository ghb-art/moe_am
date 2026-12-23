"""Run pinned CPU-only BLAS contracts / real-score audit behind shared guard.

This launcher never starts a GPU worker and does not modify platform services.
It explicitly sets four library threads inside its own bounded 2-CPU container
for the existing four-thread numerical comparison; elapsed times are not a
performance comparison. No stage resumes/overwrites a different identity.
"""
from __future__ import annotations
import argparse
from pathlib import Path

from .common import atomic_json,now,read_json,sha_file
from .five_core_prepare import MODEL
from .history_prediction import configure
from .guard import retry_container
from .local_single_pipeline import BudgetMonitor

PROJECT=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/local_single_cpu_blas_search_v1')
EXECUTION=Path('/opt/moe/data/execution/local_single_cpu_blas_search_v1')
NAMES=('moe_am/native/local_single_cpu_blas_search.cpp','moe_am/local_single_cpu_blas_search.py',
       'moe_am/local_single_cpu_blas_real_audit.py','moe_am/local_single_cpu_blas_runner.py',
       'tests/test_local_single_cpu_blas_search.py','moe_am/history_evaluation.py',
       'moe_am/local_single_cpu_core.py','moe_am/local_single_thread_audit.py',
       'moe_am/joint_collector.py','moe_am/common.py','moe_am/local_single_pipeline.py')
ENV=['env','OMP_NUM_THREADS=4','MKL_NUM_THREADS=4','OPENBLAS_NUM_THREADS=4']


def source_hashes():return {str(PROJECT/x):sha_file(PROJECT/x) for x in NAMES}


def run(stage):
    if stage not in ('contracts','real'):raise ValueError('Unknown CPU-only audit stage')
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    marker=EXECUTION/(stage+'_complete.json');before=source_hashes()
    if marker.exists():
        old=read_json(marker)
        if old.get('passed') is not True or old.get('source_sha256')!=before:
            raise ValueError('Existing stage receipt conflicts with current source; use a new identity')
        if sha_file(old['worker_log'])!=old['worker_log_sha256']:
            raise ValueError('Existing worker log differs')
        if stage=='real' and sha_file(old['result_path'])!=old['result_sha256']:
            raise ValueError('Existing real-score result differs')
        return old
    if stage=='real':
        prior=read_json(EXECUTION/'contracts_complete.json')
        if (prior.get('passed') is not True or prior.get('source_sha256')!=before
                or sha_file(prior['worker_log'])!=prior['worker_log_sha256']):
            raise ValueError('Pinned CPU contracts have not passed for these sources')
    with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        argv=(ENV+['python','-m','unittest','tests.test_local_single_cpu_blas_search','-v'] if stage=='contracts'
              else ENV+['python','-m','moe_am.local_single_cpu_blas_real_audit'])
        attempt=retry_container(monitor,argv,gpu=False,label='local-single-cpu-blas-'+stage)
        log=attempt/'worker.log';text=log.read_text()
        if stage=='contracts' and ('skipped=' in text or '\nOK\n' not in text):
            raise RuntimeError('Pinned contracts were skipped or failed')
        if before!=source_hashes():raise RuntimeError('Source changed during guarded stage')
        result={'passed':True,'stage':stage,'completed_at':now(),'gpu_requested':False,
                'source_sha256':before,'worker_log':str(log),'worker_log_sha256':sha_file(log),
                'thread_policy':'OMP/MKL/OpenBLAS set to 4 inside 2-CPU guarded container; actual values audited',
                'attempt':str(attempt)}
        if stage=='real':
            path=ROOT/'real_score_audit.json';data=read_json(path)
            if (data.get('passed') is not True or data.get('events')!=12 or data.get('audited_areas')!=24
                    or data.get('mismatched_events')<0):raise ValueError('Real-score audit incomplete')
            result.update({'result_path':str(path),'result_sha256':sha_file(path),
                'bitwise_score_and_choice_parity':data['bitwise_score_and_choice_parity'],
                'mismatched_events':data['mismatched_events']})
        atomic_json(marker,result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('contracts','real'))
    result=run(parser.parse_args().stage);print(result,flush=True)
