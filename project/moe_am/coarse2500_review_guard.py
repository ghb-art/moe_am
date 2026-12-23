"""Publish the input-only 40-request review under the existing CPU guard."""
from pathlib import Path

from .common import atomic_json, now, read_json, sha_file
from . import coarse2500_prepare as prep


def main():
    from . import cpu_fast_pipeline as shared
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .speculating_experts import usable
    review=Path('/opt/moe/project/moe_am/wildchat_400_review.py')
    digest=sha_file(review);prep.budget(8<<20)
    if not read_json(prep.EX/'prepare_inputs.json')['passed']:
        raise ValueError('Verified input preparation required')
    old=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=prep.ROOT,prep.EX,prep.budget
    try:
        with installed(evidence_path=prep.EX/'review_ownership.json'),shared.guarded() as guard:
            guard.RUN_LIMIT=32<<20
            with cpu_monitor_type(guard.GammaBudgetMonitor)(output=prep.ROOT,execution=prep.EX,poll=1) as monitor:
                configure(monitor,prep.ROOT,Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664'))
                argv=['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
                      'OPENBLAS_NUM_THREADS=1','python3','-m','moe_am.wildchat_400_review']
                attempt=run_cpu_container(monitor,argv,label='fine500-input-review')
        if not usable(attempt,False) or sha_file(review)!=digest:
            raise RuntimeError('Review worker or source identity failed')
        atomic_json(prep.EX/'review_complete.json',{'passed':True,'at':now(),'source_sha256':digest,
            'review_sha256':sha_file(prep.ROOT/'inputs/new40_review.json'),
            'plan_sha256':sha_file(prep.ROOT/'inputs/planned400_reviewed.jsonl'),
            'attempt':str(attempt),'release_sha256':sha_file(attempt/'release.json'),
            'budget':prep.budget()})
    finally:
        shared.ROOT,shared.EXECUTION,shared.space=old


if __name__=='__main__':main()
