"""Guarded CPU tests and publication for the 400-request trace manifest.

The publication is admitted only after the reviewed fresh40 capture has a
complete 40-request result and its owning GPU container has been released.
This controller never starts a model, changes platform services, or removes
existing artifacts.  A missing fresh collection is a waiting state.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import atomic_json, now, read_json, sha_file
from . import coarse2500_prepare as prep
from . import wildchat_400_capture_control as study

PROJECT = Path('/opt/moe/project')
FILES = ('moe_am/wildchat_400_manifest_control.py','moe_am/wildchat_400_manifest.py',
         'tests/test_wildchat_400_manifest.py','tests/test_wildchat_400_manifest_control.py',
         'moe_am/wildchat_400_inputs.py','moe_am/wildchat_oneahead_data.py',
         'moe_am/wildchat_data.py','moe_am/coarse_sources.py','moe_am/common.py',
         'moe_am/wildchat_400_capture_control.py','moe_am/cpu_fast_pipeline.py',
         'moe_am/c4_guarded_docker_v1.py','moe_am/cpu_incremental_cpu_guard.py',
         'moe_am/gamma_async_guard.py')
MODEL_REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'


def sources():
    return {name:sha_file(PROJECT/name) for name in FILES}


def capture_status(root=prep.ROOT, execution=prep.EX, *, usable_fn=None):
    """Distinguish a live/incomplete capture from a released, complete one."""
    root,execution=Path(root),Path(execution)
    collection=root/'collection/new40'
    receipt=execution/'capture_collect.json'
    complete=collection/'complete.json'
    committed=len(list((collection/'evaluation/requests').glob('*/complete.json')))
    if not receipt.exists():
        return {'ready':False,'committed_requests':committed,
                'reason':'waiting_for_capture_completion_and_release'}
    if not complete.is_file() or complete.is_symlink():
        raise ValueError('Capture release receipt exists but its complete manifest is missing')
    result,release_receipt=read_json(complete),read_json(receipt)
    if (release_receipt.get('passed') is not True or result.get('passed') is not True
            or result.get('actual_cuda') is not True or result.get('request_count') != 40
            or result.get('prediction_or_performance_results') is not False
            or result.get('binding',{}).get('model_revision') != MODEL_REVISION):
        raise ValueError('Fresh capture receipt or real-model identity differs')
    requests=result.get('requests')
    if not isinstance(requests,list) or len(requests)!=40:
        raise ValueError('Fresh capture manifest does not bind 40 requests')
    ids=[r.get('id') for r in requests]
    if (any(not isinstance(i,str) or not i for i in ids) or len(set(ids))!=40
            or committed!=40):
        raise ValueError('Fresh capture has missing or repeated request commits')
    reviewed=root/'inputs/new40_reviewed.jsonl'
    review=root/'inputs/new40_review.json'
    binding=result.get('binding',{}).get('inputs',{})
    if (binding.get('sha256')!=sha_file(reviewed) or binding.get('review_sha256')!=sha_file(review)):
        raise ValueError('Fresh capture is not bound to the reviewed inputs')
    attempt=Path(release_receipt.get('attempt','')).resolve()
    if not attempt.is_relative_to((execution/'guard/attempts').resolve()):
        raise ValueError('Fresh capture attempt is outside this experiment')
    if sha_file(attempt/'release.json')!=release_receipt.get('release_sha256'):
        raise ValueError('Fresh capture release receipt hash differs')
    if usable_fn is None:
        from .speculating_experts import usable as usable_fn
    if not usable_fn(attempt,True):
        raise ValueError('Fresh capture GPU process exit/release not verified')
    return {'ready':True,'committed_requests':40,'capture_manifest':str(complete),
            'capture_manifest_sha256':sha_file(complete),
            'capture_receipt':str(receipt),'capture_receipt_sha256':sha_file(receipt),
            'capture_attempt':str(attempt)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contracts','publish','status'))
    phase=parser.parse_args().phase
    if phase=='status':
        print(json.dumps({'capture':capture_status(),
            'manifest_exists':(prep.ROOT/'request_manifest.json').exists(),
            'budget':study.budget()},ensure_ascii=False),flush=True)
        return
    from . import cpu_fast_pipeline as shared
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .speculating_experts import usable
    before=sources();study.budget(8<<20)
    if phase=='publish':
        contracts=read_json(prep.EX/'manifest_contracts.json')
        if contracts.get('passed') is not True or contracts.get('sources')!=before:
            raise ValueError('Current fixed-image CPU contract receipt required')
        contract_attempt=Path(contracts.get('attempt','')).resolve()
        if (not contract_attempt.is_relative_to((prep.EX/'guard/attempts').resolve())
                or not usable(contract_attempt,False)
                or sha_file(contract_attempt/'worker.log')!=contracts.get('worker_sha256')
                or sha_file(contract_attempt/'release.json')!=contracts.get('release_sha256')):
            raise ValueError('Contract execution or resource-release evidence differs')
        ready=capture_status()
        if not ready['ready']:
            print(json.dumps({'phase':'waiting_for_fresh40',**ready},ensure_ascii=False),flush=True)
            return
        target=prep.ROOT/'request_manifest.json'
        if target.exists():
            raise FileExistsError('Existing request manifest is preserved; verify its receipt')
    old=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=prep.ROOT,prep.EX,study.budget
    try:
        with installed(evidence_path=prep.EX/('manifest_'+phase+'_ownership.json')),shared.guarded() as guard:
            guard.RUN_LIMIT=study.CAP
            with cpu_monitor_type(guard.GammaBudgetMonitor)(output=prep.ROOT,execution=prep.EX,poll=1) as monitor:
                configure(monitor,prep.ROOT,PROJECT/'models/DeepSeek-V2-Lite-604d5664')
                env=['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
                if phase=='contracts':
                    code=("import sys,unittest;sys.path.insert(0,'/opt/moe/project/tests');"
                          "suite=unittest.TestLoader().loadTestsFromNames(['test_wildchat_400_manifest',"
                          "'test_wildchat_400_manifest_control']);"
                          "sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())")
                    argv=env+['python3','-c',code]
                else:
                    # Recheck the exact released capture after waiting for a CPU slot.
                    if capture_status()!=ready:
                        raise ValueError('Capture state changed before manifest publication')
                    argv=env+['python3','-m','moe_am.wildchat_400_manifest',
                              '--output',str(target),'--fresh-manifest',ready['capture_manifest'],
                              '--lease',str(monitor.path)]
                attempt=run_cpu_container(monitor,argv,label='fine500-manifest-'+phase)
        if not usable(attempt,False) or sources()!=before:
            raise RuntimeError('Manifest worker, code identity or resource release not verified')
        artifact = None
        if phase=='publish':
            value=read_json(target)
            if (value.get('passed') is not True or value.get('request_count')!=400
                    or len(value.get('requests',[]))!=400):
                raise ValueError('Published manifest is not the complete400 result')
            if capture_status()!=ready:
                raise ValueError('Capture state changed during manifest publication')
            artifact={'path':str(target),'sha256':sha_file(target),'fresh_capture':ready}
        atomic_json(prep.EX/('manifest_'+phase+'.json'),{'passed':True,'at':now(),'sources':before,
            'attempt':str(attempt),'worker_sha256':sha_file(attempt/'worker.log'),
            'release_sha256':sha_file(attempt/'release.json'),'artifact':artifact,'budget':study.budget()})
    finally:
        shared.ROOT,shared.EXECUTION,shared.space=old


if __name__=='__main__':main()
