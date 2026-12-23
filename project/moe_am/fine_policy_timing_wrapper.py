"""Guarded original CPU timing workers with deterministic final CSV columns.

Prediction, clocks, inputs, requests and the frozen plan remain unchanged.
Only two final timing CSV exports are normalized after requests complete.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile

from .common import atomic_json, check_lease, now, read_json, sha_file
from . import fine_policy_cpu_control as control
from . import fine_policy_stream as stream
from . import wildchat_400_capture_control as capture

EX=control.EX
ROOT=control.ROOT
HERE=Path(__file__)
TEST=Path('/opt/moe/project/tests/test_fine_policy_timing_wrapper.py')
STAGES=('timing1_full','timing2_full')


def require(condition,message):
    if not condition:raise ValueError(message)


def _identity():
    return {'source_sha256':sha_file(HERE),'tests_sha256':sha_file(TEST),
            'frozen_plan_sha256':sha_file(control.PLAN),
            'frozen_stream_sha256':sha_file(Path(stream.__file__))}


@contextmanager
def canonical_final_csv(stage):
    """Temporarily normalize only the two final, experiment-local CSVs."""
    require(stage in STAGES,'Only the two later full timing stages are supported')
    round_index=int(stage[len('timing')])
    folder=control.TIMINGS[round_index].resolve()
    allowed={folder/'timing_by_request.csv',folder/'timing_by_request_layer.csv'}
    old=stream._csv_once;calls=[]
    def export(path,rows):
        original_path=path
        path=Path(path).resolve()
        if path not in allowed:return old(original_path,rows)
        rows=list(rows);require(bool(rows),'Cannot normalize an empty timing table')
        require(all(isinstance(row,dict) for row in rows),'Timing rows must be dictionaries')
        fields=sorted(rows[0])
        require(all(set(row)==set(fields) for row in rows),'Timing CSV field sets differ')
        # A new mapping only changes insertion order; time values are copied
        # by reference with no arithmetic, rounding or filter.
        normalized=[{key:row[key] for key in fields} for row in rows]
        result=old(path,normalized)
        calls.append({'path':str(path),'rows':len(rows),'fields':fields})
        return result
    stream._csv_once=export
    try:yield calls
    finally:stream._csv_once=old


def worker(stage,lease):
    require(stage in STAGES,'Unknown wrapper stage');check_lease(lease)
    capture.budget(4<<20);control._verify_plan();identity=_identity()
    artifact=control._stage_artifact(stage);already_complete=artifact.exists()
    with canonical_final_csv(stage) as calls:
        result=control.worker(stage,lease)
    require(result.get('passed') is True,'Original worker did not complete')
    if not already_complete:
        require(len(calls)==2 and {Path(x['path']).name for x in calls}==
                {'timing_by_request.csv','timing_by_request_layer.csv'},
                'Both and only the final timing exports must pass the wrapper')
    else:require(not calls,'Unexpected export while resuming an existing completion')
    require(_identity()==identity,'Wrapper source, tests, plan or stream changed')
    control._verify_plan();check_lease(lease);capture.budget()
    proof={'passed':True,'stage':stage,'identity':identity,'artifact_sha256':sha_file(artifact),
           'csv_calls':calls,'already_complete':already_complete,
           'effect':'only final CSV dictionary key order; original CPU timing path unchanged',
           'at':now()}
    proofpath=EX/'timing_wrapper'/f'{stage}_proof.json'
    if proofpath.exists():
        previous=read_json(proofpath)
        # The worker may complete and then be interrupted before the outer seal.
        # In that case resume validates the already sealed original artifact.
        require(previous.get('passed') and previous.get('identity')==identity
                and previous.get('artifact_sha256')==proof['artifact_sha256'],
                'Existing wrapper proof differs')
    else:atomic_json(proofpath,proof)
    return proof


def _publish_once(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        require(read_json(path)==value,'An existing stage seal differs');return
    fd,temp=tempfile.mkstemp(prefix='.wrapper-seal-',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(value,f,sort_keys=True,indent=2,ensure_ascii=False);f.write('\n');f.flush();os.fsync(f.fileno())
        os.link(temp,path)
        directory=os.open(path.parent,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
        try:os.fsync(directory)
        finally:os.close(directory)
    finally:Path(temp).unlink(missing_ok=True)


def launch(stage=None,*,contracts=False):
    """Explicitly admit one fixed-image CPU worker; never starts on import."""
    from . import cpu_fast_pipeline as shared
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .speculating_experts import usable
    plan=control._verify_plan();capture.budget(4<<20);identity=_identity()
    label='contracts' if contracts else stage
    if not contracts:
        require(stage in STAGES,'Unknown timing wrapper stage')
        checks=read_json(EX/'timing_wrapper/contracts.json')
        require(checks.get('passed') and checks['identity']==identity,'Matching wrapper tests required')
        checks=read_json(EX/'policy_cpu_contracts.json')
        require(checks.get('passed') and checks['sources']==plan['sources'],'Frozen CPU contracts differ')
        for prior in plan['stage_order'][:plan['stage_order'].index(stage)]:
            receipt=read_json(EX/('policy_cpu_'+prior+'.json'))
            require(receipt.get('passed') and receipt.get('artifact_sha256')==sha_file(control._stage_artifact(prior)),
                    'Prior original stage is not sealed: '+prior)
        seal=EX/f'policy_cpu_{stage}.json'
        if seal.exists():
            old=read_json(seal)
            require(old.get('passed') and old.get('sources')==plan['sources']
                    and old.get('artifact_sha256')==sha_file(control._stage_artifact(stage)),
                    'Existing original controller seal differs')
            return old
    old_state=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,capture.budget
    try:
        with installed(evidence_path=EX/'timing_wrapper'/f'{label}_ownership.json'),shared.guarded() as guard:
            guard.RUN_LIMIT=capture.CAP
            with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT,execution=EX,poll=1) as monitor:
                configure(monitor,ROOT,control.MODEL)
                env=['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
                     'OPENBLAS_NUM_THREADS=1','MAX_JOBS=1']
                if contracts:
                    code=("import sys,unittest;sys.path.insert(0,'/opt/moe/project/tests');"
                          "s=unittest.TestLoader().loadTestsFromName('test_fine_policy_timing_wrapper');"
                          "sys.exit(not unittest.TextTestRunner(verbosity=2).run(s).wasSuccessful())")
                    argv=env+['python3','-c',code]
                else:
                    argv=env+['python3','-m','moe_am.fine_policy_timing_wrapper','worker',
                              '--stage',stage,'--lease',str(monitor.path)]
                attempt=run_cpu_container(monitor,argv,label='fine500-timing-wrapper-'+label)
        require(usable(attempt,False) and _identity()==identity,
                'Wrapper CPU worker, code identity or exact resource release failed')
        control._verify_plan()
        if contracts:
            receipt={'passed':True,'identity':identity,'attempt':str(attempt),
                     'worker_sha256':sha_file(attempt/'worker.log'),
                     'release_sha256':sha_file(attempt/'release.json'),'at':now()}
            atomic_json(EX/'timing_wrapper/contracts.json',receipt);return receipt
        artifact=control._stage_artifact(stage)
        require(stream._completed(artifact.parent,read_json(artifact.parent/'binding.json')) is not None,
                'Original timing completion is not sealed')
        proof=EX/'timing_wrapper'/f'{stage}_proof.json';proof_data=read_json(proof)
        require(proof_data.get('passed') and proof_data['identity']==identity
                and proof_data['artifact_sha256']==sha_file(artifact),'Wrapper proof differs')
        receipt={'passed':True,'stage':stage,'sources':plan['sources'],'attempt':str(attempt),
                 'artifact_sha256':sha_file(artifact),'worker_sha256':sha_file(attempt/'worker.log'),
                 'release_sha256':sha_file(attempt/'release.json'),'budget':capture.budget(),'at':now(),
                 'wrapper_identity':identity,'wrapper_proof_sha256':sha_file(proof),
                 'wrapper_effect':'final CSV field order only'}
        _publish_once(EX/f'policy_cpu_{stage}.json',receipt);return receipt
    finally:shared.ROOT,shared.EXECUTION,shared.space=old_state


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('contracts','run','worker'))
    parser.add_argument('--stage',choices=STAGES);parser.add_argument('--lease')
    args=parser.parse_args()
    if args.command=='contracts':result=launch(contracts=True)
    elif args.command=='run':result=launch(args.stage)
    else:
        require(args.stage and args.lease,'Admitted worker stage and lease required')
        result=worker(args.stage,args.lease)
    print({'passed':result['passed'],'wrapper_only':True},flush=True)


if __name__=='__main__':main()
