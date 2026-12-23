"""Guarded host lifecycle for mixed-bank validation (smoke, then full).

No model or Docker action occurs on import. The existing monitor and global
GPU lock protect both owners; a durable intent is retained on any uncertain
failure. This source is independently frozen and binds all upstream receipts.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
import uuid

from moe_am import coarse_1000_layer1 as study
from moe_am.common import atomic_json, check_lease, now, read_json, sha_file
from . import identity as ident

BASE=study.EX/'validation_v2'


def require(ok, reason):
    if not ok: raise RuntimeError(reason)


def prepare(mode):
    """Freeze this package, after all upstream stages have been accepted."""
    study.reserve_remaining();config=ident.current_config(mode)
    directory=BASE/'source'/config['identity'];path=BASE/('config_'+config['identity']+'.json')
    require(not BASE.is_symlink() and not directory.is_symlink() and not path.is_symlink(), 'Unsafe source snapshot')
    if path.exists():
        require(path.is_file() and read_json(path)==config, 'Validation config collision')
    else:
        study.budget(sum((ident.PACKAGE/name).stat().st_size for name in config['source_sha256'])+65536)
        directory.mkdir(parents=True,exist_ok=True)
        for name,wanted in config['source_sha256'].items():
            target=directory/name
            if target.exists():
                require(not target.is_symlink() and target.is_file() and sha_file(target)==wanted,
                        'Validation snapshot collision')
            else:
                # Exclusive publication: a failed partial is not a source.
                data=(ident.PACKAGE/name).read_bytes()
                require(sha_file(ident.PACKAGE/name)==wanted, 'Validation source changed while freezing')
                fd,tmp=tempfile.mkstemp(prefix='.validation-source-',dir=directory)
                try:
                    with os.fdopen(fd,'wb') as stream:
                        stream.write(data);stream.flush();os.fsync(stream.fileno())
                    require(sha_file(tmp)==wanted, 'Validation snapshot data differs')
                    os.link(tmp,target,follow_symlinks=False)
                finally:os.unlink(tmp)
        atomic_json(path,config)
    verify_snapshot(config,path)
    return config,path


def verify_snapshot(config,path):
    require(not Path(path).is_symlink() and Path(path).is_file() and read_json(path)==config,
            'Validation config file differs')
    ident.verify_config(config)
    directory=BASE/'source'/config['identity']
    for name,wanted in config['source_sha256'].items():
        p=directory/name
        require(not p.is_symlink() and p.is_file() and sha_file(p)==wanted, 'Frozen source differs: '+name)
    return True


def make_job(config, lease, *, phase):
    return {'stage':'validation_evaluate','identity':config['identity'],'mode':config['mode'],
            'legacy_identity':config['legacy_identity'],'source_sha256':config['source_sha256'],
            'validation_manifest_sha256':config['validation_manifest_sha256'],
            'smoke_ids':config['smoke_ids'],'phase_directory':str(phase),'lease_path':str(lease)}


def _test_modules(config):
    return ['coarse1000_validation_v2.'+Path(name).stem
            for name in sorted(config['source_sha256']) if name.startswith('test_') and name.endswith('.py')]


def run_contract_worker(job,config,config_path):
    from .worker import verify_runtime
    ident.validate_job(job,config);verify_snapshot(config,config_path);verify_runtime('cpu')
    modules=_test_modules(config)
    require(modules, 'No fixed-image contract tests')
    result=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromNames(modules))
    require(result.testsRun>0 and not result.errors and not result.failures and not result.skipped,
            'Fixed-image contract failed or skipped')
    import torch
    require(not torch.cuda.is_initialized(), 'CPU contract initialized CUDA')
    check_lease(job['lease_path']);study.budget(65536)
    proof={'schema':'coarse1000-validation-contract-v2','identity':config['identity'],'mode':config['mode'],
           'passed':True,'tests':result.testsRun,'skipped':0,'cuda_initialized':False}
    path=BASE/('contracts_proof_'+config['identity']+'.json')
    if path.exists():require(not path.is_symlink() and read_json(path)==proof, 'Contract proof collision')
    else:atomic_json(path,proof)
    return proof


def verify_contract(config):
    receipt=BASE/('contracts_receipt_'+config['identity']+'.json')
    proof=BASE/('contracts_proof_'+config['identity']+'.json')
    require(not receipt.is_symlink() and receipt.is_file() and not proof.is_symlink() and proof.is_file(),
            'Validation fixed-image contracts missing')
    data=read_json(receipt);p=read_json(proof)
    require(data.get('passed') is True and data.get('identity')==config['identity'] and
            data.get('proof_sha256')==sha_file(proof) and p.get('passed') is True and
            p.get('identity')==config['identity'] and p.get('mode')==config['mode'] and
            type(p.get('tests')) is int and p['tests']>0 and p.get('skipped')==0 and
            p.get('cuda_initialized') is False, 'Validation contract evidence differs')
    attempt=Path(data.get('attempt',''))
    require(not attempt.is_symlink() and attempt.is_dir() and
            attempt.resolve().is_relative_to((study.EX/'guard/attempts').resolve()), 'Unsafe contract owner')
    for name,key in (('terminal.json','terminal_sha256'),('release.json','release_sha256'),
                     ('complete.json','complete_sha256'),('launch.json','launch_sha256'),
                     ('applied_limits.json','applied_limits_sha256'),('kernel_limits.json','kernel_limits_sha256'),
                     ('kernel_approved.json','approval_sha256'),('worker.log','log_sha256')):
        path=attempt/name
        require(not path.is_symlink() and path.is_file() and sha_file(path)==data.get(key),
                'Contract owner evidence changed')
    terminal=read_json(attempt/'terminal.json');release=read_json(attempt/'release.json')
    complete=read_json(attempt/'complete.json');launch=read_json(attempt/'launch.json')
    require(type(terminal.get('ExitCode')) is int and terminal['ExitCode']==0 and
            terminal.get('Running') is False and type(terminal.get('Pid')) is int and terminal['Pid']==0 and
            terminal.get('OOMKilled') is False and release.get('released') is True and
            complete.get('passed') is True and complete.get('GPU') is False and
            complete.get('business_revoked') is False and launch.get('gpu') is False and
            isinstance(release.get('creation'),dict) and release['creation'].get('released') is True and
            isinstance(release.get('start'),dict) and release['start'].get('released') is True and
            release.get('name')==launch.get('name') and release.get('attempt_tag')==launch.get('attempt_tag'),
            'CPU contract owner not released')
    job=Path(data.get('job_path',''))
    require(not job.is_symlink() and job.is_file() and
            job.resolve().is_relative_to((study.EX/'jobs').resolve()) and sha_file(job)==data.get('job_sha256'),
            'Validation contract job changed')
    saved=read_json(job);argv=launch.get('argv')
    require(saved.get('identity')==config['identity'] and saved.get('mode')==config['mode'] and
            isinstance(argv,list) and study.IMAGE in argv and '--gpus' not in argv and
            'CUDA_VISIBLE_DEVICES=' in argv and 'coarse1000_validation_v2.launcher' in argv and
            str(job) in argv and '--token' in argv and '--approval' in argv,
            'Validation contract job/launch identity differs')
    try:token=argv[argv.index('--token')+1];approval=argv[argv.index('--approval')+1]
    except (ValueError,IndexError) as exc:raise RuntimeError('Contract approval identity missing') from exc
    require(approval==str(attempt/'kernel_approved.json') and
            read_json(attempt/'kernel_approved.json').get('token')==token, 'Contract approval differs')
    from moe_am import guard
    from moe_am.coarse1000_layer1_authorization import _kernel
    guard.verify_limits(read_json(attempt/'applied_limits.json'),False)
    _kernel(read_json(attempt/'kernel_limits.json'),guard.DEVICES)
    return data


def run_contract(mode):
    from moe_am.history_prediction import configure
    from moe_am.cpu_incremental_cpu_guard import cpu_monitor_type
    from moe_am.c4_guarded_docker_v1 import run_cpu_container
    from moe_am.speculating_experts import usable
    with study.controller_lock():
        config,path=prepare(mode)
        receipt=BASE/('contracts_receipt_'+config['identity']+'.json')
        if receipt.exists():return verify_contract(config)
        with study.guarded() as guard:
            cls=cpu_monitor_type(study.monitor_type(guard.GammaBudgetMonitor))
            with cls(output=study.ROOT,execution=study.EX,poll=1) as monitor:
                configure(monitor,study.ROOT,study.MODEL)
                phase=study.ROOT/'validation_v2'/mode
                job=make_job(config,monitor.path,phase=phase)
                job_path=study.EX/'jobs'/('validation_contract_'+uuid.uuid4().hex+'.json')
                study.budget(65536);atomic_json(job_path,job)
                argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
                      'CUDA_VISIBLE_DEVICES=','python3','-m','coarse1000_validation_v2.launcher',
                      'contract-worker','--job',str(job_path),'--config',str(path)]
                attempt=run_cpu_container(monitor,argv,label='coarse1000-validation-v2-contracts')
        require(usable(attempt,False) and read_json(attempt/'complete.json').get('passed') is True,
                'Validation contract owner failed or release unknown')
        verify_snapshot(config,path)
        proof=BASE/('contracts_proof_'+config['identity']+'.json')
        require(proof.is_file() and read_json(proof).get('passed') is True,'Contract proof absent')
        data={'passed':True,'identity':config['identity'],'attempt':str(attempt),
              'proof_sha256':sha_file(proof),'terminal_sha256':sha_file(attempt/'terminal.json'),
              'release_sha256':sha_file(attempt/'release.json'),
              'complete_sha256':sha_file(attempt/'complete.json'),'launch_sha256':sha_file(attempt/'launch.json'),
              'applied_limits_sha256':sha_file(attempt/'applied_limits.json'),
              'kernel_limits_sha256':sha_file(attempt/'kernel_limits.json'),
              'approval_sha256':sha_file(attempt/'kernel_approved.json'),
              'log_sha256':sha_file(attempt/'worker.log'),'job_path':str(job_path),
              'job_sha256':sha_file(job_path),'at':now()}
        require(not receipt.exists() and not receipt.is_symlink(),'Contract receipt already exists')
        study.budget(65536);atomic_json(receipt,data)
        return verify_contract(config)


def _verify_sealed(config,phase,ipc,guard):
    """Read back the independently sealed peers and their request outputs."""
    from .supervisor import check_peers
    phase=Path(phase);path=phase/'owner_complete.json'
    require(not path.is_symlink() and path.is_file(),'Owner completion proof missing')
    value=read_json(path);ids=[r['id'] for r in ipc.rows]
    require(value.get('schema')=='coarse1000-validation-owner-v2' and value.get('passed') is True and
            value.get('identity')==config['identity'] and value.get('mode')==config['mode'] and
            value.get('ordered_ids')==ids and value.get('gpu_release_verified') is True,
            'Owner completion identity differs')
    cpu,gpu=ipc.receipts(config['identity'])
    check_peers(cpu,gpu,identity=config['identity'],mode=config['mode'],ids=ids)
    for role in ('cpu','gpu'):
        proof=phase/(role+'_complete.json')
        require(not proof.is_symlink() and proof.is_file() and
                value.get('peer_sha256',{}).get(role)==sha_file(proof), 'Peer proof changed')
    guard();require(ipc.verify_outputs(cpu,gpu,config['identity'],ids) is True,'Peer output changed')
    return True


def _verify_recovered(config,phase):
    """Require the post-exit global-lock recovery evidence, not just a peer marker."""
    verify_snapshot(config,BASE/('config_'+config['identity']+'.json'))
    verify_contract(config)
    phase=Path(phase);path=phase/'recovery_complete.json'
    require(not path.is_symlink() and path.is_file(),'Smoke release recovery is missing')
    proof=read_json(path);owner=phase/'owner_complete.json'
    require(proof.get('passed') is True and proof.get('identity')==config['identity'] and
            not owner.is_symlink() and owner.is_file() and proof.get('owner_sha256')==sha_file(owner),
            'Recovered validation identity differs')
    for field,hash_field in (('archived','archived_sha256'),('evidence','evidence_sha256')):
        item=Path(proof.get(field,''))
        require(not item.is_symlink() and item.is_file() and
                item.resolve().is_relative_to((study.EX/'recovery').resolve()) and
                sha_file(item)==proof.get(hash_field), 'Recovered release evidence changed')
    marker=read_json(proof['archived']);evidence=read_json(proof['evidence'])
    require(marker.get('schema')=='coarse1000-dual-intent-v1' and
            marker.get('identity')==config['identity'] and
            evidence.get('schema')=='coarse1000-dual-recovery-proof-v1' and
            evidence.get('identity')==config['identity'] and evidence.get('mode')=='sealed_success' and
            evidence.get('marker_sha256')==proof['archived_sha256'] and
            evidence.get('original_marker')==proof['archived'], 'Recovery evidence is not bound to this intent')
    sealed=read_json(owner);owners=sealed.get('owners',{})
    require(isinstance(owners,dict) and set(owners)=={'cpu','gpu'}, 'Sealed owners missing')
    for kind in ('cpu','gpu'):
        wanted={k:owners[kind].get(k) for k in ('name','attempt_tag','container_id')}
        require(all(marker.get('owners',{}).get(kind,{}).get(k)==v for k,v in wanted.items()) and
                evidence.get('owners',{}).get(kind)==wanted, 'Recovered owner identity differs')
    return proof


def run_dual(mode):
    """Real dual owners; incomplete cleanup leaves the existing inflight barrier."""
    from moe_am import gamma_async_guard as original
    from moe_am.c4_guarded_docker_v1 import DeferredSignals
    from moe_am.coarse1000_layer1_docker_adapter import (DockerOwner,build_commands,
        global_experiment_lock,validate_ipc_directory)
    from moe_am.coarse1000_layer1_dual_intent import DualIntent
    from moe_am.coarse1000_layer1_recovery_probe import RecoveryProbe
    from moe_am.coarse1000_layer1_dual_recovery import _recover
    from moe_am.history_prediction import configure
    from moe_am.coarse1000_layer1_eval_worker import order_validation
    from .ipc_adapter import ValidationIPC
    from .producer import ordered_rows
    from .seal import make_sealer,publish
    from .supervisor import supervise

    require(mode in ('smoke','full'),'Unknown validation mode')
    with study.controller_lock():
        config,config_path=prepare(mode);verify_contract(config)
        if mode=='full':
            smoke=ident.current_config('smoke')
            _verify_recovered(smoke,study.ROOT/'validation_v2'/'smoke')
        phase=study.ROOT/'validation_v2'/mode
        require(not (phase/'owner_complete.json').exists(), 'Existing validation proof requires readback')
        source=read_json(study.preflight.VALIDATION)
        rows=ordered_rows(source,mode=mode,smoke_ids=config['smoke_ids'])
        require(len(rows)==(2 if mode=='smoke' else 80), 'Validation source count differs')
        with study.guarded() as guard:
            with study.monitor_type(guard.GammaBudgetMonitor)(output=study.ROOT,execution=study.EX,poll=1) as monitor:
                configure(monitor,study.ROOT,study.MODEL)
                run_id=uuid.uuid4().hex
                attempt=monitor.directory/'attempts'/('coarse1000-validation-v2_'+run_id)
                job_path=study.EX/'jobs'/('validation_v2_'+run_id+'.json')
                study.budget(65536);attempt.mkdir(parents=True,exist_ok=False)
                job=make_job(config,monitor.path,phase=phase);atomic_json(job_path,job)
                ipc_dir=Path(tempfile.mkdtemp(prefix='moe-am-validation-v2-',dir='/dev/shm'))
                validate_ipc_directory(ipc_dir)
                allowed=lambda:guard.guard.running_allowed(monitor.state)
                def check():
                    require(allowed() is True,'Platform state unavailable or busy')
                    study.budget()
                def snapshot(identity):
                    try:return identity==config['identity'] and verify_snapshot(config,config_path) is True
                    except (OSError,ValueError,RuntimeError):return False
                original._assert_no_inflight(study.EX)
                cpu_tag,gpu_tag,cpu_token,gpu_token=[uuid.uuid4().hex for _ in range(4)]
                cpu_name='moe-am-cpu-'+cpu_tag;gpu_name='moe-am-gpu-'+gpu_tag
                cpu_approval=attempt/'cpu_approval.json';gpu_approval=attempt/'gpu_approval.json'
                cpu_argv=['python3','-m','coarse1000_validation_v2.worker','--job',str(job_path),
                          '--config',str(config_path),'--role','cpu']
                gpu_argv=['python3','-m','coarse1000_validation_v2.worker','--job',str(job_path),
                          '--config',str(config_path),'--role','gpu','--host-approval',str(gpu_approval),
                          '--approval-token',gpu_token,'--attempt-tag',gpu_tag]
                gpu_cmd,cpu_cmd=build_commands(monitor,gpu_argv,cpu_argv,
                    gpu_name=gpu_name,gpu_tag=gpu_tag,gpu_token=gpu_token,gpu_approval=gpu_approval,
                    cpu_name=cpu_name,cpu_tag=cpu_tag,cpu_token=cpu_token,cpu_approval=cpu_approval,
                    ipc_directory=ipc_dir)
                ledger=DualIntent(study.EX,identity=config['identity'],cpu_name=cpu_name,cpu_tag=cpu_tag,
                                  gpu_name=gpu_name,gpu_tag=gpu_tag)
                class CoordinatedIPC(ValidationIPC):
                    def prepare(self,identity):
                        self.guard();ledger.begin();self.guard();super().prepare(identity)
                ipc=CoordinatedIPC(directory=ipc_dir,root=study.ROOT,phase=phase,rows=rows,
                    manifest_sha256=config['validation_manifest_sha256'],guard_callback=check,mode=mode)
                atomic_json(attempt/'launch.json',{'schema':'coarse1000-validation-launch-v2',
                    'identity':config['identity'],'mode':mode,'job_path':str(job_path),
                    'job_sha256':sha_file(job_path),'config_sha256':sha_file(config_path),
                    'ipc_dir':str(ipc_dir),'automatic_resume':False,'at':now()})
                succeeded=False
                try:
                    with (attempt/'workers.log').open('wb') as log, DeferredSignals() as signals:
                        cpu=DockerOwner(name=cpu_name,tag=cpu_tag,token=cpu_token,command=cpu_cmd,
                            approval=cpu_approval,gpu=False,signals=signals,intent=ledger.record,log=log,allowed=allowed)
                        gpu=DockerOwner(name=gpu_name,tag=gpu_tag,token=gpu_token,command=gpu_cmd,
                            approval=gpu_approval,gpu=True,signals=signals,intent=ledger.record,log=log,allowed=allowed,
                            approval_binding={'identity':config['identity'],'job_sha256':sha_file(job_path),
                                              'stage':'validation_evaluate'})
                        owners={'cpu':cpu,'gpu':gpu}
                        seal=make_sealer(root=study.ROOT,phase=phase,identity=config['identity'],mode=mode,
                            ids=[r['id'] for r in rows],owners=owners,ipc=ipc,snapshot=snapshot,
                            budget=study.budget,guard=check)
                        result=supervise(lock=global_experiment_lock(allowed),monitor=monitor,allowed=allowed,
                            cpu=cpu,gpu=gpu,ipc=ipc,identity=config['identity'],mode=mode,
                            ids=[r['id'] for r in rows],budget=study.budget,snapshot=snapshot,seal=seal)
                    require(result.get('passed') is True and _verify_sealed(config,phase,ipc,check),
                            'Dual validation was not sealed')
                    # Reinspect exact owners under the original global GPU lock.
                    # The strict recovery primitive archives its own intent and
                    # refuses uncertain exit, stale platform or changed proof.
                    marker=ledger.snapshot();marker_sha=sha_file(ledger.path)
                    expected={k:{field:marker['owners'][k].get(field) for field in
                                    ('name','attempt_tag','container_id')} for k in ('cpu','gpu')}
                    recovery=study.EX/'recovery';study.budget(65536);recovery.mkdir(parents=True,exist_ok=True)
                    probe=RecoveryProbe(marker=marker,guard=check)
                    recovered=_recover(execution=study.EX,recovery_dir=recovery,identity=config['identity'],
                        expected_owners=expected,expected_marker_sha256=marker_sha,
                        lock=global_experiment_lock(allowed),allowed=allowed,budget=study.budget,
                        verify_current=probe,mode='sealed_success',
                        verify_sealed=lambda identity,_sha:identity==config['identity'] and
                            snapshot(identity) and _verify_sealed(config,phase,ipc,check))
                    require(isinstance(recovered,dict) and recovered.get('passed') is True,
                            'Dual owner recovery not verified')
                    data={'passed':True,'identity':config['identity'],'mode':mode,
                          'owner_sha256':sha_file(phase/'owner_complete.json'),
                          'archived':recovered['archived'],'archived_sha256':sha_file(recovered['archived']),
                          'evidence':recovered['evidence'],'evidence_sha256':sha_file(recovered['evidence'])}
                    publish(phase/'recovery_complete.json',data,budget=study.budget,guard=check)
                    _verify_recovered(config,phase);succeeded=True
                    return data
                finally:
                    # Preserve the private nonce/socket and inflight evidence on
                    # failure; remove only after independently verified release.
                    if succeeded:
                        validate_ipc_directory(ipc_dir);shutil.rmtree(ipc_dir)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('contracts-smoke','contracts-full','smoke','full','contract-worker'))
    parser.add_argument('--job');parser.add_argument('--config')
    args=parser.parse_args()
    if args.command=='contract-worker':
        require(args.job and args.config,'CPU contract job and config required')
        config=read_json(args.config);job=read_json(args.job)
        run_contract_worker(job,config,args.config)
    elif args.command.startswith('contracts-'):
        require(args.job is None and args.config is None,'Unexpected worker args')
        print(json.dumps(run_contract(args.command.removeprefix('contracts-')),sort_keys=True),flush=True)
    else:
        require(args.job is None and args.config is None,'Unexpected worker args')
        print(json.dumps(run_dual(args.command),sort_keys=True),flush=True)


if __name__=='__main__':main()
