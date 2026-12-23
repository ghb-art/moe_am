"""Isolated authenticated CPU/GPU validation owner for the sampled bank.

No GPU action on import.  Owner completion is distinct from peer completion;
interrupted or unverified owners retain their recovery barrier.
"""
from __future__ import annotations
import argparse, csv, fcntl, gzip, hashlib, json, os, re, shutil, socket, tempfile, uuid
from contextlib import contextmanager
from pathlib import Path
from moe_am.common import atomic_json, check_lease, digest, now, read_json, sha_file
from coarse1000_sampled_v1 import downstream, runtime, selection_provider

ROOT=runtime.ROOT
EX=runtime.EXECUTION
BASE=EX/'validation'


def require(ok, message):
    if not ok: raise RuntimeError(message)


def values_owner():
    info=downstream.selection_inputs(selection_provider); config=downstream.values_config(info)
    owner=ROOT/'supplement/values_owner.json'; result=ROOT/'supplement/values_result.json'
    require(not owner.is_symlink() and owner.is_file() and not result.is_symlink() and result.is_file(),
            'Verified values owner and result required')
    data=read_json(owner); proof=read_json(result)
    require(data.get('schema')=='sampled-values-owner-v1' and data.get('passed') is True
            and data.get('identity')==config['identity'] and data.get('result_sha256')==sha_file(result)
            and proof.get('passed') is True and proof.get('values_config')==config,
            'Values owner/result identity differs')
    owner_data=data.get('owner')
    require(isinstance(owner_data,dict) and owner_data.get('passed') is True,'Values owner proof missing')
    attempt=Path(owner_data.get('attempt',''))
    require(not attempt.is_symlink() and attempt.is_dir() and
            attempt.resolve().is_relative_to((EX/'guard/attempts').resolve()), 'Values attempt outside study')
    for name in ('terminal.json','release.json','complete.json'):
        file=attempt/name
        require(not file.is_symlink() and file.is_file() and sha_file(file)==owner_data.get(name+'_sha256'),
                'Values owner evidence differs: '+name)
    terminal,release,complete=(read_json(attempt/name) for name in ('terminal.json','release.json','complete.json'))
    require(type(terminal.get('ExitCode')) is int and terminal['ExitCode']==0 and terminal.get('Running') is False
            and type(terminal.get('Pid')) is int and terminal['Pid']==0 and terminal.get('OOMKilled') is False
            and release.get('released') is True and release.get('gpu_release',{}).get('verified') is True
            and complete.get('passed') is True and complete.get('business_revoked') is False
            and complete.get('GPU') is True, 'Values owner did not exit/release cleanly')
    return config


def current_config(mode):
    from moe_am import coarse_1000_layer1 as study, coarse1000_layer1_worker as old
    require(mode in ('smoke','full'),'Invalid validation phase')
    v=values_owner();source=selection_provider.read_config(); selection_provider.verify_selection_receipt(source)
    legacy=study.verify_config();checks=study.ROOT/'phases/smoke/checks.json'
    marker=read_json(study.ROOT/'phases/smoke/complete.json')
    require(marker['outputs'].get('phases/smoke/checks.json')==sha_file(checks),'Old smoke identity differs')
    smoke=read_json(checks);ids=[r['request_id'] for r in smoke['requests']]
    require(smoke.get('passed') is True and len(ids)==2 and len(set(ids))==2,'Old smoke IDs differ')
    manifest=sha_file(old.VALIDATION)
    require(manifest==legacy['input_manifest_sha256'][str(old.VALIDATION)],'Validation input changed')
    body={'schema':'sampled-validation-owner-v1','mode':mode,'selection_identity':source['identity'],
          'values_identity':v['identity'],'values_owner_sha256':sha_file(ROOT/'supplement/values_owner.json'),
          'validation_manifest_sha256':manifest,'smoke_ids':ids,
          'downstream_sha256':sha_file(downstream.__file__),'owner_sha256':sha_file(__file__)}
    return dict(body,identity=digest(body))


def verify_config(config):
    require(isinstance(config,dict) and config==current_config(config.get('mode')),'Validation identity changed')
    return True


def prepare(mode):
    config=current_config(mode); path=BASE/('config_'+config['identity']+'.json')
    runtime.budget(128<<10);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): require(not path.is_symlink() and read_json(path)==config,'Config collision')
    else: atomic_json(path,config)
    return config,path


def verify_snapshot(config,path):
    require(not Path(path).is_symlink() and Path(path).is_file() and read_json(path)==config,
            'Frozen validation config differs')
    return verify_config(config)


def make_job(config, lease, *, phase):
    return {'stage':'validation_evaluate','identity':config['identity'],'mode':config['mode'],
            'smoke_ids':config['smoke_ids'],'validation_manifest_sha256':config['validation_manifest_sha256'],
            'phase_directory':str(phase),'lease_path':str(lease)}


def validate_job(job,config):
    verify_config(config)
    require(job==make_job(config,job.get('lease_path'),phase=ROOT/'validation'/config['mode']),
            'Validation job differs')
    path=Path(job['lease_path'])
    require(not path.is_symlink() and path.is_file() and
            path.resolve().is_relative_to((EX/'guard/leases').resolve()),'Invalid lease owner')
    check_lease(str(path))


def worker(role,job,config,ipc):
    from coarse1000_validation_v2.worker import (verify_runtime,ready_publisher,
        verify_acknowledgments,verify_smoke_a0)
    from moe_am.coarse1000_layer1_eval_worker import _nonce,_canonical,_publish_once
    verify_runtime(role);validate_job(job,config)
    guard=lambda:check_lease(job['lease_path']);guard();runtime.budget(2<<20)
    secret,nonce_sha=_nonce(ipc);phase=Path(job['phase_directory']);out=phase/(role+'_complete.json')
    require(not out.exists() and not out.is_symlink(),'Existing peer result requires recovery')
    if role=='cpu':
        proof=downstream.serve_validation(selection_provider=selection_provider,
            values_identity=config['values_identity'],verify_owner=lambda:values_owner()['identity']==config['values_identity'],
            identity=config['identity'],secret=secret,ipc_directory=ipc,phase_directory=phase,mode=config['mode'],
            smoke_ids=config['smoke_ids'],guard=guard,budget=runtime.budget,
            announce_ready=ready_publisher(ipc,config['identity'],nonce_sha,guard))
        proof.update(stage='validation_evaluate_cpu',requests=proof['request_count'],unique_acked=proof['ack_count'],
                     nonce_sha256=nonce_sha,validation_manifest_sha256=config['validation_manifest_sha256'])
    else:
        from moe_am import coarse1000_layer1_worker as old
        from moe_am.coarse1000_layer1_producer import _checked_ready
        from coarse1000_validation_v2.producer import ordered_rows
        endpoint=_checked_ready(ipc,identity=config['identity'],nonce_sha=nonce_sha)
        _,validation=old.manifests();rows=ordered_rows(validation,mode=config['mode'],smoke_ids=config['smoke_ids'])
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as peer:
            peer.settimeout(1.0);guard();peer.connect(str(endpoint))
            native=downstream.run_validation_producer(validation=validation,mode=config['mode'],
                smoke_ids=config['smoke_ids'],lease=job['lease_path'],budget=runtime.budget,sock=peer,
                secret=secret,identity=config['identity'])
        acknowledged=verify_acknowledgments(rows,native['result'],identity=config['identity'],
                                             request_dir=phase/'requests',guard=guard)
        if config['mode']=='smoke': verify_smoke_a0(rows,acknowledged,guard)
        proof={'passed':True,'stage':'validation_evaluate_gpu','identity':config['identity'],'mode':config['mode'],
            'requests':len(rows),'ordered_ids':[r['id'] for r in rows],'request_count':len(rows),
            'completed':acknowledged,'ack_count':len(acknowledged),'unique_acked':len(acknowledged),
            'pending':0,'ack_after_seal':True,'validation_manifest_sha256':config['validation_manifest_sha256'],
            'nonce_sha256':nonce_sha,'raw_a0_persisted':False,'owner_release_verified':False,
            'smoke_a0_bitwise_verified':config['mode']=='smoke',
            'native_source_sha256':native['native_source_sha256'],'precision':native['precision'],
            'official_proof':native['official_proof'],'parameter_device_bytes':native['parameter_device_bytes']}
    verify_config(config);_publish_once(out,_canonical(proof),guard=guard,budget=runtime.budget)
    return proof


def _verify_sealed(config,phase,ipc,guard):
    """Read back the independently sealed peers and their request outputs."""
    from coarse1000_validation_v2.supervisor import check_peers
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
    phase=Path(phase);path=phase/'recovery_complete.json'
    require(not path.is_symlink() and path.is_file(),'Smoke release recovery is missing')
    proof=read_json(path);owner=phase/'owner_complete.json'
    require(proof.get('passed') is True and proof.get('identity')==config['identity'] and
            not owner.is_symlink() and owner.is_file() and proof.get('owner_sha256')==sha_file(owner),
            'Recovered validation identity differs')
    for field,hash_field in (('archived','archived_sha256'),('evidence','evidence_sha256')):
        item=Path(proof.get(field,''))
        require(not item.is_symlink() and item.is_file() and
                item.resolve().is_relative_to((EX/'recovery').resolve()) and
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



@contextmanager
def controller_lock():
    """Serialize controllers for this new study only."""
    runtime.budget(0);EX.mkdir(parents=True,exist_ok=True)
    path=EX/'validation_controller.lock'
    fd=os.open(path,os.O_CREAT|os.O_WRONLY|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try: yield
        finally: fcntl.flock(handle,fcntl.LOCK_UN)

def run_validation(mode):
    """Real dual owners; incomplete cleanup leaves the existing inflight barrier."""
    from moe_am import gamma_async_guard as original
    from moe_am import coarse_1000_layer1 as study
    from moe_am.c4_guarded_docker_v1 import DeferredSignals
    from moe_am.coarse1000_layer1_docker_adapter import (DockerOwner,build_commands,
        global_experiment_lock,validate_ipc_directory)
    from moe_am.coarse1000_layer1_dual_intent import DualIntent
    from moe_am.coarse1000_layer1_recovery_probe import RecoveryProbe
    from moe_am.coarse1000_layer1_dual_recovery import _recover
    from moe_am.history_prediction import configure
    from moe_am.coarse1000_layer1_eval_worker import order_validation
    from coarse1000_validation_v2.ipc_adapter import ValidationIPC
    from coarse1000_validation_v2.producer import ordered_rows
    from coarse1000_validation_v2.seal import make_sealer,publish
    from coarse1000_validation_v2.supervisor import supervise

    require(mode in ('smoke','full'),'Unknown validation mode')
    with controller_lock():
        from moe_am import coarse1000_layer1_worker as old, coarse_1000_layer1 as study
        config,config_path=prepare(mode)
        if mode=='full':
            smoke=current_config('smoke')
            _verify_recovered(smoke,ROOT/'validation'/'smoke')
        phase=ROOT/'validation'/mode
        if (phase/'owner_complete.json').exists():
            guard=lambda:runtime.budget(0)
            _verified_peers(config,guard=guard)
            return _verify_recovered(config,phase)
        source=read_json(old.VALIDATION)
        rows=ordered_rows(source,mode=mode,smoke_ids=config['smoke_ids'])
        require(len(rows)==(2 if mode=='smoke' else 80), 'Validation source count differs')
        with runtime.guarded() as guard:
            with runtime.monitor_type(guard)(output=ROOT,execution=EX,poll=1) as monitor:
                configure(monitor,ROOT,study.MODEL)
                run_id=uuid.uuid4().hex
                attempt=monitor.directory/'attempts'/('coarse1000-sampled-validation_'+run_id)
                job_path=EX/'jobs'/('sampled_validation_'+run_id+'.json')
                runtime.budget(65536);attempt.mkdir(parents=True,exist_ok=False)
                job=make_job(config,monitor.path,phase=phase);atomic_json(job_path,job)
                ipc_dir=Path(tempfile.mkdtemp(prefix='moe-am-validation-v2-',dir='/dev/shm'))
                validate_ipc_directory(ipc_dir)
                allowed=lambda:guard.guard.running_allowed(monitor.state)
                def check():
                    require(allowed() is True,'Platform state unavailable or busy')
                    runtime.budget()
                def snapshot(identity):
                    try:return identity==config['identity'] and verify_snapshot(config,config_path) is True
                    except (OSError,ValueError,RuntimeError):return False
                original._assert_no_inflight(EX)
                cpu_tag,gpu_tag,cpu_token,gpu_token=[uuid.uuid4().hex for _ in range(4)]
                cpu_name='moe-am-cpu-'+cpu_tag;gpu_name='moe-am-gpu-'+gpu_tag
                cpu_approval=attempt/'cpu_approval.json';gpu_approval=attempt/'gpu_approval.json'
                cpu_argv=['python3','-m','coarse1000_sampled_v1.validation_owner','--job',str(job_path),
                          '--config',str(config_path),'--role','cpu']
                gpu_argv=['python3','-m','coarse1000_sampled_v1.validation_owner','--job',str(job_path),
                          '--config',str(config_path),'--role','gpu','--host-approval',str(gpu_approval),
                          '--approval-token',gpu_token,'--attempt-tag',gpu_tag]
                gpu_cmd,cpu_cmd=build_commands(monitor,gpu_argv,cpu_argv,
                    gpu_name=gpu_name,gpu_tag=gpu_tag,gpu_token=gpu_token,gpu_approval=gpu_approval,
                    cpu_name=cpu_name,cpu_tag=cpu_tag,cpu_token=cpu_token,cpu_approval=cpu_approval,
                    ipc_directory=ipc_dir)
                ledger=DualIntent(EX,identity=config['identity'],cpu_name=cpu_name,cpu_tag=cpu_tag,
                                  gpu_name=gpu_name,gpu_tag=gpu_tag)
                class CoordinatedIPC(ValidationIPC):
                    def prepare(self,identity):
                        self.guard();ledger.begin();self.guard();super().prepare(identity)
                ipc=CoordinatedIPC(directory=ipc_dir,root=ROOT,phase=phase,rows=rows,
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
                        seal=make_sealer(root=ROOT,phase=phase,identity=config['identity'],mode=mode,
                            ids=[r['id'] for r in rows],owners=owners,ipc=ipc,snapshot=snapshot,
                            budget=runtime.budget,guard=check)
                        result=supervise(lock=global_experiment_lock(allowed),monitor=monitor,allowed=allowed,
                            cpu=cpu,gpu=gpu,ipc=ipc,identity=config['identity'],mode=mode,
                            ids=[r['id'] for r in rows],budget=runtime.budget,snapshot=snapshot,seal=seal)
                    require(result.get('passed') is True and _verify_sealed(config,phase,ipc,check),
                            'Dual validation was not sealed')
                    # Reinspect exact owners under the original global GPU lock.
                    # The strict recovery primitive archives its own intent and
                    # refuses uncertain exit, stale platform or changed proof.
                    marker=ledger.snapshot();marker_sha=sha_file(ledger.path)
                    expected={k:{field:marker['owners'][k].get(field) for field in
                                    ('name','attempt_tag','container_id')} for k in ('cpu','gpu')}
                    recovery=EX/'recovery';runtime.budget(65536);recovery.mkdir(parents=True,exist_ok=True)
                    probe=RecoveryProbe(marker=marker,guard=check)
                    recovered=_recover(execution=EX,recovery_dir=recovery,identity=config['identity'],
                        expected_owners=expected,expected_marker_sha256=marker_sha,
                        lock=global_experiment_lock(allowed),allowed=allowed,budget=runtime.budget,
                        verify_current=probe,mode='sealed_success',
                        verify_sealed=lambda identity,_sha:identity==config['identity'] and
                            snapshot(identity) and _verify_sealed(config,phase,ipc,check))
                    require(isinstance(recovered,dict) and recovered.get('passed') is True,
                            'Dual owner recovery not verified')
                    data={'passed':True,'identity':config['identity'],'mode':mode,
                          'owner_sha256':sha_file(phase/'owner_complete.json'),
                          'archived':recovered['archived'],'archived_sha256':sha_file(recovered['archived']),
                          'evidence':recovered['evidence'],'evidence_sha256':sha_file(recovered['evidence'])}
                    publish(phase/'recovery_complete.json',data,budget=runtime.budget,guard=check)
                    _verify_recovered(config,phase);succeeded=True
                    return data
                finally:
                    # Preserve the private nonce/socket and inflight evidence on
                    # failure; remove only after independently verified release.
                    if succeeded:
                        validate_ipc_directory(ipc_dir);shutil.rmtree(ipc_dir)



def _verified_peers(config, *, guard):
    """Recheck both released owners and every bound result before any CSV read."""
    from coarse1000_validation_v2.ipc_adapter import _file, source_token_hash
    from coarse1000_validation_v2.producer import ordered_rows
    from coarse1000_validation_v2.supervisor import check_peers
    from moe_am import coarse1000_layer1_worker as old
    from coarse1000_validation_v2.report import ARMS
    root=ROOT.resolve(strict=True);phase=root/'validation'/config['mode']
    _verify_recovered(config, phase)
    owner=read_json(phase/'owner_complete.json');cpu_path=phase/'cpu_complete.json';gpu_path=phase/'gpu_complete.json'
    for role,path in (('cpu',cpu_path),('gpu',gpu_path)):
        require(not path.is_symlink() and path.is_file() and owner.get('peer_sha256',{}).get(role)==sha_file(path),
                'Peer proof differs: '+role)
    cpu,gpu=read_json(cpu_path),read_json(gpu_path)
    source=read_json(old.VALIDATION)
    rows=ordered_rows(source,mode=config['mode'],smoke_ids=config['smoke_ids'])
    ids=[r['id'] for r in rows];check_peers(cpu,gpu,identity=config['identity'],mode=config['mode'],ids=ids)
    require(owner.get('schema')=='coarse1000-validation-owner-v2' and owner.get('passed') is True
            and owner.get('identity')==config['identity'] and owner.get('mode')==config['mode']
            and owner.get('ordered_ids')==ids and owner.get('gpu_release_verified') is True,
            'Owner completion differs')
    require(cpu.get('validation_manifest_sha256')==gpu.get('validation_manifest_sha256')==config['validation_manifest_sha256']
            and isinstance(cpu.get('nonce_sha256'),str) and cpu['nonce_sha256']==gpu.get('nonce_sha256'),
            'Peer source or nonce differs')
    outputs=cpu.get('outputs');completed=gpu.get('completed')
    require(isinstance(outputs,dict) and isinstance(completed,list) and len(completed)==len(rows),
            'Incomplete peer artifacts')
    prefix=phase.relative_to(root).as_posix()+'/'
    names=[prefix+'requests/'+hashlib.sha256(row['id'].encode()).hexdigest()[:24]+'.json.gz' for row in rows]
    fixed=({prefix+n for n in ('by_request_layer.csv.gz','by_request.csv.gz','summary.csv','paired.csv')}
           if config['mode']=='full' else {prefix+'scalar_oracle.json'})
    require(len(set(names))==len(names) and set(outputs)==set(names)|fixed,'Output inventory differs')
    for name in sorted(fixed): _file(root,name,outputs[name],guard)
    oracle=None
    if config['mode']=='smoke':
        oracle=read_json(root/(prefix+'scalar_oracle.json'))
        expected={(arm,row['id'],step,target) for arm in ARMS for row in rows
                  for step in (0,1) if step<row['n_decode'] for target in (1,12,26)}
        events=oracle.get('events') if isinstance(oracle,dict) else None
        require(isinstance(events,list) and all(isinstance(e,dict) for e in events),'Oracle events absent')
        actual={(e.get('arm'),e.get('request_id'),e.get('decode_step'),e.get('target_layer')) for e in events}
        require(cpu.get('smoke_prediction_oracle_verified') is True
                and oracle.get('schema')=='coarse1000-validation-scalar-oracle-v1'
                and oracle.get('passed') is True and oracle.get('scope_complete') is True
                and oracle.get('failed_events')==0 and oracle.get('checked_events')==len(expected)
                and oracle.get('expected_events')==len(expected) and len(events)==len(actual) and actual==expected
                and all(e.get('passed') is True and isinstance(e.get('checks'),dict) and
                        all(e['checks'].get(k) is True for k in ('candidate','source','fallback','state_bits','top6_set'))
                        for e in events), 'Smoke predictor oracle differs')
    for index,(row,record,name) in enumerate(zip(rows,completed,names,strict=True)):
        guard()
        require(record.get('request_id')==row['id'] and record.get('source_trace_sha256')==row['trace_sha256']
                and record.get('n_decode')==row['n_decode'] and record.get('cpu_request_receipt_sha256')==outputs[name]
                and record.get('input_token_sha256')==source_token_hash(row,guard)
                and isinstance(record.get('transient_a0_sha256'),str)
                and re.fullmatch('[0-9a-f]{64}',record['transient_a0_sha256']), 'GPU request differs')
        path=_file(root,name,outputs[name],guard)
        with gzip.open(path,'rb') as source_file: raw=source_file.read((2<<20)+1)
        require(len(raw)<=2<<20,'Request proof too large')
        doc=json.loads(raw);summary=doc.get('summary',{})
        require(doc.get('schema')=='coarse1000-validation-request-v1' and doc.get('identity')==config['identity']
                and doc.get('stream_index')==index and summary.get('request_id')==row['id']
                and summary.get('category')==row['category'] and summary.get('source_trace_sha256')==row['trace_sha256']
                and summary.get('transient_a0_sha256')==record['transient_a0_sha256'], 'CPU request differs')
    return cpu,gpu,phase,oracle



def report_worker(lease):
    """Bounded CPU reporting worker; consumes only fully recovered peers."""
    from coarse1000_validation_v2.worker import verify_runtime
    from coarse1000_validation_v2.report import _rows
    from coarse1000_validation_v2.seal import publish
    verify_runtime('cpu');check_lease(lease)
    guard=lambda:check_lease(lease)
    config=current_config('full');smoke=current_config('smoke')
    cpu,gpu,phase,_=_verified_peers(config,guard=guard)
    smoke_cpu,smoke_gpu,_,oracle=_verified_peers(smoke,guard=guard)
    selected=selection_provider.verify_selection_receipt(selection_provider.read_config())
    selection=read_json(selected['selection_path'])
    coverage_path=selection_provider.RESULT/'coverage.json.gz'
    require(sha_file(coverage_path)==selected['coverage_sha256'],'Coverage changed')
    with gzip.open(coverage_path,'rt',encoding='utf-8') as source:coverage=json.load(source)
    summaries=_rows(phase/'summary.csv');paired=_rows(phase/'paired.csv')
    text=downstream.render_report(selection,coverage,cpu,smoke_cpu,smoke_gpu,oracle,
                                 summaries,paired,runtime.budget())
    text+='\n复现：`python3 -m coarse1000_sampled_v1 run`。\n'
    target=ROOT/'report/RESULTS.zh.md';proof=ROOT/'report/worker_complete.json'
    guard();runtime.budget(len(text.encode())+65536);target.parent.mkdir(parents=True,exist_ok=True)
    require(not target.exists() and not target.is_symlink() and not proof.exists(), 'Report requires recovery')
    fd,name=tempfile.mkstemp(prefix='.report-',dir=target.parent)
    try:
        with os.fdopen(fd,'wb') as out:out.write(text.encode());out.flush();os.fsync(out.fileno())
        guard();os.link(name,target,follow_symlinks=False)
    finally:os.unlink(name)
    value={'passed':True,'identity':config['identity'],'report_sha256':sha_file(target),
           'full_owner_sha256':sha_file(phase/'owner_complete.json'),
           'full_recovery_sha256':sha_file(phase/'recovery_complete.json')}
    publish(proof,value,budget=runtime.budget,guard=guard)
    return value


def report():
    """Start the isolated CPU report worker, then verify its released owner."""
    config=current_config('full');guard=lambda:runtime.budget(0)
    _verified_peers(config,guard=guard);_verified_peers(current_config('smoke'),guard=guard)
    target=ROOT/'report/RESULTS.zh.md';proof=ROOT/'report/worker_complete.json';receipt=ROOT/'report/owner_receipt.json'
    if receipt.exists():
        doc=read_json(receipt);attempt=Path(doc.get('attempt',''))
        require(doc.get('passed') is True and doc.get('identity')==config['identity']
            and doc.get('proof_sha256')==sha_file(proof) and read_json(proof).get('report_sha256')==sha_file(target),
            'Existing report proof differs')
        from moe_am.speculating_experts import usable
        require(not attempt.is_symlink() and attempt.is_dir() and
                attempt.resolve().is_relative_to((EX/'guard/attempts').resolve()) and usable(attempt,False),
                'Report owner not released')
        for name in ('terminal.json','release.json','complete.json'):
            require(sha_file(attempt/name)==doc.get(name+'_sha256'),'Report owner evidence changed')
        complete=read_json(attempt/'complete.json')
        require(complete.get('passed') is True and complete.get('GPU') is False and
                complete.get('business_revoked') is False,'Report completion differs')
        return doc
    require(not target.exists() and not proof.exists(), 'Unsealed report requires inspection')
    attempt=runtime.run_cpu(lambda lease:['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1',
        'MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','python3','-m','coarse1000_sampled_v1.validation_owner',
        '--report-worker','--lease',lease],label='sampled-report')
    result=read_json(proof);require(result.get('passed') is True and result.get('identity')==config['identity']
        and result.get('report_sha256')==sha_file(target),'Report proof differs')
    complete=read_json(attempt/'complete.json')
    require(complete.get('passed') is True and complete.get('GPU') is False and
            complete.get('business_revoked') is False,'Report completion differs')
    record={'passed':True,'identity':config['identity'],'attempt':str(attempt),'proof_sha256':sha_file(proof),
            **{name+'_sha256':sha_file(attempt/name) for name in ('terminal.json','release.json','complete.json')}}
    from coarse1000_validation_v2.seal import publish
    publish(receipt,record,budget=runtime.budget,guard=guard)
    return record


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--report-worker',action='store_true');parser.add_argument('--lease')
    parser.add_argument('--job');parser.add_argument('--config')
    parser.add_argument('--role',choices=('cpu','gpu'))
    parser.add_argument('--ipc-dir',default='/run/moe-am-ipc')
    parser.add_argument('--host-approval');parser.add_argument('--approval-token');parser.add_argument('--attempt-tag')
    args=parser.parse_args()
    if args.report_worker:
        require(bool(args.lease),'Report worker lease required');report_worker(args.lease);return
    require(all((args.job,args.config,args.role)),'Worker arguments required')
    job=read_json(args.job);config=read_json(args.config)
    verify_snapshot(config,args.config);validate_job(job,config)
    from moe_am.coarse1000_layer1_eval_worker import _private_ipc_directory
    ipc=_private_ipc_directory(args.ipc_dir)
    if args.role=='gpu':
        from moe_am.coarse1000_layer1_producer import verify_host_approval
        require(all((args.host_approval,args.approval_token,args.attempt_tag)),'Missing GPU approval')
        verify_host_approval(job,args.job,args.host_approval,args.approval_token,args.attempt_tag,execution_root=EX)
    worker(args.role,job,config,ipc)


if __name__=='__main__':main()
