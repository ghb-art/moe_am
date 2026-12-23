"""Durable, business-priority controller for the no-extra-storage study."""
from __future__ import annotations
import argparse
import fcntl
import json
from pathlib import Path
import signal
import subprocess
import time

from .common import atomic_json,now,read_json,sha_file
from .full_trace_precheck import OLD,NEW,LIMIT
from .guard import retry_container
from .history_common import MODEL_PATH,MODEL_REVISION
from .history_prediction import configure
from .history_v2_budget import v2_budget
from .joint_guard import Monitor
from .noextra_audit import ROOT
from .pipeline import save_job


def status(root,monitor=None,**data):
    payload={'registry':'local-cross-layer-noextra-v1','updated_at':now(),**data}
    if monitor is not None:payload['lease_path']=str(monitor.path)
    atomic_json(root/'status.json',payload);print(json.dumps(data,ensure_ascii=False),flush=True)


def job_path(root,monitor,namespace,mode,**kwargs):
    job={'mode':mode,'source_dir':str(OLD.resolve()),'output_dir':str(root),
         'source_precheck_path':str((NEW/'precheck.json').resolve()),'precheck_path':str((NEW/'precheck.json').resolve()),
         'model_path':str(MODEL_PATH.resolve()),'model_key':'deepseek','revision':MODEL_REVISION,
         'lease_path':str(monitor.path),'seed':17,'result_limit_bytes':LIMIT,
         'gpu_memory_gib':34,'cpu_memory_gib':48}
    job.update(kwargs);name=namespace+'_'+mode
    if 'version' in kwargs:name+='_'+str(kwargs['version'])
    if 'versions' in kwargs:name+='_'+'-'.join(kwargs['versions'])
    if 'request_index' in kwargs:name+='_'+str(kwargs['request_index'])
    if 'trial_set' in kwargs:name+='_'+str(kwargs['trial_set'])
    if 'repeat_target' in kwargs:name+='_'+str(kwargs['repeat_target'])
    path=root/'jobs'/(name+'.json');path.parent.mkdir(parents=True,exist_ok=True);save_job(path,job);return path


def _safe_sha(folder,name,expected):
    path=(folder/name).resolve()
    if not path.is_relative_to(folder.resolve()) or not path.is_file() or sha_file(path)!=expected:
        raise ValueError('Committed stage artifact changed: '+str(folder/name))


def _validate_receipt(path,result):
    folder=path.parent
    for name,expected in result.get('outputs',{}).items():_safe_sha(folder,name,expected)
    for name,expected in result.get('request_receipts',{}).items():
        child=folder/'requests'/name
        receipt=child/('capture.complete.json' if (child/'capture.complete.json').exists() else 'complete.json')
        if not receipt.is_file() or sha_file(receipt)!=expected:raise ValueError('Request receipt changed: '+str(receipt))
        item=read_json(receipt)
        if not item.get('passed'):raise ValueError('Request receipt did not pass')
        if item.get('events_sha256'):
            name='events.jsonl.gz' if (child/'events.jsonl.gz').exists() else 'events.csv'
            _safe_sha(child,name,item['events_sha256'])
        for name,field in (('storage_inventory.json','storage_sha256'),('rss_pss_samples.json','rss_pss_sha256')):
            if item.get(field):_safe_sha(child,name,item[field])
        for name,wanted in item.get('outputs',{}).items():_safe_sha(child,name,wanted)
    for name,expected in result.get('trials_sha256',{}).items():_safe_sha(folder/'trials',name,expected)
    for name,expected in result.get('group_receipts_sha256',{}).items():_safe_sha(folder/'groups',name,expected)
    if result.get('latency_sha256'):_safe_sha(folder,'request_latency.csv',result['latency_sha256'])
    for name,field in (('events.csv','events_sha256'),('storage_inventory.json','storage_sha256'),
                       ('rss_pss_samples.json','rss_pss_sha256')):
        if result.get(field):_safe_sha(folder,name,result[field])
    if isinstance(result.get('strace_sha256'),dict):
        for index,wanted in result['strace_sha256'].items():_safe_sha(folder/'requests'/index,'syscalls.log',wanted)
    if path.name=='comparison.complete.json':
        _safe_sha(folder,'complete.json',result['candidate_complete_sha256'])
        base=(folder.parent.parent/'A'/('repeat1_'+folder.parent.name) if folder.name=='repeat1' else folder.parent/'A')
        _safe_sha(base,'complete.json',result['A_complete_sha256'])
        if result.get('primary_comparison_sha256'):
            _safe_sha(folder.parent,'comparison.complete.json',result['primary_comparison_sha256'])
        _validate_receipt(folder/'complete.json',read_json(folder/'complete.json'))
        _validate_receipt(base/'complete.json',read_json(base/'complete.json'))


def stage(root,monitor,namespace,module,mode,marker,*,gpu,**fields):
    path=root/marker
    job=job_path(root,monitor,namespace,mode,**fields)
    if not path.is_file():
        v2_budget(128<<20,limit_bytes=LIMIT);status(root,monitor,phase=namespace+'_'+mode,**fields)
        command=['python','-m','moe_am.noextra_precision','--settings',str(root/'precision_settings.json'),
                 '--module',module,'--job',str(job)]
        retry_container(monitor,command,gpu=gpu,label='noextra-'+namespace+'-'+mode)
    result=read_json(path)
    if not result.get('passed'):raise RuntimeError('Stage failed: '+str(marker))
    _validate_receipt(path,result)
    if 'version' in fields and result.get('version')!=fields['version']:
        raise ValueError('Stage version changed: '+str(marker))
    if 'enabled' in fields and 'enabled' in result and result['enabled']!=fields['enabled']:
        raise ValueError('Stage enabled features changed: '+str(marker))
    return result


def freeze(root):
    from .spec import BASE_IMAGE
    import hashlib
    source=Path('/opt/moe/project/moe_am');tests=source.parent/'tests'
    names=sorted(p for p in source.glob('noextra_*') if p.suffix in ('.py','.c'))
    names.append(source/'local_cross_layer_noextra.py')
    testfiles=sorted(tests.glob('test_noextra_*.py'))
    if len(names)<8 or len(testfiles)<4:raise RuntimeError('Noextra implementation or tests incomplete')
    config={'schema':'local-cross-layer-noextra-v1','model_path':str(MODEL_PATH.resolve()),'revision':MODEL_REVISION,
        'base_image':BASE_IMAGE,'source_audit_sha256':sha_file(root/'audit.json'),
        'A_profile_sha256':sha_file(root/'profile/complete.json'),'gpu_current_profile_sha256':sha_file(root/'profile_live/complete.json'),
        'A_equivalence_sha256':sha_file(root/'equivalence/A/full/complete.json'),
        'A_accuracy_sha256':sha_file(root/'accuracy/A/complete.json'),'seed':17,'layers':list(range(2,27)),
        'precision_settings_sha256':sha_file(root/'precision_settings.json'),
        'allocator_evidence_sha256':sha_file(root/'allocator_evidence.json'),
        'history_requests':50,'consumer':'cpu','result_limit_bytes':LIMIT,'disk_reserve_bytes':20<<30,
        'sources':{p.name:sha_file(p) for p in names},'tests':{p.name:sha_file(p) for p in testfiles},
        'memory_diagnostic_tools':{p.name:sha_file(p) for p in sorted((root/'tools').iterdir()) if p.is_file()}}
    path=root/'run_config.json'
    if path.exists() and read_json(path)!=config:raise RuntimeError('Frozen noextra sources/configuration changed')
    if not path.exists():atomic_json(path,config)


def _wait_a(root):
    while not (root/'accuracy/A/complete.json').is_file():
        state=subprocess.run(['systemctl','is-active','--quiet','moe-noextra-eq-a-20261030-v1.service']).returncode
        if state!=0:raise RuntimeError('A validation controller ended before accuracy completed')
        status(root,phase='waiting_A_equivalence',completed_requests=len(list((root/'equivalence/A/full/requests').glob('*/complete.json'))))
        time.sleep(15)
    if not read_json(root/'accuracy/A/complete.json').get('passed'):raise ValueError('A accuracy receipt failed')
    for rel in ('equivalence/A/full/complete.json','accuracy/A/complete.json'):
        path=root/rel;_validate_receipt(path,read_json(path))


def _eq(root,monitor,version,enabled):
    for mode,sub in [('smoke','smoke'),('equivalence','full')]:
        marker=f'equivalence/{version}/{sub}/complete.json'
        try:
            stage(root,monitor,'equivalence','moe_am.noextra_equivalence',mode,marker,gpu=True,version=version,enabled=enabled)
        except RuntimeError:
            mismatch=root/f'equivalence/{version}/{sub}/mismatch.json'
            if not mismatch.is_file():raise
            data=read_json(mismatch)
            if 'audit_execution_or_A_reference' in data.get('differences',[]):raise
            return {'passed':False,'reason':'scientific_mismatch','evidence':str(mismatch.relative_to(root))}
    stage(root,monitor,'accuracy','moe_am.noextra_equivalence','accuracy',f'accuracy/{version}/complete.json',
          gpu=False,version=version,enabled=enabled)
    return {'passed':True}


def _bench(root,monitor,version,enabled):
    versions=['A'] if version=='A' else ['A',version]
    enabled_map={'A':[]}
    if version!='A':enabled_map[version]=enabled
    marker='benchmark/'+'-'.join(versions)+'/complete.json'
    stage(root,monitor,'benchmark','moe_am.noextra_measure','benchmark',marker,gpu=True,
          versions=versions,enabled_by_version=enabled_map,rounds=3)
    return marker


def _eligible(root,version,enabled,extra,*,memory_rel=None):
    evidence={f'equivalence/{version}/full/complete.json':sha_file(root/f'equivalence/{version}/full/complete.json'),
              f'accuracy/{version}/complete.json':sha_file(root/f'accuracy/{version}/complete.json')}
    for name in extra:evidence[name]=sha_file(root/name)
    path=root/'eligible'/f'{version}.json';path.parent.mkdir(parents=True,exist_ok=True)
    value={'passed':True,'version':version,'enabled':enabled,'evidence_sha256':evidence}
    if memory_rel is not None:value['memory_comparison_rel']=memory_rel
    if path.exists() and read_json(path)!=value:raise RuntimeError('Eligibility identity changed')
    if not path.exists():atomic_json(path,value)
    return path


def _request(root,monitor,version,enabled,mode,trial_set='primary',**extra):
    suffix=mode if trial_set=='primary' else mode+'_'+trial_set
    return stage(root,monitor,'request','moe_am.noextra_request',mode,
        f'request/{version}/{suffix}/complete.json',gpu=True,version=version,enabled=enabled,trial_set=trial_set,**extra)


def _decide(root,monitor,version,mode,trial_set='primary'):
    name=(f'decisions/{version}_replay.json' if mode=='replay' else f'decisions/{version}_step.json' if mode=='step'
          else f'decisions/{version}_request_{trial_set}.json')
    path=root/name
    if monitor is not None:
        status(root,monitor,phase='decide_'+mode,version=version,trial_set=trial_set)
        job=job_path(root,monitor,'decide',mode,version=version,trial_set=trial_set)
        retry_container(monitor,['python','-m','moe_am.noextra_precision','--settings',str(root/'precision_settings.json'),
                                '--module','moe_am.noextra_decide','--job',str(job)],gpu=False,label='noextra-decide-'+mode)
    result=read_json(path)
    if result.get('version')!=version:raise ValueError('Decision version differs')
    return result


def _memory(root,monitor,version,enabled,*,trial_set='primary',repeat_target=None):
    tools_dir=root/'tools';tracer=tools_dir/'strace';heap=tools_dir/'noextra_heaptrack.so'
    if not tracer.is_file() or not heap.is_file():raise ValueError('Guarded memory diagnostic tools are absent')
    if trial_set=='primary':base=root/'memory'/version;extra={}
    elif trial_set=='repeat1' and repeat_target in ('B','C','D'):
        base=root/'memory'/version/('repeat1_'+repeat_target if version=='A' else 'repeat1')
        extra={'trial_set':trial_set,'repeat_target':repeat_target}
    else:raise ValueError('Invalid memory trial set')
    for index in range(5):
        folder=base/'requests'/str(index);marker=folder/'capture.complete.json'
        if marker.is_file():
            captured=read_json(marker)
            if not captured.get('passed') or captured.get('version')!=version or captured.get('enabled')!=enabled:
                raise ValueError('Memory capture identity differs')
            continue
        v2_budget(128<<20,limit_bytes=LIMIT);folder.mkdir(parents=True,exist_ok=True)
        status(root,monitor,phase='memory_capture',version=version,request_index=index)
        job=job_path(root,monitor,'memory','memory',version=version,enabled=enabled,request_index=index,**extra)
        argv=['env','LD_LIBRARY_PATH='+str(tools_dir),str(tracer),'-A','-f','-ttt','-s','256',
              '-e','trace=mmap,munmap,mremap,brk,write','-o',str(folder/'syscalls.log'),
              'env','-u','LD_LIBRARY_PATH','LD_PRELOAD='+str(heap),'NOEXTRA_SYSCALL_TRACE=1',
              'python','-m','moe_am.noextra_precision','--settings',str(root/'precision_settings.json'),
              '--module','moe_am.noextra_measure','--job',str(job)]
        retry_container(monitor,argv,gpu=True,label='noextra-memory-'+version+'-'+str(index))
        if not read_json(marker).get('passed'):raise ValueError('Memory capture did not commit')
    stage(root,monitor,'memory','moe_am.noextra_measure','memory_merge',
          str((base/'capture.complete.json').relative_to(root)),gpu=False,version=version,enabled=enabled,**extra)
    result=stage(root,monitor,'memory','moe_am.noextra_measure','memory_analyze',
          str((base/'complete.json').relative_to(root)),gpu=False,version=version,enabled=enabled,**extra)
    if version!='A':
        result=stage(root,monitor,'memory','moe_am.noextra_measure','memory_compare',
                     str((base/'comparison.complete.json').relative_to(root)),gpu=False,version=version,enabled=enabled,**extra)
    return result


def _decision_evidence(root,version,decision):
    paths=[f'equivalence/{version}/smoke/complete.json',f'equivalence/{version}/full/complete.json',
           f'equivalence/{version}/smoke/mismatch.json',f'equivalence/{version}/full/mismatch.json',
           f'accuracy/{version}/complete.json',f'request/{version}/verify/complete.json',
           f'memory/{version}/comparison.complete.json',f'memory/{version}/repeat1/comparison.complete.json',
           f'benchmark/A-{version}/complete.json',f'decisions/{version}_replay.json',
           f'request/{version}/smoke/complete.json',f'request/{version}/run/complete.json',
           f'request/{version}/run_repeat1/complete.json',f'request/{version}/step/complete.json',
           f'decisions/{version}_request_primary.json',f'decisions/{version}_request_repeat1.json',
           f'decisions/{version}_step.json']
    return {name:sha_file(root/name) for name in paths if (root/name).is_file()}


def _validate_decision(root,monitor,version,decision):
    if decision.get('version')!=version or decision.get('status') not in ('accepted','rejected'):
        raise ValueError('Invalid saved candidate decision')
    evidence=decision.get('evidence_sha256')
    if not isinstance(evidence,dict) or not evidence:raise ValueError('Saved decision has no evidence inventory')
    for rel,wanted in evidence.items():
        _safe_sha(root,rel,wanted);path=root/rel
        if path.name in ('complete.json','comparison.complete.json'):
            receipt=read_json(path)
            if receipt.get('passed'):_validate_receipt(path,receipt)
    if decision.get('reason')=='scientific_mismatch':
        mismatch=read_json(root/decision['evidence'])
        if mismatch.get('passed') is not False or 'audit_execution_or_A_reference' in mismatch.get('differences',[]):
            raise ValueError('Saved scientific mismatch is not established')
    if decision.get('reason')=='memory_not_proven':
        memory=read_json(root/decision['memory_receipt'])
        if not memory.get('passed') or memory.get('comparison_passed') is not False:
            raise ValueError('Saved memory decision differs from evidence')
    if decision.get('paired_result') is not None:
        old=decision['paired_result'];trial=old.get('trial_set','primary')
        current=_decide(root,monitor,version,'request',trial)
        if current!=old:raise ValueError('Saved paired request decision changed')
        if decision.get('incremental_result') is not None:
            incremental=_decide(root,monitor,version,'step')
            if incremental!=decision['incremental_result']:raise ValueError('Saved incremental decision changed')
        supported=bool(current.get('passed') and (decision.get('incremental_result') is None or decision['incremental_result'].get('passed')))
        if (decision['status']=='accepted')!=supported:raise ValueError('Saved decision status contradicts paired evidence')


def workflow(root,monitor):
    if not read_json(root/'audit.json').get('passed'):raise ValueError('Source audit missing')
    # Revalidate the already committed audit under the current immutable
    # source before freezing the workflow; old artifacts remain read-only.
    status(root,monitor,phase='revalidating_source_audit')
    audit_job=job_path(root,monitor,'refresh_audit','audit')
    retry_container(monitor,['python','-m','moe_am.noextra_audit','--job',str(audit_job)],
                    gpu=False,label='noextra-refresh-audit')
    for name in ('test_noextra_candidates.py','test_noextra_equivalence.py','test_noextra_request.py',
                 'test_noextra_measure.py','test_noextra_finalize.py','test_noextra_controller.py','test_noextra_step_stats.py'):
        status(root,monitor,phase='cpu_contracts',test=name)
        retry_container(monitor,['python','-m','unittest','discover','-s','/opt/moe/project/tests','-p',name,'-v'],
                        gpu=False,label='noextra-final-test-'+name[:-3])
    if not (root/'precision_settings.json').is_file():
        status(root,monitor,phase='precision_settings')
        job=job_path(root,monitor,'precision','capture')
        retry_container(monitor,['python','-m','moe_am.noextra_precision','--capture-job',str(job)],
                        gpu=False,label='noextra-precision')
    if not read_json(root/'precision_settings.json').get('passed'):raise ValueError('Torch reduction settings unavailable')
    freeze(root)
    _bench(root,monitor,'A',[])
    _memory(root,monitor,'A',[])
    accepted=[];chosen='A';chosen_run=None;decisions={};evidence=[]
    for version in ('B','C','D'):
        enabled=accepted+[version]
        decision_path=root/'decisions'/f'{version}.json';decision_path.parent.mkdir(parents=True,exist_ok=True)
        if decision_path.is_file():
            decision=read_json(decision_path)
            if decision.get('enabled')!=enabled:raise ValueError('Resumed decision predecessor differs')
            _validate_decision(root,monitor,version,decision)
        else:
            equivalence=_eq(root,monitor,version,enabled)
            if not equivalence['passed']:
                decision={'version':version,'enabled':enabled,'status':'rejected','reason':equivalence['reason'],
                          'evidence':equivalence['evidence']}
            else:
                _request(root,monitor,version,enabled,'verify')
                mem=_memory(root,monitor,version,enabled)
                memory_rel=f'memory/{version}/comparison.complete.json'
                if mem.get('needs_repeat') is True:
                    _memory(root,monitor,'A',[],trial_set='repeat1',repeat_target=version)
                    mem=_memory(root,monitor,version,enabled,trial_set='repeat1',repeat_target=version)
                    memory_rel=f'memory/{version}/repeat1/comparison.complete.json'
                if not mem.get('comparison_passed'):
                    decision={'version':version,'enabled':enabled,'status':'rejected','reason':'memory_not_proven',
                              'memory_receipt':memory_rel,'memory_blockers':mem.get('blockers',[])}
                else:
                    bench=_bench(root,monitor,version,enabled)
                    preliminary=_decide(root,monitor,version,'replay')
                    _request(root,monitor,version,enabled,'smoke')
                    extra=[f'request/{version}/verify/complete.json',memory_rel,bench]
                    _eligible(root,version,enabled,extra,memory_rel=memory_rel)
                    _request(root,monitor,version,enabled,'run')
                    compared=_decide(root,monitor,version,'request')
                    if compared.get('timing_passed') and not compared.get('request_memory_passed'):
                        _request(root,monitor,version,enabled,'run','repeat1')
                        compared=_decide(root,monitor,version,'request','repeat1')
                    incremental=None
                    if compared.get('passed') and chosen!='A':
                        _request(root,monitor,version,enabled,'step',previous_version=chosen,previous_enabled=accepted)
                        incremental=_decide(root,monitor,version,'step')
                    passed=bool(compared.get('passed') and (incremental is None or incremental.get('passed')))
                    decision={'version':version,'enabled':enabled,'status':'accepted' if passed else 'rejected',
                        'reason':'paired_timing_and_memory_passed' if passed else 'paired_timing_or_memory_not_proven',
                        'request_run_rel':compared['request_run_rel'],'paired_result':compared,
                        'incremental_result':incremental,'replay_improved':preliminary.get('replay_improved'),
                        'memory_receipt':memory_rel}
            decision['evidence_sha256']=_decision_evidence(root,version,decision)
            if not decision['evidence_sha256']:raise ValueError('Candidate decision has no committed evidence')
            atomic_json(decision_path,decision)
        decisions[version]=decision
        if decision['status']=='accepted':
            accepted=enabled;chosen=version;chosen_run=decision['request_run_rel']
    if chosen=='A':
        _request(root,monitor,'A',[],'smoke')
        _eligible(root,'A',[],['benchmark/A/complete.json'])
        _request(root,monitor,'A',[],'run');chosen_run='request/A/run'
    for name in [f'equivalence/{chosen}/full/complete.json',f'accuracy/{chosen}/complete.json',chosen_run+'/complete.json']:
        evidence.append(name)
    if chosen!='A':evidence += [decisions[chosen]['memory_receipt'],f'request/{chosen}/verify/complete.json',f'benchmark/A-{chosen}/complete.json']
    if chosen!='A' and decisions[chosen].get('incremental_result') is not None:
        evidence += [f'request/{chosen}/step/complete.json',f'decisions/{chosen}_step.json',
                     f"decisions/{decisions[chosen]['incremental_result']['previous_version']}.json"]
    selection={'passed':True,'version':chosen,'enabled':accepted,'request_run_rel':chosen_run,'decisions':decisions,
               'evidence_sha256':{name:sha_file(root/name) for name in evidence}}
    if chosen!='A':selection['memory_comparison_rel']=decisions[chosen]['memory_receipt']
    atomic_json(root/'selection.json',selection)
    stage(root,monitor,'report','moe_am.noextra_finalize','finalize','complete.json',gpu=False)
    status(root,monitor,phase='complete',selected_version=chosen)


def read_status(root):
    state=read_json(root/'status.json') if (root/'status.json').is_file() else {}
    if not state and (root/'equiv_status.json').is_file():
        state=read_json(root/'equiv_status.json')
    observation=state
    if state.get('phase')=='waiting_A_equivalence' and (root/'equiv_status.json').is_file():
        observation=read_json(root/'equiv_status.json')
    lease_path=observation.get('lease_path');lease={}
    if lease_path and Path(lease_path).is_file():lease=read_json(lease_path)
    try:owner=int(Path(lease_path).stem.split('_',1)[0]) if lease_path else 0
    except (TypeError,ValueError):owner=0
    alive=bool(owner and Path('/proc',str(owner)).exists())
    fresh=bool(alive and time.time()<=lease.get('expires_at',0))
    phase=state.get('phase','not_started')
    if fresh and phase not in ('complete','stopped_error'):
        if not lease.get('idle'):phase='waiting_business_or_resources'
        elif lease.get('idle_seconds',0)<60:phase='waiting_idle_window'
    results={'activity':phase,'recorded_stage':state,'observed_worker_stage':observation,
             'lease_fresh':fresh,'business_blockers':lease.get('gpu_service_blockers',[]) if fresh else [],
             'audit_passed':(root/'audit.json').is_file(),'profile_passed':(root/'profile/complete.json').is_file(),
             'gpu_current_profile_passed':(root/'profile_live/complete.json').is_file(),
             'A_requests':len(list((root/'equivalence/A/full/requests').glob('*/complete.json'))),
             'A_complete':(root/'accuracy/A/complete.json').is_file(),
             'variants':{v:{'equivalence_requests':len(list((root/f'equivalence/{v}/full/requests').glob('*/complete.json'))),
                            'live_verified_requests':len(list((root/f'request/{v}/verify/groups').glob('*.json'))),
                            'decision':read_json(root/f'decisions/{v}.json') if (root/f'decisions/{v}.json').is_file() else None}
                         for v in ('B','C','D')},
             'finished':(root/'complete.json').is_file(),'output_dir':str(root)}
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('audit','profile','equivalence','benchmark','request','run','status'))
    p.add_argument('--version',choices=('A','B','C','D'),default='A')
    p.add_argument('--enabled',default='',help='Comma-separated B,C,D changes already accepted by the prior stages')
    p.add_argument('--request-stage',choices=('verify','smoke','run'),default='run')
    p.add_argument('--trial-set',choices=('primary','repeat1'),default='primary')
    args=p.parse_args();root=ROOT.resolve();root.mkdir(parents=True,exist_ok=True)
    if args.command=='status':print(json.dumps(read_status(root),ensure_ascii=False,indent=2));return
    if args.command in ('audit','profile','equivalence'):
        if args.command=='audit':from .noextra_audit_controller import main as run_stage
        elif args.command=='profile':from .noextra_profile_live_controller import main as run_stage
        else:from .noextra_equiv_controller import main as run_stage
        run_stage();return
    enabled=[x for x in args.enabled.split(',') if x]
    if len(enabled)!=len(set(enabled)) or any(x not in ('B','C','D') for x in enabled):
        raise ValueError('Enabled changes must be a unique subset of B,C,D')
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    with (root/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            _wait_a(root)
            with Monitor() as monitor:
                configure(monitor,root,MODEL_PATH.resolve())
                if args.command=='benchmark':
                    if not (root/'run_config.json').is_file():raise ValueError('Run configuration must be frozen first')
                    _bench(root,monitor,args.version,enabled)
                elif args.command=='request':
                    if not (root/'run_config.json').is_file():raise ValueError('Run configuration must be frozen first')
                    _request(root,monitor,args.version,enabled,args.request_stage,args.trial_set)
                else:workflow(root,monitor)
        except BaseException as exc:
            status(root,phase='stopped_error',error=repr(exc));raise


if __name__=='__main__':main()
