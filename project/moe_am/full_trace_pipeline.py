"""Guarded orchestration for the GSM8K full-trajectory timing experiment."""
from __future__ import annotations

import argparse
import fcntl
import json
import signal
import time
from pathlib import Path

from .common import atomic_json, now, read_json, sha_file
from .guard import retry_container, snapshot
from .history_common import MODEL_PATH
from .history_cpu_guard import HistoryCPUMonitor
from .history_prediction import configure
from .history_v2_budget import v2_budget
from .full_trace_precheck import OLD, NEW, LIMIT
from .joint_guard import Monitor
from .pipeline import save_job


def status(root,monitor=None,**fields):
    value={'registry':'gsm8k-full-trace-timing-v1','updated_at':now(),**fields}
    if monitor is not None:value['lease_path']=str(monitor.path)
    atomic_json(root/'status.json',value);print(json.dumps(fields,ensure_ascii=False),flush=True)


def job_path(root,model,monitor,mode,*,namespace=None,**extra):
    job={'mode':mode,'output_dir':str(root),'source_dir':str(OLD.resolve()),'model_path':str(model),
         'revision':'604d5664dddd88a0433dbae533b7fe9472482de0','model_key':'deepseek',
         'lease_path':str(monitor.path),'seed':17,'result_limit_bytes':LIMIT,
         'gpu_memory_gib':34,'cpu_memory_gib':48}
    job.update(extra);path=root/'jobs'/((namespace+'_' if namespace else '')+mode+'.json');path.parent.mkdir(exist_ok=True)
    save_job(path,job);return path


def precheck(root,model,monitor):
    v2_budget(16<<20,limit_bytes=LIMIT)
    status(root,monitor,phase='verifying_existing_gsm8k',execution='cpu_only')
    job=job_path(root,model,monitor,'precheck')
    retry_container(monitor,['python','-m','moe_am.full_trace_precheck','--job',str(job)],
                    gpu=False,label='full-trace-precheck')
    if read_json(root/'precheck.json').get('passed') is not True:raise ValueError('Precheck did not pass')
    status(root,monitor,phase='precheck_complete')


def reproduce(root,model,monitor):
    if not (root/'precheck.json').is_file() or read_json(root/'precheck.json').get('passed') is not True:
        raise ValueError('Source verification must pass before native reproduction')
    status(root,monitor,phase='testing_reproduction_contracts')
    retry_container(monitor,['python','-m','unittest','discover','-s','/opt/moe/project/tests',
        '-p','test_history_full_accuracy.py','-v'],gpu=False,label='full-trace-accuracy-tests')
    status(root,monitor,phase='reproduce_controls')
    job=job_path(root,model,monitor,'reproduce',precheck_path=str(root/'precheck.json'))
    retry_container(monitor,['python','-m','moe_am.history_full_accuracy','--job',str(job)],
                    gpu=True,label='full-trace-reproduce')
    receipt=read_json(root/'reproduce'/'complete.json')
    if receipt.get('passed') is not True or receipt.get('requests')!=50 or receipt.get('events')!=80000:
        raise ValueError('Full original control reproduction did not pass')
    status(root,monitor,phase='reproduction_complete',requests=50,events=receipt['events'])


def stage(root,model,monitor,*,module,mode,label,gpu,marker,namespace):
    path=root/marker
    if not path.is_file():
        status(root,monitor,phase=label)
        job=job_path(root,model,monitor,mode,namespace=namespace,precheck_path=str(root/'precheck.json'),
                     requests_path=str(OLD/'requests.jsonl'))
        retry_container(monitor,['python','-m',module,'--job',str(job)],gpu=gpu,label='full-trace-'+label)
    receipt=read_json(path)
    if receipt.get('passed') is not True:raise ValueError('Stage receipt failed: '+str(path))
    return receipt


def freeze_configuration(root,model):
    names=('full_trace_precheck.py','full_trace_pipeline.py','history_full_accuracy.py','history_full_online.py',
           'history_full_timing_a.py','history_live_queue.py','history_live_hooks.py','history_live_clock.py',
           'history_live_b.py','full_trace_finalize.py','history_evaluation.py','history_capture_v2.py','joint_guard.py','guard.py')
    values={'schema':'gsm8k-full-trace-timing-v1','model_path':str(model),'limit_bytes':LIMIT,
            'precheck_sha256':sha_file(root/'precheck.json'),'consumer':'cpu','seed':17,
            'methods':['baseline','time','space','full'],'layers':list(range(2,27)),
            'sources':{name:sha_file(Path(__file__).with_name(name)) for name in names},
            'tests':{name:sha_file(Path('/opt/moe/project/tests')/name) for name in
                ('test_history_full_accuracy.py','test_history_full_online.py','test_history_live_queue.py',
                 'test_history_live_clock.py','test_history_full_timing_a.py','test_history_live_b.py','test_full_trace_finalize.py')}}
    path=root/'run_config.json'
    if path.is_file() and read_json(path)!=values:raise RuntimeError('Frozen experiment configuration changed')
    if not path.is_file():atomic_json(path,values)


def workflow(root,model,monitor):
    v2_budget(64<<20,limit_bytes=LIMIT)
    pre=read_json(root/'precheck.json')
    if pre.get('passed') is not True or pre.get('request_count')!=50:
        raise ValueError('Verified full GSM8K source precheck is required')
    reproduction=read_json(root/'reproduce'/'complete.json')
    if reproduction.get('passed') is not True or reproduction.get('requests')!=50 or reproduction.get('events')!=80000:
        raise ValueError('The frozen old methods must be reproduced on all events')
    status(root,monitor,phase='testing_full_trace_contracts')
    for name in ('test_history_full_accuracy.py','test_history_full_online.py','test_history_live_queue.py',
                 'test_history_live_clock.py','test_history_full_timing_a.py','test_history_live_b.py',
                 'test_full_trace_finalize.py'):
        if not (Path('/opt/moe/project/tests')/name).is_file():raise ValueError('Required experiment test is absent: '+name)
        retry_container(monitor,['python','-m','unittest','discover','-s','/opt/moe/project/tests','-p',name,'-v'],
                        gpu=False,label='full-trace-tests-'+name[:-3])
    freeze_configuration(root,model)
    validation=stage(root,model,monitor,module='moe_am.history_full_timing_a',mode='validate',label='validate_online',
                     gpu=True,marker='replay_validation/complete.json',namespace='replay')
    if validation.get('request_count')!=50:raise ValueError('Online projection validation requires all50 requests')
    stage(root,model,monitor,module='moe_am.history_full_timing_a',mode='smoke',label='replay_smoke',
          gpu=True,marker='replay/smoke/complete.json',namespace='replay')
    accuracy=stage(root,model,monitor,module='moe_am.history_full_accuracy',mode='full',label='full_accuracy',
                   gpu=True,marker='accuracy/complete.json',namespace='accuracy')
    if accuracy.get('requests')!=50:raise ValueError('Full accuracy requires all50 requests')
    replay=stage(root,model,monitor,module='moe_am.history_full_timing_a',mode='run',label='replay_timing',
                 gpu=True,marker='replay/complete.json',namespace='replay')
    if replay.get('request_count')!=5 or replay.get('rounds')!=3:raise ValueError('Replay timing sample differs')
    for mode,marker in [('smoke','decode/smoke.complete.json'),('run','decode/complete.json')]:
        if (root/'decode/unmeasured.json').is_file():break
        status(root,monitor,phase='decode_'+mode)
        job=job_path(root,model,monitor,mode,namespace='decode',precheck_path=str(root/'precheck.json'),
                     requests_path=str(OLD/'requests.jsonl'))
        if not (root/marker).is_file():
            retry_container(monitor,['python','-m','moe_am.history_live_b','--job',str(job)],
                            gpu=True,label='full-trace-decode-'+mode)
        if not (root/marker).is_file() and not (root/'decode/unmeasured.json').is_file():
            raise ValueError('Decode stage has neither a completion nor an explicit unmeasured receipt')
    status(root,monitor,phase='finalize')
    job=job_path(root,model,monitor,'finalize',namespace='report',precheck_path=str(root/'precheck.json'))
    retry_container(monitor,['python','-m','moe_am.full_trace_finalize','--job',str(job)],
                    gpu=False,label='full-trace-finalize')
    result=read_json(root/'complete.json')
    if result.get('passed') is not True:raise ValueError('Final report did not pass')
    status(root,monitor,phase='complete',decode_status=result.get('decode_status'))


def read_status(root):
    path=root/'status.json';record=read_json(path) if path.is_file() else {}
    leasepath=record.get('lease_path');lease=read_json(leasepath) if leasepath and Path(leasepath).is_file() else {}
    try:owner=int(Path(leasepath).stem.split('_',1)[0]) if leasepath else 0
    except (ValueError,TypeError):owner=0
    alive=bool(owner and Path('/proc',str(owner)).exists());fresh=bool(alive and time.time()<=lease.get('expires_at',0))
    phase=record.get('phase','not_started')
    if phase not in ('precheck_complete','reproduction_complete','complete','stopped_error') and record:
        if not fresh:phase='controller_stopped_or_lease_unknown'
        elif not lease.get('idle'):phase='waiting_business'
        elif lease.get('idle_seconds',0)<60:phase='waiting_continuous_idle_window'
    return {'activity':phase,'recorded_stage':record,'controller_alive':alive,'lease_fresh':fresh,
            'blockers':lease.get('gpu_service_blockers',[]) if fresh else [],
            'precheck_complete':(root/'precheck.json').is_file(),
            'old_reproduction_requests':len(list((root/'reproduce').glob('[0-9][0-9][0-9][0-9]_*.json'))),
            'online_validation_requests':len(list((root/'replay_validation'/'requests').glob('[0-9][0-9][0-9][0-9]_*.json'))),
            'full_accuracy_requests':len(list((root/'accuracy'/'requests').glob('*/complete.json'))),
            'replay_timing_requests':len(list((root/'replay'/'requests').glob('*/complete.json'))),
            'output_dir':str(root),'finished':(root/'complete.json').is_file()}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['precheck','reproduce','run','status']);a=p.parse_args()
    root=NEW.resolve();model=MODEL_PATH.resolve()
    if a.command=='status':
        print(json.dumps(read_status(root),ensure_ascii=False,indent=2));return
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    root.mkdir(parents=True,exist_ok=True)
    with (root/'controller.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            if a.command!='run':raise RuntimeError('Another full-trace controller owns the run')
            print('Waiting for full-trace precheck.',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            if a.command=='precheck':
                state=snapshot();pids=state.get('foreign_gpu_pids')
                if state.get('error') or not isinstance(pids,list) or any(type(p) is not int or p<=0 for p in pids):
                    raise RuntimeError('Cannot establish known GPU process inventory')
                with HistoryCPUMonitor(allowed_pids=set(pids)) as monitor:
                    configure(monitor,root,model);precheck(root,model,monitor)
            elif a.command=='reproduce':
                with Monitor() as monitor:
                    configure(monitor,root,model);reproduce(root,model,monitor)
            else:
                with Monitor() as monitor:
                    configure(monitor,root,model);workflow(root,model,monitor)
        except BaseException as exc:
            status(root,phase='stopped_error',error=repr(exc));raise


if __name__=='__main__':main()
