"""Protected controller for the GSM8K local cross-layer comparison."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import signal
import time

from .common import atomic_json, now, read_json, sha_file
from .full_trace_precheck import OLD, NEW, LIMIT
from .guard import retry_container
from .history_common import MODEL_PATH, MODEL_REVISION
from .history_prediction import configure
from .history_v2_budget import v2_budget
from .joint_guard import Monitor
from .pipeline import save_job
from .local_opt_preflight import ROOT


def status(root, monitor=None, **fields):
    value = {'registry':'local-cross-layer-optimized-v1','updated_at':now(), **fields}
    if monitor is not None:
        value['lease_path'] = str(monitor.path)
    atomic_json(root/'status.json', value)
    print(json.dumps(fields, ensure_ascii=False), flush=True)


def job_for(root, monitor, mode, namespace):
    job = {'mode':mode,'source_dir':str(OLD.resolve()),'output_dir':str(root),
           'precheck_path':str((NEW/'precheck.json').resolve()),'requests_path':str((OLD/'requests.jsonl').resolve()),
           'source_precheck_path':str((NEW/'precheck.json').resolve()),
           'model_key':'deepseek','model_path':str(MODEL_PATH.resolve()),'revision':MODEL_REVISION,
           'lease_path':str(monitor.path),'seed':17,'result_limit_bytes':LIMIT,
           'gpu_memory_gib':34,'cpu_memory_gib':48}
    path = root/'jobs'/f'{namespace}_{mode}.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    save_job(path,job)
    return path


def freeze(root):
    from .spec import BASE_IMAGE
    required = ['local_cross_layer_index.py','local_opt_accuracy.py','local_opt_benchmark.py',
                'local_cross_layer_request.py','local_cross_layer_optimized.py','local_opt_preflight.py',
                'history_evaluation.py','history_full_accuracy.py','history_full_online.py',
                'history_capture_v2.py','guard.py','joint_guard.py']
    tests = ['test_local_cross_layer_index.py','test_local_opt_accuracy.py',
             'test_local_opt_benchmark.py','test_local_cross_layer_request.py']
    base = Path(__file__).parent
    inputs = read_json(root/'input_audit.json')
    if not inputs.get('passed') or inputs.get('request_count') != 50:
        raise ValueError('Independent input audit did not pass')
    values = {'schema':'local-cross-layer-optimized-v1','model_revision':MODEL_REVISION,
        'model_path':str(MODEL_PATH.resolve()),'source_dir':str(OLD.resolve()),
        'source_audit_sha256':sha_file(root/'input_audit.json'),'source_precheck_sha256':sha_file(NEW/'precheck.json'),
        'environment_sha256':sha_file(root/'environment.json'),'base_image':BASE_IMAGE,
        'seed':17,'timing_request_ids':inputs['timing_request_ids'],'target_layers':list(range(2,27)),
        'methods':['baseline','old_local','optimized_local'],'online_consumer':'cpu',
        'route':'native_rmsnorm_gate','key_dtype':'float32','weights_dtype':'bfloat16',
        'attention':'eager','max_new_tokens':65,'batch_size':1,'generation':'greedy',
        'global_results_limit_bytes':LIMIT,'disk_reserve_bytes':20<<30,
        'sources':{n:sha_file(base/n) for n in required},
        'tests':{n:sha_file(base.parent/'tests'/n) for n in tests}}
    path=root/'run_config.json'
    if path.exists() and read_json(path)!=values:
        raise RuntimeError('Frozen experiment configuration changed; preserve receipts and diagnose')
    if not path.exists():atomic_json(path,values)


def stage(root,monitor,module,mode,marker,*,gpu,namespace):
    path=root/marker
    if not path.is_file():
        v2_budget(64<<20,limit_bytes=LIMIT)
        status(root,monitor,phase=namespace+'_'+mode,execution='gpu' if gpu else 'cpu_only')
        job=job_for(root,monitor,mode,namespace)
        retry_container(monitor,['python','-m',module,'--job',str(job)],gpu=gpu,label='local-opt-'+namespace+'-'+mode)
    result=read_json(path)
    if result.get('passed') is not True:
        raise ValueError('Stage did not pass: '+str(path))
    return result


def workflow(root,monitor,command):
    if not (root/'input_audit.json').is_file():
        raise RuntimeError('Source preflight has not completed; inspect preflight_status.json')
    if not (root/'environment.json').is_file():
        status(root,monitor,phase='runtime_environment',execution='cpu_only')
        retry_container(monitor,['python','-m','moe_am.joint_environment','--output',str(root/'environment.json'),
                                  '--lease-path',str(monitor.path)],gpu=False,label='local-opt-environment')
    for name in ('test_local_cross_layer_index.py','test_local_opt_accuracy.py',
                 'test_local_opt_benchmark.py','test_local_cross_layer_request.py'):
        status(root,monitor,phase='cpu_contracts',test=name)
        retry_container(monitor,['python','-m','unittest','discover','-s','/opt/moe/project/tests',
                                 '-p',name,'-v'],gpu=False,label='local-opt-test-'+name[:-3])
    freeze(root)
    if command in ('run','equivalence'):
        stage(root,monitor,'moe_am.local_opt_accuracy','equivalence_smoke','equivalence_smoke/complete.json',gpu=True,namespace='equivalence')
        eq=stage(root,monitor,'moe_am.local_opt_accuracy','equivalence','equivalence/complete.json',gpu=True,namespace='equivalence')
        if eq.get('requests')!=50:raise ValueError('Equivalence must cover every original request')
    if command in ('run','accuracy'):
        acc=stage(root,monitor,'moe_am.local_opt_accuracy','accuracy','accuracy/complete.json',gpu=False,namespace='accuracy')
        if acc.get('requests')!=50:raise ValueError('Accuracy must cover every original request')
    if command in ('run','benchmark'):
        stage(root,monitor,'moe_am.local_opt_benchmark','smoke','replay/smoke/complete.json',gpu=True,namespace='benchmark')
        stage(root,monitor,'moe_am.local_opt_benchmark','run','replay/complete.json',gpu=True,namespace='benchmark')
    if command in ('run','request'):
        stage(root,monitor,'moe_am.local_cross_layer_request','prepare','request/inputs.audit.json',gpu=False,namespace='request_data')
        stage(root,monitor,'moe_am.local_cross_layer_request','smoke','request/smoke/complete.json',gpu=True,namespace='request')
        stage(root,monitor,'moe_am.local_cross_layer_request','run','request/run/complete.json',gpu=True,namespace='request')
    if command=='run':
        status(root,monitor,phase='report_contracts',execution='cpu_only')
        retry_container(monitor,['python','-m','unittest','discover','-s','/opt/moe/project/tests',
                                 '-p','test_local_opt_finalize.py','-v'],gpu=False,label='local-opt-test-finalize')
        stage(root,monitor,'moe_am.local_opt_finalize','finalize','complete.json',gpu=False,namespace='report')
        status(root,monitor,phase='complete')
    else:
        status(root,monitor,phase=command+'_complete')


def read_status(root):
    item=read_json(root/'status.json') if (root/'status.json').is_file() else {}
    leasepath=item.get('lease_path');lease=read_json(leasepath) if leasepath and Path(leasepath).is_file() else {}
    try: owner=int(Path(leasepath).stem.split('_',1)[0]) if leasepath else 0
    except (ValueError,TypeError):owner=0
    alive=bool(owner and Path('/proc',str(owner)).exists())
    fresh=bool(alive and time.time()<=lease.get('expires_at',0))
    phase=item.get('phase','not_started')
    if alive and fresh and phase not in ('complete','stopped_error'):
        if not lease.get('idle'):phase='waiting_business_or_resources'
        elif lease.get('idle_seconds',0)<60:phase='waiting_idle_window'
    return {'activity':phase,'recorded_stage':item,'controller_alive':alive,'lease_fresh':fresh,
       'business_blockers':lease.get('gpu_service_blockers',[]) if fresh else [],
       'input_audit_passed':(root/'input_audit.json').is_file(),
       'equivalence_requests':len(list((root/'equivalence/requests').glob('*/complete.json'))),
       'equivalence_passed':(root/'equivalence/complete.json').is_file(),
       'accuracy_passed':(root/'accuracy/complete.json').is_file(),
       'benchmark_passed':(root/'replay/complete.json').is_file(),
       'request_trials':len(list((root/'request/run/trials').glob('*.json'))),
       'request_passed':(root/'request/run/complete.json').is_file(),
       'finished':(root/'complete.json').is_file(),'output_dir':str(root)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('audit','equivalence','accuracy','benchmark','request','run','status'))
    args=p.parse_args();root=ROOT.resolve();root.mkdir(parents=True,exist_ok=True)
    if args.command=='status':
        print(json.dumps(read_status(root),ensure_ascii=False,indent=2));return
    if args.command=='audit':
        from .local_opt_preflight import main as audit_main
        audit_main();return
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    with (root/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            with Monitor() as monitor:
                configure(monitor,root,MODEL_PATH.resolve());workflow(root,monitor,args.command)
        except BaseException as exc:
            status(root,phase='stopped_error',error=repr(exc));raise


if __name__=='__main__':main()
