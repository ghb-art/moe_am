"""Protected orchestration for the independently sampled v2 history study."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import signal
from pathlib import Path

from .common import atomic_json, digest, now, read_json, sha_file
from .guard import retry_container, snapshot
from .history_common import MODEL_PATH, MODEL_REVISION, RESULTS_ROOT, SEED
from .history_prediction import configure, validate_calibration
from .history_cpu_guard import HistoryCPUMonitor
from .history_v2_budget import DEFAULT_LIMIT, v2_budget
from .joint_guard import Monitor
from .pipeline import save_job

ROOT=RESULTS_ROOT/'deepseek_history_prediction_v2'
COUNTS={'gsm8k':50,'c4':200}


def status(root,monitor=None,**values):
    data={'updated_at':now(),'registry':'deepseek-history-prediction-v2',**values}
    if monitor is not None:data['lease_path']=str(monitor.path)
    atomic_json(root/'status.json',data)
    print(json.dumps(values,ensure_ascii=False),flush=True)


def prepare(root,model,monitor):
    v2_budget()
    status(root,monitor,phase='cpu_tests_and_sampling',execution='cpu_only')
    for pattern in ('test_history_v2_budget.py','test_history_data_v2.py'):
        retry_container(monitor,['python','-m','unittest','discover','-s','/opt/moe/project/tests',
            '-p',pattern,'-v'],gpu=False,label='v2-'+pattern[:-3])
    retry_container(monitor,['python','-m','moe_am.history_data_v2','--output-dir',str(root),
        '--model-path',str(model),'--lease-path',str(monitor.path)],gpu=False,label='v2-history-prepare')
    audit=read_json(root/'sampling_audit.json')
    if not audit.get('passed'):raise ValueError('Input preparation did not pass')
    status(root,monitor,phase='sampling_complete',datasets=audit.get('datasets'))


def cpu_tests(root,monitor):
    status(root,monitor,phase='checking_v2_cpu_contracts',execution='cpu_only')
    for name in ('test_history_v2_budget.py','test_history_data_v2.py','test_history_v2_capture.py',
                 'test_history_v2_evaluation.py','test_history_v2_pipeline.py'):
        retry_container(monitor,['python','-m','unittest','discover','-s','/opt/moe/project/tests',
            '-p',name,'-v'],gpu=False,label='v2-cpu-check-'+name[:-3])
    status(root,monitor,phase='cpu_contracts_complete')


def validate_inputs(root,model):
    from .history_v2_contract import validate_v2_prompt
    from .history_data import _ids_sha
    from .history_data_v2 import PREVIOUS_ROOT, previous_c4
    from .spec import DATASETS
    audit=read_json(root/'sampling_audit.json');path=root/'requests.jsonl'
    config=audit.get('configuration',{})
    if (audit.get('passed') is not True or audit.get('requests_sha256')!=sha_file(path)
            or audit.get('configuration_sha256')!=digest(config) or audit.get('seed')!=SEED):
        raise ValueError('V2 sample receipt or configuration differs')
    source_names={'source_sha256':'history_data_v2.py','shared_reader_sha256':'history_data.py',
                  'source_reader_sha256':'prompts.py'}
    for key,name in source_names.items():
        if config.get(key)!=sha_file(Path(__file__).with_name(name)):
            raise ValueError('V2 sampling implementation changed: '+name)
    excluded_ids,excluded_inputs,previous_sha=previous_c4(PREVIOUS_ROOT)
    tokenizer=config.get('tokenizer',{})
    if (config.get('dataset_specs')!={d:DATASETS[d] for d in COUNTS} or config.get('requested')!=COUNTS
            or config.get('previous_c4_requests_sha256')!=previous_sha
            or tokenizer.get('repo')!='deepseek-ai/DeepSeek-V2-Lite'
            or tokenizer.get('revision')!=MODEL_REVISION or tokenizer.get('path')!=str(model)
            or tokenizer.get('receipt_sha256')!=sha_file(model/'.moe_am_verified.json')):
        raise ValueError('V2 data source, prior input or tokenizer identity differs')
    files=tokenizer.get('files_sha256',{})
    if not isinstance(files,dict) or not {'config.json','tokenizer_config.json'}<=set(files) or not ({'tokenizer.json','tokenizer.model'}&set(files)):
        raise ValueError('V2 tokenizer file inventory is incomplete')
    for name,expected in files.items():
        if Path(name).name!=name or sha_file(model/name)!=expected:
            raise ValueError('V2 tokenizer file changed: '+name)
    rows=[];seen=set();seen_inputs=set();per={d:[] for d in COUNTS}
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():continue
        row=json.loads(line);dataset=row.get('dataset');key=(dataset,row.get('id'))
        if (dataset not in COUNTS or key in seen or not isinstance(key[1],str)
                or not isinstance(row.get('document_group'),str) or not row['document_group']):
            raise ValueError('Invalid v2 request identity')
        validate_v2_prompt(row,1<<31)
        input_sha=_ids_sha(row['input_ids']);input_key=(dataset,input_sha)
        if (input_key in seen_inputs or row.get('input_ids_sha256')!=input_sha
                or (dataset=='c4' and (row['id'] in excluded_ids or input_sha in excluded_inputs))):
            raise ValueError('Repeated, modified or previously selected v2 input')
        seen_inputs.add(input_key)
        seen.add(key);rows.append(row);per[dataset].append(row['id'])
    for dataset,n in COUNTS.items():
        record=audit.get('datasets',{}).get(dataset,{})
        if len(per[dataset])!=n or record.get('selected_count')!=n or record.get('selected_ids')!=per[dataset]:
            raise ValueError('V2 dataset sample count or identity differs: '+dataset)
    return rows


def capture_marker(root,rows,mode):
    marker=read_json(root/mode/'complete.json')
    expected=([next(x for x in rows if x['dataset']==d) for d in COUNTS]
              if mode=='smoke' else rows)
    if (marker.get('passed') is not True or marker.get('mode')!=mode
            or marker.get('request_count')!=len(expected) or marker.get('actual_cuda') is not True
            or marker.get('actual_official_checkpoint') is not True
            or marker.get('requests_sha256')!=sha_file(root/'requests.jsonl')
            or marker.get('cache_checks_passed') is not True or marker.get('native_router_expert_arguments_equal') is not True
            or (mode=='smoke' and (marker.get('hook_generation_equal') is not True or marker.get('residual_checks_passed') is not True))):
        raise ValueError('Incomplete v2 native '+mode+' receipt')
    base=root/'smoke' if mode=='smoke' else root;total=0
    for row in expected:
        stem=row['dataset']+'_'+hashlib.sha256(row['id'].encode()).hexdigest()[:24]
        meta=read_json(base/'trace_metadata'/(stem+'.json'));raw_path=base/meta['trace_path'];path=raw_path.resolve()
        if (raw_path.is_symlink() or not path.is_relative_to(base.resolve()) or not path.is_file() or meta.get('passed') is not True
                or meta.get('dataset')!=row['dataset'] or meta.get('id')!=row['id']
                or meta.get('input_ids')!=row['input_ids'] or meta.get('document_group')!=row['document_group']
                or meta.get('identity')!=marker.get('identity') or sha_file(path)!=meta.get('trace_sha256')):
            raise ValueError('Invalid v2 committed trace: '+row['id'])
        if mode=='smoke' and meta.get('n_decode',0)<1:raise ValueError('Smoke has no real decode')
        total+=meta['n_decode']
    if total!=marker.get('n_decode_total'):raise ValueError('V2 decode count differs')
    return marker


def freeze(root,model,limit):
    names=('history_v2_pipeline.py','history_v2_budget.py','history_v2_contract.py','history_data_v2.py',
           'history_capture_v2.py','history_v2_worker.py','history_v2_evaluation.py','history_v2_finalize.py',
           'history_evaluation.py','history_data.py','prompts.py','guard.py','joint_guard.py')
    info={'schema':'history-v2','model_path':str(model),'revision':MODEL_REVISION,'seed':SEED,
          'dataset_counts':COUNTS,'gsm8k_min_exclusive':64,'c4_prefix_tokens':256,'max_new_tokens':65,
          'limit_bytes':limit,'requests_sha256':sha_file(root/'requests.jsonl'),
          'sources':{name:sha_file(Path(__file__).with_name(name)) for name in names}}
    path=root/'run_config.json'
    if path.exists() and read_json(path)!=info:raise RuntimeError('Frozen v2 run identity changed')
    if not path.exists():atomic_json(path,info)


def run_worker(root,model,monitor,mode,limit,*,dataset=None):
    job={'mode':mode,'model_key':'deepseek','revision':MODEL_REVISION,'model_path':str(model),
         'requests_path':str(root/'requests.jsonl'),'output_dir':str(root),'lease_path':str(monitor.path),
         'seed':SEED,'max_input_tokens':256,'max_new_tokens':65,'smoke_max_new_tokens':9,
         'gpu_memory_gib':34,'cpu_memory_gib':48,'result_limit_bytes':limit}
    if dataset:job['dataset']=dataset
    name=mode+('_'+dataset if dataset else '');path=root/'jobs'/(name+'.json')
    path.parent.mkdir(parents=True,exist_ok=True);save_job(path,job)
    module=('moe_am.history_v2_worker' if mode=='evaluate' else
            'moe_am.history_v2_finalize' if mode=='finalize' else 'moe_am.history_capture_v2')
    status(root,monitor,phase=mode,dataset=dataset)
    retry_container(monitor,['python','-m',module,'--job',str(path)],gpu=mode!='finalize',label='v2-'+name)


def workflow(root,model,monitor,limit):
    from .history_v2_finalize import validate_dataset
    v2_budget(limit_bytes=limit);rows=validate_inputs(root,model)
    status(root,monitor,phase='checking_runtime_and_v2_contracts')
    retry_container(monitor,['python','-m','moe_am.joint_environment','--output',str(root/'environment.json'),
        '--lease-path',str(monitor.path)],label='v2-runtime')
    for name in ('test_history_v2_budget.py','test_history_data_v2.py','test_history_v2_capture.py',
                 'test_history_v2_evaluation.py','test_history_v2_pipeline.py'):
        retry_container(monitor,['python','-m','unittest','discover','-s','/opt/moe/project/tests',
            '-p',name,'-v'],label='v2-check-'+name[:-3])
    freeze(root,model,limit)
    if not (root/'smoke'/'complete.json').is_file():run_worker(root,model,monitor,'smoke',limit)
    capture_marker(root,rows,'smoke')
    if not (root/'collect'/'complete.json').is_file():run_worker(root,model,monitor,'collect',limit)
    capture_marker(root,rows,'collect')
    if not (root/'route_replay_audit.json').is_file():run_worker(root,model,monitor,'calibrate',limit)
    calibration=validate_calibration(root);audit_sha=sha_file(root/'route_replay_audit.json')
    for dataset in COUNTS:
        marker=root/'evaluation'/dataset/'complete.json'
        if not marker.is_file():run_worker(root,model,monitor,'evaluate',limit,dataset=dataset)
        result=validate_dataset(root,dataset,audit_sha)
        if result.get('mode')!=calibration['route_mode']:raise ValueError('Evaluation route mode changed')
    if not (root/'complete.json').is_file():run_worker(root,model,monitor,'finalize',limit)
    result=read_json(root/'complete.json')
    if (result.get('passed') is not True or set(result.get('datasets_evaluated',[]))!=set(COUNTS)
            or result.get('request_count')!=sum(COUNTS.values()) or result.get('calibration_sha256')!=audit_sha
            or result.get('requests_sha256')!=sha_file(root/'requests.jsonl')
            or result.get('sampling_audit_sha256')!=sha_file(root/'sampling_audit.json')):
        raise ValueError('V2 final receipt differs')
    for dataset in COUNTS:
        if result.get('evaluation_complete_sha256',{}).get(dataset)!=sha_file(root/'evaluation'/dataset/'complete.json'):
            raise ValueError('V2 final evaluation receipt differs')
    outputs=result.get('output_sha256',{})
    if set(outputs)!={'summary.md','overall_comparison.csv'}:raise ValueError('V2 final inventory differs')
    for name,expected in outputs.items():
        if sha_file(root/name)!=expected:raise ValueError('V2 final artifact differs: '+name)
    status(root,monitor,phase='complete',datasets_evaluated=list(COUNTS))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','test','run','status'])
    parser.add_argument('--output-dir',type=Path,default=ROOT)
    parser.add_argument('--model-path',type=Path,default=MODEL_PATH)
    parser.add_argument('--limit-bytes',type=int,default=DEFAULT_LIMIT)
    args=parser.parse_args();root=args.output_dir.resolve();model=args.model_path.resolve()
    if root!=ROOT.resolve() or not model.is_dir():raise ValueError('Unexpected v2 results or model path')
    if args.command=='status':
        from .history_prediction import read_status
        print(json.dumps(read_status(root),ensure_ascii=False,indent=2));return
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    root.mkdir(parents=True,exist_ok=True)
    with (root/'controller.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            if args.command not in ('run','test'):raise RuntimeError('A v2 controller is already active')
            print('Waiting for v2 input preparation.',flush=True)
            fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            if args.command in ('prepare','test'):
                state=snapshot();pids=state.get('foreign_gpu_pids')
                if state.get('error') or not isinstance(pids,list) or any(type(p) is not int or p<=0 for p in pids):
                    raise RuntimeError('Existing GPU process inventory unavailable')
                with HistoryCPUMonitor(allowed_pids=set(pids)) as monitor:
                    configure(monitor,root,model)
                    if args.command=='prepare':prepare(root,model,monitor)
                    else:cpu_tests(root,monitor)
            else:
                with Monitor() as monitor:
                    configure(monitor,root,model);workflow(root,model,monitor,args.limit_bytes)
        except BaseException as exc:
            status(root,phase='stopped_error',error=repr(exc));raise


if __name__=='__main__':main()
