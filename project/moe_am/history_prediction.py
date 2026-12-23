"""Orchestrate the guarded DeepSeek history routing experiment."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import time

from .common import atomic_json, digest, now, read_json, sha_file
from .guard import retry_container
from .history_common import (BASE_IMAGE, DATASET_ORDER, DEFAULT_RUN, DISK_RESERVE,
                             GLOBAL_LIMIT, INPUT_TOKENS, MAX_NEW_TOKENS, MODEL_PATH,
                             MODEL_REPO, MODEL_REVISION, REQUEST_COUNT, RESULTS_ROOT,
                             SEED, DATASETS, EPSILON, disk_budget)
from .joint_guard import Monitor
from .pipeline import configure_mounts, guard_probe, save_job


def status_write(root, monitor=None, **fields):
    value = dict(updated_at=now(), registry='deepseek-history-prediction-v1', **fields)
    if monitor is not None:
        value['lease_path'] = str(monitor.path)
    atomic_json(Path(root) / 'status.json', value)
    print(json.dumps(fields, ensure_ascii=False), flush=True)


def validate_paths(root, model_path):
    root, model_path = Path(root).resolve(), Path(model_path).resolve()
    if (root.parent != RESULTS_ROOT.resolve()
            or root.name in ('run_20261028_v1','run_qwen3_20261029_v2')):
        raise ValueError('Experiment must use a new dedicated directory immediately below the shared results root')
    if root.is_relative_to(model_path) or model_path.is_relative_to(root):
        raise ValueError('Results must not overlap model assets')
    if not model_path.is_dir():
        raise ValueError('The pinned local DeepSeek checkpoint does not exist')
    return root, model_path


def configure(monitor, root, model_path):
    from types import SimpleNamespace
    configure_mounts(monitor, SimpleNamespace(model_path=['deepseek='+str(model_path)],
        output_dir=root, output=None, requests=None, collection_dir=None))


def read_status(root):
    root = Path(root)
    status_path = root / 'status.json'
    stage = read_json(status_path) if status_path.exists() else {}
    lease_path = stage.get('lease_path')
    lease = {}
    if lease_path and Path(lease_path).is_file():
        lease = read_json(lease_path)
    try:
        owner = int(Path(lease_path).stem.split('_',1)[0]) if lease_path else 0
    except (ValueError, TypeError):
        owner = 0
    alive = owner > 0 and Path('/proc', str(owner)).exists()
    fresh = bool(alive and time.time() <= lease.get('expires_at',0))
    phase = stage.get('phase','not_started')
    if phase not in ('complete','stopped_error','length_preflight_complete','smoke_complete',
                     'collect_complete','calibrate_complete','no_eligible_data') and stage:
        if not fresh:
            phase='controller_stopped_or_lease_unknown'
        elif not lease.get('idle'):
            phase='waiting_business'
        elif lease.get('idle_seconds',0)<60:
            phase='waiting_continuous_idle_window'
    audit_path=root/'sampling_audit.json'
    audit=read_json(audit_path) if audit_path.is_file() else {}
    datasets={}
    for dataset in DATASET_ORDER:
        record=audit.get('datasets',{}).get(dataset,{})
        checkpoint=root/'sampling_checkpoint'/(dataset+'.complete.json')
        if not record and checkpoint.is_file():
            record=read_json(checkpoint).get('payload',{})
        datasets[dataset]={'input_status':record.get('status','not_checked'),
            'eligible_count':record.get('eligible_count'), 'selected_count':record.get('selected_count')}
    # Progress counts committed receipts, not partially written files. Full SHA
    # verification remains the responsibility of the stage acceptance gates.
    for meta_path in (root/'trace_metadata').glob('*.json'):
        try:
            meta=read_json(meta_path);dataset=meta.get('dataset');trace=(root/meta.get('trace_path','')).resolve()
            if (dataset in datasets and meta.get('passed') is True and trace.is_relative_to(root.resolve())
                    and trace.is_file() and type(meta.get('n_decode')) is int):
                d=datasets[dataset];d['committed_traces']=d.get('committed_traces',0)+1
                d['committed_decode_tokens']=d.get('committed_decode_tokens',0)+meta['n_decode']
        except (ValueError,OSError,TypeError):
            continue
    for dataset,d in datasets.items():
        d.setdefault('committed_traces',0);d.setdefault('committed_decode_tokens',0)
        count=0
        for path in (root/'evaluation'/dataset/'requests').glob('*/complete.json'):
            try:
                entry=read_json(path)
                if entry.get('passed') is True and entry.get('dataset')==dataset:count+=1
            except (ValueError,OSError,TypeError):continue
        d['committed_evaluations']=count
        d['evaluation_complete']=(root/'evaluation'/dataset/'complete.json').is_file()
    return {'activity':phase,'recorded_stage':stage,'controller_alive':alive,'lease_fresh':fresh,
            'business_idle':lease.get('idle') if fresh else None,
            'blockers':lease.get('gpu_service_blockers',[]) if fresh else [],
            'platform_gpu_visibility':(lease.get('platform_gpu_visibility') or {}).get('status') if fresh else 'unknown',
            'datasets':datasets,'output_dir':str(root),
            'preflight_complete':audit.get('passed') is True,
            'smoke_complete':(root/'smoke'/'complete.json').is_file(),
            'collection_complete':(root/'collect'/'complete.json').is_file(),
            'calibration_complete':(root/'route_replay_audit.json').is_file(),
            'finished':(root/'complete.json').is_file() or phase=='no_eligible_data'}


def prepare(root, model_path, monitor):
    disk_budget()
    status_write(root, monitor, phase='checking_preflight_contracts')
    retry_container(monitor, ['python','-m','unittest','discover','-s','/opt/moe/project/tests',
        '-p','test_history_data.py','-v'], label='history-preflight-tests')
    status_write(root, monitor, phase='preparing_length_preflight')
    retry_container(monitor, ['python','-m','moe_am.history_data', '--output-dir',str(root),
        '--model-path',str(model_path),'--num-requests',str(REQUEST_COUNT),'--seed',str(SEED),
        '--input-tokens',str(INPUT_TOKENS),'--lease-path',str(monitor.path)], label='history-length-preflight')
    audit=read_json(root/'sampling_audit.json')
    if (audit.get('passed') is not True or audit.get('requests_sha256')!=sha_file(root/'requests.jsonl')
            or set(audit.get('datasets',{})) != set(DATASET_ORDER)):
        raise RuntimeError('Length preflight did not commit matching input identities')
    for dataset in DATASET_ORDER:
        info=audit['datasets'][dataset]
        if info.get('status') not in ('eligible','insufficient_length'):
            raise RuntimeError('Unknown dataset eligibility status')
        expected = REQUEST_COUNT if info['status']=='eligible' else 0
        if info.get('selected_count')!=expected:
            raise RuntimeError('Selected input count differs from eligibility')
    status_write(root,monitor,phase='length_preflight_complete',
        datasets={k:{'status':v['status'],'eligible_count':v['eligible_count'],'selected_count':v['selected_count']}
                  for k,v in audit['datasets'].items()})
    return audit


def validated_preflight(root, model_path):
    path=root/'sampling_audit.json'; inputs=root/'requests.jsonl'
    if not path.is_file() or not inputs.is_file():
        raise ValueError('Complete all three dataset length preflights first')
    audit=read_json(path);config=audit.get('configuration',{})
    if (audit.get('passed') is not True or audit.get('seed')!=SEED or audit.get('input_tokens')!=INPUT_TOKENS
            or audit.get('requests_sha256')!=sha_file(inputs) or audit.get('configuration_sha256')!=digest(config)
            or config.get('dataset_specs')!=DATASETS or config.get('sampling_source_sha256')!=sha_file(Path(__file__).with_name('history_data.py'))
            or config.get('source_reader_sha256')!=sha_file(Path(__file__).with_name('prompts.py'))):
        raise ValueError('Preflight configuration, input SHA or source identity differs')
    tokenizer=config.get('tokenizer',{})
    if (tokenizer.get('repo')!=MODEL_REPO or tokenizer.get('revision')!=MODEL_REVISION
            or tokenizer.get('path')!=str(model_path) or tokenizer.get('receipt_sha256')!=sha_file(model_path/'.moe_am_verified.json')):
        raise ValueError('Preflight tokenizer checkpoint identity differs')
    for name,expected in tokenizer.get('files_sha256',{}).items():
        if Path(name).name!=name or sha_file(model_path/name)!=expected:
            raise ValueError('Preflight tokenizer asset changed: '+name)
    rows=[];seen=set()
    for line in inputs.read_text(encoding='utf-8').splitlines():
        if not line.strip():continue
        row=json.loads(line); key=(row.get('dataset'),row.get('id'))
        if (key in seen or key[0] not in DATASET_ORDER or not isinstance(key[1],str)
                or not isinstance(row.get('document_group'),str) or not row['document_group']
                or not isinstance(row.get('input_ids'),list) or len(row['input_ids'])!=INPUT_TOKENS
                or any(type(v) is not int or v<0 for v in row['input_ids'])):
            raise ValueError('Prepared input identity, token IDs or groups are invalid')
        seen.add(key);rows.append(row)
    eligible=[]
    for dataset in DATASET_ORDER:
        item=audit.get('datasets',{}).get(dataset,{})
        if item.get('status') not in ('eligible','insufficient_length'):
            raise ValueError('A dataset has no final preflight status')
        selected=[r['id'] for r in rows if r['dataset']==dataset]
        wanted=REQUEST_COUNT if item['status']=='eligible' else 0
        count=item.get('eligible_count')
        if (type(count) is not int or count<0 or (count>=REQUEST_COUNT)!=(wanted==REQUEST_COUNT)
                or item.get('selected_count')!=wanted or len(selected)!=wanted or selected!=item.get('selected_ids')):
            raise ValueError('Prepared request IDs differ from preflight audit: '+dataset)
        if wanted:eligible.append(dataset)
    return audit,rows,eligible


def freeze_configuration(root,model_path):
    names=('history_common.py','history_data.py','history_capture.py','history_evaluation.py',
           'history_worker.py','history_finalize.py','history_prediction.py','joint_guard.py','guard.py')
    config={'registry':'deepseek-history-prediction-v1','model_repo':MODEL_REPO,'model_revision':MODEL_REVISION,
        'model_path':str(model_path),'base_image':BASE_IMAGE,'datasets':DATASETS,'requests_per_dataset':REQUEST_COUNT,
        'seed':SEED,'input_tokens':INPUT_TOKENS,'max_new_tokens':MAX_NEW_TOKENS,'smoke_max_new_tokens':9,
        'dtype':'bfloat16','attention_backend':'eager','experts_backend':'eager','template':'{text}',
        'target_layers':list(range(2,27)),'top_k':6,'bootstrap_repetitions':2000,'epsilon':EPSILON,
        'gpu_memory_gib':34,'cpu_memory_gib':48,'global_result_limit':GLOBAL_LIMIT,'disk_reserve':DISK_RESERVE,
        'source_sha256':{name:sha_file(Path(__file__).with_name(name)) for name in names}}
    path=root/'run_config.json'
    if path.exists() and read_json(path)!=config:
        raise RuntimeError('Frozen run configuration or implementation changed; preserve artifacts and diagnose')
    if not path.exists():atomic_json(path,config)
    return config


def trace_stem(row):
    return row['dataset']+'_'+hashlib.sha256(row['id'].encode()).hexdigest()[:24]


def validate_capture(root,mode,rows):
    phase=root/mode/'complete.json';marker=read_json(phase)
    expected=rows[:1] if mode=='smoke' else rows
    if (marker.get('passed') is not True or marker.get('mode')!=mode or marker.get('actual_cuda') is not True
            or marker.get('actual_official_checkpoint') is not True or marker.get('request_count')!=len(expected)
            or marker.get('requests_sha256')!=sha_file(root/'requests.jsonl')
            or marker.get('native_router_expert_arguments_equal') is not True or marker.get('cache_checks_passed') is not True):
        raise ValueError('Incomplete native '+mode+' marker')
    if mode=='smoke' and (marker.get('hook_generation_equal') is not True or marker.get('residual_checks_passed') is not True):
        raise ValueError('Native smoke lacks hook/residual verification')
    trace_root=root/'smoke' if mode=='smoke' else root
    total=0
    for row in expected:
        meta=read_json(trace_root/'trace_metadata'/(trace_stem(row)+'.json'))
        path=(trace_root/meta['trace_path']).resolve()
        if (not path.is_relative_to(trace_root.resolve()) or not path.is_file()
                or meta.get('passed') is not True or meta.get('id')!=row['id']
                or meta.get('dataset')!=row['dataset'] or meta.get('document_group')!=row['document_group']
                or meta.get('input_ids')!=row['input_ids'] or meta.get('identity')!=marker['identity']
                or sha_file(path)!=meta.get('trace_sha256')):
            raise ValueError('Committed native request trace differs: '+row['id'])
        total+=meta['n_decode']
    if marker.get('n_decode_total')!=total or (mode=='smoke' and total<1):
        raise ValueError('Native decode count differs or smoke has no decode')
    return marker


def validate_calibration(root):
    audit=read_json(root/'route_replay_audit.json');collect=read_json(root/'collect/complete.json')
    counts=audit.get('counts',{});total=collect.get('n_decode_total',0)
    invalid=audit.get('invalid_router_states')
    if not isinstance(invalid,list) or len(invalid)!=counts.get('invalid_router_states'):
        raise ValueError('Global calibration invalid-state inventory is incomplete')
    keys=[]
    for state in invalid:
        if (not isinstance(state,dict) or state.get('dataset') not in DATASET_ORDER
                or not isinstance(state.get('id'),str) or type(state.get('decode_step')) is not int
                or state['decode_step']<0 or type(state.get('layer')) is not int
                or not 1<=state['layer']<=26 or not isinstance(state.get('reason'),str) or not state['reason']):
            raise ValueError('Malformed calibration invalid-state record')
        keys.append((state['dataset'],state['id'],state['decode_step'],state['layer']))
    if len(keys)!=len(set(keys)):
        raise ValueError('Duplicate calibration invalid-state coordinate')
    if (audit.get('passed') is not True or audit.get('route_mode') not in ('native','simplified')
            or audit.get('global_mode_applies_to_all_datasets_and_methods') is not True
            or audit.get('collection_complete_sha256')!=sha_file(root/'collect/complete.json')
            or audit.get('requests_sha256')!=sha_file(root/'requests.jsonl')
            or counts.get('residual_reconstruction_checks')!=25*total
            or counts.get('valid_router_states',0)+counts.get('invalid_router_states',0)!=26*total
            or counts.get('native_set_different')!=0
            or (audit['route_mode']=='simplified' and counts.get('simplified_set_different')!=0)):
        raise ValueError('Global real-state numerical calibration is incomplete')
    return audit


def job_for(root,model_path,monitor,mode,**extra):
    job={'mode':mode,'model_key':'deepseek','revision':MODEL_REVISION,'model_path':str(model_path),
         'requests_path':str(root/'requests.jsonl'),'output_dir':str(root),'run_root':str(root),
         'lease_path':str(monitor.path),'seed':SEED,'max_input_tokens':INPUT_TOKENS,
         'max_new_tokens':MAX_NEW_TOKENS,'smoke_max_new_tokens':9,'gpu_memory_gib':34,'cpu_memory_gib':48}
    job.update(extra)
    name=mode+('_'+extra['dataset'] if 'dataset' in extra else '')
    path=root/'jobs'/(name+'.json');path.parent.mkdir(parents=True,exist_ok=True);save_job(path,job)
    return path


def validate_evaluation(root,dataset,calibration):
    base=root/'evaluation'/dataset;record=read_json(base/'complete.json')
    if (record.get('passed') is not True or record.get('dataset')!=dataset
            or record.get('request_count')!=REQUEST_COUNT or record.get('mode')!=calibration['route_mode']
            or record.get('calibration_sha256')!=sha_file(root/'route_replay_audit.json')):
        raise ValueError('Evaluation dataset completion differs: '+dataset)
    required={'prediction_events.jsonl','request_metrics.csv','layer_metrics.csv',
              'overall_metrics.csv','comparisons.csv','summary.md'}
    outputs=record.get('output_sha256',{})
    if set(outputs)!=required:raise ValueError('Evaluation output inventory differs: '+dataset)
    for name,expected in outputs.items():
        path=base/name
        if path.is_symlink() or not path.is_file() or sha_file(path)!=expected:
            raise ValueError('Evaluation output failed SHA verification: '+str(path))
    commits=record.get('request_commit_sha256',{})
    if not isinstance(commits,dict) or len(commits)!=REQUEST_COUNT:
        raise ValueError('Evaluation request receipt inventory differs: '+dataset)
    for folder,expected in commits.items():
        if Path(folder).name!=folder:raise ValueError('Unsafe evaluation request path')
        path=base/'requests'/folder/'complete.json'
        if path.is_symlink() or not path.is_file() or sha_file(path)!=expected:
            raise ValueError('Evaluation request receipt failed SHA verification: '+str(path))
        receipt=read_json(path)
        if (receipt.get('passed') is not True or receipt.get('dataset')!=dataset
                or receipt.get('identity')!=record.get('identity')):
            raise ValueError('Evaluation request identity differs: '+str(path))
        for filename,key in [('events.jsonl','events_sha256'),('request_metrics.csv','metrics_sha256')]:
            item=path.parent/filename
            if item.is_symlink() or not item.is_file() or sha_file(item)!=receipt.get(key):
                raise ValueError('Evaluation request artifact failed SHA verification: '+str(item))
    return record


def validate_final(root,eligible):
    result=read_json(root/'complete.json')
    if (result.get('passed') is not True or result.get('datasets_evaluated')!=eligible
            or result.get('requests_sha256')!=sha_file(root/'requests.jsonl')
            or result.get('sampling_audit_sha256')!=sha_file(root/'sampling_audit.json')
            or result.get('calibration_sha256')!=sha_file(root/'route_replay_audit.json')):
        raise ValueError('Final campaign completion is invalid')
    commits=result.get('evaluation_complete_sha256',{})
    if set(commits)!=set(eligible):raise ValueError('Final evaluation inventory differs')
    for dataset,expected in commits.items():
        if sha_file(root/'evaluation'/dataset/'complete.json')!=expected:
            raise ValueError('Final evaluation receipt SHA differs: '+dataset)
    outputs=result.get('output_sha256',{})
    if set(outputs)!={'prediction_events.jsonl','request_metrics.csv','layer_metrics.csv','summary.md'}:
        raise ValueError('Final output inventory differs')
    for name,expected in outputs.items():
        path=root/name
        if path.is_symlink() or not path.is_file() or sha_file(path)!=expected:
            raise ValueError('Final artifact failed SHA verification: '+str(path))
    return result


def worker(monitor,root,model_path,mode,*,dataset=None):
    extra={'dataset':dataset} if dataset else {}
    path=job_for(root,model_path,monitor,mode,**extra)
    module='moe_am.history_worker' if mode=='evaluate' else 'moe_am.history_finalize' if mode=='finalize' else 'moe_am.history_capture'
    status_write(root,monitor,phase=mode,dataset=dataset)
    retry_container(monitor,['python','-m',module,'--job',str(path)],gpu=mode!='finalize',
                    label='history-'+mode+('-'+dataset if dataset else ''))


def workflow(root,model_path,monitor,command):
    disk_budget()
    status_write(root,monitor,phase='checking_runtime_and_contracts')
    retry_container(monitor,['python','-m','moe_am.joint_environment','--output',str(root/'environment.json'),
        '--lease-path',str(monitor.path)],label='history-environment-audit')
    retry_container(monitor,['python','-m','unittest','discover','-s','/opt/moe/project/tests','-v'],label='history-all-cpu-tests')
    if not (root/'sampling_audit.json').is_file():prepare(root,model_path,monitor)
    audit,rows,eligible=validated_preflight(root,model_path)
    freeze_configuration(root,model_path)
    if not eligible:
        text='所有数据集未达到至少32条、每条至少256 Token的输入条件；未启动模型采集或预测。\n'
        (root/'summary.md').write_text(text,encoding='utf-8')
        status_write(root,monitor,phase='no_eligible_data',datasets={d:audit['datasets'][d]['eligible_count'] for d in DATASET_ORDER})
        return
    guard_probe(monitor)
    if command in ('run','smoke'):
        if not (root/'smoke/complete.json').is_file():worker(monitor,root,model_path,'smoke')
        validate_capture(root,'smoke',rows)
        if command=='smoke':
            status_write(root,monitor,phase='smoke_complete');return
    if command in ('run','collect'):
        validate_capture(root,'smoke',rows)
        if not (root/'collect/complete.json').is_file():worker(monitor,root,model_path,'collect')
        validate_capture(root,'collect',rows)
        if command=='collect':
            status_write(root,monitor,phase='collect_complete');return
    if command in ('run','calibrate'):
        validate_capture(root,'collect',rows)
        if not (root/'route_replay_audit.json').is_file():worker(monitor,root,model_path,'calibrate')
        validate_calibration(root)
        if command=='calibrate':
            status_write(root,monitor,phase='calibrate_complete');return
    if command in ('run','evaluate'):
        validate_capture(root,'collect',rows);calibration=validate_calibration(root)
        for dataset in eligible:
            marker=root/'evaluation'/dataset/'complete.json'
            if not marker.is_file():worker(monitor,root,model_path,'evaluate',dataset=dataset)
            validate_evaluation(root,dataset,calibration)
        if not (root/'complete.json').is_file():worker(monitor,root,model_path,'finalize')
        result=validate_final(root,eligible)
        status_write(root,monitor,phase='complete',datasets_evaluated=eligible,
                     datasets_skipped=result['datasets_skipped'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','smoke','collect','calibrate','evaluate','run','status'])
    p.add_argument('--output-dir',type=Path,default=DEFAULT_RUN)
    p.add_argument('--model-path',type=Path,default=MODEL_PATH)
    args=p.parse_args();root,model_path=validate_paths(args.output_dir,args.model_path)
    if args.command=='status':
        print(json.dumps(read_status(root),ensure_ascii=False,indent=2));return
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    root.mkdir(parents=True,exist_ok=True)
    lock=(root/'controller.lock').open('a')
    owned_lock=False
    try:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            if args.command!='run':
                raise RuntimeError('A history experiment controller already owns this run')
            print('Waiting for the existing history controller to release its lock.',flush=True)
            fcntl.flock(lock,fcntl.LOCK_EX)
        owned_lock=True
        with Monitor() as monitor:
            configure(monitor,root,model_path)
            if args.command=='prepare':
                prepare(root,model_path,monitor)
            else:
                workflow(root,model_path,monitor,args.command)
    except BaseException as exc:
        if owned_lock:status_write(root,phase='stopped_error',error=repr(exc))
        raise
    finally:
        lock.close()


if __name__=='__main__':main()
