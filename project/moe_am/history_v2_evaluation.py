"""Auditable compressed-event evaluation for the larger history study.

The existing event broker and statistical calculations are reused verbatim.
Request event files are gzip-compressed without loss and indexed instead of
being concatenated into two additional full copies.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import time
import uuid

from .common import atomic_json, check_lease, digest, now, sha_file
from .history_common import RESULTS_ROOT
from .history_v2_budget import DEFAULT_LIMIT, v2_budget
from . import history_evaluation as old

COUNTS = {'c4':200, 'gsm8k':50}


def _folder(index, request_id):
    return f'{index:04d}_{hashlib.sha256(str(request_id).encode()).hexdigest()[:12]}'


def _verify_request(folder, identity, request):
    marker=folder/'complete.json';entry=json.loads(marker.read_text(encoding='utf-8'))
    if (entry.get('passed') is not True or entry.get('identity')!=identity
            or entry.get('request_id')!=str(request['id']) or entry.get('dataset')!=request['dataset']
            or entry.get('events_sha256')!=sha_file(folder/'events.jsonl.gz')
            or entry.get('metrics_sha256')!=sha_file(folder/'request_metrics.csv')):
        raise ValueError('Committed v2 evaluation request changed: '+str(folder))
    return entry


def _request_result(output,request,index,identity,bank,gate,mode,layers,top_k,expert_count,
                    lease_path,invalid_by_state,limit_bytes):
    final=output/'requests'/_folder(index,request['id'])
    if (final/'complete.json').is_file():
        _verify_request(final,identity,request)
        return old._read_csv(final/'request_metrics.csv')
    if final.exists():raise ValueError('Uncommitted final request folder exists')
    parent=final.parent;parent.mkdir(parents=True,exist_ok=True)
    for stale in parent.glob('.'+final.name+'.*.partial'):
        if stale.is_dir() and not stale.is_symlink():shutil.rmtree(stale)
    staging=parent/('.'+final.name+'.'+uuid.uuid4().hex+'.partial');staging.mkdir()
    stats={};count=0;last_budget=time.monotonic()
    try:
        with (staging/'events.jsonl.gz').open('wb') as raw:
            with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0,compresslevel=3) as zipped:
                with io.TextIOWrapper(zipped,encoding='utf-8') as stream:
                    for step in range(request['a'].shape[0]):
                        for layer in layers:
                            if count%16==0:check_lease(lease_path)
                            if time.monotonic()-last_budget>=10:
                                v2_budget(8<<20,limit_bytes=limit_bytes);last_budget=time.monotonic()
                            event=old.predict_event(bank,request,step,layer,gate,mode,top_k=top_k,
                                                    expert_count=expert_count,invalid_by_state=invalid_by_state)
                            old._accumulate(stats,event)
                            stream.write(json.dumps(event,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
                            count+=1
            raw.flush();os.fsync(raw.fileno())
        rows=old._rows_for_request(stats,request,layers)
        old._write_csv(staging/'request_metrics.csv',rows)
        check_lease(lease_path);v2_budget(8<<20,limit_bytes=limit_bytes)
        atomic_json(staging/'complete.json',{'passed':True,'identity':identity,'request_id':str(request['id']),
            'dataset':request['dataset'],'event_count':count,'decode_count':request['a'].shape[0],
            'event_format':'lossless_jsonl_gzip','events_sha256':sha_file(staging/'events.jsonl.gz'),
            'metrics_sha256':sha_file(staging/'request_metrics.csv'),'completed_at':now()})
        staging.replace(final);v2_budget(limit_bytes=limit_bytes)
        print(json.dumps({'phase':'history_v2_evaluated_request','dataset':request['dataset'],
                          'id':str(request['id']),'events':count}),flush=True)
        return rows
    finally:
        if staging.exists():shutil.rmtree(staging)


def evaluate_dataset(records,gate,output_dir,*,mode,seed=17,lease_path=None,calibration_sha256,
                     invalid_router_states=(),limit_bytes=DEFAULT_LIMIT,layers=tuple(range(2,27)),
                     expert_count=64,top_k=6,repetitions=2000,allow_fixture=False):
    import torch
    records=sorted(records,key=lambda r:str(r['id']));layers=tuple(layers)
    if not records:raise ValueError('Dataset contains no records')
    dataset=records[0]['dataset']
    if mode not in ('native','simplified') or not layers or any(l<2 for l in layers):
        raise ValueError('A calibrated routing mode and valid layers are required')
    if not allow_fixture and (dataset not in COUNTS or len(records)!=COUNTS[dataset]
            or layers!=tuple(range(2,27)) or expert_count!=64 or top_k!=6 or repetitions!=2000):
        raise ValueError('Formal v2 requires C4=200/GSM8K=50 and the fixed router/statistics protocol')
    if not isinstance(calibration_sha256,str) or len(calibration_sha256)!=64:
        raise ValueError('Global route calibration SHA is required')
    by_id={str(r['id']):r for r in records};invalid_by_state={};binding=[]
    for state in invalid_router_states:
        if state.get('dataset')!=dataset:continue
        rid=str(state['id']);step=state['decode_step'];layer=state['layer'];reason=str(state['reason'])
        if (rid not in by_id or type(step) is not int or not 0<=step<by_id[rid]['a'].shape[0]
                or type(layer) is not int or not 1<=layer<=max(layers) or not reason):
            raise ValueError('Malformed invalid-router-state record')
        invalid_by_state.setdefault((rid,step,layer),[]).append(reason)
        binding.append({'dataset':dataset,'id':rid,'decode_step':step,'layer':layer,'reason':reason})
    binding.sort(key=lambda x:(x['id'],x['decode_step'],x['layer'],x['reason']))
    old._validate_records(records,layers,expert_count,top_k,invalid_by_state)
    output=Path(output_dir).resolve()
    if not allow_fixture and not output.is_relative_to(RESULTS_ROOT.resolve()):
        raise ValueError('Evaluation output escapes the shared results budget')
    output.mkdir(parents=True,exist_ok=True)
    identity=digest({'protocol':'history-prediction-v2-compressed-events',
        'implementation_sha256':sha_file(__file__),'event_broker_sha256':sha_file(old.__file__),
        'calibration_sha256':calibration_sha256,'mode':mode,'seed':seed,'layers':layers,
        'expert_count':expert_count,'top_k':top_k,'bootstrap_repetitions':repetitions,
        'invalid_router_states':binding,'records':[{'id':str(r['id']),'dataset':r['dataset'],
            'document_group':r['document_group'],'trace_sha256':r['trace_sha256']} for r in records]})
    complete=output/'complete.json'
    if complete.is_file():
        existing=json.loads(complete.read_text(encoding='utf-8'))
        if existing.get('passed') is not True or existing.get('identity')!=identity:
            raise ValueError('Completed v2 evaluation identity changed')
        for name,sha in existing['output_sha256'].items():
            if Path(name).name!=name or (output/name).is_symlink() or sha_file(output/name)!=sha:
                raise ValueError('Completed v2 output changed')
        commits=existing.get('request_commit_sha256',{})
        if len(commits)!=len(records):raise ValueError('V2 request inventory incomplete')
        for index,request in enumerate(records):
            folder=output/'requests'/_folder(index,request['id'])
            if commits.get(folder.name)!=sha_file(folder/'complete.json'):raise ValueError('Request receipt changed')
            _verify_request(folder,identity,request)
        return existing
    check_lease(lease_path);v2_budget(16<<20,limit_bytes=limit_bytes)
    with torch.inference_mode():
        bank=old.FeatureBank(records,gate,layers,expert_count,lease_path)
        rows=[]
        for index,request in enumerate(records):
            check_lease(lease_path)
            rows.extend(_request_result(output,request,index,identity,bank,gate,mode,layers,top_k,
                        expert_count,lease_path,invalid_by_state,limit_bytes))
    check_lease(lease_path)
    layer_rows,overall,comparisons=old._aggregate(rows,records,layers,seed,repetitions)
    v2_budget(16<<20,limit_bytes=limit_bytes)
    for name,data in [('request_metrics.csv',rows),('layer_metrics.csv',layer_rows),
                      ('overall_metrics.csv',overall),('comparisons.csv',comparisons)]:
        old._write_csv(output/name,data)
    index_path=output/'events_index.jsonl';partial=output/'.events_index.jsonl.partial'
    with partial.open('w',encoding='utf-8') as stream:
        for index,request in enumerate(records):
            check_lease(lease_path)
            folder=output/'requests'/_folder(index,request['id']);entry=_verify_request(folder,identity,request)
            item={'dataset':dataset,'request_id':str(request['id']),'event_count':entry['event_count'],
                  'file':str((folder/'events.jsonl.gz').relative_to(output)),
                  'sha256':entry['events_sha256'],'encoding':'gzip JSONL'}
            stream.write(json.dumps(item,ensure_ascii=False,sort_keys=True)+'\n')
        stream.flush();os.fsync(stream.fileno())
    partial.replace(index_path)
    def pct(x):return 'N/A' if x is None else f'{100*float(x):.2f}%'
    lines=[f'# {dataset} 历史轨迹预测','',f'请求数 {len(records)}；主比较排除首个 decode；路由模式：{mode}；请求及目标层等权。',
           '同任务内组留一及已完成的当前请求历史；不可用回退同阶段基线。','',
           '| 阶段 | 方法 | Recall@6 | 完整命中率 | 相对基线 | 95%区间 |','|---|---|---:|---:|---:|---:|']
    for row in overall:
        if row['scope']=='main':
            lines.append(f"| {row['stage']} | {row['method']} | {pct(row['recall_at_k'])} | {pct(row['exact_match'])} | {pct(row['gain_vs_baseline'])} | [{pct(row['gain_vs_baseline_ci_low'])}, {pct(row['gain_vs_baseline_ci_high'])}] |")
    lines+=['',f'配对请求 bootstrap {repetitions} 次；留一历史库相互重叠，区间仅描述本数据条件下的不确定性。',
            '事件逐请求无损压缩保存，坐标和 SHA 见 events_index.jsonl。','']
    (output/'summary.md').write_text('\n'.join(lines),encoding='utf-8')
    names=['events_index.jsonl','request_metrics.csv','layer_metrics.csv','overall_metrics.csv','comparisons.csv','summary.md']
    folders=[output/'requests'/_folder(i,r['id']) for i,r in enumerate(records)]
    def event_count(scope,field):
        return sum(int(row[field]) for row in rows if row['scope']==scope and row['stage']=='first' and row['method']=='baseline')
    result={'passed':True,'dataset':dataset,'request_count':len(records),'identity':identity,'mode':mode,'seed':seed,
        'calibration_sha256':calibration_sha256,'target_layers':list(layers),'main_events':event_count('main','n_events'),
        'main_events_excluded_invalid':event_count('main','invalid_events'),'cold_start_events':event_count('cold_start','n_events'),
        'cold_start_events_excluded_invalid':event_count('cold_start','invalid_events'),'bootstrap_repetitions':repetitions,
        'actual_route_prediction_only':True,'invalid_router_state_count':len(binding),'event_format':'lossless_jsonl_gzip',
        'request_commit_sha256':{folder.name:sha_file(folder/'complete.json') for folder in folders},
        'output_sha256':{name:sha_file(output/name) for name in names},'completed_at':now()}
    check_lease(lease_path);v2_budget(limit_bytes=limit_bytes);atomic_json(complete,result)
    return result
