"""Verify and publish the GSM8K full-trajectory accuracy/timing report."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import time

from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file
from .history_v2_budget import v2_budget

LIMIT=24<<30
METHODS=('baseline','time','space','full')
STAGES=('first','corrected')
LAYERS=tuple(range(2,27))


def _safe(base,name):
    name=Path(name)
    if name.is_absolute() or len(name.parts)!=1 or name.name in ('.','..'):
        raise ValueError('Unsafe artifact name')
    path=base/name
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(base.resolve()):
        raise ValueError('Missing or unsafe artifact: '+str(path))
    return path


def _validate_outputs(base,marker,required):
    value=read_json(base/marker);outputs=value.get('output_sha256')
    if value.get('passed') is not True or not isinstance(outputs,dict) or set(outputs)!=set(required):
        raise ValueError('Incomplete or malformed output receipt: '+str(base/marker))
    for name,sha in outputs.items():
        if sha_file(_safe(base,name))!=sha:raise ValueError('Output SHA differs: '+str(base/name))
    return value


def _accuracy(root):
    base=root/'accuracy';required=['accuracy_by_request.csv','accuracy_by_layer.csv','accuracy_overall.csv','paired_comparisons.csv']
    value=_validate_outputs(base,'complete.json',required)
    if value.get('requests')!=50 or value.get('target_layers')!=list(LAYERS) or value.get('bootstrap_repetitions')!=2000:
        raise ValueError('Accuracy sample or bootstrap contract differs')
    if value.get('reproduction_sha256')!=sha_file(root/'reproduce'/'complete.json'):
        raise ValueError('Accuracy reproduction receipt differs')
    commits=value.get('request_receipts',{})
    if not isinstance(commits,dict) or len(commits)!=50:raise ValueError('Accuracy request inventory incomplete')
    for folder,sha in commits.items():
        if Path(folder).name!=folder:raise ValueError('Unsafe accuracy request folder')
        parent=base/'requests'/folder;receipt=_safe(parent,'complete.json')
        if sha_file(receipt)!=sha:raise ValueError('Accuracy request receipt changed')
        entry=read_json(receipt)
        if (entry.get('passed') is not True or entry.get('identity')!=value.get('identity')
                or sha_file(_safe(parent,'events.jsonl.gz'))!=entry.get('events_sha256')
                or sha_file(_safe(parent,'accuracy_by_request.csv'))!=entry.get('metrics_sha256')):
            raise ValueError('Accuracy request artifact changed')
    return value


def _replay(root):
    base=root/'replay';required=['timing_events.csv','timing_tokens.csv','timing_summary.csv','setup_and_memory.json']
    value=_validate_outputs(base,'complete.json',required)
    if value.get('request_count')!=5 or value.get('rounds')!=3 or value.get('mode')!='native':
        raise ValueError('Replay sample/round/router differs')
    validation=read_json(root/'replay_validation'/'complete.json')
    if (validation.get('passed') is not True or validation.get('request_count')!=50
            or validation.get('precheck_sha256')!=sha_file(root/'precheck.json')
            or len(validation.get('request_receipt_sha256',{}))!=50):
        raise ValueError('Online legacy validation incomplete')
    for name,sha in validation['request_receipt_sha256'].items():
        if sha_file(_safe(root/'replay_validation'/'requests',name))!=sha:
            raise ValueError('Online legacy validation receipt changed')
    smoke=read_json(base/'smoke'/'complete.json')
    if (smoke.get('passed') is not True or smoke.get('identity')!=value.get('identity')
            or sha_file(_safe(base/'smoke','events.csv'))!=smoke.get('events_sha256')
            or sha_file(_safe(base/'smoke','tokens.csv'))!=smoke.get('tokens_sha256')):
        raise ValueError('Replay smoke identity or outputs differ')
    commits=sorted((base/'requests').glob('[0-9][0-9][0-9][0-9]_*'))
    if len(commits)!=5:raise ValueError('Replay request inventory incomplete')
    for folder in commits:
        entry=read_json(_safe(folder,'complete.json'))
        if entry.get('passed') is not True or entry.get('identity')!=value.get('identity'):
            raise ValueError('Replay request identity changed')
        for name,sha in entry.get('output_sha256',{}).items():
            if sha_file(_safe(folder,name))!=sha:raise ValueError('Replay request artifact changed')
    return value


def _decode(root):
    base=root/'decode';done=base/'complete.json';missing=base/'unmeasured.json'
    if done.exists() and missing.exists():raise ValueError('Conflicting measured and unmeasured decode receipts')
    if missing.is_file():
        value=read_json(missing)
        if value.get('status')!='unmeasured' or not value.get('reason'):
            raise ValueError('Unmeasured decode lacks a reason')
        return 'unmeasured',value,[]
    if not done.is_file():raise ValueError('Decode is neither complete nor explicitly unmeasured')
    value=read_json(done)
    if (value.get('passed') is not True or value.get('mode')!='run' or value.get('request_count')!=5
            or value.get('token_ids_equal_native') is not True or value.get('trials')!=75):
        raise ValueError('Real decode completion incomplete')
    if sha_file(_safe(base,'run.setup.json'))!=value.get('setup_sha256'):
        raise ValueError('Decode setup SHA differs')
    inventory=value.get('output_sha256',{})
    if set(inventory)!={'decode_overhead.csv','timing_events.csv','timing_summary.csv'}:
        raise ValueError('Decode output inventory differs')
    for name,digest in inventory.items():
        if sha_file(_safe(base,name))!=digest:raise ValueError('Decode output SHA differs')
    commits=value.get('trial_receipts',{})
    if not isinstance(commits,dict) or len(commits)!=75:raise ValueError('Decode trial inventory incomplete')
    event_paths=[]
    for folder,sha in sorted(commits.items()):
        if Path(folder).name!=folder:raise ValueError('Unsafe decode trial folder')
        parent=base/'trials'/folder;marker=_safe(parent,'complete.json')
        if sha_file(marker)!=sha:raise ValueError('Decode trial receipt changed')
        trial=read_json(marker)
        if trial.get('passed') is not True or trial.get('identity')!=value.get('identity'):
            raise ValueError('Decode trial identity changed')
        inventory=trial.get('outputs',{})
        if set(inventory)!={'timing_events.csv','maintenance.csv','clock_audit.json'}:
            raise ValueError('Decode trial output inventory differs')
        for name,digest in inventory.items():
            if sha_file(_safe(parent,name))!=digest:raise ValueError('Decode trial output changed')
        event_paths.append(parent/'timing_events.csv')
    return 'measured',value,event_paths


def _csv_rows(path):
    with Path(path).open(newline='',encoding='utf-8') as stream:return list(csv.DictReader(stream))


def _fieldnames(path):
    with Path(path).open(newline='',encoding='utf-8') as stream:return csv.DictReader(stream).fieldnames or []


def _write_csv(path,fields,rows):
    path=Path(path);partial=path.with_name('.'+path.name+'.partial')
    with partial.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='raise');writer.writeheader();writer.writerows(rows)
        stream.flush();os.fsync(stream.fileno())
    partial.replace(path)


def _number(value):
    if value is None or value=='':return None
    out=float(value)
    if not __import__('math').isfinite(out):raise ValueError('Non-finite value in result CSV')
    return out


def _pair_request(rows):
    index={}
    for row in rows:
        key=(row['request_id'],row['scope'],row['stage'],row['layer'],row['method'])
        if key in index:raise ValueError('Duplicate request accuracy cell')
        index[key]=row
    for row in rows:
        row['full_minus_space_recall']='';row['full_minus_space_exact']=''
        if row['method']!='full':continue
        ref=index.get((row['request_id'],row['scope'],row['stage'],row['layer'],'space'))
        if ref is None:raise ValueError('Full method has no paired local method')
        for metric,out in [('recall_at_6','full_minus_space_recall'),('exact_match','full_minus_space_exact')]:
            a=_number(row[metric]);b=_number(ref[metric])
            if a is not None and b is not None:row[out]=a-b
    return rows


def _pair_layers(rows,comparisons):
    lookup={}
    for row in comparisons:
        if row['comparison']=='full_minus_space' and row['layer']!='all':
            key=(row['scope'],row['stage'],row['layer'],row['metric'])
            if key in lookup:raise ValueError('Duplicate layer comparison')
            lookup[key]=row
    for row in rows:
        for metric in ('recall_at_6','exact_match'):
            for suffix in ('mean','ci_low','ci_high'):row['full_minus_space_'+metric+'_'+suffix]=''
        if row['method']!='full':continue
        for metric in ('recall_at_6','exact_match'):
            entry=lookup.get((row['scope'],row['stage'],row['layer'],metric))
            if entry is None:raise ValueError('Missing paired layer estimate')
            for suffix in ('mean','ci_low','ci_high'):row['full_minus_space_'+metric+'_'+suffix]=entry[suffix]
    return rows


def _combine_events(root,paths,lease):
    replay=root/'replay'/'timing_events.csv';inputs=[('replay',replay)]+[('decode',p) for p in paths]
    fields=['measurement_source','timing_device']
    for _,path in inputs:
        for name in _fieldnames(path):
            if name not in fields:fields.append(name)
    if len(fields)==2:raise ValueError('Missing timing event schema')
    partial=root/'.timing_events.csv.partial';count=0
    with partial.open('w',encoding='utf-8',newline='') as output:
        writer=csv.DictWriter(output,fieldnames=fields);writer.writeheader()
        for source,path in inputs:
            with path.open(encoding='utf-8',newline='') as stream:
                for row in csv.DictReader(stream):
                    if count%8192==0:check_lease(lease)
                    row['measurement_source']=source
                    if source=='decode':row['timing_device']='cuda_events_host_clock_bounded'
                    writer.writerow(row);count+=1
        output.flush();os.fsync(output.fileno())
    partial.replace(root/'timing_events.csv');return count


def _quantile(values,q):
    if not values:return None
    values=sorted(values);x=(len(values)-1)*q;lo=int(x);hi=min(lo+1,len(values)-1)
    return values[lo]+(values[hi]-values[lo])*(x-lo)


def _live_summary(paths,lease):
    grouped={};count=0
    for path in paths:
        with path.open(encoding='utf-8',newline='') as stream:
            for row in csv.DictReader(stream):
                if count%8192==0:check_lease(lease)
                count+=1
                for layer in ('all',row['layer']):
                    key=(row['method'],row['stage'],layer)
                    group=grouped.setdefault(key,{'low':[],'high':[],'n_events':0,'unmeasured':0})
                    group['n_events']+=1;lo=_number(row.get('query_to_ready_ms_low'));hi=_number(row.get('query_to_ready_ms_high'))
                    if lo is None or hi is None:group['unmeasured']+=1
                    else:group['low'].append(lo);group['high'].append(hi)
    out=[]
    for (method,stage,layer),g in sorted(grouped.items()):
        out.append({'measurement_source':'decode','method':method,'stage':stage,'layer':layer,
            'n_events':g['n_events'],'unmeasured_events':g['unmeasured'],
            'mean_ms_low':statistics.mean(g['low']) if g['low'] else None,
            'mean_ms_high':statistics.mean(g['high']) if g['high'] else None,
            'p50_ms_low':_quantile(g['low'],.5),'p50_ms_high':_quantile(g['high'],.5),
            'p95_ms_low':_quantile(g['low'],.95),'p95_ms_high':_quantile(g['high'],.95),
            'consumer':'cpu','timing_basis':'CUDA trigger to CPU-ready, clock-bounded'})
    return out


def _timing_summary(root,paths,lease,*,decode_status='measured',decode_reason=None):
    replay=_csv_rows(root/'replay'/'timing_summary.csv')
    tokens=_csv_rows(root/'replay'/'timing_tokens.csv')
    groups={}
    for row in tokens:
        if row.get('run_kind')!='main':continue
        groups.setdefault(row['method'],[]).append(row)
    rows=[]
    for row in replay:
        r={'measurement_source':'replay','method':row['method'],'stage':row['stage'],'layer':row['layer'],
           'n_events':row['n_events'],'unmeasured_events':0,'consumer':'cpu',
           'timing_basis':'independent monotonic wall to CPU result'}
        for key in ('mean_ms','p50_ms','p95_ms'):
            r[key+'_low']=row.get(key,'');r[key+'_high']=row.get(key,'')
        samples=groups.get(row['method'],[]) if row['layer']=='all' else []
        for field in ('token_wall_ms','maintenance_ms','history_append_ms'):
            numbers=[_number(s[field]) for s in samples if _number(s[field]) is not None]
            r['mean_'+field]=statistics.mean(numbers) if numbers else None
        r['mean_per_token_stage_event_sum_ms']=row.get('mean_per_token_stage_event_sum_ms','')
        r['p50_two_stage_token_wall_ms']=row.get('p50_two_stage_token_wall_ms','')
        r['p95_two_stage_token_wall_ms']=row.get('p95_two_stage_token_wall_ms','')
        rows.append(r)
    rows.extend(_live_summary(paths,lease))
    if decode_status=='unmeasured':
        for method in METHODS:
            for stage in STAGES:
                rows.append({'measurement_source':'decode','method':method,'stage':stage,'layer':'all',
                    'n_events':None,'unmeasured_events':None,'consumer':'cpu','timing_basis':'unmeasured',
                    'unmeasured_reason':decode_reason})
    fields=['measurement_source','method','stage','layer','n_events','unmeasured_events',
        'mean_ms_low','mean_ms_high','p50_ms_low','p50_ms_high','p95_ms_low','p95_ms_high',
        'mean_token_wall_ms','mean_maintenance_ms','mean_history_append_ms','mean_per_token_stage_event_sum_ms',
        'p50_two_stage_token_wall_ms','p95_two_stage_token_wall_ms','consumer','timing_basis','unmeasured_reason']
    _write_csv(root/'timing_summary.csv',fields,rows)
    return rows


def _layer_comparison(root,accuracy,comparison,timing):
    a={(r['scope'],r['stage'],r['layer'],r['method']):r for r in accuracy}
    c={(r['scope'],r['stage'],r['layer'],r['metric']):r for r in comparison if r['comparison']=='full_minus_space'}
    t={(r['measurement_source'],r['stage'],r['layer'],r['method']):r for r in timing}
    rows=[]
    for stage in STAGES:
        for layer in LAYERS:
            l=str(layer);local=a[('main',stage,l,'space')];full=a[('main',stage,l,'full')]
            rec=c[('main',stage,l,'recall_at_6')];exact=c[('main',stage,l,'exact_match')]
            lt=t.get(('replay',stage,l,'space'),{});ft=t.get(('replay',stage,l,'full'),{})
            lm=_number(lt.get('mean_ms_low'));fm=_number(ft.get('mean_ms_low'))
            rows.append({'stage':stage,'layer':layer,'space_recall_at_6':local['recall_at_6'],
                'full_recall_at_6':full['recall_at_6'],'recall_full_minus_space':rec['mean'],
                'recall_difference_ci_low':rec['ci_low'],'recall_difference_ci_high':rec['ci_high'],
                'space_exact_match':local['exact_match'],'full_exact_match':full['exact_match'],
                'exact_full_minus_space':exact['mean'],'exact_difference_ci_low':exact['ci_low'],
                'exact_difference_ci_high':exact['ci_high'],'space_replay_mean_ms':lm,'full_replay_mean_ms':fm,
                'full_minus_space_replay_mean_ms':fm-lm if fm is not None and lm is not None else None,
                'replay_mean_time_ratio':fm/lm if fm is not None and lm is not None and lm>0 else None})
    _write_csv(root/'per_layer_comparison.csv',list(rows[0]),rows);return rows


def _boot_id():
    try:return Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    except OSError:return None


def _experiment_wall(root):
    path=root/'experiment_timing.json'
    if not path.is_file():return {'seconds':None,'status':'unmeasured','reason':'missing experiment-wide start receipt'}
    info=read_json(path);start=info.get('start_monotonic_ns');end=time.monotonic_ns();boot=_boot_id()
    if (type(start) is not int or start<=0 or start>end or not boot or info.get('boot_id')!=boot
            or info.get('includes_guard_waits') is not True):
        return {'seconds':None,'status':'unmeasured','reason':'invalid or cross-boot monotonic start',
                'start_receipt_sha256':sha_file(path)}
    return {'seconds':(end-start)/1e9,'status':'measured',
        'end_boundary':'after consolidated event/metric/summary write, before final metadata receipt commit',
        'includes_guard_waits':True,'start_source':info.get('start_source'),'start_receipt_sha256':sha_file(path)}


def _format_percent(value):
    number=_number(value)
    return '未测' if number is None else f'{100*number:.2f}%'


def _format_pp(value):
    number=_number(value)
    return '未测' if number is None else f'{100*number:+.2f}'


def _format_ms(value):
    number=_number(value)
    return '未测' if number is None else f'{number:.3f}'


def _report(root,overall,comparisons,timing,layer_rows,replay_setup,decode_status,decode_receipt):
    a={(r['scope'],r['stage'],r['method']):r for r in overall}
    t={(r['measurement_source'],r['stage'],r['layer'],r['method']):r for r in timing}
    c={(r['scope'],r['stage'],r['layer'],r['metric']):r for r in comparisons if r['comparison']=='full_minus_space'}
    indices={}
    for method in METHODS:
        values=[x.get('index_and_online_cache_bytes_after_run') for x in replay_setup.get('offline_indices',[])
                if x.get('method')==method and type(x.get('index_and_online_cache_bytes_after_run')) is int]
        indices[method]=(statistics.mean(values)/2**20 if values else None)
    lines=['# GSM8K 局部与完整轨迹：准确率和耗时','',
        '50 请求的准确率按请求和目标层等权，首个 decode 单列；计时回放为固定 5 请求、3 轮。',
        '当前请求的查询按可见事件在线维护；离线历史采用同源组留一和在线过去 Token。','',
        '| 阶段 | 方法 | Recall@6 | Top-6 完整命中 | 回放均值 ms/事件 | P50 | P95 | 索引与在线缓存均值 MiB |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for stage in STAGES:
        for method in METHODS:
            row=a[('main',stage,method)];tm=t.get(('replay',stage,'all',method),{})
            memory='未测' if indices[method] is None else f'{indices[method]:.2f}'
            lines.append(f"| {stage} | {method} | {_format_percent(row['recall_at_6'])} | {_format_percent(row['exact_match'])} | {_format_ms(tm.get('mean_ms_low'))} | {_format_ms(tm.get('p50_ms_low'))} | {_format_ms(tm.get('p95_ms_low'))} | {memory} |")
    lines+=['','完整轨迹相对局部跨层（百分点，配对请求 bootstrap 2,000 次）：','']
    for stage in STAGES:
        r=c[('main',stage,'all','recall_at_6')];e=c[('main',stage,'all','exact_match')]
        lines.append(f"- {stage}：Recall {_format_pp(r['mean'])}，95% 区间 [{_format_pp(r['ci_low'])}, {_format_pp(r['ci_high'])}]；完整命中 {_format_pp(e['mean'])}，95% 区间 [{_format_pp(e['ci_low'])}, {_format_pp(e['ci_high'])}]。")
    lines+=['','逐层增益和完整/局部回放均值差、耗时比见 `per_layer_comparison.csv`；是否值得使用取决于可接受的时延和覆盖，不能只选最好层。','',
        '回放中两阶段事件耗时是 CPU 消费者独立墙钟；每 Token 的维护与追加另在 timing_summary.csv 列出。',
        'GPU 分项是独立 profiling 结果，包含主机提交间隔的 stream 时间段，不应相加替代墙钟。','']
    if decode_status=='unmeasured':
        lines += ['真实 decode 异步接入：**未测**。原因：'+str(decode_receipt['reason'])+'。',
                  '回放耗时不能当作真实模型 decode 开销。','']
    else:
        rows=_csv_rows(root/'decode'/'decode_overhead.csv')
        lines+=['真实 decode 按方法独立执行；以下为每个方法 5 请求×3 轮的 ms/真实 decode Token 均值。',
                '就绪率、逾期率、未校准和不确定数量在 decode_overhead.csv 中保留。','',
                '| 方法 | 模型 decode ms/Token | 相对纯模型额外 ms/Token |','|---|---:|---:|']
        for method in ('pure',*METHODS):
            selected=[r for r in rows if r['method']==method]
            vals=[_number(r['model_ms_per_decode_token']) for r in selected]
            extra=[_number(r.get('extra_ms_per_token_vs_pure')) for r in selected]
            vals=[x for x in vals if x is not None];extra=[x for x in extra if x is not None]
            lines.append(f"| {method} | {_format_ms(statistics.mean(vals) if vals else None)} | {_format_ms(statistics.mean(extra) if extra else None)} |")
        lines+=['']
    lines += ['该结果仅反映本轮 GSM8K、既有离线历史库及已测装置；不推断跨模型泛化、因果、专家预取或吞吐收益。','']
    partial=root/'.summary.md.partial';partial.write_text('\n'.join(lines),encoding='utf-8');partial.replace(root/'summary.md')


def finalize(job):
    root=Path(job['output_dir']).resolve();lease=job['lease_path'];limit=job.get('result_limit_bytes',LIMIT)
    if limit!=LIMIT:raise ValueError('The approved global results budget is 24 GiB')
    check_lease(lease);v2_budget(128<<20,limit_bytes=limit);started=time.perf_counter_ns()
    pre=read_json(root/'precheck.json')
    if pre.get('passed') is not True or pre.get('request_count')!=50 or pre.get('old_route_mode')!='native':
        raise ValueError('Source precheck did not pass')
    source=Path(pre['source_dir']).resolve()
    if (sha_file(source/'requests.jsonl')!=pre['requests_sha256']
            or sha_file(source/'collect/complete.json')!=pre['collect_sha256']
            or sha_file(source/'route_replay_audit.json')!=pre['calibration_sha256']):
        raise ValueError('Verified source SHA changed')
    accuracy=_accuracy(root);replay=_replay(root);decode_status,decode,live_paths=_decode(root)
    if (accuracy.get('binding',{}).get('calibration_sha256')!=pre['calibration_sha256']
            or read_json(root/'replay'/'setup_and_memory.json').get('precheck_sha256')!=sha_file(root/'precheck.json')):
        raise ValueError('Stage source identity differs from precheck')
    # Bound a complete additional event copy plus tabular/metadata overhead.
    # Count old final files too, since interruption can leave them in place.
    extra=(root/'replay'/'timing_events.csv').stat().st_size+sum(p.stat().st_size for p in live_paths)+(64<<20)
    check_lease(lease);v2_budget(extra,limit_bytes=limit)
    by_request=_pair_request(_csv_rows(root/'accuracy'/'accuracy_by_request.csv'))
    comparisons=_csv_rows(root/'accuracy'/'paired_comparisons.csv')
    by_layer=_pair_layers(_csv_rows(root/'accuracy'/'accuracy_by_layer.csv'),comparisons)
    if not by_request or not by_layer:raise ValueError('Accuracy tables are empty')
    _write_csv(root/'accuracy_by_request.csv',list(by_request[0]),by_request)
    _write_csv(root/'accuracy_by_layer.csv',list(by_layer[0]),by_layer)
    event_count=_combine_events(root,live_paths,lease)
    timing=_timing_summary(root,live_paths,lease,decode_status=decode_status,decode_reason=decode.get('reason'))
    layer_rows=_layer_comparison(root,by_layer,comparisons,timing)
    if decode_status=='measured':
        rows=_csv_rows(root/'decode'/'decode_overhead.csv')
        if not rows:raise ValueError('Measured decode has no trials')
        for row in rows:row['measurement_source']='decode';row['availability']='measured';row['unmeasured_reason']=''
        _write_csv(root/'decode_overhead.csv',list(rows[0]),rows)
    else:
        fields=['measurement_source','availability','unmeasured_reason','request_id','method','round',
                'model_decode_wall_ms','model_ms_per_decode_token','extra_ms_per_token_vs_pure']
        _write_csv(root/'decode_overhead.csv',fields,[{'measurement_source':'decode','availability':'unmeasured',
            'unmeasured_reason':decode['reason']}])
    replay_setup=read_json(root/'replay'/'setup_and_memory.json')
    overall=_csv_rows(root/'accuracy'/'accuracy_overall.csv')
    _report(root,overall,comparisons,timing,layer_rows,replay_setup,decode_status,decode)
    traces=pre.get('traces',[]);excluded={}
    for row in traces:
        excluded[row['id']]=sorted(x['id'] for x in traces if x['id']==row['id'] or x['document_group']==row['document_group'])
    setup={'schema':'full-trace-setup-and-memory-v1','source_precheck_sha256':sha_file(root/'precheck.json'),
        'source_dir':str(source),'requests_sha256':pre['requests_sha256'],'collection_sha256':pre['collect_sha256'],
        'calibration_sha256':pre['calibration_sha256'],'model_revision':pre['model_revision'],
        'reproduction_sha256':sha_file(root/'reproduce'/'complete.json'),
        'accuracy_sha256':sha_file(root/'accuracy'/'complete.json'),'replay_sha256':sha_file(root/'replay'/'complete.json'),
        'decode_status':decode_status,'decode_receipt_sha256':sha_file(root/'decode'/('complete.json' if decode_status=='measured' else 'unmeasured.json')),
        'excluded_offline_request_ids_by_request':excluded,
        'online_candidate_policy':'same request u>=1 and u<=t-1, only completed tokens; offline excludes all same-document group',
        'replay_setup':replay_setup,'decode_setup':read_json(root/'decode'/'run.setup.json') if decode_status=='measured' else None,
        'decode_unmeasured_reason':decode.get('reason') if decode_status=='unmeasured' else None,
        'experiment_wall_clock':_experiment_wall(root),'finalize_elapsed_seconds_before_metadata':(time.perf_counter_ns()-started)/1e9,
        'result_limit_bytes':limit,'free_disk_reserve_bytes':20<<30,'recorded_at':now()}
    atomic_json(root/'setup_and_memory.json',setup)
    names=['accuracy_by_request.csv','accuracy_by_layer.csv','timing_events.csv','timing_summary.csv',
           'per_layer_comparison.csv','decode_overhead.csv','setup_and_memory.json','summary.md']
    check_lease(lease);v2_budget(limit_bytes=limit)
    result={'passed':True,'status':'complete','dataset':'gsm8k','request_count':50,'decode_status':decode_status,
        'accuracy_sha256':sha_file(root/'accuracy'/'complete.json'),'replay_sha256':sha_file(root/'replay'/'complete.json'),
        'decode_sha256':setup['decode_receipt_sha256'],'event_rows':event_count,
        'output_sha256':{name:sha_file(root/name) for name in names},'completed_at':now()}
    check_lease(lease);atomic_json(root/'complete.json',result)
    print(json.dumps({'phase':'full_trace_finalized','decode_status':decode_status,'event_rows':event_count}),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',type=Path,required=True);a=p.parse_args()
    try:finalize(read_json(a.job))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
