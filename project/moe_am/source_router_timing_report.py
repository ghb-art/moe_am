"""CPU-only immutable report from fully verified v2 serial timing receipts.

No model, GPU, partial trials or unpublished metrics are consumed. The caller
must use the existing resource and business lease guard.
"""
from __future__ import annotations
import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import statistics
import tempfile

from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file
from .history_v2_budget import v2_budget
from . import source_router_request as worker
from . import source_router_results as accuracy
from . import simple_early_request as old

ROOT=worker.ROOT
LIMIT=worker.LIMIT
METHODS=worker.METHODS
LAYERS=worker.LAYERS
FILES=('summary.md','comparison.csv','event_summary.csv','layer_timing.csv','memory_comparison.csv','evidence.json')


def _float(x):
    if x is None or x=='':return None
    x=float(x)
    if not math.isfinite(x):raise ValueError('Non-finite result')
    return x


def _close(x,y):
    x,y=_float(x),_float(y)
    return (x is None and y is None) or (x is not None and y is not None and math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-12))


def _one(rows,**criteria):
    values=[r for r in rows if all(str(r.get(k))==str(v) for k,v in criteria.items())]
    if len(values)!=1:raise ValueError('Missing or duplicate result row: '+repr(criteria))
    return values[0]


def _csv_rows(path):
    with Path(path).open(newline='',encoding='utf-8') as stream:return list(csv.DictReader(stream))


def _compare(rows,expected,keys):
    if len(rows)!=len(expected):raise ValueError('Committed summary row coverage differs from trials')
    for want in expected:
        actual=_one(rows,**{k:want[k] for k in keys})
        for name,value in want.items():
            if name not in keys and (name not in actual or not _close(actual[name],value)):
                raise ValueError('Committed summary differs from trial recomputation: '+name)


def _validate_tokens(row,mode,winner):
    """Recheck real per-layer CPU-ready events, not just the group marker."""
    n=row.get('real_decode_forwards');generated=row.get('generated_token_ids')
    if (type(n) is not int or not 0<=n<=64 or not isinstance(generated,list) or len(generated)!=n+1
            or not all(type(x) is int and x>=0 for x in generated)
            or row.get('stop_reason') not in ('eos','max_new_tokens','other')
            or row.get('stop_reason')=='max_new_tokens' and len(generated)!=65):
        raise ValueError('Natural generation or true decode count differs')
    method=row['method']; active=method!='pure'
    if row.get('prediction_event_count')!=(n*len(LAYERS)*2 if active else 0):
        raise ValueError('Prediction event count differs')
    if mode=='request_memory':
        for name in ('request_wall_ms','episode_wall_ms','prefill_first_token_ready_wall_ms','prefill_gpu_ms',
                     'decode_wall_ms','decode_ms_per_token','constructor_ms','release_with_gc_ms'):
            if row.get(name) is not None:raise ValueError('Diagnostic memory must not be treated as timing')
        if row.get('timing_tokens')!=[] or row.get('cpu_constructor_temporary_peak_bytes') is not None:
            raise ValueError('Diagnostic memory contains incorrect timing or CPU peak claim')
        for group in ('memory_before','memory_after_index','memory_after_release'):
            snapshot=row.get(group)
            if not isinstance(snapshot,dict):raise ValueError('Missing memory observation')
            for key in ('rss_bytes','pss_bytes','cuda_allocated_bytes','cuda_reserved_bytes'):
                value=snapshot.get(key)
                if value is not None and (type(value) is not int or value<0):
                    raise ValueError('Invalid observed memory value')
        peak=row.get('gpu_peak')
        if not isinstance(peak,dict):raise ValueError('Missing GPU peak observation')
        for key in ('allocated_bytes','reserved_bytes'):
            value=peak.get(key)
            if value is not None and (type(value) is not int or value<0):raise ValueError('Invalid GPU peak')
        if method in ('A','selected'):
            private=row.get('request_private_storage')
            if not isinstance(private,dict) or not isinstance(private.get('bytes'),int) or private['bytes']<0:
                raise ValueError('Request-private storage observation absent')
            if private.get('gpu_bytes')!=0:
                raise ValueError('Request-private history must not be resident on GPU')
        elif row.get('request_private_storage') is not None:
            raise ValueError('Unexpected private history for zero/pure')
        return [],[]
    for name in ('request_wall_ms','episode_wall_ms','constructor_ms'):
        value=_float(row.get(name))
        if value is None or value<0:raise ValueError('Request/episode timing is missing')
    if row['episode_wall_ms']+1e-6 < row['request_wall_ms']+row['constructor_ms']:
        raise ValueError('Independent episode cannot precede constructor plus request boundaries')
    tokens=row.get('timing_tokens')
    if not isinstance(tokens,list) or len(tokens)!=n:raise ValueError('Timed decode-token coverage differs')
    events=[];out=[]
    for step,tok in enumerate(tokens):
        if tok.get('decode_step')!=step:raise ValueError('Timed decode positions differ')
        period='early' if step<n/2 else 'late'; counts=tok.get('maintenance_counts',{});maintenance=tok.get('maintenance_ms',{})
        if counts.get('native_id_capture')!=0:raise ValueError('Unexpected native ID capture')
        if method in ('A','selected') and (counts.get('begin')!=1 or counts.get('commit')!=1):
            raise ValueError('Online history lifecycle differs')
        for v in maintenance.values():
            if v is not None and (_float(v) is None or _float(v)<0):raise ValueError('Invalid maintenance duration')
        occupied=[]
        for stage in ('first','corrected'):
            values=tok.get(stage+'_ms')
            if not active:
                if values is not None:raise ValueError('Pure-model prediction events are invalid')
                continue
            if not isinstance(values,list) or len(values)!=len(LAYERS):raise ValueError('CPU-ready layer event coverage differs')
            for layer,value in zip(LAYERS,values):
                if _float(value) is None or _float(value)<0:raise ValueError('Invalid event duration')
                occupied.append(value)
                events.append({'method':method,'decode_step':step,'token_period':period,
                               'layer':layer,'stage':stage,'elapsed_ms':value})
        occupied.extend(v for v in maintenance.values() if v is not None)
        active_value=sum(occupied) if occupied else None
        if not _close(tok.get('prediction_and_maintenance_active_ms'),active_value):
            raise ValueError('Active time differs from observed serial intervals')
        out.append({'method':method,'decode_step':step,'token_period':period,
                    'prediction_and_maintenance_active_ms':active_value})
    return events,out


def _timing_phase(ctx,selection,summary_sha,sources,pre,parent_setup_sha,mode,smoke_sha,lease):
    ids=pre['timing_request_ids'];winner=selection['winner'];rounds=worker._design(mode)['rounds']
    folder=ROOT/'request_timing'/('run' if mode=='request_run' else 'memory')
    identity=worker._phase_identity(ctx,selection,summary_sha,sources,mode,ids,parent_setup_sha,smoke_sha)
    done=old._validate_complete(folder,identity,ids,METHODS,rounds)
    if (done.get('mode')!=mode or done.get('winner')!=winner or done.get('requests')!=5
            or done.get('trials')!=5*4*rounds or done.get('protocol_sha256')!=accuracy.PROTOCOL_SHA
            or done.get('accuracy_config_sha256')!=ctx['run_config_sha256']
            or done.get('selection_sha256')!=sha_file(ROOT/'selection.json')
            or done.get('confirmation_summary_sha256')!=summary_sha or done.get('smoke_sha256')!=smoke_sha
            or done.get('request_source_sha256')!=sources):
        raise ValueError('Timing phase does not bind the selected method and source chain')
    trials=[];events=[];tokens=[];sessions={};warmups=[]
    for name,wanted in sorted(done['trials_sha256'].items()):
        check_lease(lease);row=read_json(old._safe(folder/'trials',name,wanted))
        event_rows,token_rows=_validate_tokens(row,mode,winner)
        trials.append(row);events.extend(event_rows);tokens.extend(token_rows)
    for name,wanted in done['groups_sha256'].items():
        group=read_json(old._safe(folder/'groups',name,wanted));rid=group['request_id']
        ordered={(r['round'],r['execution_position']):r for r in trials if r['request_id']==rid}
        for rnd in range(rounds):
            for position in range(3):
                if ordered[rnd,position]['trial_outer_end_monotonic_ns']>ordered[rnd,position+1]['trial_outer_start_monotonic_ns']:
                    raise ValueError('Serial execution order overlaps')
        warmups.extend({'request_id':rid,'method':method,**entry} for method,entry in group['warmups'].items())
        key=group['session']+'.json';session=read_json(old._safe(folder/'sessions',key,group['setup_session_sha256']))
        if (session.get('request_sources_sha256')!=sources or session.get('winner')!=winner
                or session.get('original_parent_setup_sha256')!=parent_setup_sha
                or session.get('base_image')!=ctx['protocol']['base_image']
                or session.get('execution')!='serial' or session.get('consumer')!='cpu'):
            raise ValueError('Actual timing session scientific identity differs')
        sessions[key]=session
    timing_expected,request_expected=old._summaries(trials,events,tokens)
    for row in request_expected:
        row.update({'episode_wall_ms_'+k:v for k,v in old._stats(
            x.get('episode_wall_ms') for x in trials if x['method']==row['method']).items()})
    _compare(_csv_rows(old._safe(folder,'timing_summary.csv',done['outputs']['timing_summary.csv'])),
             timing_expected,('method','stage','period','layer'))
    _compare(_csv_rows(old._safe(folder,'request_summary.csv',done['outputs']['request_summary.csv'])),
             request_expected,('method',))
    if mode=='request_run':
        paired={'request_wall':old._paired_request_ci(trials,ids,METHODS),
                'episode_wall':old._paired_request_ci([{**r,'request_wall_ms':r['episode_wall_ms']} for r in trials],ids,METHODS)}
        if read_json(old._safe(folder,'paired_request_ci.json',done['outputs']['paired_request_ci.json']))!=paired:
            raise ValueError('Request bootstrap receipt does not match raw trial pairs')
    else:paired=None
    return {'done_sha256':sha_file(folder/'complete.json'),'identity':identity,'done':done,'trials':trials,
            'events':events,'tokens':tokens,'timing':timing_expected,'request':request_expected,
            'paired':paired,'sessions':sessions,'warmups':warmups}


def collect(job):
    lease=job['lease_path'];check_lease(lease)
    if (Path(job['output_dir']).resolve()!=ROOT.resolve() or job.get('result_limit_bytes')!=LIMIT
            or job.get('seed')!=17):raise ValueError('Registered report root, seed and budget required')
    ctx,selection,explore,confirm,summary_sha=worker._confirmation(job)
    sources=worker._sources(job);pre,_,_,parent_setup_sha=old._inputs(job,ctx['protocol'])
    ids=pre['timing_request_ids']
    smoke_ids=ids[:2]
    smoke_id=worker._phase_identity(ctx,selection,summary_sha,sources,'request_smoke',smoke_ids,parent_setup_sha)
    smoke_sha=worker._smoke(ROOT/'request_timing/smoke',smoke_id,smoke_ids,selection['winner'])
    run=_timing_phase(ctx,selection,summary_sha,sources,pre,parent_setup_sha,'request_run',smoke_sha,lease)
    memory=_timing_phase(ctx,selection,summary_sha,sources,pre,parent_setup_sha,'request_memory',smoke_sha,lease)
    # Compare all 140 real outputs with each other and the independently bound
    # original generation metadata; no task answer/score is read or executed.
    trace_info={r['id']:r for r in pre['traces']}
    for rid in ids:
        bound=trace_info[rid];meta=read_json(accuracy._external(bound['metadata_path'],bound['metadata_sha256']))
        expected=(meta['generated_token_ids'],meta['stop_reason'])
        for trial in (*run['trials'],*memory['trials']):
            if trial['request_id']==rid and (trial['generated_token_ids'],trial['stop_reason'])!=expected:
                raise ValueError('Real model output differs between phases or original trace')
    cs=read_json(ROOT/'gsm8k/confirm_summary/complete.json')
    full_path=old._safe(ROOT/'gsm8k/confirm_summary','full50_accuracy_overall.csv',cs['outputs']['full50_accuracy_overall.csv'])
    full=_csv_rows(full_path)
    for method in ('zero','A',selection['winner']):
        for stage in ('first','corrected'):
            row=_one(full,method=method,stage=stage,scope='main',dataset='gsm8k')
            if int(row['n_requests_valid'])!=50 or int(row['n_layers_valid'])!=25:
                raise ValueError('GSM full50 accuracy panel is incomplete')
    return {'ctx':ctx,'selection':selection,'accuracy_sha256':sha_file(full_path),'accuracy':full,
        'run':run,'memory':memory,'smoke_sha256':smoke_sha,'request_sources':sources,
        'summary_sha256':summary_sha,'ids':ids}


def _mean(values):
    vals=[_float(x) for x in values if x is not None and x!='']
    return statistics.mean(vals) if vals else None


def _memory_rows(trials,ids):
    """Keep each five-request round drift, with missing metrics left absent."""
    fields=('rss_bytes','pss_bytes','cuda_allocated_bytes','cuda_reserved_bytes')
    result=[]
    for method in METHODS:
        sample=[r for r in trials if r['method']==method]
        for scope,rid in [('all',None),*(('request',x) for x in ids)]:
            rows=sample if rid is None else [r for r in sample if r['request_id']==rid]
            item={'method':method,'scope':scope,'request_id':rid,'observations':len(rows)}
            for group in ('memory_before','memory_after_index','memory_after_release'):
                for field in fields:item[group+'_'+field+'_mean']=_mean(r.get(group,{}).get(field) for r in rows)
            for field in ('allocated_bytes','reserved_bytes'):
                vals=[r.get('gpu_peak',{}).get(field) for r in rows]
                item['whole_trial_gpu_peak_'+field+'_max']=max((x for x in vals if x is not None),default=None)
            item['request_private_unique_storage_bytes_mean']=_mean(
                (r.get('request_private_storage') or {}).get('bytes') for r in rows)
            item['request_private_unique_storage_bytes_max']=max(
                ((r.get('request_private_storage') or {}).get('bytes') for r in rows
                 if (r.get('request_private_storage') or {}).get('bytes') is not None),default=None)
            for field in fields:
                diffs=[]
                for request_id in (ids if rid is None else [rid]):
                    first=_one(rows,request_id=request_id,round=0)
                    last=_one(rows,request_id=request_id,round=2)
                    a=first.get('memory_after_release',{}).get(field);b=last.get('memory_after_release',{}).get(field)
                    if a is not None and b is not None:diffs.append(b-a)
                item['after_release_'+field+'_round2_minus_round0_mean']=_mean(diffs)
            item['cpu_constructor_temporary_peak_bytes']=None
            result.append(item)
    return result


def _tables(data):
    run=data['run'];winner=data['selection']['winner'];full=data['accuracy'];comparison=[]
    for method in METHODS:
        timing=_one(run['request'],method=method);a=winner if method=='selected' else method
        row={'dataset':'gsm8k','method':method,'selected_method':winner if method=='selected' else None}
        for stage in ('first','corrected'):
            if method=='pure':
                row[stage+'_recall_at_6']=None;row[stage+'_exact_match']=None
            else:
                result=_one(full,dataset='gsm8k',scope='main',stage=stage,method=a)
                row[stage+'_recall_at_6']=_float(result['recall_at_6']);row[stage+'_exact_match']=_float(result['exact_match'])
        for field in ('request_wall_ms','episode_wall_ms','prefill_first_token_ready_wall_ms','decode_wall_ms',
                      'decode_ms_per_token','real_decode_forwards','constructor_ms','release_with_gc_ms'):
            for key in ('mean','p50','p95'):row[field+'_'+key]=timing.get(field+'_'+key)
        active=[x for x in run['timing'] if x['method']==method and x['stage']=='prediction_plus_maintenance'
                and x['period']=='all' and x['layer']=='all']
        if len(active)>1:raise ValueError('Duplicate active timing')
        for key in ('mean','p50','p95'):row['prediction_maintenance_active_ms_per_token_'+key]=active[0][key] if active else None
        comparison.append(row)
    event=[];layer_rows=[]
    for method in METHODS:
        for stage in ('first','corrected'):
            for layer in ('all',*LAYERS):
                found=[r for r in run['timing'] if r['method']==method and r['stage']==stage
                       and r['period']=='all' and r['layer']==layer]
                if len(found)>1:raise ValueError('Duplicate layer timing')
                info=found[0] if found else {}
                row={'dataset':'gsm8k','method':method,'stage':stage,'layer':layer,
                     **{k:info.get(k) for k in ('n','mean','p50','p95')}}
                (event if layer=='all' else layer_rows).append(row)
    return comparison,event,layer_rows,_memory_rows(data['memory']['trials'],data['ids'])


def _csv_bytes(rows):
    if not rows:raise ValueError('Cannot publish empty report table')
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def _f(value,scale=1):
    value=_float(value)
    return '未测' if value is None else f'{value*scale:.3f}'


def _md(headers,rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join(
        '| '+' | '.join(str(x).replace('|','\\|').replace('\n',' ') for x in row)+' |\n' for row in rows)


def _summary(data,comparison,event,memory):
    winner=data['selection']['winner'];run=data['run'];lines=['# GSM8K 源路由预测：真实模型计时','',
        f'锁定方法：**{winner}**。准确率为本轮 GSM8K 50 条真实轨迹的描述性结果；'
        '计时是同模型上的 5 条固定请求，各组每请求轮换 4 次，共 80 次。内存诊断另做 60 次完整自然生成。',
        '两阶段预测均保留，真实原生路由和生成不受预测结果修改；各组与原轨迹的生成 Token 和停止原因已核验。','',
        '## 准确率与独立请求墙钟','']
    lines.append(_md(['方法','首次 Recall@6 %','首次完整命中 %','修正 Recall@6 %','修正完整命中 %',
                      '请求 mean/P50/P95 ms','episode mean/P50/P95 ms','预填充均值 ms','decode均值 ms',
                      '实际decode次数均值','ms/decode','构造均值 ms'],[
        [r['method'],_f(r['first_recall_at_6'],100),_f(r['first_exact_match'],100),
         _f(r['corrected_recall_at_6'],100),_f(r['corrected_exact_match'],100),
         '/'.join(_f(r['request_wall_ms_'+k]) for k in ('mean','p50','p95')),
         '/'.join(_f(r['episode_wall_ms_'+k]) for k in ('mean','p50','p95')),
         _f(r['prefill_first_token_ready_wall_ms_mean']),_f(r['decode_wall_ms_mean']),
         _f(r['real_decode_forwards_mean']),_f(r['decode_ms_per_token_mean']),_f(r['constructor_ms_mean'])]
        for r in comparison]))
    lines += ['`request` 从分词开始，到必要 GPU 工作完成且文本可交付；`episode` 从请求预测器构造之前开始，'
              '以同一个真实文本就绪时刻结束，是独立墙钟而非构造和请求均值相加。纯模型没有预测准确率。','',
              '## CPU-ready 预测与在线维护','']
    lines.append(_md(['方法','阶段','事件均值 ms','P50 ms','P95 ms'],[
        [r['method'],r['stage'],_f(r['mean']),_f(r['p50']),_f(r['p95'])] for r in event]))
    lines.append(_md(['方法','预测+维护 active / Token mean/P50/P95 ms'],[
        [r['method'],'/'.join(_f(r['prediction_maintenance_active_ms_per_token_'+k]) for k in ('mean','p50','p95'))]
        for r in comparison]))
    lines += ['事件终点是专家 ID 对 CPU 消费者可用；active 为串行不重叠预测和维护区间之和，'
              '不是独立 decode 或请求墙钟。首次事件包括额外的源层原生 Norm+Gate。','',
              '## 相同请求配对差','']
    pairs=[]
    for boundary in ('request_wall','episode_wall'):
        for name,r in run['paired'][boundary].items():
            pairs.append([boundary,name,_f(r['mean_delta_ms']),_f(r['ci_low_ms']),_f(r['ci_high_ms'])])
    lines.append(_md(['墙钟','比较','均值差 ms','95%下限','95%上限'],pairs))
    lines += ['区间为 5 个固定请求按请求配对重采样 2000 次的条件性区间，不表示独立大样本推断。','',
              '## 独立内存诊断','']
    overall=[r for r in memory if r['scope']=='all']
    lines.append(_md(['方法','构造后 RSS/PSS bytes','释放后 RSS/PSS bytes','GPU allocated 构造后/整请求峰值',
                      'GPU reserved 构造后/整请求峰值','请求私有存储 bytes','释放后 RSS 第3轮−第1轮 bytes'],[
        [r['method'],_f(r['memory_after_index_rss_bytes_mean'])+'/'+_f(r['memory_after_index_pss_bytes_mean']),
         _f(r['memory_after_release_rss_bytes_mean'])+'/'+_f(r['memory_after_release_pss_bytes_mean']),
         _f(r['memory_after_index_cuda_allocated_bytes_mean'])+'/'+_f(r['whole_trial_gpu_peak_allocated_bytes_max']),
         _f(r['memory_after_index_cuda_reserved_bytes_mean'])+'/'+_f(r['whole_trial_gpu_peak_reserved_bytes_max']),
         _f(r['request_private_unique_storage_bytes_mean']),_f(r['after_release_rss_bytes_round2_minus_round0_mean'])]
        for r in overall]))
    lines += ['内存由独立完整请求采样：GPU 峰值覆盖构造与整个诊断请求，不是单独构造峰值；'
              'CPU 构造临时峰值未测。私有存储清单只覆盖构造后的离线和在线数组，'
              '不覆盖已完成 token 的 BF16 历史和全部暂时分配。OpenBLAS 池与临时峰值存在盲点，不能断言严格零内存增长。'
              '每个请求的三轮释放后漂移见 memory_comparison.csv。','', '## 加载与准备','']
    for key,s in sorted(run['sessions'].items()):
        lines.append(f"会话 {key}：原始轨迹与 Gate 加载 {_f(s.get('trace_and_gate_load_seconds'))} 秒；"
            f"模型加载 {_f(s.get('model_load_seconds'))} 秒；共享索引构建 {_f(s.get('shared_index_build_seconds'))} 秒。"
            f" 调用记录：`{s.get('invocation',{}).get('executable','未记录')} "
            f"{' '.join(s.get('invocation',{}).get('argv',[]))}`。")
    for method in METHODS:
        w=[r.get('wall_ms') for r in run['warmups'] if r['method']==method]
        lines.append(f'{method} 每请求预热墙钟均值 {_f(_mean(w))} ms（共 {len(w)} 条）。')
    lines += ['构造、释放和预热与请求墙钟分别记录，评估写盘耗时未测，不能补零。',
              'C4 未做真实模型计时，不能将此 GSM8K 时延套用到 C4。源模型、软件、精度、'
              '命令和各会话 SHA 见 evidence.json 及 request_timing 下的已验证收据。',
              '准确率与时延应结合判断；此报告不宣称跨模型泛化、因果作用或吞吐收益，亦不标记全局目标完成。','']
    return '\n'.join(lines)


def _install(path,payload):
    if path.exists():
        if path.is_symlink() or path.read_bytes()!=payload:raise ValueError('Existing immutable report differs: '+str(path))
        return
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def run(job):
    lease=job['lease_path'];check_lease(lease);v2_budget(16 << 20,limit_bytes=LIMIT)
    data=collect(job);comparison,event,layer,memory=_tables(data)
    source={'protocol_sha256':accuracy.PROTOCOL_SHA,'accuracy_config_sha256':data['ctx']['run_config_sha256'],
        'selection_sha256':sha_file(ROOT/'selection.json'),'gsm_accuracy_summary_sha256':data['summary_sha256'],
        'gsm_full50_accuracy_csv_sha256':data['accuracy_sha256'],'request_smoke_complete_sha256':data['smoke_sha256'],
        'request_run_complete_sha256':data['run']['done_sha256'],'request_memory_complete_sha256':data['memory']['done_sha256'],
        'timing_source_sha256':data['request_sources']}
    identity=digest({'source':source,'report_source_sha256':sha_file(__file__)})
    folder=ROOT/'reports/timing_v1';marker=folder/'complete.json'
    if marker.exists():
        old_marker=read_json(marker)
        if (old_marker.get('passed') is not True or old_marker.get('identity')!=identity
                or old_marker.get('global_goal_complete') is not False or set(old_marker.get('outputs',{}))!=set(FILES)):
            raise ValueError('Existing immutable timing report identity differs')
        for name,wanted in old_marker['outputs'].items():old._safe(folder,name,wanted)
        return old_marker
    stop_counts={}
    for row in data['run']['trials']:
        stop_counts[row['stop_reason']]=stop_counts.get(row['stop_reason'],0)+1
    evidence={'scope':'GSM8K only; C4 real-model timing unmeasured','global_goal_complete':False,
        'selection':data['selection']['winner'],'source_sha256':source,'timing_trials':80,'memory_trials':60,
        'smoke_trials':4,'request_ids':data['ids'],'natural_stop_counts_in_timing_trials':stop_counts,
        'paired_request_bootstrap':data['run']['paired'],'sessions':data['run']['sessions'],
        'memory_sessions':data['memory']['sessions'],
        'memory_limitations':'CPU temporary peaks and OpenBLAS allocator pools unmeasured; private inventory excludes completed raw history',
        'timing_limitations':'serial CPU-ready; event active intervals are not independent request/decode walls',
        'unmeasured':{'C4_real_model_timing':None,'cpu_constructor_temporary_peak_bytes':None,
                      'report_write_seconds':None,'report_complete_wall_seconds':None}}
    payloads={'summary.md':_summary(data,comparison,event,memory).encode('utf-8'),
        'comparison.csv':_csv_bytes(comparison),'event_summary.csv':_csv_bytes(event),
        'layer_timing.csv':_csv_bytes(layer),'memory_comparison.csv':_csv_bytes(memory),
        'evidence.json':(json.dumps(evidence,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()}
    check_lease(lease);v2_budget(sum(len(x) for x in payloads.values())+(1 << 20),limit_bytes=LIMIT)
    folder.mkdir(parents=True,exist_ok=True)
    for name in FILES:
        check_lease(lease);_install(folder/name,payloads[name])
    # Recheck source and phase inventories before marking the report complete.
    worker._confirmation(job);worker._sources(job)
    for phase in ('run','memory'):
        wanted=source['request_'+phase+'_complete_sha256']
        if sha_file(ROOT/'request_timing'/phase/'complete.json')!=wanted:raise ValueError('Timing phase changed during reporting')
    complete={'passed':True,'identity':identity,'global_goal_complete':False,'scope':'GSM8K real model only',
        'source_sha256':source,'report_source_sha256':sha_file(__file__),'completed_at':now(),
        'outputs':{name:sha_file(folder/name) for name in FILES}}
    check_lease(lease);atomic_json(marker,complete);return complete


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True)
    try:print(json.dumps(run(read_json(parser.parse_args().job)),ensure_ascii=False))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
