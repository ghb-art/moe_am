"""Evidence-bound CPU finalizer for the completed simple early-routing v1.

Only completed, hash-verified native accuracy and real-model request trials
are consumed. This finalizer neither runs a model nor changes the winner.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import tempfile

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from .history_v2_budget import v2_budget
from . import simple_early_request as request
from . import simple_early_results as results

ROOT=Path('/opt/moe/data/results/simple_early_routing_v1')
PARENT=Path('/opt/moe/data/results/local_cross_layer_noextra_v1')
LIMIT=24 << 30
EXTRA_CONFIRM=('paired_by_request.csv','paired_request_layer.csv','paired_by_layer.csv',
    'paired_overall.csv','comparisons.json','full50_accuracy_by_request.csv',
    'full50_accuracy_request_layer.csv','full50_accuracy_by_layer.csv',
    'full50_accuracy_overall.csv','full50_coverage.csv')


def _rows(path):
    with Path(path).open(newline='',encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def _num(value):
    if value is None or value=='':return None
    try:value=float(value)
    except (TypeError,ValueError) as exc:raise ValueError('Invalid numeric result') from exc
    if not math.isfinite(value):raise ValueError('Nonfinite numeric result')
    return value


def _fmt(value,*,scale=1,places=3):
    value=_num(value)
    return '未测' if value is None else f'{value*scale:.{places}f}'


def _one(rows,**criteria):
    found=[row for row in rows if all(str(row.get(k))==str(v) for k,v in criteria.items())]
    if len(found)!=1:raise ValueError('Missing or repeated evidence row: '+repr(criteria))
    return found[0]


def _close(a,b):
    a,b=_num(a),_num(b)
    return a is None and b is None or a is not None and b is not None and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)


def _compare_summary(actual,expected,keys):
    for item in expected:
        row=_one(actual,**{k:item[k] for k in keys})
        for name,value in item.items():
            if name in keys:continue
            if name not in row or not _close(row[name],value):
                raise ValueError('Derived timing summary differs from committed trial: '+name)
    if len(actual)!=len(expected):raise ValueError('Derived timing summary has extra rows')


def _accuracy(root,lease):
    """Use existing strict readers; verify both source panels and summary SHA."""
    context=results._context(root)
    exploration=results._phase(context,'explore')
    selection=results._selection(context,exploration)
    selected_sha=sha_file(root/'selection.json')
    expected={'phase':'explore_summary','accuracy_only':True,'winner':selection['winner'],
        **results._bound(context,exploration),'selection_sha256':selected_sha,
        'requests':25,'coverage_verified':True,'coverage_complete':True,
        'timing':results.TIMING_UNMEASURED,'real_model_timing_measured':False}
    explore_summary=results._complete(root/'explore_summary',expected,results.SUMMARY_FILES)
    if explore_summary is None:raise ValueError('Exploration accuracy summary is absent')
    confirmation=results._phase(context,'confirm',selection)
    expected={'phase':'confirm_summary','accuracy_only':True,'winner':selection['winner'],
        **results._bound(context,exploration),'selection_sha256':selected_sha,
        'confirmation_complete_sha256':confirmation['sha256'],
        'exploration_summary_complete_sha256':sha_file(root/'explore_summary/complete.json'),
        'requests_confirmation':25,'requests_descriptive':50,'coverage_verified':True,
        'coverage_complete':True,'timing':results.TIMING_UNMEASURED,
        'global_goal_complete':False,'real_model_timing_measured':False}
    confirm_summary=results._complete(root/'confirm_summary',expected,(*results.SUMMARY_FILES,*EXTRA_CONFIRM))
    if confirm_summary is None:raise ValueError('Confirmation accuracy summary is absent')
    check_lease(lease)
    job={'selection_sha256':selected_sha,'protocol_sha256':context['protocol_sha256'],
         'event_manifest_sha256':context['event_manifest_sha256']}
    _,summary_sha=request._confirmation(job,root,context['protocol'],context['manifest'],context['source_sha256'])
    return context,exploration,confirmation,selection,explore_summary,confirm_summary,summary_sha


def _timing(context,selection,summary_sha,lease):
    root=context['root'];protocol=context['protocol'];selection_sha=sha_file(root/'selection.json')
    parent=read_json(PARENT/'complete.json')
    supplement=read_json(PARENT/'summary_supplement.complete.json')
    if (sha_file(PARENT/'complete.json')!=protocol['parent_complete_sha256']
            or sha_file(PARENT/'summary_supplement.complete.json')!=protocol['parent_supplement_complete_sha256']
            or not parent.get('passed') or not supplement.get('passed')):
        raise ValueError('Parent experiment identity differs')
    pre,_,_,parent_setup_sha=request._inputs({'precheck_path':str(results.PRECHECK)},protocol)
    ids=pre['timing_request_ids'];winner=selection['winner']
    sources={name:sha_file(Path(request.__file__).parent/name) for name in request.SOURCE_NAMES}
    smoke_folder=root/'request_timing/smoke';run_folder=root/'request_timing/run'
    smoke_identity=digest({'protocol':context['protocol_sha256'],'event_manifest':context['event_manifest_sha256'],
        'selection':selection_sha,'confirmation_summary':summary_sha,'request_sources':sources,
        'parent_setup_sha256':parent_setup_sha,'mode':'request_smoke','ids':ids[:2],'winner':winner})
    smoke_sha=request._smoke_evidence(smoke_folder,smoke_identity,ids[:2],winner)
    run_identity=digest({'protocol':context['protocol_sha256'],'event_manifest':context['event_manifest_sha256'],
        'selection':selection_sha,'confirmation_summary':summary_sha,'request_sources':sources,
        'parent_setup_sha256':parent_setup_sha,'mode':'request_run','ids':ids,'winner':winner,'smoke_sha256':smoke_sha})
    done=request._validate_complete(run_folder,run_identity,ids,request.METHODS,4)
    if (done.get('mode')!='request_run' or done.get('requests')!=5 or done.get('trials')!=80
            or done.get('winner')!=winner or done.get('protocol_sha256')!=context['protocol_sha256']
            or done.get('event_manifest_sha256')!=context['event_manifest_sha256']
            or done.get('selection_sha256')!=selection_sha or done.get('confirmation_summary_sha256')!=summary_sha
            or done.get('smoke_sha256')!=smoke_sha or done.get('request_source_sha256')!=sources):
        raise ValueError('Actual 80-trial timing receipt is not bound to confirmation and smoke')
    trials=[];event_rows=[];token_rows=[];warmups=[];sessions={}
    for name,wanted in sorted(done['trials_sha256'].items()):
        check_lease(lease)
        row=read_json(request._safe(run_folder/'trials',name,wanted));trials.append(row)
        n=row.get('real_decode_forwards');method=row['method'];tokens=row.get('timing_tokens')
        if (type(n) is not int or not 1<=n<=64 or not isinstance(tokens,list) or len(tokens)!=n
                or row.get('prediction_event_count')!=(0 if method=='pure' else n*25*2)):
            raise ValueError('Actual decode or prediction trigger coverage differs')
        for step,tok in enumerate(tokens):
            if tok.get('decode_step')!=step:raise ValueError('Timed decode Token sequence differs')
            period='early' if step<n/2 else 'late';active=method!='pure'
            counts=tok.get('maintenance_counts',{});maintenance=tok.get('maintenance_ms',{})
            expected_capture=25 if method=='selected' and winner=='previous_ids' else 0
            if counts.get('native_id_capture')!=expected_capture:
                raise ValueError('Native ID capture count differs')
            if method in ('A','selected') and (counts.get('begin')!=1 or counts.get('commit')!=1):
                raise ValueError('History lifecycle count differs')
            for key,value in maintenance.items():
                if value is not None and (_num(value) is None or _num(value)<0):
                    raise ValueError('Invalid maintenance interval')
            token_rows.append({'method':method,'decode_step':step,'token_period':period,
                'prediction_and_maintenance_active_ms':tok.get('prediction_and_maintenance_active_ms')})
            for stage in ('first','corrected'):
                values=tok.get(stage+'_ms')
                if not active:
                    if values is not None:raise ValueError('Pure model has prediction events')
                    continue
                if not isinstance(values,list) or len(values)!=25:
                    raise ValueError('CPU-ready prediction event layer coverage differs')
                for layer,value in zip(request.LAYERS,values):
                    if _num(value) is None or _num(value)<0:raise ValueError('Invalid prediction interval')
                    event_rows.append({'method':method,'decode_step':step,'token_period':period,
                                       'layer':layer,'stage':stage,'elapsed_ms':value})
            occupied=([*tok['first_ms'],*tok['corrected_ms']] if active else [])
            occupied.extend(v for v in maintenance.values() if v is not None)
            expected_active=sum(occupied) if occupied else None
            if not _close(tok.get('prediction_and_maintenance_active_ms'),expected_active):
                raise ValueError('Token active interval does not match its component observations')
    for group_name,wanted in done['groups_sha256'].items():
        group=read_json(request._safe(run_folder/'groups',group_name,wanted));rid=group['request_id']
        ordered={(r['round'],r['execution_position']):r for r in trials if r['request_id']==rid}
        for rnd in range(4):
            for pos in range(3):
                if ordered[rnd,pos]['trial_outer_end_monotonic_ns']>ordered[rnd,pos+1]['trial_outer_start_monotonic_ns']:
                    raise ValueError('Serial timing trial boundaries overlap')
        warmups.extend({'request_id':rid,'method':method,**entry} for method,entry in group['warmups'].items())
        name=group['session']+'.json'
        sessions[name]=read_json(request._safe(run_folder/'sessions',name,group['setup_session_sha256']))
    expected_timing,expected_requests=request._summaries(trials,event_rows,token_rows)
    timing=_rows(request._safe(run_folder,'timing_summary.csv',done['outputs']['timing_summary.csv']))
    request_summary=_rows(request._safe(run_folder,'request_summary.csv',done['outputs']['request_summary.csv']))
    _compare_summary(timing,expected_timing,('method','stage','period','layer'))
    _compare_summary(request_summary,expected_requests,('method',))
    paired=read_json(request._safe(run_folder,'paired_request_ci.json',done['outputs']['paired_request_ci.json']))
    if paired!=request._paired_request_ci(trials,ids,request.METHODS):
        raise ValueError('Paired request timing bootstrap differs from actual trials')
    # Earlier noextra memory audit explicitly does not cover OpenBLAS pools.
    parent_cfg=read_json(request._safe(PARENT,'run_config.json',supplement['run_config_sha256']))
    allocator=request._safe(PARENT,'allocator_evidence.json',parent_cfg['allocator_evidence_sha256'])
    return {'ids':ids,'winner':winner,'smoke_sha256':smoke_sha,'run_sha256':sha_file(run_folder/'complete.json'),
            'request_sources':sources,'timing':timing,'request_summary':request_summary,'paired':paired,
            'warmups':warmups,'sessions':sessions,'trial_count':len(trials),'allocator_evidence_sha256':sha_file(allocator)}


def collect(root,lease):
    check_lease(lease)
    context,explore,confirm,selection,es,cs,summary_sha=_accuracy(root,lease)
    timing=_timing(context,selection,summary_sha,lease)
    root=Path(root)
    return {'context':context,'selection':selection,'timing':timing,
        'explore_rows':_rows(results._safe(root/'explore_summary','accuracy_overall.csv',es['outputs']['accuracy_overall.csv'])),
        'confirm_rows':_rows(results._safe(root/'confirm_summary','accuracy_overall.csv',cs['outputs']['accuracy_overall.csv'])),
        'full_rows':_rows(results._safe(root/'confirm_summary','full50_accuracy_overall.csv',cs['outputs']['full50_accuracy_overall.csv'])),
        'paired_rows':_rows(results._safe(root/'confirm_summary','paired_overall.csv',cs['outputs']['paired_overall.csv'])),
        'source_sha256':{'protocol':context['protocol_sha256'],'event_manifest':context['event_manifest_sha256'],
            'run_config':context['run_config_sha256'],'selection':sha_file(root/'selection.json'),
            'explore_phase':explore['sha256'],'confirm_phase':confirm['sha256'],
            'explore_summary':sha_file(root/'explore_summary/complete.json'),'confirm_summary':summary_sha,
            'request_smoke':timing['smoke_sha256'],'request_run':timing['run_sha256']}}


def _table(head,rows):
    return '| '+' | '.join(head)+' |\n| '+' | '.join(['---']*len(head))+' |\n'+''.join(
        '| '+' | '.join(str(x).replace('|','\\|').replace('\n',' ') for x in row)+' |\n' for row in rows)


def render(data):
    winner=data['selection']['winner'];timing=data['timing'];lines=['# 简单提前一层路由：v1 实测总结','',
        '本轮验证了内部复用的 GSM8K 探索/确认与真实模型串行计时；仅描述当前模型与数据，不代表更准确目标已完成。',
        '首次触发位于上一层 attention 完成之后、上一层 MoE 和目标 attention 到达之前；主准确率排除首个 decode。',
        '', '## 25 请求探索：首次', '']
    methods=('zero','A',*results.stats.CANDIDATES)
    panel=[_one(data['explore_rows'],scope='main',stage='first',method=m) for m in methods]
    lines.append(_table(['方法','Recall@6 %','完整集合命中 %','回退 %'],[
        [m,_fmt(r['recall_at_6'],scale=100,places=2),_fmt(r['exact_match'],scale=100,places=2),
         _fmt(r['fallback_rate'],scale=100,places=2)] for m,r in zip(methods,panel)]))
    baseline=_num(panel[0]['recall_at_6']);historical=_num(panel[1]['recall_at_6'])
    if baseline is not None and historical is not None and all(_num(r['recall_at_6'])<min(baseline,historical) for r in panel[2:]):
        lines.append('四个简单候选的探索首次 Recall 均低于零补偿和 A；锁定只是四者内部的比较，不代表超过基线。')
    lines += ['',f'锁定方法：**{winner}**。探索与确认按文档组划分；GSM8K 已被此前实验使用，属于内部确认。',
              '', '## 25 请求确认：与 A 的配对差', '']
    paired=[]
    for stage in ('first','corrected'):
        for metric in ('recall_at_6','exact_match'):
            row=_one(data['paired_rows'],comparison=winner+'_minus_A',scope='main',stage=stage,layer='all',metric=metric)
            paired.append([stage,metric,_fmt(row['mean_delta'],scale=100,places=2),
                           _fmt(row['ci_low'],scale=100,places=2),_fmt(row['ci_high'],scale=100,places=2)])
    lines.append(_table(['阶段','指标','差值（百分点）','95%下限','95%上限'],paired))
    lines += ['首次与 A 是主要比较，修正阶段为补充；区间为按请求重采样2000次的条件性区间。A 使用重叠的历史库，不能称为独立新数据或跨模型结论。',
              '', '## 全 50 请求：描述性准确率', '']
    lines.append(_table(['方法','阶段','Recall@6 %','完整集合命中 %','回退 %'],[
        [method,stage,_fmt(r['recall_at_6'],scale=100,places=2),_fmt(r['exact_match'],scale=100,places=2),
         _fmt(r['fallback_rate'],scale=100,places=2)]
        for method in ('zero','A',winner) for stage in ('first','corrected')
        for r in [_one(data['full_rows'],scope='main',stage=stage,method=method)]]))
    lines += ['', '## 真实模型请求与预测时延', '',
              '同一模型、同一固定5请求，各组每请求4轮并轮换；预测组均保留两次触发，预测不改变原生路由和生成。', '']
    table=[]
    for method in request.METHODS:
        r=_one(timing['request_summary'],method=method)
        active=[x for x in timing['timing'] if x['method']==method and x['stage']=='prediction_plus_maintenance'
                and x['period']=='all' and x['layer']=='all']
        if len(active)>1:raise ValueError('Ambiguous Token active timing')
        active=active[0] if active else {}
        table.append([method,_fmt(r.get('request_wall_ms_mean')),_fmt(r.get('request_wall_ms_p50')),
            _fmt(r.get('request_wall_ms_p95')),_fmt(r.get('prefill_first_token_ready_wall_ms_mean')),
            _fmt(r.get('decode_wall_ms_mean')),_fmt(r.get('real_decode_forwards_mean')),
            _fmt(r.get('decode_ms_per_token_mean')),_fmt(active.get('mean'))])
    lines.append(_table(['方法','请求均值 ms','请求P50','请求P95','prefill/首Token ms','decode ms',
                         'decode次数','ms/decode','预测+维护active ms/Token'],table))
    event_table=[]
    for method in request.METHODS:
        for stage in ('first','corrected'):
            candidates=[x for x in timing['timing'] if x['method']==method and x['stage']==stage
                        and x['period']=='all' and x['layer']=='all']
            if len(candidates)>1:raise ValueError('Duplicate event summary')
            r=candidates[0] if candidates else {}
            event_table.append([method,stage,_fmt(r.get('mean')),_fmt(r.get('p50')),_fmt(r.get('p95'))])
    lines.append(_table(['方法','阶段','CPU-ready事件均值 ms','P50','P95'],event_table))
    lines += ['请求墙钟从分词开始，到生成结束、必要 GPU 工作完成和文本可交付结束；事件终点为 CPU 专家 ID 可用。',
              'active 是计时得到的非重叠串行预测与维护区间之和，并非独立 decode 或完整请求墙钟。不要与上一轮 CPU 轨迹回放的事件值直接比较。',
              '各组天然 EOS、Token ID 和两阶段触发覆盖已校验；位置和单调时钟用于检查串行轮换。', '']
    for label,result in timing['paired'].items():
        lines.append(f"{label} 请求均值差 {_fmt(result['mean_delta_ms'])} ms，95%区间 "
                     f"[{_fmt(result['ci_low_ms'])}, {_fmt(result['ci_high_ms'])}] ms；仅5条固定请求的条件性区间。")
    lines += ['', '## 内存与独立准备耗时', '']
    memory=[]
    for method in request.METHODS:
        r=_one(timing['request_summary'],method=method)
        memory.append([method,_fmt(r.get('rss_steady_bytes_mean'),places=0),_fmt(r.get('pss_steady_bytes_mean'),places=0),
            _fmt(r.get('predictor_increment_rss_bytes_mean'),places=0),_fmt(r.get('predictor_increment_pss_bytes_mean'),places=0),
            _fmt(r.get('cuda_allocated_steady_bytes_mean'),places=0)+' / '+_fmt(r.get('cuda_allocated_peak_bytes_max'),places=0),
            _fmt(r.get('cuda_reserved_steady_bytes_mean'),places=0)+' / '+_fmt(r.get('cuda_reserved_peak_bytes_max'),places=0),
            _fmt(r.get('predictor_increment_cuda_allocated_bytes_mean'),places=0),
            _fmt(r.get('predictor_increment_cuda_reserved_bytes_mean'),places=0)])
    lines.append(_table(['方法','RSS均值 bytes','PSS均值 bytes','预测器RSS增量','预测器PSS增量',
        'GPU allocated 稳态/峰值','GPU reserved 稳态/峰值','预测器allocated增量','预测器reserved增量'],memory))
    prep=[]
    for method in request.METHODS:
        r=_one(timing['request_summary'],method=method)
        warm=[x['wall_ms'] for x in timing['warmups'] if x['method']==method]
        prep.append([method,_fmt(r.get('constructor_ms_mean')),_fmt(r.get('release_with_gc_ms_mean')),
                     _fmt(request._stats(warm)['mean']),len(warm)])
    lines.append(_table(['方法','请求视图构造均值 ms','释放含GC均值 ms','每请求8步预热均值 ms','预热请求数'],prep))
    for name,session in sorted(timing['sessions'].items()):
        lines.append(f"运行会话 {name}：模型加载 {_fmt(session.get('model_load_seconds'))} s，"
            f"轨迹加载 {_fmt(session.get('trace_load_seconds'))} s，Gate加载 {_fmt(session.get('gate_load_seconds'))} s，"
            f"共享索引构建 {_fmt(session.get('shared_index_build_seconds'))} s。")
    lines += ['请求视图构造、释放、预热及加载均在上面的分词到文本请求墙钟之外，不能直接相加当作同一次请求实测。',
        '适配器源码与收据表明 selected 借用 A 的请求私有容量；这不是对所有瞬时分配的完整证明。'
        '既有 OpenBLAS 工作区池覆盖盲点仍在，不能宣称绝对无内存增长。',
        '准确率和时延应共同判断：如果候选虽快但首次准确率低于基线，不能表述为更准确目标已实现。',
        '', '结果详情见 explore_summary/、confirm_summary/ 和 request_timing/run/；本 v1 完成不代表后续探索或全局目标完成。','']
    return '\n'.join(lines)


def _install(path,data):
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def run(job):
    root=Path(job['output_dir']).resolve();lease=job['lease_path']
    if root!=ROOT.resolve() or job.get('result_limit_bytes')!=LIMIT:
        raise ValueError('Finalizer requires the dedicated v1 root and 24 GiB budget')
    check_lease(lease);v2_budget(16 << 20,limit_bytes=LIMIT)
    data=collect(root,lease);identity=digest({'sources':data['source_sha256'],
        'finalizer_sha256':sha_file(__file__),'request_sources':data['timing']['request_sources']})
    marker=root/'v1_complete.json'
    if marker.exists():
        existing=read_json(marker)
        if (existing.get('passed') is not True or existing.get('identity')!=identity
                or existing.get('global_goal_complete') is not False):
            raise ValueError('Existing v1 finalization differs')
        for name,wanted in existing['outputs'].items():request._safe(root,name,wanted)
        return existing
    report=render(data).encode('utf-8')
    evidence={'scope':'Completed v1 only; global goal remains incomplete',
        'global_goal_complete':False,'selected':data['selection']['winner'],
        'source_sha256':data['source_sha256'],'request_source_sha256':data['timing']['request_sources'],
        'allocator_evidence_sha256':data['timing']['allocator_evidence_sha256'],
        'accuracy_requests_explore':25,'accuracy_requests_confirm':25,'accuracy_requests_descriptive':50,
        'real_smoke_requests':2,'real_smoke_trials':4,'real_timing_requests':5,'real_timing_trials':80,
        'paired_request_ci':data['timing']['paired'],
        'memory_limit':'OpenBLAS static allocator coverage is incomplete; no absolute zero-growth claim',
        'timing_limit':'serial CPU-ready active intervals are not independent request/decode wall clocks'}
    evidence_bytes=(json.dumps(evidence,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    check_lease(lease);v2_budget(len(report)+len(evidence_bytes)+(1 << 20),limit_bytes=LIMIT)
    # Never touch a finalizer or result file belonging to the earlier run.
    _install(root/'v1_summary.md',report);_install(root/'v1_evidence.json',evidence_bytes)
    complete={'passed':True,'identity':identity,'global_goal_complete':False,'selected':data['selection']['winner'],
        'source_sha256':data['source_sha256'],'finalizer_sha256':sha_file(__file__),
        'outputs':{name:sha_file(root/name) for name in ('v1_summary.md','v1_evidence.json')},'completed_at':now()}
    check_lease(lease);atomic_json(marker,complete);return complete


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True)
    try:print(json.dumps(run(read_json(parser.parse_args().job)),ensure_ascii=False))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
