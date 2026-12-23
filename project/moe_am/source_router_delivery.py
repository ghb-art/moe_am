"""Immutable final delivery from sealed accuracy, plots and real-timing reports.

This helper never evaluates a predictor, reads activations, starts a service or
marks the user's goal complete.  Its completion certifies an exploratory
delivery, including negative findings and explicitly unproven memory gates.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import io
import json
import math
from pathlib import Path
import random

from .common import check_lease, digest, now, read_json, sha_file
from .history_v2_budget import v2_budget
from . import source_router_results as results
from . import source_router_report as accuracy_report

V1_ROOT=Path('/opt/moe/data/results/simple_early_routing_v1')
NOEXTRA_ROOT=Path('/opt/moe/data/results/local_cross_layer_noextra_v1')
CONDITIONAL_SHA='797270b0f890ea6a545df9a56cdf2933bd94efc275d9c5497b490e6839c60a81'
TIMING_REQUESTS=5
TIMING_ROUNDS=4
MEMORY_ROUNDS=3
METHODS=('pure','zero','A','selected')
TIMING_FILES=('summary.md','comparison.csv','event_summary.csv','layer_timing.csv','memory_comparison.csv','evidence.json')
PLOT_FILES=tuple(n+s for n in ('first_recall_by_layer','corrected_recall_by_layer',
    'locked_winner_minus_A_by_layer') for s in ('.png','.pdf'))
FILES=('summary.md','evidence.json','comparison.csv')
SCHEMA='source-router-exploratory-delivery-v1'


def _num(value):
    if value is None or value=='':return None
    if isinstance(value,bool):raise ValueError('Boolean is not a measured number')
    try:value=float(value)
    except (TypeError,ValueError,OverflowError) as exc:raise ValueError('Invalid sealed numeric result') from exc
    if not math.isfinite(value):raise ValueError('Nonfinite sealed result')
    return value


def _one(rows,**criteria):
    selected=[r for r in rows if all(str(r.get(k))==str(v) for k,v in criteria.items())]
    if len(selected)!=1:raise ValueError('Missing or repeated sealed result row: '+repr(criteria))
    return selected[0]


def _rows(path):
    with Path(path).open(newline='',encoding='utf-8') as stream:rows=list(csv.DictReader(stream))
    if not rows:raise ValueError('Empty sealed result table')
    return rows


def _same(a,b):
    a,b=_num(a),_num(b)
    return a is None and b is None or a is not None and b is not None and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)


def _input(inputs,path,wanted=None):
    path=Path(path)
    path=results._safe(path.parent,path.name) if wanted is None else results._external(path,wanted)
    value=sha_file(path);inputs[str(path.resolve())]=value;return path


def _sealed(inputs,folder,names,expected):
    marker=_input(inputs,Path(folder)/'complete.json');done=read_json(marker)
    if done.get('passed') is not True or any(done.get(k)!=v for k,v in expected.items()):
        raise ValueError('Sealed report identity differs: '+str(folder))
    results._outputs(folder,names,done.get('outputs'))
    for name,wanted in done['outputs'].items():_input(inputs,Path(folder)/name,wanted)
    return done


def _inventory(sources):
    if not isinstance(sources,dict) or not sources:raise ValueError('Sealed source inventory missing')
    for name,wanted in sources.items():
        if Path(name).name!=name:raise ValueError('Unsafe source inventory name')
        results._safe(Path(__file__).parent,name,wanted)


def _phase(inputs,root,relative,wanted,expected):
    folder=root/relative;marker=_input(inputs,folder/'complete.json',wanted);done=read_json(marker)
    if done.get('passed') is not True or any(done.get(k)!=v for k,v in expected.items()):
        raise ValueError('Actual-model phase identity differs: '+relative)
    for key,sub in (('trials_sha256','trials'),('groups_sha256','groups')):
        inventory=done.get(key)
        if not isinstance(inventory,dict) or not inventory:raise ValueError('Native trial/group SHA inventory missing')
        for name,sha in inventory.items():
            _input(inputs,results._safe(folder/sub,name,sha),sha)
    if len(done['trials_sha256'])!=expected['trials'] or len(done['groups_sha256'])!=expected['requests']:
        raise ValueError('Actual-model trial/group coverage differs')
    setup=read_json(_input(inputs,folder/'setup.json',done.get('setup_sha256')))
    sessions=setup.get('sessions_sha256')
    if not isinstance(sessions,dict) or not sessions:raise ValueError('Actual-model setup sessions missing')
    for name,sha in sessions.items():_input(inputs,results._safe(folder/'sessions',name,sha),sha)
    outputs=done.get('outputs')
    if not isinstance(outputs,dict) or not outputs:raise ValueError('Actual-model output SHA inventory missing')
    for name,sha in outputs.items():_input(inputs,results._safe(folder,name,sha),sha)
    return done


def _references(context,inputs):
    p=context['protocol'];v1=V1_ROOT;prior=NOEXTRA_ROOT
    for relative,key in (('protocol.json','round1_protocol_sha256'),('confirm_summary/complete.json','round1_accuracy_sha256'),
            ('request_timing/run/complete.json','round1_timing_sha256')):
        _input(inputs,v1/relative,p[key])
    parent_protocol=read_json(v1/'protocol.json')
    v1_done=read_json(_input(inputs,v1/'v1_complete.json'))
    if v1_done.get('passed') is not True or v1_done.get('global_goal_complete') is not False:
        raise ValueError('Completed v1 reference delivery is required')
    if set(v1_done.get('outputs',{}))!={'v1_summary.md','v1_evidence.json'}:
        raise ValueError('Completed v1 summary/evidence inventory differs')
    for name,sha in v1_done['outputs'].items():_input(inputs,results._safe(v1,name,sha),sha)
    for relative,key in (('complete.json','parent_complete_sha256'),
            ('summary_supplement.complete.json','parent_supplement_complete_sha256')):
        done=read_json(_input(inputs,prior/relative,parent_protocol[key]))
        if done.get('passed') is not True:raise ValueError('Noextra prerequisite reference is not passed')
        outputs=done.get('outputs',done.get('output_sha256',{}))
        if not isinstance(outputs,dict) or not outputs:raise ValueError('Noextra reference output inventory absent')
        for name,sha in outputs.items():_input(inputs,results._safe(prior,name,sha),sha)
    return {'v1_root':str(v1),'v1_complete_sha256':sha_file(v1/'v1_complete.json'),
        'v1_selected':v1_done.get('selected'),'noextra_root':str(prior),
        'usage':'Historical reference and prerequisite only; no v1/noextra latency is relabeled as new v2 measurement.'}


def _condition(context,inputs,winner):
    root=context['root'];p=context['protocol']
    registered=read_json(_input(inputs,root/'conditional_c4_timing_protocol.json',CONDITIONAL_SHA))
    expected_ids=random.Random(17).sample(sorted(p['datasets']['c4']['confirmation_ids']),TIMING_REQUESTS)
    if (registered.get('schema')!='conditional-c4-runtime-check-v1'
            or registered.get('protocol_sha256')!=context['protocol_sha256']
            or registered.get('selection_sha256')!=sha_file(root/'selection.json')
            or registered.get('locked_method')!=winner or registered.get('request_ids')!=expected_ids
            or registered.get('history_request_ids')!=p['datasets']['c4']['history_request_ids']
            or registered.get('methods')!=['A','selected'] or registered.get('rounds')!=4
            or registered.get('smoke_requests')!=2 or registered.get('warmup_decode')!=8
            or registered.get('C4_summary_complete_at_registration') is not False
            or registered.get('partial_C4_prediction_metrics_read') is not False):
        raise ValueError('Conditional C4 runtime preregistration differs')
    summary=root/'c4/confirm_summary';complete=read_json(_input(inputs,summary/'complete.json'))
    path=_input(inputs,summary/'comparisons.json',complete.get('outputs',{}).get('comparisons.json'))
    comparisons=read_json(path).get('comparisons',[])
    comparison=_one(comparisons,left=winner,right='A',stage='first',scope='main')
    if comparison.get('coverage_verified') is not True or comparison.get('coverage_complete') is not True:
        raise ValueError('C4 primary comparison is not independently complete')
    values=comparison.get('overall',{}).get('recall_at_6',{})
    mean,lo,hi=(_num(values.get(k)) for k in ('mean_delta','ci_low','ci_high'))
    if any(x is None for x in (mean,lo,hi)) or lo>hi:
        raise ValueError('C4 primary interval missing')
    primary={'comparison':winner+'_minus_A','stage':'first','scope':'main','metric':'recall_at_6',
        'mean_delta':mean,'ci_low':lo,'ci_high':hi}
    decision_path=_input(inputs,root/'conditional_c4_timing_decision.json');decision=read_json(decision_path)
    if (decision.get('schema')!='conditional-c4-runtime-decision-v1' or decision.get('passed') is not True
            or decision.get('conditional_protocol_sha256')!=CONDITIONAL_SHA
            or decision.get('selection_sha256')!=sha_file(root/'selection.json')
            or decision.get('c4_summary_complete_sha256')!=sha_file(summary/'complete.json')
            or decision.get('c4_comparisons_sha256')!=sha_file(path) or decision.get('primary')!=primary
            or type(decision.get('triggered')) is not bool):
        raise ValueError('Conditional C4 runtime decision is not bound to sealed primary evidence')
    triggered=mean>0 and lo>0
    if decision['triggered']!=triggered:raise ValueError('Conditional C4 decision differs from its registered trigger')
    if triggered:
        # Its runtime schema must be registered and implemented separately.
        # Never accept an arbitrary C4 marker or combine GSM timing with C4 accuracy.
        raise ValueError('Positive C4 primary requires independently completed C4 runtime; delivery pending supported runtime evidence')
    if decision.get('status')!='skipped_no_positive_primary_accuracy_gain' or decision.get('c4_runtime_measured') is not False:
        raise ValueError('Untriggered C4 runtime requires an explicit, honest skip receipt')
    return {'protocol_sha256':CONDITIONAL_SHA,'decision_sha256':sha_file(decision_path),
        'primary':primary,'triggered':False,'status':decision['status'],'c4_runtime_measured':False,
        'latency_ms':None,'tokenizer_ms':None,'reason':decision.get('reason'),
        'interpretation':'Positive point estimate is possible without a demonstrated gain; ci_low<=0 does not establish superiority.'}


def _load(root):
    context=results._context(root);root=context['root'];inputs={}
    for name in ('protocol.json','run_config.json','selection.json'):_input(inputs,root/name)
    winner=read_json(root/'selection.json').get('winner')
    if winner not in results.METHODS:raise ValueError('A preregistered exploratory winner is required')
    accuracy_folder=root/accuracy_report.REPORT_REL
    accuracy=_sealed(inputs,accuracy_folder,accuracy_report.OUTPUTS,{
        'schema':accuracy_report.SCHEMA,'accuracy_report_only':True,'accuracy_only':True,'winner':winner,
        'protocol_sha256':context['protocol_sha256'],'run_config_sha256':context['run_config_sha256'],
        'selection_sha256':sha_file(root/'selection.json'),'source_sha256':context['sources'],
        'statistics_source_sha256':context['statistics_source_sha256'],
        'results_source_sha256':context['results_source_sha256'],
        'report_source_sha256':sha_file(Path(accuracy_report.__file__)),
        'coverage_verified':True,'coverage_complete':True,'global_goal_complete':False,
        'real_model_timing_measured':False,'timing_evidence_manifest':None})
    for path,sha in accuracy['inputs'].items():_input(inputs,results._safe(root,path,sha),sha)
    plots=_sealed(inputs,root/accuracy_report.PLOTS_REL,PLOT_FILES,{
        'schema':'source-router-accuracy-plots-v1',
        'accuracy_report_complete_sha256':sha_file(accuracy_folder/'complete.json'),
        'source_table_sha256':accuracy['outputs']['layer_comparison.csv'],
        'report_source_sha256':sha_file(Path(accuracy_report.__file__)),
        'accuracy_only':True,'global_goal_complete':False,'real_model_timing_measured':False,
        'timing_evidence_manifest':None})
    folder=root/'reports/timing_v1';marker=read_json(_input(inputs,folder/'complete.json'))
    source=marker.get('source_sha256',{})
    expected={'protocol_sha256':context['protocol_sha256'],'accuracy_config_sha256':context['run_config_sha256'],
        'selection_sha256':sha_file(root/'selection.json'),
        'gsm_accuracy_summary_sha256':sha_file(root/'gsm8k/confirm_summary/complete.json'),
        'gsm_full50_accuracy_csv_sha256':sha_file(root/'gsm8k/confirm_summary/full50_accuracy_overall.csv')}
    if any(source.get(k)!=v for k,v in expected.items()):raise ValueError('Timing report and accuracy identity differ')
    _inventory(source.get('timing_source_sha256'))
    timing=_sealed(inputs,folder,TIMING_FILES,{'global_goal_complete':False,'source_sha256':source,
        'scope':'GSM8K real model only','report_source_sha256':sha_file(Path(__file__).parent/'source_router_timing_report.py'),
        'identity':digest({'source':source,'report_source_sha256':sha_file(Path(__file__).parent/'source_router_timing_report.py')})})
    timing_evidence=read_json(folder/'evidence.json')
    ids=context['protocol']['timing_request_ids']
    if (len(ids)!=TIMING_REQUESTS or timing_evidence.get('source_sha256')!=source
            or timing_evidence.get('selection')!=winner or timing_evidence.get('global_goal_complete') is not False
            or timing_evidence.get('request_ids')!=ids
            or timing_evidence.get('timing_trials')!=TIMING_REQUESTS*4*TIMING_ROUNDS
            or timing_evidence.get('memory_trials')!=TIMING_REQUESTS*4*MEMORY_ROUNDS
            or timing_evidence.get('unmeasured',{}).get('cpu_constructor_temporary_peak_bytes','absent') is not None):
        raise ValueError('Timing/memory report scope or missing-value policy differs')
    shared={'request_ids':ids,'requests':TIMING_REQUESTS,'methods':list(METHODS),'winner':winner,
        'protocol_sha256':context['protocol_sha256'],'accuracy_config_sha256':context['run_config_sha256'],
        'selection_sha256':sha_file(root/'selection.json'),
        'confirmation_summary_sha256':source['gsm_accuracy_summary_sha256'],
        'request_source_sha256':source['timing_source_sha256']}
    for mode,rounds in (('run',TIMING_ROUNDS),('memory',MEMORY_ROUNDS)):
        _phase(inputs,root,'request_timing/'+mode,source['request_'+mode+'_complete_sha256'],
            {**shared,'mode':'request_run' if mode=='run' else 'request_memory',
             'rounds':rounds,'trials':TIMING_REQUESTS*4*rounds,
             'smoke_sha256':source['request_smoke_complete_sha256']})
    smoke=read_json(_input(inputs,root/'request_timing/smoke/complete.json',source['request_smoke_complete_sha256']))
    if smoke.get('passed') is not True:raise ValueError('Real timing smoke must pass')
    refs=_references(context,inputs);condition=_condition(context,inputs,winner)
    return {'context':context,'winner':winner,'inputs':inputs,'accuracy':accuracy,'plots':plots,'timing':timing,
        'timing_evidence':timing_evidence,'references':refs,'conditional_c4':condition,
        'accuracy_rows':_rows(accuracy_folder/'comparison.csv'),
        'timing_rows':_rows(folder/'comparison.csv'),'event_rows':_rows(folder/'event_summary.csv'),
        'memory_rows':_rows(folder/'memory_comparison.csv')}


def _tables(data):
    context=data['context'];winner=data['winner'];rows=[]
    for dataset,methods,panel in (('gsm8k',METHODS,'gsm8k_full50_descriptive'),
            ('c4',('zero','A','selected'),'c4_locked_confirmation')):
        for method in methods:
            row={'dataset':dataset,'method':method,'selected_method':winner if method=='selected' else None,
                'accuracy_panel':panel,'accuracy_requests':results.GSM_BANK if dataset=='gsm8k' else results.C4_QUERIES,
                'history_requests':len(context['protocol']['datasets'][dataset]['history_request_ids']),
                'timing_requests':TIMING_REQUESTS if dataset=='gsm8k' else None,
                'timing_rounds':TIMING_ROUNDS if dataset=='gsm8k' else None,
                'timing_boundary':'tokenizer-to-text request and independent constructor-to-text episode' if dataset=='gsm8k' else None,
                'cpu_constructor_temporary_peak_bytes':None,'openblas_temporary_peak_bytes':None,
                'strict_memory_gate_proven':False,'retained_reference':'A'}
            for stage in results.STAGES:
                item=None if method=='pure' else _one(data['accuracy_rows'],panel=panel,stage=stage,scope='main',
                    method=winner if method=='selected' else method)
                for key in ('recall_at_6','exact_match','fallback_rate'):
                    row[stage+'_'+key]=None if item is None else _num(item[key])
                event=_one(data['event_rows'],method=method,stage=stage,layer='all') if dataset=='gsm8k' else {}
                for key in ('mean','p50','p95'):row[stage+'_prediction_ms_'+key]=_num(event.get(key))
            timing=_one(data['timing_rows'],method=method) if dataset=='gsm8k' else {}
            if dataset=='gsm8k':
                for stage in results.STAGES:
                    for key in ('recall_at_6','exact_match'):
                        if not _same(timing.get(stage+'_'+key),row[stage+'_'+key]):
                            raise ValueError('Timing report must use the identical GSM accuracy panel')
            for name in ('request_wall_ms','episode_wall_ms','constructor_ms','prefill_first_token_ready_wall_ms',
                    'decode_wall_ms','decode_ms_per_token','real_decode_forwards','prediction_maintenance_active_ms_per_token'):
                for key in ('mean','p50','p95'):row[name+'_'+key]=_num(timing.get(name+'_'+key))
            memory=_one(data['memory_rows'],method=method,scope='all') if dataset=='gsm8k' else {}
            if memory and int(memory['observations'])!=TIMING_REQUESTS*MEMORY_ROUNDS:
                raise ValueError('Independent memory observation coverage differs')
            for name in ('memory_after_index_rss_bytes_mean','memory_after_index_pss_bytes_mean',
                'memory_after_index_cuda_allocated_bytes_mean','memory_after_index_cuda_reserved_bytes_mean',
                'whole_trial_gpu_peak_allocated_bytes_max','whole_trial_gpu_peak_reserved_bytes_max',
                'request_private_unique_storage_bytes_mean','request_private_unique_storage_bytes_max',
                'after_release_rss_bytes_round2_minus_round0_mean','after_release_pss_bytes_round2_minus_round0_mean'):
                row[name]=_num(memory.get(name))
            if _num(memory.get('cpu_constructor_temporary_peak_bytes')) is not None:
                raise ValueError('Unmeasured CPU transient peak must not be represented as observed')
            rows.append(row)
    return rows


def _gates(data):
    winner=data['winner'];internal=_one(data['accuracy_rows'],panel='gsm8k_internal_confirmation',stage='first',scope='main',method=winner)
    def accuracy_gate(row):
        a=_num(row.get('recall_at_6_minus_A_mean_delta'));lo=_num(row.get('recall_at_6_minus_A_ci_low'))
        return a is not None and lo is not None and a>0 and lo>0
    pairs=data['timing_evidence'].get('paired_request_bootstrap',{})
    speed={}
    for boundary in ('request_wall','episode_wall'):
        row=pairs.get(boundary,{}).get('selected_minus_A')
        if not isinstance(row,dict):raise ValueError('Same-condition paired timing interval missing')
        mean,hi=_num(row.get('mean_delta_ms')),_num(row.get('ci_high_ms'))
        if mean is None or hi is None:raise ValueError('Same-condition timing interval is unmeasured')
        speed[boundary]={'mean_delta_ms':mean,'ci_low_ms':_num(row.get('ci_low_ms')),'ci_high_ms':hi,
            'demonstrated_faster':mean<0 and hi<0}
    return {'gsm8k':{'accuracy_gate':accuracy_gate(internal),'accuracy_scope':'reused GSM internal25 first/main, conditional only',
        'speed_gates':speed,'strict_memory_gate':False,'strict_memory_status':'not_proven_CPU_transient_and_OpenBLAS_unknown',
        'simultaneous_three_gate_pass':False,'decision':'retain_A'},
        'c4':{'accuracy_gate':False,'accuracy_scope':'locked50 conditional/transductive first/main',
        'runtime_measured':False,'runtime_skip':data['conditional_c4']['status'],
        'strict_memory_gate':False,'simultaneous_three_gate_pass':False,'decision':'retain_A'},
        'retained_reference':'A','reason':'No replacement without same-condition accuracy, real speed and strict memory evidence; unknown CPU peaks block the strict memory claim.'}


def _fmt(value,scale=1):
    value=_num(value);return '未测' if value is None else f'{value*scale:.3f}'


def _md(headers,rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join('---' for _ in headers)+' |\n'+''.join(
        '| '+' | '.join(str(x).replace('|','\\|').replace('\n',' ') for x in row)+' |\n' for row in rows)


def _render(data,rows,gates):
    root=data['context']['root'];winner=data['winner'];c4=data['conditional_c4']['primary']
    c4word=('正点估计，但区间跨过或包含0，未建立优于A的证据' if c4['ci_low']<=0<=c4['ci_high'] else
        '正点估计，但预注册区间未支持优于A') if c4['mean_delta']>0 else '本轮未建立优于A的证据'
    lines=['# 简单合法信息提前路由：探索交付总结','',
        f'本轮锁定 `{winner}`；完成预注册探索的证据交付，继续保留 A。'
        '这不等于找到了同时更准确、更快且严格无额外内存的方案，也不能推断不存在其他更好的方法。','',
        '首次预测在上一层 attention 残差已到达、上一层 MoE(l−1) 和目标 attention(l) 尚未知时触发。'
        '查询对已知 z 执行源层(l−1)原生 RMSNorm+Gate，得到全部64维 logits；这里没有执行源专家或未来 attention。'
        'NN1/NN3是固定候选，选择同一合法历史行集的 m、a，NN3分别均权；首次按原生BF16顺序 (z+m̂)+â 合成，再经目标原生 Norm+Gate。'
        '修正用真实 m 替换估计，只余 â 未知，不能用它代替首次提前量。','',
        '## GSM8K：准确率、真实请求与存储同表','',
        f'准确率是完整{results.GSM_BANK}条的描述性结果，选型只看原探索组首次/main；内部确认不是全新独立数据。'
        f'真实计时仅固定{TIMING_REQUESTS}条、各方法{TIMING_ROUNDS}轮，共{TIMING_REQUESTS*4*TIMING_ROUNDS}次；'
        f'独立内存诊断{TIMING_REQUESTS*4*MEMORY_ROUNDS}次，不将诊断时延混入主计时。','']
    gsm=[r for r in rows if r['dataset']=='gsm8k']
    lines.append(_md(['方法','首次/修正 Recall %','首次/修正完整命中 %','请求/episode均值 ms',
        '每Token预测+维护 ms','构造后CPU RSS/PSS bytes','GPU构造后/整诊断请求峰值 allocated bytes','私有storage bytes'],[
        [r['method'],_fmt(r['first_recall_at_6'],100)+'/'+_fmt(r['corrected_recall_at_6'],100),
         _fmt(r['first_exact_match'],100)+'/'+_fmt(r['corrected_exact_match'],100),
         _fmt(r['request_wall_ms_mean'])+'/'+_fmt(r['episode_wall_ms_mean']),
         _fmt(r['prediction_maintenance_active_ms_per_token_mean']),
         _fmt(r['memory_after_index_rss_bytes_mean'])+'/'+_fmt(r['memory_after_index_pss_bytes_mean']),
         _fmt(r['memory_after_index_cuda_allocated_bytes_mean'])+'/'+_fmt(r['whole_trial_gpu_peak_allocated_bytes_max']),
         _fmt(r['request_private_unique_storage_bytes_mean'])] for r in gsm]))
    lines+=['request从分词到GPU完成且文本可交付；episode从预测器构造前至同一文本交付端点，独立测量而非均值相加。'
        '事件以CPU专家ID就绪为终点；每Token active是串行预测及维护成本，不能替代独立decode/request墙钟。'
        '构造、prefill、decode、首次/修正P50/P95、reserved和重复释放漂移见comparison.csv及原计时报表。','',
        '同条件相对A的真实配对时延（5个固定请求的条件bootstrap，不是新的独立大样本）：','']
    lines.append(_md(['边界','均值差 ms','95%区间 ms','是否支持更快'],[
        [b,_fmt(x['mean_delta_ms']),_fmt(x['ci_low_ms'])+' ～ '+_fmt(x['ci_high_ms']),x['demonstrated_faster']]
        for b,x in gates['gsm8k']['speed_gates'].items()]))
    lines+=['','## C4：单列条件跨域准确率','',
        f"首次Recall相对A的差值 {_fmt(c4['mean_delta'],100)} pp，95%区间"
        f" [{_fmt(c4['ci_low'],100)}, {_fmt(c4['ci_high'],100)}] pp；{c4word}。"
        '未满足预注册正向触发，独立C4真实计时合法跳过，延迟保持未测。不能把GSM的速度拼接成C4同时更准更快。','']
    lines.append(_md(['方法','首次/修正 Recall %','首次/修正完整命中 %','C4请求时延 ms'],[
        [r['method'],_fmt(r['first_recall_at_6'],100)+'/'+_fmt(r['corrected_recall_at_6'],100),
         _fmt(r['first_exact_match'],100)+'/'+_fmt(r['corrected_exact_match'],100),_fmt(r['request_wall_ms_mean'])]
        for r in rows if r['dataset']=='c4']))
    lines+=['','## 结论边界与保留规则','',
        'A仅在同一条件下的准确率、真实请求代价、严格内存三门槛均获支持时才可替换。'
        '本轮CPU临时峰值与OpenBLAS池未完整观测，私有离线/在线storage清单也不等于全部历史和暂时分配；'
        '不能宣称严格零内存增长。当前保留A。',
        '负结果只约束本轮固定的简单直接候选与源Gate近邻方案、当前模型/数据/历史规模；'
        '不是“所有简单合法信号均不可预测”，也不是不存在任何更好算法。','']
    for limitation in data['context']['limitations']:lines.append('- '+limitation)
    lines+=['','GSM历史50文档、C4历史200文档，原库含其他确认文档输出；每查询仍排除自身/同源组及在线未来。'
        '这些是条件传导结果。C4此前已采集并用于校准，跨轮全文近重复无法完整复核；两任务不池化。','',
        '## 可重放材料','',
        f'- [本轮准确率与分层表]({root}/reports/accuracy_v1/summary.md)',
        f'- [本轮真实计时与内存]({root}/reports/timing_v1/summary.md)',
        f'- [首次逐层曲线]({root}/reports/accuracy_v1_plots/first_recall_by_layer.png)',
        f'- [修正逐层曲线]({root}/reports/accuracy_v1_plots/corrected_recall_by_layer.png)',
        f'- [赢家−A分层差值及区间]({root}/reports/accuracy_v1_plots/locked_winner_minus_A_by_layer.png)',
        f'- [v1参考报告]({V1_ROOT}/v1_summary.md)（只作历史参考，不借用旧时延作为新测）',
        f'- [先决noextra记录]({NOEXTRA_ROOT}/summary.md)',
        f'- [当前预测源码]({Path(__file__).parent}/source_router_online.py)',
        f'- [真实计时源码与调用记录]({Path(__file__).parent}/source_router_request.py)',
        '',f'复核命令：`python3 -m moe_am.source_router_delivery --root {root}`；'
        '原真实采集/计时命令、设备、软件与会话SHA见timing_v1/evidence.json和原始sessions。',
        '', '本helper仅标记探索交付完成，`global_goal_complete=false`，全局目标由root另行审计。','']
    return '\n'.join(lines).encode()


def run(root=results.ROOT,*,lease_path=None):
    root=Path(root).resolve();check_lease(lease_path)
    with (root/'delivery.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        data=_load(root);rows=_tables(data);gates=_gates(data)
        identity={'schema':SCHEMA,'winner':data['winner'],'scope':'completed preregistered exploratory evidence only',
            'protocol_sha256':data['context']['protocol_sha256'],'selection_sha256':sha_file(root/'selection.json'),
            'inputs':data['inputs'],'delivery_source_sha256':sha_file(Path(__file__)),
            'global_goal_complete':False,'A_retained':True,'strict_memory_gate_proven':False}
        folder=root/'final_report';marker=folder/'complete.json'
        if marker.exists():
            done=read_json(results._safe(folder,'complete.json'))
            if done.get('passed') is not True or any(done.get(k)!=v for k,v in identity.items()):
                raise ValueError('Existing delivery identity differs; preserve it and use a new version')
            results._outputs(folder,FILES,done.get('outputs'));return done
        evidence={**identity,'classification':'Exploration completed; improvement was not promised or established by helper completion.',
            'gates':gates,'conditional_c4_timing':data['conditional_c4'],'historical_references':data['references'],
            'same_condition_policy':'GSM accuracy/timing and C4 accuracy are reported separately; no cross-task latency substitution.',
            'memory_unmeasured':{'cpu_constructor_temporary_peak_bytes':None,'OpenBLAS_temporary_peak_bytes':None},
            'limits':data['context']['limitations'],'new_method_metrics_computed':False,'activation_files_read':False,
            'timing_claim_source':'Only sealed current v2 actual-model timing_v1; v1/noextra are historical references.'}
        stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        payloads={'comparison.csv':stream.getvalue().encode(),'evidence.json':results._json_bytes(evidence),
            'summary.md':_render(data,rows,gates)}
        check_lease(lease_path);v2_budget(sum(len(x) for x in payloads.values())+(1<<20),limit_bytes=results.LIMIT)
        for path,wanted in data['inputs'].items():results._external(path,wanted)
        for name,contents in payloads.items():check_lease(lease_path);results._install(folder/name,contents)
        done={'passed':True,**identity,'outputs':{name:sha_file(folder/name) for name in payloads},'completed_at':now()}
        check_lease(lease_path);results._install(marker,results._json_bytes(done));return done


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--root',default=str(results.ROOT));parser.add_argument('--lease-path')
    args=parser.parse_args();print(json.dumps(run(args.root,lease_path=args.lease_path),ensure_ascii=False,allow_nan=False))


if __name__=='__main__':main()
