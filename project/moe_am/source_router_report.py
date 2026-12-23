"""Versioned, accuracy-only report from sealed source-router summary receipts.

No predictions or new metric estimates are computed here.  Accuracy values and
paired bootstrap intervals are read from previously committed summary outputs.
Activation files, model weights and timing-worker outputs are never opened.
Any later timing report must use a new version and an explicit timing manifest;
this accuracy-v1 completion never means that real timing or the goal is done.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import io
import json
import math
from pathlib import Path

from .common import check_lease, now, read_json, sha_file
from .history_v2_budget import v2_budget
from . import source_router_results as results

SCHEMA = 'source-router-accuracy-report-v1'
REPORT_REL = 'reports/accuracy_v1'
PLOTS_REL = 'reports/accuracy_v1_plots'
OUTPUTS = ('comparison.csv', 'layer_comparison.csv', 'evidence_manifest.json', 'summary.md')
PAIR_FILES = ('paired_by_request.csv','paired_request_layer.csv','paired_by_layer.csv',
              'paired_overall.csv','comparisons.json')
METRICS = ('recall_at_6','exact_match')
TIMING = {'measured':False,'predictor_first_ms':None,'predictor_corrected_ms':None,
    'prediction_ms_per_decode_token':None,'request_wall_ms':None,'decode_wall_ms':None,
    'constructor_ms':None,'cpu_ram_bytes':None,'gpu_steady_bytes':None,'gpu_peak_bytes':None,
    'reason':'This version is accuracy-only. No real-model timing evidence manifest is consumed; '
             'latency, constructor cost and memory require a separately bound later report version.'}


def _number(value, label, *, integer=False, lower=None, upper=None):
    if value in ('',None):return None
    if isinstance(value,bool):raise ValueError('Boolean in numeric report field: '+label)
    try:
        number=int(value) if integer else float(value)
    except (ValueError,TypeError,OverflowError) as exc:
        raise ValueError('Invalid numeric report field: '+label) from exc
    if (not math.isfinite(number) or integer and str(number)!=str(value)
            or lower is not None and number<lower or upper is not None and number>upper):
        raise ValueError('Out-of-range report field: '+label)
    return number


def _csv(path):
    with Path(path).open(newline='',encoding='utf-8') as stream:
        reader=csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames))!=len(reader.fieldnames):
            raise ValueError('Invalid derived CSV header: '+str(path))
        rows=list(reader)
    if not rows or any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError('Empty or malformed derived CSV: '+str(path))
    return rows


def _summary_expected(context,exploration,selected,phase):
    dataset=phase['dataset']
    return {'phase':'gsm_confirm_summary' if dataset=='gsm8k' else 'c4_confirm_summary',
        'dataset':dataset,'accuracy_only':True,'winner':selected['winner'],
        **results._bound(context,exploration),'selection_sha256':sha_file(context['root']/'selection.json'),
        'confirmation_complete_sha256':phase['sha256'],
        'confirmation_manifest_sha256':phase['manifest_sha256'],
        'exploration_summary_complete_sha256':sha_file(context['root']/'gsm8k/explore_summary/complete.json'),
        'requests_confirmation':len(phase['ids']),
        'requests_descriptive':results.GSM_BANK if dataset=='gsm8k' else None,
        'history_request_count':results.GSM_BANK if dataset=='gsm8k' else results.C4_BANK,
        'coverage_verified':True,'coverage_complete':True,'timing':results.TIMING_UNMEASURED,
        'global_goal_complete':False,'real_model_timing_measured':False}


def _bound_summaries(context):
    """Verify every native request/summary SHA; do not parse raw event outcomes."""
    root=context['root'];explore=results._phase(context,'gsm_explore')
    selected=results._selection(context,explore)
    explore_folder=root/'gsm8k/explore_summary'
    marker=results._complete(explore_folder,results._explore_expected(context,explore,selected),results.SUMMARY_FILES)
    if marker is None:raise ValueError('Exploration accuracy summary is not complete')
    panels=[{'name':'gsm8k_exploration','dataset':'gsm8k','role':'exploratory_selection',
        'folder':explore_folder,'prefix':'','ids':explore['ids'],'methods':explore['methods'],
        'phase':explore,'marker':marker}]
    for dataset,mode,name,role in (
        ('gsm8k','gsm_confirm','gsm8k_internal_confirmation','reused_GSM_internal_conditional'),
        ('c4','c4_confirm','c4_locked_confirmation','locked_cross_domain_transductive')):
        phase=results._phase(context,mode,selected);folder=root/dataset/'confirm_summary'
        names=(*results.SUMMARY_FILES,*PAIR_FILES)
        if dataset=='gsm8k':names=(*names,*('full50_'+n for n in results.SUMMARY_FILES if n!='summary.json'))
        marker=results._complete(folder,_summary_expected(context,explore,selected,phase),names)
        if marker is None:raise ValueError('Confirmation accuracy summary is not complete: '+dataset)
        panels.append({'name':name,'dataset':dataset,'role':role,'folder':folder,'prefix':'',
            'ids':phase['ids'],'methods':['zero','A',selected['winner']],'phase':phase,'marker':marker})
        if dataset=='gsm8k':
            panels.append({'name':'gsm8k_full50_descriptive','dataset':dataset,'role':'selected_method_descriptive_only',
                'folder':folder,'prefix':'full50_','ids':context['explore_ids']+context['gsm_confirm_ids'],
                'methods':['zero','A',selected['winner']],'phase':phase,'marker':marker})
    return selected,explore,panels


def _scope_counts(context,ids,scope):
    lengths=[context['registered'][rid]['n_decode'] for rid in ids]
    steps=[int(n>0) if scope=='cold_start' else max(0,n-1) for n in lengths]
    return sum(steps),sum(n>0 for n in steps)


def _accuracy_rows(context,panel,*,by_layer=False):
    """Read already computed means; verify only identities and coverage counts."""
    name=panel['prefix']+('accuracy_by_layer.csv' if by_layer else 'accuracy_overall.csv')
    rows=_csv(panel['folder']/name);seen=set();out=[]
    layers=context['protocol']['layers']
    expected={(scope,stage,method,layer) for scope in ('main','cold_start') for stage in results.STAGES
        for method in panel['methods'] for layer in (layers if by_layer else ('all',))}
    for row in rows:
        layer=_number(row.get('layer'),'physical layer',integer=True) if by_layer else 'all'
        key=row.get('scope'),row.get('stage'),row.get('method'),layer
        if key not in expected or key in seen or row.get('dataset')!=panel['dataset']:
            raise ValueError('Derived accuracy table panel/coordinate differs: '+panel['name'])
        seen.add(key)
        steps,requests=_scope_counts(context,panel['ids'],key[0])
        expected_events=steps if by_layer else steps*len(layers)
        counts={k:_number(row.get(k),k,integer=True,lower=0) for k in
            ('n_events','n_requests_expected','n_requests_valid')}
        if (counts['n_events']!=expected_events or counts['n_requests_expected']!=len(panel['ids'])
                or counts['n_requests_valid']!=requests):
            raise ValueError('Derived accuracy count differs from independent source metadata')
        if not by_layer:
            for k,wanted in (('n_layers_expected',len(layers)),('n_layers_valid',len(layers) if steps else 0)):
                counts[k]=_number(row.get(k),k,integer=True,lower=0)
                if counts[k]!=wanted:raise ValueError('Derived target-layer coverage differs')
        metrics={k:_number(row.get(k),k,lower=0,upper=1) for k in (*METRICS,'fallback_rate')}
        if any((value is None)!=(expected_events==0) for value in metrics.values()):
            raise ValueError('Missing accuracy must remain missing, never zero-filled')
        out.append({'dataset':panel['dataset'],'panel':panel['name'],'data_role':panel['role'],
            'scope':key[0],'stage':key[1],'method':key[2],'layer':layer,**counts,**metrics})
    if seen!=expected:raise ValueError('Derived accuracy table is missing a frozen panel coordinate')
    return out


def _coverage(context,panel):
    rows=_csv(panel['folder']/(panel['prefix']+'coverage.csv'));seen=set()
    expected={(scope,stage,method) for scope in ('main','cold_start') for stage in results.STAGES for method in panel['methods']}
    for row in rows:
        key=row.get('scope'),row.get('stage'),row.get('method')
        if key not in expected or key in seen or row.get('dataset')!=panel['dataset']:
            raise ValueError('Derived coverage panel differs')
        seen.add(key);steps,_=_scope_counts(context,panel['ids'],key[0]);n=steps*len(context['protocol']['layers'])
        for field,wanted in (('n_observed_events',n),('n_expected_events',n),
            ('missing_expected_events',0),('unexpected_events',0)):
            if _number(row.get(field),field,integer=True,lower=0)!=wanted:
                raise ValueError('Derived coverage differs from independent manifest')
        if row.get('coverage_verified')!='True' or row.get('coverage_complete')!='True':
            raise ValueError('Derived coverage is not verified and complete')
    if seen!=expected:raise ValueError('Derived coverage is incomplete')


def _interval(row,events):
    values={k:_number(row.get(k),k,lower=-1,upper=1) for k in ('mean_delta','ci_low','ci_high')}
    if events:
        if any(x is None for x in values.values()) or values['ci_low']>values['ci_high']:
            raise ValueError('A complete paired panel is missing a valid interval')
        if row.get('bootstrap_repetitions')!=2000 or row.get('valid_bootstrap_draws')!=2000:
            raise ValueError('Paired bootstrap settings or draw count differs')
    elif any(x is not None for x in values.values()):
        raise ValueError('Zero-event paired panel must not invent an estimate')
    return values


def _pairs(context,panel,winner,*,by_layer=False):
    if panel['role'] not in ('reused_GSM_internal_conditional','locked_cross_domain_transductive'):
        return {}
    ids=panel['ids'];steps,_=_scope_counts(context,ids,'main');layers=context['protocol']['layers']
    events=steps*len(layers);data=read_json(panel['folder']/'comparisons.json')
    if data.get('dataset')!=panel['dataset'] or data.get('limitations')!=context['limitations']:
        raise ValueError('Paired comparison task or registered limitations differ')
    source=data.get('comparisons')
    if not isinstance(source,list) or len(source)!=4:raise ValueError('Paired comparison inventory differs')
    seen=set();out={}
    for comparison in source:
        key=comparison.get('stage'),comparison.get('right')
        if key not in {(s,m) for s in results.STAGES for m in ('A','zero')} or key in seen:
            raise ValueError('Paired comparison stage or baseline differs')
        seen.add(key)
        if (comparison.get('left')!=winner or comparison.get('comparison')!=winner+'_minus_'+key[1]
                or comparison.get('scope')!='main' or comparison.get('seed')!=17
                or comparison.get('coverage_complete') is not True or comparison.get('coverage_verified') is not True
                or comparison.get('relative_alignment_complete') is not True
                or comparison.get('n_requests_expected')!=len(ids)
                or comparison.get('n_expected_events')!=events or comparison.get('n_matched_events')!=events
                or any(comparison.get(k)!=0 for k in ('missing_expected_left','missing_expected_right',
                    'unexpected_left','unexpected_right','missing_left_events','missing_right_events'))):
            raise ValueError('Paired comparison differs from frozen complete event coverage')
        overall=comparison.get('overall',{})
        if set(overall)!=set(METRICS):raise ValueError('Paired comparison metrics differ')
        for metric,row in overall.items():
            if row.get('metric')!=metric or row.get('scope')!='main' or row.get('stage')!=key[0] or row.get('layer')!='all':
                raise ValueError('Paired overall coordinate differs')
            interval=_interval(row,events)
            if not by_layer:out[key[0],key[1],metric,'all']=interval
    if by_layer:
        seen=set()
        for row in _csv(panel['folder']/'paired_by_layer.csv'):
            stage,comparison,metric=row.get('stage'),row.get('comparison'),row.get('metric')
            right=next((m for m in ('A','zero') if comparison==winner+'_minus_'+m),None)
            layer=_number(row.get('layer'),'paired physical layer',integer=True)
            key=stage,right,metric,layer
            if (stage not in results.STAGES or right is None or metric not in METRICS or layer not in layers
                    or key in seen or row.get('scope')!='main' or row.get('dataset')!=panel['dataset']):
                raise ValueError('Paired layer table coordinate differs')
            seen.add(key)
            parsed={**row,'bootstrap_repetitions':_number(row.get('bootstrap_repetitions'),'bootstrap repetitions',integer=True),
                'valid_bootstrap_draws':_number(row.get('valid_bootstrap_draws'),'valid bootstrap draws',integer=True)}
            out[key]=_interval(parsed,steps)
        expected={(s,m,metric,l) for s in results.STAGES for m in ('A','zero') for metric in METRICS for l in layers}
        if seen!=expected:raise ValueError('Paired layer table is incomplete')
    return out


def _table(context,panels,winner,*,by_layer=False):
    table=[]
    for panel in panels:
        pairs=_pairs(context,panel,winner,by_layer=by_layer)
        for row in _accuracy_rows(context,panel,by_layer=by_layer):
            row['method_locked_on_GSM_exploration']=row['method']==winner
            row['paired_comparison_role']=('primary_conditional_cross_domain_first' if panel['dataset']=='c4'
                else 'supplementary_internal_first') if row['stage']=='first' else 'supplementary_corrected'
            if not pairs or row['scope']!='main' or row['method']!=winner:row['paired_comparison_role']=None
            for baseline in ('A','zero'):
                for metric in METRICS:
                    interval=pairs.get((row['stage'],baseline,metric,row['layer']),{}) \
                        if row['method']==winner and row['scope']=='main' else {}
                    for item in ('mean_delta','ci_low','ci_high'):
                        row[metric+'_minus_'+baseline+'_'+item]=interval.get(item)
            table.append(row)
    return table


def _csv_bytes(rows):
    if not rows:raise ValueError('Report table is empty')
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows);return stream.getvalue().encode()


def _percent(value):
    return '未测／无事件' if value is None else f'{100*value:.3f}%'


def _delta(row,baseline='A'):
    prefix='recall_at_6_minus_'+baseline+'_'
    value,lo,hi=(row.get(prefix+x) for x in ('mean_delta','ci_low','ci_high'))
    if value is None:return '—'
    return f'{100*value:+.3f} pp [{100*lo:+.3f}, {100*hi:+.3f}]'


def _markdown(context,selected,panels,rows):
    main=[r for r in rows if r['scope']=='main' and r['stage']=='first']
    corrected=[r for r in rows if r['scope']=='main' and r['stage']=='corrected']
    text=['# Source-router NN：准确率阶段报告（v1）','',
        f"锁定方法：`{selected['winner']}`。仅由 GSM8K 探索组首次预测的 Recall@6、完整命中率和预注册简优先规则选定。",
        '', '查询使用当前已知残差 z 的上一物理层原生 Gate 全64维 logits，中心化、单位化后匹配历史同类表示。'
        'NN1取一行，NN3对至多三行的历史 m 与 a 分别均权平均；不使用当前未知的两个分支。',
        '', '本报告仅汇总已提交的真实轨迹回放统计，不重新计算预测或选择方法。真实模型耗时、建库代价和内存尚未纳入本版本；不能据此判断是否更快。', '',
        '## 首次预测（主 Token，不含 decode 第0步）','',
        '| 面板 | 方法 | 请求数／有效数 | Recall@6 | 完整集合命中率 | 回退率 | Recall 相对 A：差值及95%区间 | 相对 zero（次要） |',
        '|---|---|---:|---:|---:|---:|---|---|']
    for row in main:
        text.append(f"| {row['panel']} | {row['method']} | {row['n_requests_expected']}／{row['n_requests_valid']} | "
            f"{_percent(row['recall_at_6'])} | {_percent(row['exact_match'])} | {_percent(row['fallback_rate'])} | {_delta(row)} | {_delta(row,'zero')} |")
    text.extend(['','C4 的“锁定赢家减 A、首次／main”是本轮预注册主终点；GSM8K 内部确认属于重复开发数据上的条件评价。'
        '探索组排名和 GSM8K 全50条合并结果均只作描述，不算新的独立确认。','',
        '## 真实 MoE 到达后的修正预测（附表）','',
        '| 面板 | 方法 | Recall@6 | 完整集合命中率 | Recall 相对 A：差值及95%区间 |',
        '|---|---|---:|---:|---|'])
    for row in corrected:
        text.append(f"| {row['panel']} | {row['method']} | {_percent(row['recall_at_6'])} | "
            f"{_percent(row['exact_match'])} | {_delta(row)} |")
    text.extend(['','修正阶段已使用真实上一层 MoE，不能替代首次仍有两个未知分支时的成绩。'
        '第0步冷启动和全部物理目标层2–26保留在CSV中；缺失／零事件值留空，不填0。','',
        '## 样本、历史库与解释边界','',
        '| 面板 | 查询文档数 | 实际 decode 前向数 | 同任务完整历史库 | 角色 |',
        '|---|---:|---:|---:|---|'])
    for panel in panels:
        dataset=panel['dataset'];bank=context['protocol']['datasets'][dataset]['history_request_ids']
        text.append(f"| {panel['name']} | {len(panel['ids'])} | "
            f"{sum(context['registered'][rid]['n_decode'] for rid in panel['ids'])} | {len(bank)} | {panel['role']} |")
    gsm_size=len(context['protocol']['datasets']['gsm8k']['history_request_ids'])
    c4_size=len(context['protocol']['datasets']['c4']['history_request_ids'])
    text.extend(['',f'GSM8K 历史库为{gsm_size}文档，C4历史库为{c4_size}文档；跨任务差异不能只归因题材。'
        '每个查询仍排除自身／同源组，并且只允许当前请求已完成的在线 Token。',''])
    text.extend(['GSM8K 已在前几轮开发中使用，内部确认不是全新独立数据。两任务的原历史库均包含其他确认文档输出；'
        'C4 只是在方法锁定后的条件传导跨域复核，不是新总体 IID 确认。',
        '旧原文全文未全部保留，跨轮次全文近重复不能完整复核。留一库互相重叠，区间仅描述当前历史库条件；'
        '不支持因果、跨模型、任务质量或吞吐收益结论。',''])
    for item in context['limitations']:text.append('- '+item)
    text.extend(['','## 耗时与内存','',
        '真实请求时延、预测器首次／修正时延、每Token成本、构造开销、CPU RAM、GPU稳态／峰值：均为未测。'
        '不引用上一轮耗时充当本轮实测。后续计时必须通过独立 evidence manifest 绑定，并发布新报告版本。','',
        '此完成标记只覆盖准确率报告；`global_goal_complete=false`。',''])
    return '\n'.join(text).encode()


def accuracy_report(root=results.ROOT,*,lease_path=None):
    root=Path(root).resolve();check_lease(lease_path)
    with (root/'report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        context=results._context(root);selected,exploration,panels=_bound_summaries(context)
        evidence={}
        for relative in ('protocol.json','run_config.json','selection.json'):
            evidence[relative]=sha_file(root/relative)
        for phase in (exploration,*(p['phase'] for p in panels if p['prefix']=='' and p['role']!='exploratory_selection')):
            relative=str(phase['path'].relative_to(root));evidence[relative]=phase['sha256']
            evidence[str((phase['folder']/'manifest.json').relative_to(root))]=phase['manifest_sha256']
        for panel in panels:
            marker=panel['marker'];folder=panel['folder']
            evidence[str((folder/'complete.json').relative_to(root))]=sha_file(folder/'complete.json')
            for name,wanted in marker['outputs'].items():evidence[str((folder/name).relative_to(root))]=wanted
        identity={'schema':SCHEMA,'accuracy_report_only':True,'accuracy_only':True,
            'winner':selected['winner'],'protocol_sha256':context['protocol_sha256'],
            'run_config_sha256':context['run_config_sha256'],'selection_sha256':evidence['selection.json'],
            'inputs':evidence,'source_sha256':context['sources'],
            'statistics_source_sha256':context['statistics_source_sha256'],
            'results_source_sha256':context['results_source_sha256'],
            'report_source_sha256':sha_file(Path(__file__)),
            'coverage_verified':True,'coverage_complete':True,
            'timing_evidence_manifest':None,'timing':TIMING,'real_model_timing_measured':False,
            'global_goal_complete':False}
        folder=root/REPORT_REL;marker=folder/'complete.json'
        if marker.exists():
            done=read_json(results._safe(folder,'complete.json'))
            if done.get('passed') is not True or any(done.get(k)!=v for k,v in identity.items()):
                raise ValueError('Existing accuracy report has a different evidence identity; use a new version')
            results._outputs(folder,OUTPUTS,done.get('outputs'));return done
        for panel in panels:_coverage(context,panel)
        rows=_table(context,panels,selected['winner']);layer_rows=_table(context,panels,selected['winner'],by_layer=True)
        manifest={**identity,'panels':[{'panel':p['name'],'dataset':p['dataset'],'data_role':p['role'],
            'query_request_ids':p['ids'],'query_documents':len(p['ids']),
            'decode_steps':sum(context['registered'][rid]['n_decode'] for rid in p['ids']),
            'history_request_count':len(context['protocol']['datasets'][p['dataset']]['history_request_ids']),
            'history_group_count':len({context['groups'][rid] for rid in
                context['protocol']['datasets'][p['dataset']]['history_request_ids']}),
            'zero_decode_request_ids':[rid for rid in p['ids'] if context['registered'][rid]['n_decode']==0]}
            for p in panels],'limitations':context['limitations'],
            'no_metric_reestimation':True,'activation_files_read':False,
            'future_timing_policy':'Do not retrofit this immutable accuracy-v1 report. A later report version '
                'must bind a separate actual timing evidence manifest and real-model completion marker.'}
        payloads={'comparison.csv':_csv_bytes(rows),'layer_comparison.csv':_csv_bytes(layer_rows),
            'evidence_manifest.json':results._json_bytes(manifest),
            'summary.md':_markdown(context,selected,panels,rows)}
        check_lease(lease_path);v2_budget(sum(len(x) for x in payloads.values())+(1<<20),limit_bytes=results.LIMIT)
        for relative,wanted in evidence.items():results._safe(root,relative,wanted)
        if sha_file(Path(__file__))!=identity['report_source_sha256']:
            raise ValueError('Report implementation changed during publication')
        for name,data in payloads.items():check_lease(lease_path);results._install(folder/name,data)
        done={'passed':True,**identity,'outputs':{n:sha_file(folder/n) for n in payloads},'completed_at':now()}
        check_lease(lease_path);results._install(marker,results._json_bytes(done));return done


def plot_accuracy_report(root=results.ROOT,*,lease_path=None):
    """Plot only a sealed accuracy-v1 table; never evaluate or infer new values."""
    root=Path(root).resolve();check_lease(lease_path)
    with (root/'report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        report_folder=root/REPORT_REL
        marker=results._safe(report_folder,'complete.json');done=read_json(marker)
        if (done.get('passed') is not True or done.get('schema')!=SCHEMA
                or done.get('accuracy_report_only') is not True or done.get('global_goal_complete') is not False
                or done.get('real_model_timing_measured') is not False or done.get('timing_evidence_manifest') is not None
                or done.get('report_source_sha256')!=sha_file(Path(__file__))):
            raise ValueError('A complete, identity-matching accuracy-only report is required before plotting')
        results._outputs(report_folder,OUTPUTS,done.get('outputs'))
        if not isinstance(done.get('inputs'),dict):raise ValueError('Accuracy report input manifest is missing')
        for name,wanted in done['inputs'].items():results._safe(root,name,wanted)
        identity={'schema':'source-router-accuracy-plots-v1','accuracy_report_complete_sha256':sha_file(marker),
            'source_table_sha256':done['outputs']['layer_comparison.csv'],
            'report_source_sha256':sha_file(Path(__file__)),'accuracy_only':True,
            'global_goal_complete':False,'real_model_timing_measured':False,'timing_evidence_manifest':None}
        names=tuple(name+suffix for name in ('first_recall_by_layer','corrected_recall_by_layer',
            'locked_winner_minus_A_by_layer') for suffix in ('.png','.pdf'))
        folder=root/PLOTS_REL;existing=folder/'complete.json'
        if existing.exists():
            previous=read_json(results._safe(folder,'complete.json'))
            if previous.get('passed') is not True or any(previous.get(k)!=v for k,v in identity.items()):
                raise ValueError('Existing plots have a different accuracy report identity')
            results._outputs(folder,names,previous.get('outputs'));return previous
        check_lease(lease_path);v2_budget(32<<20,limit_bytes=results.LIMIT)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        rows=_csv(report_folder/'layer_comparison.csv')
        manifest=read_json(report_folder/'evidence_manifest.json');panels=manifest['panels'];winner=done['winner']
        colors={'zero':'#777777','A':'#202020','source_router_nn1':'#087e8b','source_router_nn3':'#8c4c9f'}
        titles={'gsm8k_exploration':'GSM exploration (selection)',
            'gsm8k_internal_confirmation':'GSM reused internal evaluation',
            'gsm8k_full50_descriptive':'GSM full panel (descriptive)',
            'c4_locked_confirmation':'C4 conditional cross-domain check'}
        payloads={}
        def save(fig,name):
            try:
                for suffix in ('.png','.pdf'):
                    metadata=({'Creator':'source-router-accuracy-plots-v1','CreationDate':None,'ModDate':None}
                              if suffix=='.pdf' else {'Software':'source-router-accuracy-plots-v1'})
                    buffer=io.BytesIO();fig.savefig(buffer,format=suffix[1:],dpi=160,bbox_inches='tight',metadata=metadata)
                    payloads[name+suffix]=buffer.getvalue()
            finally:plt.close(fig)
        for stage in results.STAGES:
            fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True,sharey=True)
            for ax,panel in zip(axes.flat,panels):
                selected=[r for r in rows if r['panel']==panel['panel'] and r['scope']=='main' and r['stage']==stage]
                methods=sorted({r['method'] for r in selected},key=lambda m:(('zero','A',*results.METHODS).index(m)))
                for method in methods:
                    points=sorted((r for r in selected if r['method']==method),key=lambda r:int(r['layer']))
                    x=[int(r['layer']) for r in points]
                    y=[100*float(r['recall_at_6']) if r['recall_at_6'] else float('nan') for r in points]
                    ax.plot(x,y,label=method,color=colors[method],linewidth=1.7 if method==winner else 1.2)
                ax.set_title(titles.get(panel['panel'],panel['panel']),fontsize=10)
                ax.set_ylim(0,100);ax.set_ylabel('Recall@6 (%)');ax.set_xlabel('Physical target layer')
                ax.grid(alpha=.2);ax.legend(fontsize=8)
            fig.suptitle(('First prediction: two unknown branches' if stage=='first' else
                'Corrected prediction: true previous MoE revealed')+'; accuracy only',fontsize=12)
            fig.tight_layout();save(fig,stage+'_recall_by_layer')
        fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
        confirmation=[p for p in panels if p['data_role'] in
            ('reused_GSM_internal_conditional','locked_cross_domain_transductive')]
        for i,panel in enumerate(confirmation):
            for j,stage in enumerate(results.STAGES):
                ax=axes[i,j];points=sorted((r for r in rows if r['panel']==panel['panel']
                    and r['method']==winner and r['scope']=='main' and r['stage']==stage),key=lambda r:int(r['layer']))
                x=[int(r['layer']) for r in points];prefix='recall_at_6_minus_A_'
                def values(suffix):return [100*float(r[prefix+suffix]) if r[prefix+suffix] else float('nan') for r in points]
                ax.plot(x,values('mean_delta'),color=colors[winner],label='Locked winner minus A')
                ax.fill_between(x,values('ci_low'),values('ci_high'),color=colors[winner],alpha=.18,
                    label='Recorded request bootstrap 95% interval')
                ax.axhline(0,color='#555555',linewidth=.8,linestyle='--')
                ax.set_title(titles.get(panel['panel'],panel['panel'])+' / '+stage,fontsize=10)
                ax.set_ylabel('Recall@6 difference (percentage points)');ax.set_xlabel('Physical target layer')
                ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle('Conditional/transductive comparisons; no runtime measurement',fontsize=12)
        fig.tight_layout();save(fig,'locked_winner_minus_A_by_layer')
        check_lease(lease_path);v2_budget(sum(len(x) for x in payloads.values())+(1<<20),limit_bytes=results.LIMIT)
        results._safe(report_folder,'complete.json',identity['accuracy_report_complete_sha256'])
        for name,data in payloads.items():check_lease(lease_path);results._install(folder/name,data)
        result={'passed':True,**identity,'matplotlib_version':matplotlib.__version__,
            'outputs':{name:sha_file(folder/name) for name in payloads},'completed_at':now()}
        check_lease(lease_path);results._install(existing,results._json_bytes(result));return result


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('command',choices=('accuracy','plots'))
    parser.add_argument('--root',default=str(results.ROOT));parser.add_argument('--lease-path')
    args=parser.parse_args()
    function=accuracy_report if args.command=='accuracy' else plot_accuracy_report
    print(json.dumps(function(args.root,lease_path=args.lease_path),ensure_ascii=False,allow_nan=False))


if __name__=='__main__':main()
