"""Audited quality and CPU replay report for the Qwen3.6 fixed 8/32 predictor."""
from pathlib import Path
import gzip
import json
import random
import statistics

from .common import atomic_json,now,read_json,sha_file
from .qwen36_evaluate import LAYERS,METRICS,csv_rows,manifest_items,metrics,native_summary


def present_mean(values):
    values=[x for x in values if x is not None]
    return statistics.mean(values) if values else None


def bootstrap(values,seed=17):
    values=[float(x) for x in values if x is not None]
    if not values:return {'requests':0,'mean':None,'ci_low':None,'ci_high':None}
    rng=random.Random(seed)
    means=sorted(statistics.mean(values[rng.randrange(len(values))] for _ in values) for _ in range(2000))
    return {'requests':len(values),'mean':statistics.mean(values),'ci_low':means[49],'ci_high':means[1949]}


def checked(path,expected):
    if sha_file(path)!=expected:raise ValueError('Sealed report input changed: '+str(path))
    return read_json(path)


def _jsonl(path):
    with gzip.open(path,'rt') as stream:return [json.loads(line) for line in stream]


def _q(value,percent=False):
    if value is None:return '未测／无事件'
    return f'{value*100:.5f}%' if percent else f'{value:.4f}'


def report(root):
    import numpy as np
    root=Path(root);cfg=read_json(root/'run_config.json');identity=cfg['identity']
    accuracy=read_json(root/'accuracy/complete.json');benchmark=read_json(root/'benchmark/complete.json')
    if (not accuracy.get('passed') or not benchmark.get('passed') or accuracy.get('identity')!=identity
            or benchmark.get('identity')!=identity or accuracy.get('requests')!=50
            or benchmark.get('groups')!=3 or benchmark.get('requests')!=15):
        raise ValueError('Complete50-request quality and5x3 CPU replay are required')
    manifest,items=manifest_items(root/'trace_manifest.json')
    if sha_file(root/'trace_manifest.json')!=accuracy['trace_manifest_sha256']:
        raise ValueError('Original trace manifest changed')
    if not accuracy.get('reference_equal'):raise ValueError('CPU/reference equivalence was not accepted')
    by_id={str(x['id']):x for x in items};quality_requests=[];quality_layers=[];cpu_native=[]
    request_stats={};event_count=0;cpu_layer={l:[] for l in LAYERS}
    for rid,expected in sorted(accuracy['request_receipts'].items()):
        if rid not in by_id:raise ValueError('Unknown quality request')
        folder=root/'accuracy/requests'/rid.replace(':','_');proof=checked(folder/'complete.json',expected)
        if (not proof.get('passed') or proof.get('identity')!=identity or not proof.get('reference_equal')
                or proof.get('n_decode')!=by_id[rid]['n_decode']):raise ValueError('Invalid quality receipt')
        for name,key in (('events.jsonl.gz','events_sha256'),('metrics.json','metrics_sha256'),
                         ('cpu_native_audit.jsonl.gz','cpu_native_audit_sha256'),('cpu_native_summary.json','cpu_native_summary_sha256')):
            if sha_file(folder/name)!=proof[key]:raise ValueError('Quality file changed')
        rows=_jsonl(folder/'events.jsonl.gz');d=proof['n_decode']
        if len(rows)!=d*len(LAYERS) or proof['events']!=len(rows):raise ValueError('Wrong quality grid')
        for i,row in enumerate(rows):
            if (row['request_id']!=rid or row['decode_step']!=i//len(LAYERS)
                    or row['target_layer']!=LAYERS[i%len(LAYERS)] or row.get('reference_equal') is not True
                    or len(row['ids'])!=8 or len(set(row['ids']))!=8
                    or len(row['truth_ids'])!=8 or len(set(row['truth_ids']))!=8):
                raise ValueError('Invalid quality event or numerical equivalence')
        expected_metric,expected_layers=metrics(rows,rid,d);saved=read_json(folder/'metrics.json')
        if saved!={'results':expected_metric,'layers':expected_layers}:raise ValueError('Quality summary disagrees with events')
        request_stats[rid]=expected_metric;quality_layers.extend(expected_layers);event_count+=len(rows)
        for scope in ('main','cold'):
            quality_requests.append({'request_id':rid,'scope':scope,**expected_metric[scope]})
        audit=_jsonl(folder/'cpu_native_audit.jsonl.gz')
        if len(audit)!=len(rows) or native_summary(audit)!=read_json(folder/'cpu_native_summary.json'):
            raise ValueError('CPU/native numerical audit coverage differs')
        cpu_native.append({'request_id':rid,**native_summary(audit)})
        for i,row in enumerate(audit):
            if (row['request_id']!=rid or row['decode_step']!=i//len(LAYERS)
                    or row['target_layer']!=LAYERS[i%len(LAYERS)]):raise ValueError('Numerical audit identity differs')
            cpu_layer[row['target_layer']].append(row)
    if len(request_stats)!=50 or event_count!=accuracy['events']:raise ValueError('Quality population incomplete')
    quality={};quality_intervals=[];layer_summary=[]
    for scope in ('main','cold'):
        eligible=[m[scope] for m in request_stats.values() if m[scope]['events']]
        result={'valid_requests':len(eligible),'missing_requests':50-len(eligible),
                'events':sum(m[scope]['events'] for m in request_stats.values())}
        for metric in METRICS:
            interval=bootstrap([v[metric] for v in eligible]);result[metric]=interval['mean']
            quality_intervals.append({'scope':scope,'metric':metric,**interval})
        if result!=accuracy['results'][scope]:raise ValueError('Global quality differs from request-equal summaries')
        quality[scope]=result
        for layer in LAYERS:
            rows=[r for r in quality_layers if r['scope']==scope and r['target_layer']==layer]
            if len(rows)!=50:raise ValueError('Each physical layer needs all50 request records')
            selected=[r for r in rows if r['events']]
            row={'scope':scope,'target_layer':layer,'valid_requests':len(selected),
                'missing_requests':50-len(selected),'events':sum(r['events'] for r in rows),
                **{m:present_mean(r[m] for r in selected) for m in METRICS}}
            for metric in ('recall_at8','exact_set_rate'):
                interval=bootstrap(r[metric] for r in selected)
                row[metric+'_ci_low'],row[metric+'_ci_high']=interval['ci_low'],interval['ci_high']
            layer_summary.append(row)
    timing_rows=[];timing_events=[];timing_layers={l:{} for l in LAYERS};setup=[];timing_by_request={}
    for rnd in range(3):
        folder=root/'benchmark'/str(rnd);proof=checked(folder/'complete.json',benchmark['receipts'][str(rnd)])
        if (not proof.get('passed') or proof.get('identity')!=identity or proof.get('requests')!=5
                or set(proof['request_receipts'])!=set(benchmark['request_ids'])):
            raise ValueError('Incomplete fixed-five timing group')
        setup.append({'round':rnd,'history_build_ms':proof['history_build_ms'],'warmup_ms':proof['warmup_ms'],
            'warmup_decode_steps':proof['warmup_decode_steps'],'warmup_insufficient':proof['warmup_insufficient']})
        for rid,h in sorted(proof['request_receipts'].items()):
            sub=folder/rid.replace(':','_');p=checked(sub/'complete.json',h);d=by_id[rid]['n_decode']
            if (not p.get('passed') or p.get('identity')!=identity or p.get('n_decode')!=d
                    or not p.get('equivalent_to_accuracy') or sha_file(sub/'timing.npz')!=p['timing_sha256']):
                raise ValueError('Timing receipt changed')
            with np.load(sub/'timing.npz') as z:e,t=z['events'],z['tokens']
            if (e.shape!=(d*len(LAYERS),3) or t.shape!=(d,3) or not np.isfinite(e).all()
                    or not np.isfinite(t).all() or (e<0).any() or (t<0).any()
                    or not np.equal(t[:,2],len(LAYERS)).all()):raise ValueError('Timing event grid or values differ')
            if not isinstance(p.get('predictor_replay_wall_ms'),(float,int)) or p['predictor_replay_wall_ms']<0:
                raise ValueError('Missing measured request CPU replay wall')
            row={'request_id':rid,'round':rnd,'n_decode':d,'events':len(e),
                'prediction_mean_us':float(e[:,0].mean()) if d else None,
                'prediction_p50_us':float(np.quantile(e[:,0],.5)) if d else None,
                'prediction_p95_us':float(np.quantile(e[:,0],.95)) if d else None,
                'token_mean_ms':float(t[:,0].mean()/1000) if d else None,
                'commit_mean_ms':float(t[:,1].mean()/1000) if d else None,
                'predictor_replay_wall_ms':p['predictor_replay_wall_ms'],
                'valid_for_predictor_timing':bool(d),'workspace_bytes':p['workspace_bytes'],
                'CPU_RSS_bytes':p['CPU_after'].get('VmRSS_bytes'),'CPU_PSS_bytes':p['CPU_after'].get('Pss_bytes'),
                'CPU_high_water_RSS_bytes':p['CPU_after'].get('VmHWM_bytes'),
                'missing_reason':None if d else 'no_decode_events'}
            timing_rows.append(row);timing_by_request.setdefault(rid,[]).append(row)
            for i,event in enumerate(e):
                layer=LAYERS[i%len(LAYERS)];timing_layers[layer].setdefault(rid,[]).append(float(event[0]))
                timing_events.append({'request_id':rid,'round':rnd,'decode_step':i//len(LAYERS),'target_layer':layer,
                    'CPU_ready_us':float(event[0]),'raw_candidates':int(event[1]),'valid_candidates':int(event[2])})
    if len(timing_rows)!=15:raise ValueError('All15 timing receipts required')
    timing_intervals=[];timing={};timing_request_means=[]
    for metric in ('prediction_mean_us','token_mean_ms','commit_mean_ms','predictor_replay_wall_ms'):
        per=[]
        for rid,rows in timing_by_request.items():
            if len(rows)!=3:raise ValueError('Each fixed request requires3 rounds')
            values=[r[metric] for r in rows if r['valid_for_predictor_timing']]
            if values:per.append(statistics.mean(values))
        interval=bootstrap(per);timing[metric]=interval['mean'];timing_intervals.append({'metric':metric,**interval})
    # Quantiles describe the measured event distribution; means and intervals
    # above retain equal request weight despite variable native EOS lengths.
    samples=[r['CPU_ready_us'] for r in timing_events]
    timing.update(prediction_p50_us=float(np.quantile(samples,.5)) if samples else None,
        prediction_p95_us=float(np.quantile(samples,.95)) if samples else None,
        valid_requests=sum(any(r['valid_for_predictor_timing'] for r in rows) for rows in timing_by_request.values()),
        measured_requests=5,formal_runs=15,events=len(samples),
        warmup_complete=all(not r['warmup_insufficient'] for r in setup),
        CPU_RSS_mean_bytes=present_mean(r['CPU_RSS_bytes'] for r in timing_rows),
        CPU_PSS_mean_bytes=present_mean(r['CPU_PSS_bytes'] for r in timing_rows),
        CPU_high_water_RSS_peak_bytes=max((r['CPU_high_water_RSS_bytes'] for r in timing_rows if r['CPU_high_water_RSS_bytes'] is not None),default=None),
        native_workspace_peak_bytes=max((r['workspace_bytes'] for r in timing_rows if r['workspace_bytes'] is not None),default=None))
    per_layer_timing=[]
    for layer,requests in timing_layers.items():
        values=[x for v in requests.values() for x in v]
        per_layer_timing.append({'target_layer':layer,'events':len(values),'valid_requests':len(requests),
            'prediction_mean_us':statistics.mean(statistics.mean(v) for v in requests.values()) if values else None,
            'prediction_p50_us':float(np.quantile(values,.5)) if values else None,
            'prediction_p95_us':float(np.quantile(values,.95)) if values else None})
    numeric_layers=[{'target_layer':l,**native_summary(rows)} for l,rows in cpu_layer.items()]
    native_path=root/'native_calibration.json'
    native={'path':str(native_path),'sha256':sha_file(native_path),'receipt':read_json(native_path)} if native_path.exists() else None
    if native and native['receipt'].get('passed') is not True:raise ValueError('Native BF16 replay was not accepted')
    cpu_path=root/'cpu_gate_calibration.json';cpu=checked(cpu_path,accuracy['cpu_gate_calibration_sha256'])
    if cpu.get('by_request')!=cpu_native:raise ValueError('CPU gate calibration summary changed')
    numeric={'native_replay':native,'cpu_fp32_full_rms_on_true_states':cpu,
        'request_equal_set_mismatch_rate':present_mean(v['set_mismatch_rate'] for v in cpu_native),
        'pooled_valid_events':sum(v['valid_events'] for v in cpu_native),
        'pooled_set_mismatches':sum(v['set_mismatches'] for v in cpu_native),
        'description':'CPU FP32 Gate on complete native target states; differences include device/reduction/Gate precision and are not retrieval errors.'}
    out=root/'report';out.mkdir(parents=True,exist_ok=True);outputs=[]
    for name,rows in (('accuracy_by_request.csv',quality_requests),('accuracy_by_layer_request.csv',quality_layers),
        ('accuracy_by_layer.csv',layer_summary),('accuracy_intervals.csv',quality_intervals),
        ('timing_by_request.csv',timing_rows),('timing_events.csv',timing_events),
        ('timing_by_layer.csv',per_layer_timing),('timing_intervals.csv',timing_intervals),
        ('numeric_calibration_by_request.csv',cpu_native),('numeric_calibration_by_layer.csv',numeric_layers),('setup.csv',setup)):
        csv_rows(out/name,rows);outputs.append(name)
    summary={'passed':True,'complete':True,'identity':identity,'model_key':'qwen36',
        'model_revision':manifest['model_revision'],'precision':{'history_values':'INT8','keys':'FP32',
            'gamma':'1 + native weight.float(), FP32 multiplication then BF16 cast','prediction_gate':'CPU FP32',
            'truth_gate':'Native BF16 GPU'},
        'source_manifest_sha256':sha_file(root/'trace_manifest.json'),'config_sha256':sha_file(root/'run_config.json'),
        'accuracy_sha256':sha_file(root/'accuracy/complete.json'),'benchmark_sha256':sha_file(root/'benchmark/complete.json'),
        'quality':quality,'quality_intervals':quality_intervals,'timing':timing,'timing_intervals':timing_intervals,
        'storage':benchmark['storage'],'numerical_calibration':numeric,'requests':50,'decode_steps':sum(v['n_decode'] for v in items),
        'per_request_decode_steps':{str(v['id']):v['n_decode'] for v in items},'target_layers':list(LAYERS),
        'scope':'CPU predictor replay only; no new GPU throughput, expert cache, prefetch or end-to-end model latency measurement.',
        'statistical_scope':'Request-equal metrics and2000 request bootstrap; overlapping leave-one histories, conditional evidence on this fixed dataset.',
        'timing_boundary':'Legal real inputs to CPU Top8 IDs, including real residual rebuild and online query-key staging; token wall additionally includes value compression/commit/maintenance.',
        'memory_scope':'Packed historical numerical payload excludes evaluator truth, process libraries/allocator, CPU Gate and temporary workspace; RSS/PSS reported separately.',
        'at':now()}
    atomic_json(out/'summary.json',summary);outputs.append('summary.json')
    csv_rows(out/'summary.csv',[{'model':'qwen36','scope':scope,
        **{'quality_'+k:v for k,v in quality[scope].items()},
        **{'timing_'+k:v for k,v in timing.items()},**benchmark['storage']} for scope in ('main','cold')]);outputs.append('summary.csv')
    lines=['# Qwen3.6固定INT8 a/m＋FP32键：局部跨层单次预测','',
        f"模型revision `{manifest['model_revision']}`；50条GSM8K完整题面、纯文本greedy，实际记录{summary['decode_steps']}次decode。目标物理层2–39，原生Top-8。",'',
        '## 质量','', '| 数据范围 | 有效／缺失请求 | 事件 | Recall@8 | 完整集合命中率 | 回退率 |','|---|---:|---:|---:|---:|---:|']
    for scope in ('main','cold'):
        q=quality[scope];lines.append(f"| {scope} | {q['valid_requests']}/{q['missing_requests']} | {q['events']} | {_q(q['recall_at8'],True)} | {_q(q['exact_set_rate'],True)} | {_q(q['fallback_rate'],True)} |")
    lines+=['','主集排除首decode；短轨迹和零decode请求保留为缺失记录，不补零。先请求内按层平均，再请求等权；区间基于2,000次请求bootstrap，仅描述当前重叠历史库条件。','',
        '## CPU回放','', '| 单次均值/P50/P95 μs | Token总/commit ms | 完整预测器回放 ms | 有效计时请求 |', '|---:|---:|---:|---:|',
        f"| {_q(timing['prediction_mean_us'])}/{_q(timing['prediction_p50_us'])}/{_q(timing['prediction_p95_us'])} | {_q(timing['token_mean_ms'])}/{_q(timing['commit_mean_ms'])} | {_q(timing['predictor_replay_wall_ms'])} | {timing['valid_requests']}/5 |",'',
        '固定5题各3轮，8个真实decode预热后重置在线状态，计时预测与准确率事件一致。单次终点为CPU可读Top-8；Token墙钟含在线历史压缩、维护和提交。上述时间不含GPU模型推进、D2H、专家H2D或预取调度，不能称为模型端到端加速。',
        '' if timing['warmup_complete'] else '警告：存在不足8decode的预热轮，详见setup.csv；不可视为完成标准预热的正式性能结论。','',
        '## 存储与数值校准','',
        '数值库容量包含实际INT8输出、FP32尺度、两路FP32键和packed2bit状态；CPU Gate、请求缓冲和工作区另计。RSS/PSS包括其他进程驻留，不能用数组压缩率代替整进程节省。',
        f"CPU完整RMS＋FP32 Gate在真实目标状态上的请求等权集合不一致率：{_q(numeric['request_equal_set_mismatch_rate'],True)}。这项校准不计入检索错误，差异同时包含设备、归约及Gate精度，不能单独归因为BF16舍入。",
        '原生BF16独立回放：'+('已收录native_calibration.json及SHA。' if native else '未找到收据，明确标为未提供。'),'',
        '主观测面板为第2、12、25、39层；全部层见accuracy_by_layer.csv。CPU/reference候选、回退、BF16预测状态及Top-8逐事件一致。DeepSeek旧Top-6准确率或旧耗时仅可作历史参考，本报告不计算跨模型加速率。','',
        '## 复现','', '`python3 -m moe_am.qwen36_local_prediction status`；运行与恢复使用同入口的`run`，完整命令和模型放置以run_config.json及采集收据为准。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n');outputs.append('summary.md')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for ax,metric,title in zip(axes,('recall_at8','exact_set_rate'),('Recall@8 (%)','Exact Top-8 hit (%)')):
        for scope in ('main','cold'):
            rows=[r for r in layer_summary if r['scope']==scope]
            ax.plot([r['target_layer'] for r in rows],[np.nan if r[metric] is None else 100*r[metric] for r in rows],label=scope,marker='.',linewidth=1)
        for layer in (2,12,25,39):ax.axvline(layer,color='gray',alpha=.2,linewidth=.8)
        ax.set_xlabel('Physical target layer');ax.set_ylabel(title);ax.set_title(title);ax.legend()
    fig.savefig(out/'accuracy_by_layer.png',dpi=160);plt.close(fig);outputs.append('accuracy_by_layer.png')
    atomic_json(out/'publication.json',{'passed':True,'identity':identity,'outputs':{name:sha_file(out/name) for name in outputs},'at':now()})
    return summary
