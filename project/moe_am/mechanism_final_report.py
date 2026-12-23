"""Report audited replay quality, CPU-ready time and actual shared memory."""
import csv
import json
from collections import defaultdict
from pathlib import Path

from .common import atomic_json,now,read_json,sha_file
from .mechanism_report_parquet import generate,write_csv
from .mechanism_statistics import _quantile,nondominated,paired

ROOT=Path('/opt/moe/data/results/deepseek_mechanism_comparison_v1')
METHODS=('B0','B1','M1','M2H2','M2H4','M3','M4')


def mean(values):
    values=[x for x in values if x is not None]
    return sum(values)/len(values) if values else None


def delta(after,before):return None if after is None or before is None else after-before


def summarize_timing():
    done=read_json(ROOT/'benchmark/complete.json')
    if not done.get('passed') or done.get('events')!=168000 or done.get('tokens')!=6720:
        raise ValueError('Benchmark coverage incomplete')
    for name,wanted in done['outputs'].items():
        if sha_file(ROOT/'benchmark'/name)!=wanted:raise ValueError('Benchmark source changed: '+name)
    samples=defaultdict(list);layers=defaultdict(list);tokens=defaultdict(list);byrequest=defaultdict(list)
    with (ROOT/'benchmark/timing_events.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            method=row['method'];rid=row['request_id'];layer=int(row['target_layer']);value=float(row['cpu_ready_ms'])
            samples[method].append(value);layers[method,layer].append(value);byrequest[method,rid].append(value)
    with (ROOT/'benchmark/timing_tokens.csv').open(newline='') as f:
        for row in csv.DictReader(f):tokens[row['method'],row['request_id']].append(float(row['token_wall_ms']))
    setup=read_json(ROOT/'benchmark/setup_and_memory.json');runs=defaultdict(list)
    for row in setup['runs']:runs[row['method']].append(row)
    rows=[]
    memory_by_request=defaultdict(list)
    for method in METHODS:
        request_means=[mean(v) for (m,_),v in byrequest.items() if m==method]
        token_means=[mean(v) for (m,_),v in tokens.items() if m==method]
        memory=runs[method]
        totals=[]
        for run in memory:
            inventories=[run.get('unique_storage'),run.get('unique_storage_at_end')]
            sizes=[sum(item['totals'].values()) for item in inventories if item]
            amount=max(sizes) if sizes else None;totals.append(amount)
            if amount is not None:memory_by_request[method,run['request_id']].append(amount)
        rows.append({'method':method,'event_count':len(samples[method]),'request_equal_event_mean_ms':mean(request_means),
            'event_p50_ms':_quantile(samples[method],.5),'event_p95_ms':_quantile(samples[method],.95),
            'request_equal_token_wall_ms':mean(token_means),
            'rss_bytes_mean':mean([x['after_setup']['rss_bytes'] for x in memory]),
            'pss_bytes_mean':mean([x['after_setup']['pss_bytes'] for x in memory]),
            'gpu_allocated_bytes_mean':mean([x['after_setup']['gpu_allocated_bytes'] for x in memory]),
            'gpu_reserved_bytes_mean':mean([x['after_setup']['gpu_reserved_bytes'] for x in memory]),
            'gpu_peak_allocated_bytes_max':max(max(x['after']['gpu_peak_allocated_bytes'],x['feature_after']['gpu_peak_allocated_bytes']) for x in memory),
            'gpu_peak_reserved_bytes_max':max(max(x['after']['gpu_peak_reserved_bytes'],x['feature_after']['gpu_peak_reserved_bytes']) for x in memory),
            'gpu_allocated_increment_mean':mean([x['after_setup']['gpu_allocated_bytes']-x['feature_before']['gpu_allocated_bytes'] for x in memory]),
            'rss_increment_mean':mean([delta(x['after_setup']['rss_bytes'],x['feature_before']['rss_bytes']) for x in memory]),
            'unique_storage_bytes_mean':mean([x for x in totals if x is not None]),
            'method_feature_build_ms_mean':mean([x['method_feature_build_ms'] for x in memory]),
            'session_setup_ms_mean':mean([x['setup_ms'] for x in memory]),
            'maintenance_ms_mean':mean([x['maintenance_ms'] for x in memory])})
    layer_rows=[{'method':m,'target_layer':l,'event_count':len(v),'mean_ms':mean(v),
                 'p50_ms':_quantile(v,.5),'p95_ms':_quantile(v,.95)} for (m,l),v in sorted(layers.items())]
    write_csv(ROOT/'report/timing_summary.csv',rows);write_csv(ROOT/'report/timing_by_layer.csv',layer_rows)
    paired_rows=[]
    for metric,data in (('token_wall_ms',tokens),('event_cpu_ready_ms',byrequest),('unique_storage_bytes',memory_by_request)):
        means={(method,0,rid):mean(values) for (method,rid),values in data.items() if values}
        for method in METHODS:
            for baseline in ('B0','M1'):
                try:result=paired(means,baseline,method,layers=(0,),repetitions=2000,seed=17)
                except ValueError:result={'n_requests':None,'difference':None,'ci95_low':None,'ci95_high':None,
                                          'reason':'incomplete request coverage'}
                paired_rows.append({'metric':metric,'method':method,'baseline':baseline,**result})
    write_csv(ROOT/'report/timing_paired_intervals.csv',paired_rows)
    return rows


def generate_all():
    outputs=generate();timing=summarize_timing()
    with (ROOT/'report/accuracy_by_layer.csv').open(newline='',encoding='utf-8') as f:
        quality=defaultdict(list);selected=[]
        for row in csv.DictReader(f):
            if row['scope']=='main' and row['method'] in METHODS:
                quality[row['method']].append((float(row['recall_at_6']),float(row['exact_set'])))
                if int(row['target_layer']) in (2,12,25):selected.append(row)
    lookup={row['method']:row for row in timing};combined=[]
    for method in METHODS:
        if len(quality[method])!=25:raise ValueError('Missing target layer in final summary')
        t=lookup[method]
        combined.append({'method':method,'recall_at_6':mean([x[0] for x in quality[method]]),
            'exact_set':mean([x[1] for x in quality[method]]),'token_ms':t['request_equal_token_wall_ms'],
            'resident_bytes':t['unique_storage_bytes_mean'],'event_mean_ms':t['request_equal_event_mean_ms'],
            'event_p95_ms':t['event_p95_ms']})
    front=nondominated(combined);write_csv(ROOT/'report/combined_summary.csv',combined)
    lines=['# 六类机制离线回放结果','',
        '主集为 GSM8K 50 请求、目标层 2–26，排除首个 decode；请求和目标层等权。',
        '耗时为 CPU 可读取专家 ID 的离线回放，包含首个 decode；不是模型 decode 或端到端推理延迟。','',
        '| 方法 | Recall@6 | 完整集合命中率 | 单次预测均值 ms | P95 ms | 每 Token 墙钟 ms |',
        '|---|---:|---:|---:|---:|---:|']
    for r in combined:
        lines.append(f"| {r['method']} | {r['recall_at_6']:.4%} | {r['exact_set']:.4%} | {r['event_mean_ms']:.4f} | {r['event_p95_ms']:.4f} | {r['token_ms']:.3f} |")
    lines += ['','重点目标层：','','| 方法 | 层 | Recall@6 | 完整命中率 | 回退率 |',
              '|---|---:|---:|---:|---:|']
    for row in sorted(selected,key=lambda r:(int(r['target_layer']),METHODS.index(r['method']))):
        lines.append(f"| {row['method']} | {row['target_layer']} | {float(row['recall_at_6']):.4%} | {float(row['exact_set']):.4%} | {float(row['fallback_rate']):.4%} |")
    lines += ['',f"按本次观测的质量、Token 耗时与实际唯一存储三维比较，非支配配置：{', '.join(front)}。",
        '存储口径包含所有方法共驻留的完整模型、M1 历史索引和 Graph；这是本实现的实际占用，不能解释为各方法的最小部署内存。',
        '唯一 storage 字节统计张量和 NumPy 数组；Python 表项和引用由 RSS/PSS 单独覆盖。',
        '详细分层、回退、贡献误差和 2,000 次请求级配对 bootstrap 见 CSV；计时和存储区间只基于 5 个请求，5 次乱序诊断不是独立样本。',
        '固定请求的离线结果不证明跨数据集泛化，也不构成真实模型完整请求计时。']
    (ROOT/'report/summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    paths=outputs+[ROOT/'report/accuracy_summary.json',ROOT/'report/timing_summary.csv',ROOT/'report/timing_by_layer.csv',ROOT/'report/timing_paired_intervals.csv',
                   ROOT/'report/combined_summary.csv',ROOT/'report/summary.md']
    atomic_json(ROOT/'report/complete.json',{'passed':True,'outputs':{p.name:sha_file(p) for p in paths},
        'accuracy_sha256':sha_file(ROOT/'accuracy/complete.json'),'benchmark_sha256':sha_file(ROOT/'benchmark/complete.json'),
        'completed_at':now()})
