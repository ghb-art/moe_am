"""Request-paired summary for the completed 13 GB comparison."""
import csv
import gzip
import json
from pathlib import Path
import random
import statistics

from .common import atomic_json, now, read_json, sha_file
from .cpu_prefetch_accuracy import ROOT, space


def interval(values):
    rng=random.Random(17);n=len(values)
    if n!=5:raise ValueError('Exactly five paired requests required')
    samples=sorted(statistics.mean(rng.choice(values) for _ in values) for _ in range(2000))
    return [samples[49],samples[1949]]


def percentile(values, q):
    ordered=sorted(values)
    if not ordered:return None
    return ordered[round((len(ordered)-1)*q)]


def report():
    data=[]
    for mode in ('demand','gpu','cpu'):
        for rnd in range(3):
            root=ROOT/'timing'/mode/str(rnd);seal=read_json(root/'release_complete.json')
            if not seal.get('passed'):raise ValueError('Timing group not complete')
            for marker in sorted(root.glob('*/complete.json')):
                item=read_json(marker);path=marker.parent/'trial.json'
                if sha_file(path)!=item['trial_sha256']:raise ValueError('Trial SHA differs')
                row=read_json(path);row['round']=rnd
                event_path=marker.parent/'events.json.gz'
                if sha_file(event_path)!=item['events_sha256']:raise ValueError('Event SHA differs')
                with gzip.open(event_path,'rt') as stream:events=json.load(stream)
                predictions=events['prediction_events']
                row['predict_submitted_to_cpu_ready_ms']=[(p['cpu_result_ready_ns']-p['enqueued_ns'])/1e6 for p in predictions]
                row['predict_worker_ms']=[(p['cpu_result_ready_ns']-p['worker_started_ns'])/1e6 for p in predictions]
                row['predict_queue_ms']=[p['queue_wait_ns']/1e6 for p in predictions]
                row['gate_predictions']=len(events['gate_events'])
                row['gate_predictions_late']=sum(bool(e['deadline_passed']) for e in events['gate_events'])
                row['decode_acquire_wall_ms']=sum(e['acquire_wall_ns'] for e in events['demand_events'] if e['phase']=='decode')/1e6
                row['decode_h2d_stream_ms']=sum(e['gpu_stream_ms'] for e in events['transfers'] if e['phase']=='decode')
                data.append(row)
    if len(data)!=45:raise ValueError('Expected 45 real timing trials')
    rows=[]
    for mode in ('demand','gpu','cpu'):
        part=[r for r in data if r['mode']==mode]
        for rid in sorted({r['request_id'] for r in part}):
            trials=[r for r in part if r['request_id']==rid]
            if len(trials)!=3:raise ValueError('Expected three rounds per request')
            rows.append({'mode':mode,'request_id':rid,
                'request_ms':statistics.mean(r['request_ms'] for r in trials),
                'decode_ms_token':statistics.mean(r['decode_ms']/r['decode_steps'] for r in trials),
                'prefill_ms':statistics.mean(r['prefill_ms'] for r in trials),
                'tail_drain_ms':statistics.mean(r['tail_drain_ms'] for r in trials),
                'text_ready_ms':statistics.mean(r['text_ready_ms'] for r in trials),
                'decode_steps':statistics.mean(r['decode_steps'] for r in trials),
                'decode_acquire_wall_ms':statistics.mean(r['decode_acquire_wall_ms'] for r in trials),
                'decode_h2d_stream_ms':statistics.mean(r['decode_h2d_stream_ms'] for r in trials),
                'demand_misses':statistics.mean(r['cache_stats']['demand_misses'] for r in trials),
                'prefetch_started':statistics.mean(r['cache_stats']['prefetch_started'] for r in trials),
                'late_fraction':(sum(r['gate_predictions_late'] for r in trials)/sum(r['gate_predictions'] for r in trials)
                                 if sum(r['gate_predictions'] for r in trials) else None),
                'gpu_peak_bytes':max(r['sampled_gpu_peak_bytes'] for r in trials),
                'gpu_allocated_bytes':statistics.mean(r['gpu_allocated_bytes'] for r in trials),
                'gpu_reserved_bytes':statistics.mean(r['gpu_reserved_bytes'] for r in trials),
                'gpu_peak_allocated_bytes':max(r['gpu_peak_allocated_bytes'] for r in trials),
                'gpu_peak_reserved_bytes':max(r['gpu_peak_reserved_bytes'] for r in trials),
                'cpu_rss_bytes':statistics.mean(r['cpu_rss_bytes'] for r in trials if r['cpu_rss_bytes'] is not None),
                'cpu_pss_bytes':statistics.mean(r['cpu_pss_bytes'] for r in trials if r['cpu_pss_bytes'] is not None)})
    summary=[]
    for mode in ('demand','gpu','cpu'):
        part=[r for r in rows if r['mode']==mode];values={k:statistics.mean(r[k] for r in part)
          for k in ('request_ms','decode_ms_token','prefill_ms','tail_drain_ms','text_ready_ms','decode_steps',
                    'decode_acquire_wall_ms','decode_h2d_stream_ms','demand_misses','prefetch_started',
                    'gpu_allocated_bytes','gpu_reserved_bytes','cpu_rss_bytes','cpu_pss_bytes')}
        values.update(mode=mode,gpu_peak_bytes=max(r['gpu_peak_bytes'] for r in part))
        samples=[v for r in data if r['mode']==mode for v in r['predict_submitted_to_cpu_ready_ms']]
        worker=[v for r in data if r['mode']==mode for v in r['predict_worker_ms']]
        queue=[v for r in data if r['mode']==mode for v in r['predict_queue_ms']]
        values.update(predict_submitted_to_cpu_ready_ms_mean=statistics.mean(samples) if samples else None,
                      predict_submitted_to_cpu_ready_ms_p95=percentile(samples,.95),
                      predict_worker_ms_mean=statistics.mean(worker) if worker else None,
                      predict_queue_ms_mean=statistics.mean(queue) if queue else None,
                      late_fraction=statistics.mean(r['late_fraction'] for r in part) if mode!='demand' else None)
        if mode!='demand':
            diff=[r['request_ms']-next(x['request_ms'] for x in rows if x['mode']=='demand' and x['request_id']==r['request_id']) for r in part]
            values['minus_demand_ms']=statistics.mean(diff);values['minus_demand_95ci_ms']=interval(diff)
        summary.append(values)
    comparisons={}
    for left,right in (('gpu','demand'),('cpu','demand'),('cpu','gpu')):
        a={x['request_id']:x for x in rows if x['mode']==left};b={x['request_id']:x for x in rows if x['mode']==right}
        comparisons[left+'_minus_'+right]={}
        for metric in ('request_ms','decode_ms_token','tail_drain_ms'):
            delta=[a[k][metric]-b[k][metric] for k in sorted(a)]
            comparisons[left+'_minus_'+right][metric]={'mean':statistics.mean(delta),'95ci':interval(delta)}
    space(8<<20);out=ROOT/'report';out.mkdir(parents=True,exist_ok=True)
    with (out/'by_request.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    atomic_json(out/'timing_preliminary.json',{'groups':summary,'comparisons':comparisons,'trials':45,'at':now()})
    # Profiling is a separate guarded run after formal timing has finished.
    from .cpu_prefetch import status
    from .cpu_prefetch_profile import launch
    status('profiling')
    launch()
    profile=read_json(ROOT/'profile/summary.json')
    accuracy=read_json(ROOT/'accuracy/summary.json')
    lines=['# CPU局部预测与13 GB预取','',
           '50条真实轨迹离线准确率；真实请求为5条各3轮、三种方法。以下数值来自本轮。','',
           '| 方法 | 请求ms | decode ms/Token | prefill ms | 尾排空ms | GPU采样峰值GiB |',
           '|---|---:|---:|---:|---:|---:|']
    for x in summary:
        lines.append(f"| {x['mode']} | {x['request_ms']:.2f} | {x['decode_ms_token']:.3f} | {x['prefill_ms']:.2f} | {x['tail_drain_ms']:.2f} | {x['gpu_peak_bytes']/(1<<30):.3f} |")
    means=accuracy['results']['request_equal_layer_equal']
    lines.extend(['',f"CPU主集 Recall@6 {means['a_recall']*100:.4f}%，完整命中 {means['a_exact']*100:.4f}%；GPU参考 Recall@6 {means['b_recall']*100:.4f}%。",
        'CPU/GPU选择差异以逐事件数据为准；跨设备浮点一致性未预设。',
        f"独立8步profile：CPU预测操作设备检查{'通过' if profile['cpu_dispatch_device_check_passed'] else '失败'}；预测器插桩均值 {profile['instrumented_wall_ms_mean']:.3f} ms（插桩会改变耗时）。",
        '提交到CPU收到ID的时间包含排队和等待输入D2H；分项和传输可能与模型重叠，不能相加推断端到端开销。',
        '逐事件原始GPU投影及logits未保存在旧文件；已有归一化查询差异和候选/状态/Top6对照，不把缺失项称为已测。',
        '跨流重叠未作为可相加的成本；不能从请求差值单独推断GPU争用。',
        '显存为设备级采样目标，不是瞬时硬限制。'])
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    atomic_json(out/'summary.json',{'passed':True,'requests':5,'rounds':3,'trials':45,
                                   'groups':summary,'comparisons':comparisons,'at':now(),
                                   'profile_sha256':sha_file(ROOT/'profile/summary.json'),
                                   'report_source_sha256':sha_file(__file__)})
    return summary
