"""Summarize completed 3,000-question count and 540-trial timing panels."""
from collections import defaultdict
import csv
import gzip
from pathlib import Path
import random
import struct

from .common import atomic_json,now,read_json,sha_file
from .rolling_artifacts import ORIGIN,TRANSFER,decode
from .rolling_budget import ROOT,budget
from .rolling_metrics import bootstrap_paired,mean

MODES=('demand','fixed','rolling');DATASETS=('gsm8k','math','code');EXPERT_BYTES=17_301_504


def _rows(stage,dataset,expected_count):
    root=ROOT/'evaluation'/stage/dataset
    seal=read_json(root/'release_complete.json')
    if seal.get('passed') is not True or seal.get('trials')!=expected_count:
        raise ValueError('Incomplete released panel: '+str(root))
    rows=[]
    for marker in sorted(root.glob('*/complete.json')):
        rec=read_json(marker)
        if rec.get('passed') is not True:raise ValueError('Failed request receipt')
        for name,wanted in rec['outputs'].items():
            if Path(name).name!=name or sha_file(marker.parent/name)!=wanted:
                raise ValueError('Request artifact checksum changed')
        row=read_json(marker.parent/'summary.json')
        with gzip.open(marker.parent/'events.bin.gz','rb') as stream:parts=decode(stream.read())
        transfers=parts['transfer_events']
        if len(transfers)%TRANSFER.size:raise ValueError('Incomplete physical transfer record')
        counts=defaultdict(int);phase_counts=defaultdict(int);duration=defaultdict(float);copy_windows=[]
        prediction=parts['prediction_metadata'];record=struct.Struct('<IIIIIHBB')
        if len(prediction)!=row['decode_steps']*25*record.size:raise ValueError('Prediction metadata length differs')
        preads=list(record.iter_unpack(prediction));ready_windows=[]
        revisions=defaultdict(int)
        prediction_costs=[];queue_costs=[]
        for idx,entry in enumerate(preads):
            revisions[2+idx%25]+=entry[5]
            first,launch,trigger=entry[1],entry[3],entry[4]
            if first!=(1<<32)-1 and launch!=(1<<32)-1 and first>=launch:prediction_costs.append(first-launch)
            if trigger!=(1<<32)-1 and launch!=(1<<32)-1 and launch>=trigger:queue_costs.append(launch-trigger)
        row['revisions_by_layer']=dict(revisions)
        row['prediction_first_us_mean']=mean(prediction_costs)
        row['prediction_host_queue_us_mean']=mean(queue_costs)
        row['prediction_first_us_p95']=(sorted(prediction_costs)[int(.95*(len(prediction_costs)-1))]
                                        if prediction_costs else None)
        for gate,_,ready,_,_,_,_,valid in preads:
            if valid and ready!=(1<<32)-1 and gate>=ready:ready_windows.append(gate-ready)
        for item in TRANSFER.iter_unpack(transfers):
            kind='prefetch' if item[3] else 'demand';counts[kind]+=1;duration[kind]+=item[6]
            step,layer,_,_,submitted,_,_=item
            phase_counts[('prefill' if step==255 else 'decode')+'_'+kind]+=1
            if kind=='prefetch' and step!=255 and 0<=step<row['decode_steps'] and 2<=layer<=26:
                gate=preads[step*25+layer-2][0]
                if gate>=submitted:copy_windows.append(gate-submitted)
        row['transfer_counts']=dict(counts);row['transfer_phase_counts']=dict(phase_counts)
        row['transfer_bytes']=len(transfers)//TRANSFER.size*EXPERT_BYTES
        origins=parts['prefetch_origins']
        if len(origins)%ORIGIN.size:raise ValueError('Incomplete prefetch origin record')
        row['distinct_prefetch_experts']=len({(x[0],x[1]) for x in ORIGIN.iter_unpack(origins)})
        row['h2d_stream_ms']=dict(duration);row['ready_to_gate_us']=mean(ready_windows)
        row['prefetch_submit_to_gate_us']=mean(copy_windows)
        if row['dataset']!=dataset or row['mode'] not in MODES or row['request_id']!=rec['id']:
            raise ValueError('Request summary identity differs')
        rows.append(row)
    if len(rows)!=expected_count:raise ValueError('Request receipt count differs')
    return rows


def _quality(row,field):
    vals=[x[field] for x in row['quality_by_layer'] if x['scope']=='main' and x.get(field) is not None]
    return mean(vals)


def _aggregate(rows,stage,dataset,source='all'):
    filtered=[r for r in rows if source=='all' or r['source_dataset']==source]
    out=[]
    for mode in MODES:
        subset=[r for r in filtered if r['mode']==mode]
        by=defaultdict(list)
        for r in subset:by[r['request_id']].append(r)
        def reqavg(fn):
            values=[]
            for rr in by.values():
                v=mean(x for r in rr if (x:=fn(r)) is not None)
                if v is not None:values.append(v)
            return mean(values)
        def demand(row,state,phase='decode'):return sum(x[state] for x in row['demand_by_layer'] if x['phase']==phase)
        def waits(row):return sum(x['wait_ns'] for x in row['demand_by_layer'] if x['phase']=='decode')/1e6
        def decode_ms(row):
            return None if not row['decode_steps'] or row['decode_wall_ns'] is None else row['decode_wall_ns']/1e6/row['decode_steps']
        result={'stage':stage,'dataset':dataset,'source':source,'mode':mode,'requests':len(by),'trials':len(subset),
            'request_ms':reqavg(lambda r:r['request_wall_ns']/1e6),
            'text_ready_ms':reqavg(lambda r:r['text_ready_ns']/1e6),
            'tail_ms':reqavg(lambda r:r['tail_drain_ns']/1e6),
            'prefill_ms':reqavg(lambda r:None if r['prefill_wall_ns'] is None else r['prefill_wall_ns']/1e6),
            'demand_loads_prefill':reqavg(lambda r:demand(r,'missing','prefill')),
            'inflight_waits_prefill':reqavg(lambda r:demand(r,'inflight','prefill')),
            'ready_hits_prefill':reqavg(lambda r:demand(r,'ready','prefill')),
            'distinct_demand_prefill':reqavg(lambda r:sum(len(x['distinct_experts']) for x in r['demand_by_layer'] if x['phase']=='prefill')),
            'distinct_demand_decode':reqavg(lambda r:sum(len(x['distinct_experts']) for x in r['demand_by_layer'] if x['phase']=='decode')),
            'decode_ms_per_token':reqavg(decode_ms),'demand_loads_decode':reqavg(lambda r:demand(r,'missing')),
            'inflight_waits_decode':reqavg(lambda r:demand(r,'inflight')),
            'ready_hits_decode':reqavg(lambda r:demand(r,'ready')),'demand_wait_ms_decode':reqavg(waits),
            'prefetch_ready_decode':reqavg(lambda r:demand(r,'prefetch_ready')),
            'prefetch_inflight_decode':reqavg(lambda r:demand(r,'prefetch_inflight')),
            'prefetch_copies':reqavg(lambda r:r['transfer_counts'].get('prefetch',0)),
            'distinct_prefetch_experts':reqavg(lambda r:r['distinct_prefetch_experts']),
            'demand_copies':reqavg(lambda r:r['transfer_counts'].get('demand',0)),
            'transfer_bytes':reqavg(lambda r:r['transfer_bytes']),
            'prefill_transfer_bytes':reqavg(lambda r:sum(v for k,v in r['transfer_phase_counts'].items()
                                                       if k.startswith('prefill_'))*EXPERT_BYTES),
            'decode_transfer_bytes':reqavg(lambda r:sum(v for k,v in r['transfer_phase_counts'].items()
                                                      if k.startswith('decode_'))*EXPERT_BYTES),
            'h2d_demand_ms':reqavg(lambda r:r['h2d_stream_ms'].get('demand',0)),
            'h2d_prefetch_ms':reqavg(lambda r:r['h2d_stream_ms'].get('prefetch',0)),
            'ready_to_gate_us':None if mode=='demand' else reqavg(lambda r:r['ready_to_gate_us']),
            'prefetch_submit_to_gate_us':None if mode=='demand' else reqavg(lambda r:r['prefetch_submit_to_gate_us']),
            'prediction_first_us_mean':None if mode=='demand' else reqavg(lambda r:r['prediction_first_us_mean']),
            'prediction_host_queue_us_mean':None if mode=='demand' else reqavg(lambda r:r['prediction_host_queue_us_mean']),
            'prediction_first_us_p95_request_mean':None if mode=='demand' else reqavg(lambda r:r['prediction_first_us_p95']),
            'used_prefetch':reqavg(lambda r:r['arbiter_counts']['used_origins']),
            'unused_prefetch':reqavg(lambda r:r['arbiter_counts']['prefetch_origins']-r['arbiter_counts']['used_origins']),
            'old_version_prefetches':reqavg(lambda r:r['old_version_prefetches']),
            'invalidated_predictions':reqavg(lambda r:r['stale_count']),
            'first_recall':None if mode=='demand' else reqavg(lambda r:_quality(r,'first_recall')),
            'first_exact':None if mode=='demand' else reqavg(lambda r:_quality(r,'first_exact')),
            'first_timely':None if mode=='demand' else reqavg(lambda r:_quality(r,'first_timely')),
            'latest_recall':None if mode=='demand' else reqavg(lambda r:_quality(r,'latest_recall')),
            'latest_exact':None if mode=='demand' else reqavg(lambda r:_quality(r,'latest_exact')),
            'latest_timely':None if mode=='demand' else reqavg(lambda r:_quality(r,'latest_timely')),
            'cpu_rss_bytes':reqavg(lambda r:r['memory'].get('cpu_rss_bytes')),
            'cpu_pss_bytes':reqavg(lambda r:r['memory'].get('cpu_pss_bytes')),
            'gpu_allocated_bytes':reqavg(lambda r:r['memory'].get('gpu_allocated_bytes')),
            'gpu_reserved_bytes':reqavg(lambda r:r['memory'].get('gpu_reserved_bytes')),
            'gpu_peak_allocated_bytes':max((r['memory']['gpu_peak_allocated_bytes'] for r in subset),default=None),
            'gpu_peak_reserved_bytes':max((r['memory']['gpu_peak_reserved_bytes'] for r in subset),default=None),
            'sampled_gpu_peak_bytes':max((r['memory']['sampled_gpu_peak_bytes'] for r in subset),default=None)}
        out.append(result)
    return out


def _layers(rows,dataset):
    buckets=defaultdict(list)
    for row in rows:
        leads=defaultdict(list)
        for item in row.get('lead_by_layer',[]):
            leads[item['layer']].extend([item['lead_layers']]*item['count'])
        for q in row['quality_by_layer']:
            if q['scope']=='main':
                buckets[(row['mode'],q['layer'])].append(dict(q,
                    lead_mean=mean(leads[q['layer']]),
                    completed_predictions=row['revisions_by_layer'].get(q['layer'],0)))
    return [{'dataset':dataset,'mode':mode,'layer':layer,'requests':len(items),
             **{name:mean(x[name] for x in items) for name in
                ('first_recall','first_exact','first_timely','latest_recall','latest_exact','latest_timely','completed_predictions')},
             'lead_mean':mean(x['lead_mean'] for x in items if x['lead_mean'] is not None),
             'lead_scope':'all decode positions; CPU-ready before Gate'}
            for (mode,layer),items in sorted(buckets.items()) if mode!='demand']


def _contrasts(rows,stage,dataset):
    grouped=defaultdict(lambda:defaultdict(list))
    for r in rows:grouped[r['mode']][r['request_id']].append(r)
    per={mode:{rid:mean(x['request_wall_ns']/1e6 for x in group) for rid,group in values.items()}
         for mode,values in grouped.items()}
    results=[]
    for a,b in (('demand','fixed'),('demand','rolling'),('fixed','rolling')):
        if set(per.get(a,{}))!=set(per.get(b,{})):raise ValueError('Request pairing differs')
        results.append({'dataset':dataset,'stage':stage,'left':a,'right':b,
                        'metric':'request_ms',**bootstrap_paired(per[a],per[b])})
    for metric in ('first_recall','first_exact','first_timely','latest_recall','latest_exact','latest_timely'):
        values={mode:{rid:mean(v for row in group if (v:=_quality(row,metric)) is not None)
                      for rid,group in grouped[mode].items()} for mode in ('fixed','rolling')}
        common={rid for rid in values['fixed'] if values['fixed'][rid] is not None
                and values['rolling'].get(rid) is not None}
        if len(common)>=2:
            results.append({'dataset':dataset,'stage':stage,'left':'fixed','right':'rolling',
                'metric':metric,**bootstrap_paired({rid:values['fixed'][rid] for rid in common},
                                                   {rid:values['rolling'][rid] for rid in common})})
    return results


def _csv(path,rows):
    if not rows:raise ValueError('Cannot write an empty results table')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def _overall_contrasts(by_task,stage):
    output=[]
    for left,right in (('demand','fixed'),('demand','rolling'),('fixed','rolling')):
        deltas={}
        for domain,rows in by_task.items():
            grouped=defaultdict(lambda:defaultdict(list))
            for row in rows:grouped[row['mode']][row['request_id']].append(row['request_wall_ns']/1e6)
            if set(grouped[left])!=set(grouped[right]):raise ValueError('Overall pairing differs')
            deltas[domain]=[mean(grouped[right][rid])-mean(grouped[left][rid]) for rid in sorted(grouped[left])]
        if set(deltas)!=set(DATASETS) or any(not values for values in deltas.values()):
            raise ValueError('Overall task samples are incomplete')
        rng=random.Random(17);draws=[]
        for _ in range(2000):
            draws.append(mean(mean(values[rng.randrange(len(values))] for _ in values)
                              for values in deltas.values()))
        draws.sort()
        output.append({'dataset':'task_equal','stage':stage,'left':left,'right':right,
            'metric':'request_ms','requests':sum(map(len,deltas.values())),
            'difference':mean(mean(values) for values in deltas.values()),
            'ci95_low':draws[int(.025*1999)],'ci95_high':draws[int(.975*1999)],'draws':2000})
    return output


def run():
    budget(32<<20);tables=[];layers=[];contrasts=[];stage_rows={'count':{},'timing':{}}
    for dataset in DATASETS:
        for stage,wanted in (('smoke',None),('audit',15)):
            seal=read_json(ROOT/'evaluation'/stage/dataset/'release_complete.json')
            if (seal.get('passed') is not True or
                    (wanted is not None and seal.get('trials')!=wanted) or
                    (stage=='smoke' and (len(seal.get('smoke_qualified_ids',[]))!=2 or seal.get('trials',0)<6))):
                raise ValueError('Required native audit stage is incomplete: '+dataset+' '+stage)
        count=_rows('count',dataset,3000);timing=_rows('timing',dataset,180)
        stage_rows['count'][dataset]=count;stage_rows['timing'][dataset]=timing
        for stage,rows in (('count',count),('timing',timing)):
            tables+=_aggregate(rows,stage,dataset)
            if dataset=='code':
                for source in sorted({r['source_dataset'] for r in rows}):tables+=_aggregate(rows,stage,dataset,source)
            contrasts+=_contrasts(rows,stage,dataset)
        layers+=_layers(count,dataset)
    for stage in ('count','timing'):
        for mode in MODES:
            parts=[r for r in tables if r['stage']==stage and r['dataset'] in DATASETS
                   and r['source']=='all' and r['mode']==mode]
            if len(parts)!=3:raise ValueError('Missing per-task summary')
            keys=[k for k in parts[0] if k not in ('stage','dataset','source','mode','requests','trials')]
            combined={'stage':stage,'dataset':'task_equal','source':'all','mode':mode,
                      'requests':sum(x['requests'] for x in parts),'trials':sum(x['trials'] for x in parts)}
            combined.update({k:mean(x[k] for x in parts if x[k] is not None) for k in keys})
            for key in ('sampled_gpu_peak_bytes','gpu_peak_allocated_bytes','gpu_peak_reserved_bytes'):
                combined[key]=max(x[key] for x in parts)
            tables.append(combined)
        contrasts+=_overall_contrasts(stage_rows[stage],stage)
    out=ROOT/'report';out.mkdir(parents=True,exist_ok=True)
    _csv(out/'summary.csv',tables);_csv(out/'layer.csv',layers);_csv(out/'contrasts.csv',contrasts)
    lines=['# 13 GB 三种缓存策略对比','',
           '本报告仅使用已封存的真实请求；GPU 限制为采样目标，非瞬时硬限制。',
           '正常 3,000 题计数轮与固定 60 题三轮计时分开。主准确率排除首个 decode，未及时预测按空集合计分。','',
           '|任务|阶段|方法|请求数|完整请求 ms|decode ms/Token|按需缺失/请求|首次 Recall@6|最新有效 Recall@6|',
           '|---|---|---|---:|---:|---:|---:|---:|---:|']
    fmt=lambda x:'未测' if x is None else f'{x:.3f}'
    for r in tables:
        if r['source']!='all':continue
        lines.append(f"|{r['dataset']}|{r['stage']}|{r['mode']}|{r['requests']}|{fmt(r['request_ms'])}|"
                     f"{fmt(r['decode_ms_per_token'])}|{fmt(r['demand_loads_decode'])}|"
                     f"{fmt(r['first_recall'])}|{fmt(r['latest_recall'])}|")
    lines+=['','|任务|方法|物理层|首发 Recall@6|Gate 前最新 Recall@6|平均领先层数|',
            '|---|---|---:|---:|---:|---:|']
    for row in layers:
        if row['layer'] not in (2,12,25):continue
        lines.append(f"|{row['dataset']}|{row['mode']}|{row['layer']}|{fmt(row['first_recall'])}|"
                     f"{fmt(row['latest_recall'])}|{fmt(row['lead_mean'])}|")
    lines+=['','完整分层、分来源和配对区间见 CSV；CPU Gate 锁等待、预取来源及传输记录保留在各请求收据。',
            '预测就绪到 Gate 的窗口使用 CPU 观测时钟；H2D 时长使用 CUDA stream 事件。窗口不是实际重叠收益。',
            '单次预测耗时包含工作线程的处理和 CPU ID 交付；固定一层版本还包含其生产事件等待。',
            '主机侧排队时间从真实分支的主机提交时间或上一预测就绪时间计起，包含等待 GPU 生产事件，不等于纯队列开销。',
            '这些测量不等同于任务准确率，也不预设预测一定带来加速。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    result={'passed':True,'completed_at':now(),'outputs':{p.name:sha_file(p) for p in
        (out/'summary.csv',out/'layer.csv',out/'contrasts.csv',out/'summary.md')}}
    atomic_json(out/'complete.json',result);return result


if __name__=='__main__':run()
