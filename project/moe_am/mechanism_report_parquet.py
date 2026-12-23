"""Streaming request/layer summaries for completed mechanism replay."""
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

from .common import atomic_json,digest,now,read_json,sha_file
from .mechanism_statistics import paired
from .mechanism_event_store import decode

ROOT=Path('/opt/moe/data/results/deepseek_mechanism_comparison_v1')
BASE=('B0','B1','M1','M2H2','M2H4','M3','M4')


def write_csv(path,rows):
    rows=list(rows);path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(key for row in rows for key in row))
    temp=path.with_name('.'+path.name+'.partial')
    with temp.open('w',encoding='utf-8',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    temp.replace(path)


def extract(row):
    meta=row['metadata'];d={'recall_at_6':row['recall_at_6'],'exact_set':int(row['exact_set']),
        'fallback_rate':int(meta.get('fallback') is not None)}
    if row['method'].startswith('M2'):
        d['complete_window_rate']=int(meta.get('fallback') is None)
    if row['method']=='M4':
        used=meta.get('suffix_length',0) if meta.get('fallback') is None else 0
        for length in range(5):d['suffix_length_'+str(length)+'_rate']=int(used==length)
    for label in ('valid_candidates','count','groups','suffix_length'):
        v=meta.get(label)
        if isinstance(v,(int,float)) and math.isfinite(v):d[label]=v
    for component in ('a','m','sum'):
        for mode in ('raw','centered'):
            x=row['contribution_error'][component][mode]
            d[component+'_'+mode+'_invalid_rate']=int(not x['valid'])
            if x['valid']:d[component+'_'+mode+'_cosine_undefined']=int(x.get('cosine_undefined',True))
            for field in ('rmse','relative_l2','cosine','mean_signed_error','positive_error_mean','negative_error_mean'):
                value=x.get(field)
                if value is not None and math.isfinite(value):d[component+'_'+mode+'_'+field]=value
    return d


def event_rows(path):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
        for row in batch.to_pylist():yield decode(row)


def generate():
    done=read_json(ROOT/'accuracy/complete.json');config=read_json(ROOT/'accuracy/config.json')
    if not done.get('passed') or done['identity']!=config['identity'] or done['requests']!=50:
        raise ValueError('Cannot report incomplete accuracy stage')
    buckets=defaultdict(lambda:defaultdict(lambda:[0.,0]));events=defaultdict(int);total=defaultdict(int)
    for rid,wanted in sorted(done['receipts_sha256'].items()):
        dest=ROOT/'accuracy/requests'/digest(rid)[:24];receipt=dest/'complete.json';r=read_json(receipt)
        path=dest/'events.parquet'
        if sha_file(receipt)!=wanted or sha_file(path)!=r['events_sha256']:raise ValueError('Accuracy output changed')
        common=set()
        for x in event_rows(path):
            if x['method']=='M2H4' and x['decode_step']>0 and x['metadata'].get('fallback') is None:
                common.add((x['decode_step'],x['target_layer']))
        seen=set()
        for x in event_rows(path):
                if x['request_id']!=rid:raise ValueError('Cross-request output')
                method=x['method'];layer=x['target_layer'];step=x['decode_step'];scope=x['scope']
                if layer not in range(2,27) or (scope=='cold_start')!=(step==0):raise ValueError('Invalid event coordinate')
                coordinate=(method,layer,step)
                if coordinate in seen:raise ValueError('Duplicate event coordinate')
                seen.add(coordinate)
                total[method,scope]+=1
                scopes=[scope]+(['main_common_h4'] if scope=='main' and (step,layer) in common else [])
                values=extract(x)
                for s in scopes:
                    key=(rid,layer,method,s);events[key]+=1
                    for name,value in values.items():
                        buckets[key][name][0]+=value;buckets[key][name][1]+=1
    diagnostic=['M2H4_shuffle_'+''.join(map(str,p)) for p in itertools.permutations((1,2,3)) if p!=(1,2,3)]
    for method in (*BASE,*diagnostic):
        if total[method,'main']!=78750 or total[method,'cold_start']!=1250:
            raise ValueError('Main or cold event count incomplete: '+method)
    request_rows=[]
    for key,fields in sorted(buckets.items()):
        rid,layer,method,scope=key
        row={'request_id':rid,'target_layer':layer,'method':method,'scope':scope,'n_events':events[key]}
        for name,(total_value,n) in fields.items():
            row[name]=total_value/n if n else None
            if name.endswith('_cosine_undefined') or name.endswith('_invalid_rate'):
                row[name+'_count']=int(total_value)
        request_rows.append(row)
    grouped=defaultdict(list)
    for row in request_rows:grouped[row['scope'],row['method'],row['target_layer']].append(row)
    layer_rows=[]
    for (scope,method,layer),rows in sorted(grouped.items()):
        out={'scope':scope,'method':method,'target_layer':layer,'n_requests':len(rows),'n_events':sum(r['n_events'] for r in rows)}
        fields=set().union(*(r.keys() for r in rows)) - {'request_id','target_layer','method','scope','n_events'}
        for name in sorted(fields):
            vals=[r[name] for r in rows if r.get(name) is not None]
            out[name]=(sum(vals) if name.endswith('_count') else sum(vals)/len(vals)) if vals else None
        layer_rows.append(out)
    comparisons=[]
    for scope in ('main','cold_start','main_common_h4'):
        selected=[r for r in request_rows if r['scope']==scope]
        for metric in ('recall_at_6','exact_set'):
            means={(r['method'],r['target_layer'],r['request_id']):r[metric] for r in selected if r.get(metric) is not None}
            for method in BASE:
                for baseline in ('B0','M1'):
                    try:out=paired(means,baseline,method,repetitions=2000,seed=17)
                    except ValueError:
                        out={'n_requests':None,'difference':None,'ci95_low':None,'ci95_high':None,
                             'reason':'incomplete common request/layer coverage'}
                    comparisons.append({'scope':scope,'method':method,'baseline':baseline,'metric':metric,**out})
    diagnostics=[]
    for scope in ('main','cold_start','main_common_h4'):
        for layer in range(2,27):
            rows=[r for r in layer_rows if r['scope']==scope and r['target_layer']==layer and r['method'].startswith('M2H4_shuffle_')]
            original=next((r for r in layer_rows if r['scope']==scope and r['target_layer']==layer and r['method']=='M2H4'),None)
            if len(rows)!=5 or original is None:continue
            value={'scope':scope,'target_layer':layer,'diagnostic_permutations':5}
            for metric in ('recall_at_6','exact_set'):
                vals=[r[metric] for r in rows]
                value[metric+'_original']=original[metric];value[metric+'_shuffle_mean']=sum(vals)/len(vals)
                value[metric+'_shuffle_min']=min(vals);value[metric+'_shuffle_max']=max(vals)
            diagnostics.append(value)
        overall={}
        for method in ['M2H4']+sorted({r['method'] for r in layer_rows if r['method'].startswith('M2H4_shuffle_')}):
            rows=[r for r in layer_rows if r['scope']==scope and r['method']==method]
            if len(rows)==25:
                overall[method]={key:sum(r[key] for r in rows)/25 for key in ('recall_at_6','exact_set')}
        if len(overall)==6 and 'M2H4' in overall:
            value={'scope':scope,'target_layer':'overall','diagnostic_permutations':5}
            for metric in ('recall_at_6','exact_set'):
                vals=[x[metric] for key,x in overall.items() if key!='M2H4']
                value[metric+'_original']=overall['M2H4'][metric];value[metric+'_shuffle_mean']=sum(vals)/5
                value[metric+'_shuffle_min']=min(vals);value[metric+'_shuffle_max']=max(vals)
            diagnostics.append(value)
    directory=ROOT/'report';directory.mkdir(parents=True,exist_ok=True)
    outputs=[directory/'accuracy_by_request.csv',directory/'accuracy_by_layer.csv',directory/'paired_intervals.csv',
             directory/'h4_shuffle_diagnostic.csv']
    write_csv(outputs[0],request_rows);write_csv(outputs[1],layer_rows);write_csv(outputs[2],comparisons);write_csv(outputs[3],diagnostics)
    atomic_json(directory/'accuracy_summary.json',{'passed':True,'updated_at':now(),'source_accuracy_sha256':sha_file(ROOT/'accuracy/complete.json'),
        'outputs':{p.name:sha_file(p) for p in outputs},'note':'No latency, memory or complete Pareto conclusion until benchmark is complete.'})
    return outputs
