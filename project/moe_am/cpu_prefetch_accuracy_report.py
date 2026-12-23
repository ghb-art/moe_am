"""Derive layer and cold-start summaries from verified CPU/GPU event receipts."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import random
import statistics

from .common import atomic_json, now, read_json, sha_file
from .cpu_prefetch_accuracy import ROOT, space


def report():
    accum=defaultdict(lambda:[0,0,0,0,0,0])
    files=sorted((ROOT/'accuracy/requests').glob('*/complete.json'))
    if len(files)!=50:raise ValueError('Expected 50 request receipts')
    n=0
    for marker in files:
        receipt=read_json(marker);source=marker.parent/'events.jsonl.gz'
        if not receipt.get('passed') or sha_file(source)!=receipt['events_sha256']:
            raise ValueError('Accuracy receipt or event hash differs')
        with gzip.open(source,'rt') as stream:
            for line in stream:
                event=json.loads(line);scope='cold_start' if event['decode_step']==0 else 'main'
                if event['scope']!=scope:raise ValueError('Unexpected decode scope')
                truth=set(event['truth_ids']);cpu=set(event['cpu_ids']);gpu=set(event['gpu_ids'])
                if len(truth)!=6 or len(cpu)!=6 or len(gpu)!=6:raise ValueError('Top-6 invalid')
                cell=accum[event['request_id'],scope,event['target_layer']]
                cell[0]+=1;cell[1]+=len(truth&cpu)/6;cell[2]+=truth==cpu
                cell[3]+=len(truth&gpu)/6;cell[4]+=truth==gpu;cell[5]+=cpu!=gpu;n+=1
    if n!=80000:raise ValueError('Expected 80,000 events')
    per_request=[]
    for (rid,scope,layer),v in sorted(accum.items()):
        per_request.append({'request_id':rid,'scope':scope,'layer':layer,'events':v[0],
            'cpu_recall':v[1]/v[0],'cpu_exact':v[2]/v[0],
            'gpu_recall':v[3]/v[0],'gpu_exact':v[4]/v[0],
            'cpu_gpu_set_difference':v[5]/v[0]})
    per_layer=[]
    for scope in ('cold_start','main'):
        for layer in range(2,27):
            selected=[r for r in per_request if r['scope']==scope and r['layer']==layer]
            if len(selected)!=50:raise ValueError('Incomplete layer/request coverage')
            row={'scope':scope,'layer':layer,'requests':len(selected),'events':sum(r['events'] for r in selected)}
            for key in ('cpu_recall','cpu_exact','gpu_recall','gpu_exact','cpu_gpu_set_difference'):
                row[key]=statistics.mean(r[key] for r in selected)
            per_layer.append(row)
    per_scope={}
    for scope in ('cold_start','main'):
        selected=[r for r in per_layer if r['scope']==scope]
        per_scope[scope]={key:statistics.mean(r[key] for r in selected)
                          for key in ('cpu_recall','cpu_exact','gpu_recall','gpu_exact','cpu_gpu_set_difference')}
    request_delta=[]
    for rid in sorted({r['request_id'] for r in per_request}):
        rows=[r for r in per_request if r['request_id']==rid and r['scope']=='main']
        request_delta.append(statistics.mean(r['cpu_recall']-r['gpu_recall'] for r in rows))
    rng=random.Random(17);draws=sorted(statistics.mean(rng.choice(request_delta) for _ in request_delta) for _ in range(2000))
    out=ROOT/'accuracy';space(2<<20)
    for name,rows in (('by_layer.csv',per_layer),('by_request_layer.csv',per_request)):
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result={'passed':True,'events':n,'requests':50,'by_scope':per_scope,
            'cpu_minus_gpu_recall_95ci':[draws[49],draws[1949]],
            'source_sha256':sha_file(__file__),'at':now()}
    atomic_json(out/'layer_summary.json',result);return result


if __name__=='__main__':
    print(json.dumps(report(),ensure_ascii=False))
