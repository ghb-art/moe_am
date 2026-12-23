"""Request-equal summaries of actual-model ahead-distance timing trials."""
import csv
import json
import math
import random
import statistics
from pathlib import Path
from .common import atomic_json,read_json,sha_file


def q(values,p):
    if not values:return None
    v=sorted(values);x=(len(v)-1)*p;lo=math.floor(x);hi=math.ceil(x)
    return v[lo]+(v[hi]-v[lo])*(x-lo)


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);args=p.parse_args()
    job=read_json(args.job);root=Path(job['output_dir']);done=read_json(root/'timing/complete.json')
    if not done.get('passed') or done['identity']!=job['identity'] or done['trials']!=60:
        raise ValueError('60 actual trials required')
    trials=[]
    for receipt_path in (root/'timing/trials').glob('*/complete.json'):
        receipt=read_json(receipt_path);path=receipt_path.parent/'trial.json'
        if (not receipt['passed'] or receipt['identity']!=job['identity'] or
                sha_file(path)!=receipt['trial_sha256']):raise ValueError('Trial receipt mismatch')
        trials.append(read_json(path))
    if len(trials)!=60:raise ValueError('Missing trials')
    names=('pure','d1','d2','d3');ids=sorted({x['request_id'] for x in trials})
    if len(ids)!=5 or len({(x['request_id'],x['method'],x['round']) for x in trials})!=60:
        raise ValueError('Unbalanced methods or requests')
    rows=[];perreq={}
    for method in names:
        for rid in ids:
            cells=[x for x in trials if x['method']==method and x['request_id']==rid]
            if len(cells)!=3:raise ValueError('Expected three trials per request')
            row={'request_id':rid,'method':method}
            for k in ('prefill_ms','decode_wall_ms','text_ready_ms','tail_drain_ms','complete_ms'):
                row[k]=statistics.mean(x[k] for x in cells)
            row['decode_ms_per_token']=statistics.mean(x['decode_wall_ms']/x['decode_forwards'] for x in cells)
            perreq[rid,method]=row;rows.append(row)
    def csvwrite(path,values):
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    output=root/'report';csvwrite(output/'timing_by_request.csv',rows)
    summary=[];rng=random.Random(17)
    for method in names:
        values=[perreq[rid,method]['complete_ms'] for rid in ids]
        delta=[perreq[rid,method]['complete_ms']-perreq[rid,'pure']['complete_ms'] for rid in ids]
        boot=[statistics.mean(rng.choices(delta,k=5)) for _ in range(2000)]
        events=[e for t in trials if t['method']==method for e in t['events'] if e['step']>0]
        classified={k:sum(e['expert_deadline_status']==k for e in events)
                    for k in ('on_time','late','uncertain','unmeasured')}
        finite=lambda key:[e[key] for e in events if e.get(key) is not None]
        on=[e for e in events if e['expert_deadline_status']=='on_time']
        lows=[e['expert_slack_low_ms'] for e in on];highs=[e['expert_slack_high_ms'] for e in on]
        summary.append({'method':method,'requests':5,'trials':15,'complete_mean_ms':statistics.mean(values),
            'complete_delta_vs_pure_ms':statistics.mean(delta),'delta_ci_low_ms':q(boot,.025),'delta_ci_high_ms':q(boot,.975),
            'main_events':len(events),'on_time':classified['on_time'],'late':classified['late'],
            'uncertain':classified['uncertain'],'unmeasured':classified['unmeasured'],
            'on_time_and_full_set_hit':sum(e['expert_deadline_status']=='on_time' and e['full_set_hit'] for e in events),
            'prediction_latency_mean_lower_ms':statistics.mean(finite('prediction_latency_low_ms')) if finite('prediction_latency_low_ms') else None,
            'prediction_latency_mean_upper_ms':statistics.mean(finite('prediction_latency_high_ms')) if finite('prediction_latency_high_ms') else None,
            'cpu_queue_wait_p95_ms':q(finite('cpu_queue_wait_ms'),.95),
            'on_time_expert_window_p50_lower_ms':q(lows,.5),'on_time_expert_window_p50_upper_ms':q(highs,.5),
            'on_time_expert_window_p05_lower_ms':q(lows,.05),'on_time_expert_window_p05_upper_ms':q(highs,.05),
            'actual_expert_transfers_performed':False})
    csvwrite(output/'timing_summary.csv',summary)
    atomic_json(output/'complete.json',{'identity':job['identity'],'passed':True,
        'timing_receipt_sha256':sha_file(root/'timing/complete.json'),
        'outputs':{p.name:sha_file(p) for p in output.glob('*.csv')},
        'limits':'GPU stream spans do not prove concurrent kernel overlap; no expert transfer was performed'})


if __name__=='__main__':main()
