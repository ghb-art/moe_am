"""Summarize SHA-verified actual 13 GB cache experiment receipts."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import random
import statistics
from .common import atomic_json, read_json, sha_file

ROOT=Path('/opt/moe/data/results/deepseek_local_prefetch_13g_v1')
EXPERT_BYTES=17_301_504


def lines(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for line in f:yield json.loads(line)


def quantile(values, p):
    if not values:return None
    x=sorted(values);idx=(len(x)-1)*p;lo=math.floor(idx);hi=math.ceil(idx)
    return x[lo]+(x[hi]-x[lo])*(idx-lo)


def write_csv(path, rows):
    if not rows:raise ValueError('Refuse empty report')
    path.parent.mkdir(parents=True,exist_ok=True)
    names=sorted({key for row in rows for key in row})
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=names);writer.writeheader();writer.writerows(rows)


def load_trial(path, identity):
    receipt=read_json(path/'complete.json')
    if not receipt.get('passed') or receipt.get('identity')!=identity:
        raise ValueError('Trial identity differs')
    for name,wanted in receipt['outputs'].items():
        if Path(name).name!=name or sha_file(path/name)!=wanted:
            raise ValueError('Trial output SHA differs')
    return receipt,read_json(path/'trial.json')


def per_trial(path, identity, stage):
    receipt,trial=load_trial(path,identity)
    demands=list(lines(path/'demand.jsonl.gz'))
    predictions=list(lines(path/'predictions.jsonl.gz'))
    transfers=list(lines(path/'transfers.jsonl.gz'))
    evictions=list(lines(path/'prefetch_evictions.jsonl.gz'))
    timing=list(lines(path/'prediction_timing.jsonl.gz'))
    count=Counter(row['state_before_acquire'] for row in demands)
    stats=trial['cache_stats']
    if (count['ready']+count['inflight']!=stats['demand_hits'] or
            count['inflight']!=stats['demand_inflight_hits'] or count['missing']!=stats['demand_misses']):
        raise ValueError('Actual demand records do not reconcile with cache counters')
    transfer_kinds=Counter(row['kind'] for row in transfers)
    if (transfer_kinds['demand']!=stats['demand_misses'] or
            transfer_kinds['prefetch']!=stats['prefetch_started']):
        raise ValueError('Physical transfers do not reconcile with cache counters')
    started=sum(sum(v=='started' for v in p['actions'].values()) for p in predictions)
    if started!=transfer_kinds['prefetch']:
        raise ValueError('Prediction actions do not reconcile with prefetch transfers')
    pred_expected=0 if receipt['policy']=='demand' else trial['decode_forwards']*25
    if len(predictions)!=pred_expected or len(timing)!=pred_expected:
        raise ValueError('Prediction event coverage differs')
    native=defaultdict(set)
    for row in demands:
        if row['phase']=='decode':native[row['step'],row['layer']].add(row['expert'])
    for p in predictions:
        if len(native[p['step'],p['target']])!=6:
            raise ValueError('Missing actual six-expert decode demand')
    def metrics(rows, phase=None, layer=None):
        dd=[x for x in demands if (phase is None or x['phase']==phase) and (layer is None or x['layer']==layer)]
        tt=[x for x in transfers if (phase is None or x['phase']==phase) and (layer is None or x['layer']==layer)]
        pp=[x for x in predictions if phase in (None,'decode') and (layer is None or x['target']==layer)]
        ee=[x for x in evictions if layer is None or x['layer']==layer]
        out={'demand_accesses':len(dd),'demand_unique_experts':len({(x['layer'],x['expert']) for x in dd}),
             'ready_hits':sum(x['state_before_acquire']=='ready' for x in dd),
             'inflight_hits':sum(x['state_before_acquire']=='inflight' for x in dd),
             'demand_misses':sum(x['state_before_acquire']=='missing' for x in dd),
             'demand_acquire_ms':sum(x['acquire_wall_ns'] for x in dd)/1e6,
             'demand_transfers':sum(x['kind']=='demand' for x in tt),
             'prefetch_transfers':sum(x['kind']=='prefetch' for x in tt),
             'transfer_unique_experts':len({(x['layer'],x['expert']) for x in tt}),
             'transfer_bytes':len(tt)*EXPERT_BYTES,
             'h2d_stream_ms_sum':sum(x['gpu_stream_ms'] for x in tt),
             'prediction_events':len(pp), 'late_predictions':sum(x['deadline_passed'] for x in pp),
             'prediction_owner_ingest_delay_ms':sum((x['owner_ingest_ns']-x['cpu_ready_ns'])/1e6 for x in pp),
             'predicted_missing_at_owner_ingest':sum(v=='missing' for x in pp for v in x['states_at_owner_ingest'].values()),
             'prediction_deadline_before_start':sum(v=='deadline_before_start' for x in pp for v in x['actions'].values()),
             'merged_predictions':sum(str(v).startswith('merged_') for x in pp for v in x['actions'].values()),
             'prefetch_ready_actual_uses':sum(x['prefetch_origin'] is not None and x['state_before_acquire']=='ready' for x in dd),
             'prefetch_inflight_actual_uses':sum(x['prefetch_origin'] is not None and x['state_before_acquire']=='inflight' for x in dd),
             'prefetch_evicted_before_use':sum(not x['used_before_eviction'] for x in ee) if phase is None else None}
        correct=incorrect=ready=partial=0
        for p in pp:
            truth=native[p['step'],p['target']]
            for expert,action in p['actions'].items():
                expert=int(expert)
                if action=='started':
                    if expert in truth:correct+=1
                    else:incorrect+=1
            gate=p.get('at_gate',{})
            ready+=sum(v=='ready' and int(k) in truth for k,v in gate.items())
            partial+=sum(v=='inflight' and int(k) in truth for k,v in gate.items())
        out.update({'correct_prefetch_started':correct,'incorrect_prefetch_started':incorrect,
                    'predicted_actual_ready_at_gate':ready,'predicted_actual_inflight_at_gate':partial})
        valid=[x for x in timing if phase in (None,'decode') and
               (layer is None or x['target_layer']==layer) and x['clock']['valid'] and
               x['gpu_target_gate_offset_ns'] is not None]
        out['clock_valid_events']=len(valid)
        out['prediction_gate_slack_low_ms_p50']=quantile([
            (x['clock']['origin_low_ns']+x['gpu_target_gate_offset_ns']-x['cpu_id_ready_ns'])/1e6
            for x in valid],.5)
        out['prediction_gate_slack_high_ms_p50']=quantile([
            (x['clock']['origin_high_ns']+x['gpu_target_gate_offset_ns']-x['cpu_id_ready_ns'])/1e6
            for x in valid],.5)
        return out
    base={'stage':stage,'request_id':receipt['request_id'],'policy':receipt['policy'],
          'round':receipt['round'],'decode_forwards':trial['decode_forwards'],
          'request_complete_ms':trial['request_complete_ms'],'decode_ms':trial['decode_ms'],
          'decode_ms_per_token':trial['decode_ms']/trial['decode_forwards'],
          'prefill_ms':trial['prefill_ms'],'tail_drain_ms':trial['tail_drain_ms'],
          'gpu_max_sampled_bytes':trial['sampled_max_device_bytes'],
          'cpu_rss_bytes':trial['memory']['cpu_rss_bytes'],'pinned_master_bytes':trial['pinned_master_bytes']}
    total=dict(base,phase='all',target_layer='all',**metrics(demands))
    phase_rows=[dict(base,phase=p,target_layer='all',**metrics(demands,p)) for p in ('prefill','decode')]
    layer_rows=[dict(base,phase='decode',target_layer=l,**metrics(demands,'decode',l)) for l in range(1,27)]
    return total,phase_rows,layer_rows


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);job=read_json(parser.parse_args().job)
    identity=job['identity'];all_rows=[];phase_rows=[];layer_rows=[]
    for stage,wanted in (('count',100),('timing',30)):
        done=read_json(ROOT/stage/'complete.json')
        paths=sorted((ROOT/stage/'requests').glob('*/complete.json'))
        if not done.get('passed') or done.get('identity')!=identity or done.get('trials')!=wanted or len(paths)!=wanted:
            raise ValueError('Required actual trials are incomplete')
        for path in paths:
            total,phases,layers=per_trial(path.parent,identity,stage)
            all_rows.append(total);phase_rows.extend(phases);layer_rows.extend(layers)
    for stage in ('count','timing'):
        subset=[x for x in all_rows if x['stage']==stage]
        expected=50 if stage=='count' else 5
        if (len({x['request_id'] for x in subset})!=expected or
                any(len([x for x in subset if x['policy']==policy])!=expected*(1 if stage=='count' else 3)
                    for policy in ('demand','prefetch'))):
            raise ValueError('Experiment policy/request balance differs')
    out=ROOT/'report';out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'by_request.csv',all_rows)
    write_csv(out/'by_phase.csv',phase_rows)
    write_csv(out/'by_layer.csv',layer_rows)
    metric_names=('demand_accesses','ready_hits','inflight_hits','demand_misses','demand_transfers',
        'prefetch_transfers','transfer_bytes','correct_prefetch_started','incorrect_prefetch_started',
        'prefetch_evicted_before_use','demand_acquire_ms','request_complete_ms','decode_ms_per_token')
    summary=[]
    for stage in ('count','timing'):
        for policy in ('demand','prefetch'):
            subset=[x for x in all_rows if x['stage']==stage and x['policy']==policy]
            ids=sorted({x['request_id'] for x in subset})
            entry={'stage':stage,'policy':policy,'requests':len(ids),'trials':len(subset)}
            for name in metric_names:
                vals=[statistics.mean(x[name] for x in subset if x['request_id']==rid) for rid in ids]
                entry[name+'_request_mean']=statistics.mean(vals)
            summary.append(entry)
    write_csv(out/'summary.csv',summary)
    paired=[];rng=random.Random(17)
    for stage in ('count','timing'):
        subset=[x for x in all_rows if x['stage']==stage];ids=sorted({x['request_id'] for x in subset})
        for name in ('demand_misses','demand_transfers','prefetch_transfers','transfer_bytes',
                     'demand_acquire_ms','request_complete_ms','decode_ms_per_token'):
            delta=[]
            for rid in ids:
                def avg(policy):return statistics.mean(x[name] for x in subset if x['request_id']==rid and x['policy']==policy)
                delta.append(avg('prefetch')-avg('demand'))
            boot=[statistics.mean(rng.choices(delta,k=len(delta))) for _ in range(2000)]
            paired.append({'stage':stage,'metric':name,'contrast':'prefetch-minus-demand',
                'request_mean':statistics.mean(delta),'ci95_low':quantile(boot,.025),
                'ci95_high':quantile(boot,.975),'requests':len(ids),'draws':2000})
    write_csv(out/'paired_intervals.csv',paired)
    note=('# 13 GB 预测预取与按需加载\n\n'
          '结果来自实际模型执行；逐请求与阶段统计见同目录 CSV。'
          '按请求等权；计数轮和计时轮独立汇总。GPU 13 GB 为采样目标。'
          'prefill 访问为一次专家模块调用中被实际使用的不同专家，decode 访问逐 token 计数。'
          '预测缺失量在缓存 owner 首次处理结果时观察，并非预测线程交付 ID 时的原子快照；两时点间的延迟另有记录。'
          'H2D 流时间可能包含流内排队，不能作为独占带宽或计算重叠证明。\n')
    (out/'说明.md').write_text(note,encoding='utf-8')
    atomic_json(out/'complete.json',{'identity':identity,'passed':True,
        'outputs':{p.name:sha_file(p) for p in out.iterdir() if p.is_file() and p.name!='complete.json'}})


if __name__=='__main__':main()
