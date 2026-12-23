"""Guarded CPU-only, auditable upper bounds for fixed pinned expert replicas.

It reads frozen history and actual timing logs only; no model, CUDA, inference,
new predictions, cache simulation or staging allocation occurs. The bounds
concern recorded decode transfers and are not an estimate of runtime speedup.
"""
from __future__ import annotations
import argparse
import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

from .common import atomic_json, check_lease, digest, now
from .local_single_pipeline import budget

ROOT=Path('/opt/moe/data/results/pinned_hot_trace_audit_v1')
EXECUTION=Path('/opt/moe/data/execution/pinned_hot_trace_audit_v1')
SOURCE=Path('/opt/moe/data/results/deepseek_13gb_demand_overlap_timing_v1')
STAGE='paired_overlap_timing'
MANIFEST=Path('/opt/moe/data/results/deepseek_five_core_comparison_v1/source_manifest.json')
PROJECT=Path('/opt/moe/project')
EXPERT_BYTES=17_301_504


def checked_sha(path,lease):
    check_lease(lease);path=Path(path)
    if path.is_symlink() or not path.is_file():raise ValueError('Unsafe/missing source '+str(path))
    h=hashlib.sha256();total=0
    with path.open('rb') as stream:
        while True:
            block=stream.read(1<<20)
            if not block:break
            h.update(block);total+=len(block)
            if total%(16<<20)==0:check_lease(lease)
    return h.hexdigest()


def verify_manifest_bindings(manifest,inputs):
    """Every trace/metadata path read must be among the SHA-verified inputs."""
    traces=manifest.get('traces') if isinstance(manifest,dict) else None
    if not isinstance(traces,list) or len(traces)!=50 or not isinstance(inputs,dict):
        raise ValueError('Expected 50 individually bound trace records')
    seen=set()
    for record in traces:
        if not isinstance(record,dict):raise ValueError('Invalid trace record')
        for name,digest_name in (('trace_path','trace_sha256'),('metadata_path','metadata_sha256')):
            path=record.get(name);expected=record.get(digest_name)
            if (not isinstance(path,str) or not Path(path).is_absolute() or not isinstance(expected,str)
                    or len(expected)!=64 or inputs.get(path)!=expected):
                raise ValueError('Manifest path/hash not bound to verified timing inputs')
        if record['trace_path'] in seen:raise ValueError('Duplicate trace path')
        seen.add(record['trace_path'])
    return True


def verify_sources(lease):
    """Recheck all frozen identities and complete 40-trial receipts."""
    config_path=SOURCE/'run_config.json';config=json.loads(config_path.read_text())
    identity=config.get('identity')
    if digest({k:v for k,v in config.items() if k!='identity'})!=identity:
        raise ValueError('Frozen timing identity differs')
    sources=config.get('sources');inputs=config.get('inputs')
    if not isinstance(sources,dict) or not isinstance(inputs,dict):raise ValueError('Incomplete frozen provenance')
    for name,expected in sorted(sources.items()):
        for path in (PROJECT/name,SOURCE/'source_snapshot'/name):
            if checked_sha(path,lease)!=expected:raise ValueError('Timing source hash differs: '+str(path))
    for name,expected in sorted(inputs.items()):
        if checked_sha(name,lease)!=expected:raise ValueError('Timing input hash differs: '+name)
    receipt_path=SOURCE/'receipts'/(STAGE+'.json');receipt=json.loads(receipt_path.read_text())
    if receipt.get('passed') is not True or receipt.get('identity')!=identity or receipt.get('stage')!=STAGE:
        raise ValueError('Timing worker receipt differs')
    outputs=receipt.get('outputs')
    if not isinstance(outputs,dict) or not outputs:raise ValueError('Timing receipt lacks outputs')
    for name,expected in sorted(outputs.items()):
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe timing output')
        if checked_sha(SOURCE/relative,lease)!=expected:raise ValueError('Timing output hash differs: '+name)
    marker_path=SOURCE/'stages'/(STAGE+'.json');marker=json.loads(marker_path.read_text())
    if (marker.get('passed') is not True or marker.get('identity')!=identity or marker.get('stage')!=STAGE
            or marker.get('worker_receipt_sha256')!=checked_sha(receipt_path,lease)):
        raise ValueError('Timing controller stage differs')
    summary_path=SOURCE/STAGE/'summary.json';summary=json.loads(summary_path.read_text())
    if (summary.get('passed') is not True or summary.get('identity')!=identity
            or summary.get('scope_tag')!='formal_full_requests' or summary.get('trial_count')!=40
            or not isinstance(summary.get('trials'),list) or len(summary['trials'])!=40):
        raise ValueError('Timing stage is not the complete 40-trial experiment')
    if inputs.get(str(MANIFEST))!=checked_sha(MANIFEST,lease):raise ValueError('History manifest not bound')
    manifest=json.loads(MANIFEST.read_text())
    if manifest.get('passed') is not True or manifest.get('request_count')!=50:
        raise ValueError('Fifty-request original history required')
    verify_manifest_bindings(manifest,inputs)
    return config,summary,manifest,{'timing_identity':identity,
        'timing_run_config_sha256':checked_sha(config_path,lease),
        'timing_stage_sha256':checked_sha(marker_path,lease),
        'timing_worker_receipt_sha256':checked_sha(receipt_path,lease),
        'timing_summary_sha256':checked_sha(summary_path,lease),
        'history_manifest_sha256':checked_sha(MANIFEST,lease),
        'frozen_sources_sha256':sources,'frozen_inputs_sha256':inputs,
        'verified_worker_outputs_sha256':outputs}


def select_training(records,eval_ids):
    """Hold out every evaluation request and its entire document group."""
    if (not isinstance(records,list) or not isinstance(eval_ids,list) or len(eval_ids)!=5
            or len(set(eval_ids))!=5):raise ValueError('Expected five distinct evaluation requests')
    byid={r.get('id'):r for r in records}
    if len(byid)!=len(records) or any(i not in byid for i in eval_ids):raise ValueError('History identities differ')
    if any(not isinstance(r.get('document_group'),str) or not r['document_group'] for r in records):
        raise ValueError('Document groups missing')
    held={byid[i]['document_group'] for i in eval_ids}
    train=[r for r in records if r['id'] not in eval_ids and r['document_group'] not in held]
    excluded=[r for r in records if r not in train]
    if not train:raise ValueError('No independent historical requests')
    return train,excluded


def read_native_ids(path,lease):
    """Read only bounded expert-ID field from a validated safetensors trace."""
    check_lease(lease);path=Path(path)
    if path.is_symlink() or not path.is_file():raise ValueError('Unsafe trace')
    with path.open('rb') as stream:
        raw=stream.read(8)
        if len(raw)!=8:raise ValueError('Truncated safetensors header')
        length=struct.unpack('<Q',raw)[0]
        if not 2<=length<=1<<20:raise ValueError('Unexpected safetensors header length')
        header=json.loads(stream.read(length));item=header.get('expert_ids',{})
        shape=item.get('shape');offsets=item.get('data_offsets')
        if (item.get('dtype')!='I64' or not isinstance(shape,list) or len(shape)!=3
                or type(shape[0]) is not int or not 0<=shape[0]<=64 or shape[1:]!=[26,6]
                or not isinstance(offsets,list) or len(offsets)!=2
                or any(type(x) is not int for x in offsets) or offsets[0]<0
                or offsets[1]-offsets[0]!=shape[0]*26*6*8):raise ValueError('Unexpected expert-ID geometry')
        stream.seek(8+length+offsets[0]);raw=stream.read(offsets[1]-offsets[0])
    if len(raw)!=offsets[1]-offsets[0]:raise ValueError('Truncated expert IDs')
    values=[x[0] for x in struct.iter_unpack('<q',raw)]
    if any(x<0 or x>=64 for x in values):raise ValueError('Expert ID outside model registry')
    result=[[values[s*156+l*6:s*156+l*6+6] for l in range(26)] for s in range(shape[0])]
    if any(len(set(ids))!=6 for step in result for ids in step):raise ValueError('Duplicate Top6 IDs')
    return result


def make_hotsets(counts):
    ordered=sorted(counts,key=lambda key:(-counts[key],key[0],key[1]))
    if len(ordered)<32:raise ValueError('Not enough distinct historical experts')
    return {k:set(ordered[:k]) for k in (16,32)}


def analyze_trial(data,hotsets):
    """Compute known predicted-copy coverage and loose per-trial bounds."""
    n=data.get('decode_forwards');events=data.get('prediction_events');stats=data.get('decode_expert_demand')
    if (type(n) is not int or not 0<n<=64 or not isinstance(events,list) or not isinstance(stats,dict)):
        raise ValueError('Invalid trial')
    misses,starts=stats.get('demand_misses'),stats.get('prefetch_started')
    if any(type(x) is not int or x<0 for x in (misses,starts)):raise ValueError('Invalid transfer count')
    native=collections.Counter();pred=collections.Counter();coords=set();skips=0
    for event in events:
        step,layer=event.get('step'),event.get('layer');ids=event.get('native_ids')
        if (type(step) is not int or not 0<=step<n or type(layer) is not int or not 2<=layer<=26
                or (step,layer) in coords or not isinstance(ids,list) or len(ids)!=6
                or any(type(x) is not int or not 0<=x<64 for x in ids) or len(set(ids))!=6):
            raise ValueError('Invalid real Gate event')
        coords.add((step,layer));native.update((layer,x) for x in ids)
        actions=event.get('actions');choices=event.get('chosen_nonresident');predicted=event.get('predicted_ids')
        if (not isinstance(actions,list) or len(actions)>1 or not isinstance(choices,list)
                or len(choices)!=len(actions) or not isinstance(predicted,list) or len(predicted)!=6
                or any(type(x) is not int or not 0<=x<64 for x in predicted) or len(set(predicted))!=6):
            raise ValueError('Invalid predicted actions or Top6')
        for choice,action in zip(choices,actions):
            if (not isinstance(action,dict) or type(action.get('expert')) is not int
                    or not 0<=action['expert']<64 or action['expert']!=choice or choice not in predicted
                    or type(action.get('started')) is not bool
                    or action.get('status') not in ('started_not_proven_complete','skipped')
                    or (action['status']=='started_not_proven_complete')!=action['started']):
                raise ValueError('Invalid predicted action')
            if action['started']:pred[(layer,action['expert'])]+=1
            else:skips+=1
    if (len(coords)!=25*n or sum(pred.values())!=starts or stats.get('prefetch_skipped')!=skips
            or type(stats.get('demand_hits')) is not int or stats['demand_hits']<0
            or stats['demand_hits']+misses!=26*6*n):
        raise ValueError('Recorded prediction/copy counts differ')
    values={}
    for k,hot in hotsets.items():
        if (type(k) is not int or not isinstance(hot,set) or len(hot)!=k
                or any(not isinstance(key,tuple) or len(key)!=2
                       or type(key[0]) is not int or not 1<=key[0]<=26
                       or type(key[1]) is not int or not 0<=key[1]<64 for key in hot)):
            raise ValueError('Invalid fixed hot set')
        predicted=sum(pred[x] for x in hot);observed_native=sum(native[x] for x in hot)
        unknown_l1=min(6,sum(layer==1 for layer,_ in hot))*n
        upper=min(misses,observed_native+unknown_l1)+predicted
        values[k]={'known_predicted_hot_copies':predicted,'observed_native_hot_activations':observed_native,
                   'unknown_layer1_activation_upper':unknown_l1,'total_hot_copy_upper':upper}
    return {'decode_steps':n,'demand_copies':misses,'predicted_copies':starts,
            'total_copies':misses+starts,'by_hotset':values,'native':native,'pred':pred}


def hindsight_upper(rows,k):
    """Loose best fixed set in-sample; even this is not measured new performance."""
    if type(k) is not int or k<1 or not rows:raise ValueError('Invalid hindsight bound')
    weights=collections.Counter();steps=0;den=0
    for row in rows:
        weights.update(row['native']);weights.update(row['pred'])
        steps+=row['decode_steps'];den+=row['total_copies']
    sorted_weights=sorted(weights.values(),reverse=True)
    # Layer 1 IDs are not recorded by the timing events. For each chosen
    # layer-1 expert, assume it appears once in every token; at most six
    # different experts per token. This intentionally overstates coverage.
    raw=max(sum(sorted_weights[:k-i])+i*steps for i in range(min(k,6)+1))
    return min(raw,den),den


def _write_csv(path,rows):
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name,dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8',newline='') as out:
            writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            out.flush();os.fsync(out.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def run(lease):
    if not lease:raise ValueError('Guarded CPU lease is required')
    check_lease(lease);budget(8<<20,execution=EXECUTION)
    if (ROOT/'complete.json').exists() or (ROOT/'summary.json').exists():
        raise FileExistsError('Preserve the previous audit; do not overwrite')
    config,summary,manifest,provenance=verify_sources(lease)
    eval_ids=manifest.get('timing_request_ids');records=manifest.get('traces')
    if len(records)!=50:raise ValueError('Expected fifty source traces')
    train,excluded=select_training(records,eval_ids);training_counts=collections.Counter()
    for record in train:
        for layer_ids in read_native_ids(record['trace_path'],lease):
            for layer,experts in enumerate(layer_ids,1):training_counts.update((layer,x) for x in experts)
    hotsets=make_hotsets(training_counts)
    selected=[];seen=set();trial_sources=[]
    for item in summary['trials']:
        job=item.get('job',{})
        if job.get('policy')!='segmented_local1_on':continue
        rid,round_no=job.get('request_id'),job.get('round')
        if rid not in eval_ids or type(round_no) is not int or not 0<=round_no<4 or (rid,round_no) in seen:
            raise ValueError('Evaluation trial identity differs')
        seen.add((rid,round_no));marker=SOURCE/item['receipt']
        if checked_sha(marker,lease)!=item.get('receipt_sha256'):raise ValueError('Trial marker differs')
        receipt=json.loads(marker.read_text());path=marker.parent/'trial.json';actual=checked_sha(path,lease)
        if (receipt.get('passed') is not True or receipt.get('identity')!=config['identity']
                or receipt.get('job')!=job or receipt.get('trial_sha256')!=actual):
            raise ValueError('Trial identity or payload differs')
        data=json.loads(path.read_text());row=analyze_trial(data,hotsets)
        if data.get('job')!=job or data.get('tokens_equal_saved') is not True:
            raise ValueError('Recorded generated output not validated')
        row['request_id']=rid;row['round']=round_no;selected.append(row)
        trial_sources.append({'job':job,'receipt':str(marker),'receipt_sha256':item['receipt_sha256'],
                              'trial':str(path),'trial_sha256':actual})
    if seen!={(rid,i) for rid in eval_ids for i in range(4)}:
        raise ValueError('Need 5 requests x 4 actual overlap-on rounds')
    totals={};trial_rows=[];request_rows=[]
    for k in (16,32):
        total=sum(r['total_copies'] for r in selected);pred=sum(r['predicted_copies'] for r in selected)
        known=sum(r['by_hotset'][k]['known_predicted_hot_copies'] for r in selected)
        upper=sum(r['by_hotset'][k]['total_hot_copy_upper'] for r in selected)
        hindsight,_=hindsight_upper(selected,k)
        totals[str(k)]={'known_predicted_hot_copies':known,'predicted_copies':pred,'total_copies':total,
            'known_predicted_share_percent':100*known/pred if pred else None,
            'known_share_of_all_recorded_copies_percent':100*known/total if total else None,
            'fixed_hot_copy_upper':upper,'fixed_hot_upper_percent':100*upper/total if total else None,
            'hindsight_copy_upper':hindsight,'hindsight_upper_percent':100*hindsight/total if total else None}
        for row in selected:
            x=row['by_hotset'][k];trial_rows.append({'hot_experts':k,'request_id':row['request_id'],
                'round':row['round'],'decode_steps':row['decode_steps'],'demand_copies':row['demand_copies'],
                'predicted_copies':row['predicted_copies'],'total_copies':row['total_copies'],**x})
        for rid in eval_ids:
            subset=[r for r in selected if r['request_id']==rid];known_r=sum(r['by_hotset'][k]['known_predicted_hot_copies'] for r in subset)
            p=sum(r['predicted_copies'] for r in subset);total_r=sum(r['total_copies'] for r in subset)
            request_rows.append({'hot_experts':k,'request_id':rid,'rounds':len(subset),'demand_copies':sum(r['demand_copies'] for r in subset),
                'predicted_copies':p,'total_copies':total_r,'known_predicted_hot_copies':known_r,
                'known_predicted_share_percent':100*known_r/p if p else None,
                'fixed_hot_copy_upper':sum(r['by_hotset'][k]['total_hot_copy_upper'] for r in subset)})
    check_lease(lease);budget(8<<20,execution=EXECUTION);ROOT.mkdir(parents=True,exist_ok=True)
    trial_path=ROOT/'per_trial.csv';request_path=ROOT/'per_request.csv'
    _write_csv(trial_path,trial_rows);_write_csv(request_path,request_rows)
    result={'passed':True,'created_at':now(),'experiment':'pinned_hot_trace_audit_v1','provenance':provenance,
        'selection':{'rule':'top global native expert activation counts in previous non-evaluation documents; ties by layer then expert ID',
            'historical_ids':[x['id'] for x in train],'excluded_ids':[x['id'] for x in excluded],
            'evaluation_ids':eval_ids,'excluded_document_groups':sorted({x['document_group'] for x in excluded}),
            'hotsets':{str(k):[{'layer':layer,'expert':expert,'training_activations':training_counts[(layer,expert)]}
                                  for layer,expert in sorted(hotsets[k],key=lambda x:(-training_counts[x],x))] for k in hotsets}},
        'trial_sources':trial_sources,'totals':totals,'trial_count':len(selected),'request_count':len(eval_ids),
        'expert_bytes':EXPERT_BYTES,'additional_pinned_bytes':{'16':16*EXPERT_BYTES,'32':32*EXPERT_BYTES},
        'assumptions':['Only decode transfer events in the old overlap-on arm, not prefill.',
            'Old demand-miss expert identities were not recorded; native Gate selections bound possible demand copies.',
            'Layers 2-26 use actual saved Gate-event IDs. Layer 1 is unknown: each selected expert is assumed active once every token, at most six layer-1 experts per token.',
            'Every selected native activation is optimistically assumed to cause a demand transfer; counts can overestimate actual misses.',
            'Hindsight bound uses all evaluation events to select an unrealistically optimal fixed set and is not an available online method.',
            'Bounds describe old events, not a guarantee for a changed transport or cache trajectory.',
            'Four rounds per request are repeated measurements, not independent requests.'],
        'hardware_scope':'No GPU execution or pinned-memory allocation in this audit.'}
    atomic_json(ROOT/'summary.json',result)
    lines=['# 历史轨迹中的 pinned 专家覆盖上界','',
        f"训练请求 {len(train)} 条；排除 {len(excluded)} 条同源或待测请求。实际统计 {len(eval_ids)} 请求、每请求 4 轮。",'',
        '| 固定 pinned 专家数 | 已知热点预测传输 | 预测传输覆盖 | 全部传输已知覆盖 | 固定热点宽松上界 | 事后最优宽松上界 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for k in ('16','32'):
        t=totals[k];lines.append(f"| {k} | {t['known_predicted_hot_copies']} | {t['known_predicted_share_percent']:.2f}% | {t['known_share_of_all_recorded_copies_percent']:.2f}% | {t['fixed_hot_upper_percent']:.2f}% | {t['hindsight_upper_percent']:.2f}% |")
    lines.extend(['','上界假设选中专家的每次真实 Gate 激活都触发需求 miss；第 1 层按每个选中专家每步最多一次估算，故有意高估。需求 miss 未记录逐专家身份，不能给出实际总命中率。',
        '上述覆盖只描述旧请求的 decode 权重传输，修改 pinned 路径可能改变调度和缓存演化；结果不能换算成推理延迟收益。',
        '各请求的四轮是重复测量，逐轮和逐请求数据见 CSV；来源、SHA 与完整假设见 summary.json。'])
    (ROOT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    check_lease(lease);files=('summary.json','per_trial.csv','per_request.csv','summary.md')
    outputs={name:checked_sha(ROOT/name,lease) for name in files}
    atomic_json(ROOT/'complete.json',{'passed':True,'created_at':now(),
        'worker_sha256':checked_sha(PROJECT/'moe_am/pinned_hot_trace_audit.py',lease),'outputs':outputs})
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lease-path',required=True)
    args=parser.parse_args();run(args.lease_path)

if __name__=='__main__':main()
