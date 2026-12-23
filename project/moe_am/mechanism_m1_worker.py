"""Re-run the frozen gamma-only M1 path with per-request receipts."""
import argparse
import gzip
import json
from pathlib import Path

from .common import atomic_json,check_lease,digest,now,read_json,sha_file

ROOT=Path('/opt/moe/data/results/deepseek_mechanism_comparison_v1')
OLD=Path('/opt/moe/data/results/deepseek_local_split_v1')
PRIOR=Path('/opt/moe/data/results/deepseek_gamma_async_system_v1')


def old_events(rid):
    path=OLD/'accuracy'/'requests'/digest(rid)[:24]/'joint.events.jsonl.gz'
    receipt=read_json(path.parent/'complete.json')
    if not receipt.get('passed') or receipt['request_id']!=rid or sha_file(path)!=receipt['outputs'][path.name]:
        raise ValueError('Prior joint events changed')
    refs={}
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        for text in stream:
            row=json.loads(text);layer=row['target_layer']
            if layer<2:continue
            key=(row['decode_step'],layer)
            if key in refs or row['attention']['candidate']!=row['ffn']['candidate']:
                raise ValueError('Duplicate or unpaired previous M1 event')
            refs[key]=row
    if len(refs)!=1600:raise ValueError('Prior event coverage differs')
    return path,refs


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);args=p.parse_args()
    job=read_json(args.job);config=read_json(ROOT/'m1_reproduce/config.json')
    if job['identity']!=config['identity']:raise ValueError('M1 job identity differs')
    for name,wanted in config['source_sha256'].items():
        if sha_file(name)!=wanted:raise ValueError('Frozen M1 source changed: '+name)
    check_lease(job['lease_path'])
    from .gamma_fullgpu_tail_v1 import _build
    from .gamma_async_experiment import _full_reference
    from .gamma_gc_worker_v1 import replay,cleanup
    from .five_core_evaluation import load_request_record
    records,_,ctx,setup=_build(job)
    if len(records)!=50:raise ValueError('50 GSM8K records required')
    atomic_json(ROOT/'m1_reproduce/setup.json',setup)
    replay.method='B-S';receipts=[]
    for i,record in enumerate(records):
        check_lease(job['lease_path']);rid=record['id']
        path,old=old_events(rid);dest=ROOT/'m1_reproduce/requests'/(digest(rid)[:24]+'.json')
        if dest.exists():
            rec=read_json(dest)
            if (not rec.get('passed') or rec.get('identity')!=config['identity'] or rec.get('request_id')!=rid
                    or rec.get('old_events_sha256')!=sha_file(path) or rec.get('trace_sha256')!=sha_file(record['trace_file'])
                    or rec.get('events')!=1600):raise ValueError('Resume receipt changed')
            receipts.append(rec);continue
        trace=load_request_record(record);refs=_full_reference(PRIOR,rid)['gpu']
        # The existing independent GPU reference must itself be identical to
        # the frozen joint experiment for every candidate, state and Top-6.
        if set(old)!=set(refs):raise ValueError('Different event sets in old references')
        for key,prior in refs.items():
            joint=old[key]
            if (prior['candidate']!=joint['attention']['candidate']
                    or prior['fallback_reason']!=joint['global_fallback_reason']
                    or prior['predicted_state_sha256']!=joint['predicted_state_sha256']
                    or set(prior['predicted_experts'])!=set(joint['predicted_ids'])):
                raise ValueError('Previous references differ: '+str((rid,key)))
        receipt,rows=replay(ctx,record,trace,refs,None);cleanup(ctx)
        if len(rows)!=1600:raise ValueError('New M1 request event count differs')
        rec={'passed':True,'identity':config['identity'],'request_id':rid,'events':len(rows),
             'trace_sha256':receipt['trace_sha256'],'old_events_sha256':sha_file(path),
             'new_events_digest':receipt['events_digest'],'completed_at':now()}
        dest.parent.mkdir(parents=True,exist_ok=True);atomic_json(dest,rec);receipts.append(rec)
        print(json.dumps({'requests_complete':i+1,'total':50,'request_id':rid}),flush=True)
    if len(receipts)!=50 or sum(r['events'] for r in receipts)!=80000:raise ValueError('M1 coverage incomplete')
    atomic_json(ROOT/'m1_reproduce/complete.json',{'passed':True,'identity':config['identity'],
        'requests':50,'events':80000,'per_event_candidate_fallback_state_top6_identical':True,
        'request_receipts':{r['request_id']:sha_file(ROOT/'m1_reproduce/requests'/(digest(r['request_id'])[:24]+'.json')) for r in receipts},
        'completed_at':now()})


if __name__=='__main__':main()
