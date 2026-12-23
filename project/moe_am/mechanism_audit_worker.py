"""Read-only verification of the source trajectories for the new experiment."""
import argparse
import json
from collections import Counter
from pathlib import Path

from safetensors import safe_open

from .common import atomic_json, check_lease, now, read_json, sha_file
from .history_capture_v2 import checked_trace,trace_stem

ROOT=Path('/opt/moe/data/results/deepseek_mechanism_comparison_v1')
V2=Path('/opt/moe/data/results/deepseek_history_prediction_v2')
SPLIT=Path('/opt/moe/data/results/deepseek_local_split_v1')
REV='604d5664dddd88a0433dbae533b7fe9472482de0'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--lease',required=True);args=parser.parse_args()
    check_lease(args.lease)
    config=read_json(V2/'run_config.json');capture=read_json(V2/'collect/complete.json')
    if config['revision']!=REV or sha_file(V2/'requests.jsonl')!=config['requests_sha256']:
        raise ValueError('Model revision or request file changed')
    from .local_split_prediction import verify,complete
    old=verify()
    if complete('reproduce') is None or complete('accuracy') is None:
        raise ValueError('Prior M1 reproduction or accuracy receipt absent')
    identity=capture['identity']
    requests=[json.loads(line) for line in (V2/'requests.jsonl').read_text().splitlines() if line]
    if Counter(x['dataset'] for x in requests)!=Counter({'gsm8k':50,'c4':200}):
        raise ValueError('Unexpected source request counts')
    records=[]
    for i,row in enumerate(requests):
        check_lease(args.lease)
        meta=checked_trace(V2,row,identity)
        if meta is None:raise ValueError('Missing trace: '+row['id'])
        path=V2/meta['trace_path']; n=meta['n_decode']
        with safe_open(str(path),framework='pt',device='cpu') as handle:
            keys=set(handle.keys())
            for key,tail in [('a',(27,2048)),('ffn',(27,2048)),('router_residual',(26,2048)),('expert_ids',(26,6))]:
                if key not in keys or tuple(handle.get_slice(key).get_shape())!=(n,*tail):
                    raise ValueError('Trace geometry differs: '+row['id']+' '+key)
        if row['dataset']=='gsm8k' and n!=64:raise ValueError('Unexpected GSM8K decode count')
        mp=V2/'trace_metadata'/(trace_stem(row)+'.json')
        records.append({'dataset':row['dataset'],'id':row['id'],'document_group':row['document_group'],
                        'trace_path':str(path),'trace_sha256':meta['trace_sha256'],
                        'metadata_path':str(mp),'metadata_sha256':sha_file(mp),'n_decode':n})
        if (i+1)%25==0:print(json.dumps({'verified_traces':i+1,'total':len(requests)}),flush=True)
    counts=Counter();steps=Counter()
    for x in records:counts[x['dataset']]+=1;steps[x['dataset']]+=x['n_decode']
    if steps['gsm8k']!=3200:raise ValueError('Unexpected GSM8K event count')
    output={'passed':True,'revision':REV,'updated_at':now(),'counts':dict(counts),'decode_steps':dict(steps),
        'm1_previous_identity':old['identity'],'previous_reproduce_sha256':sha_file(SPLIT/'reproduce/complete.json'),
        'previous_accuracy_sha256':sha_file(SPLIT/'accuracy/complete.json'),
        'requests_sha256':sha_file(V2/'requests.jsonl'),'capture_receipt_sha256':sha_file(V2/'collect/complete.json'),
        'records':records,'warning':'Previous M1 receipt is provenance only; new-run 80,000-event reproduction remains required.'}
    path=ROOT/'audit'/'trace_manifest.json';path.parent.mkdir(parents=True,exist_ok=True);atomic_json(path,output)
    print(json.dumps({'passed':True,'manifest_sha256':sha_file(path),'counts':dict(counts),'decode_steps':dict(steps)}),flush=True)


if __name__=='__main__':main()
