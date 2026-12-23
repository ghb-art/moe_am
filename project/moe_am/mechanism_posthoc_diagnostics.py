"""Read-only event-level diagnostics of completed mechanism comparisons."""
import json
from collections import Counter,defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from .common import atomic_json,check_lease,digest,now,read_json,sha_file

ROOT=Path('/opt/moe/data/results/deepseek_mechanism_comparison_v1')
METHODS=('M1','M2H2','M2H4','M3','M4')


def candidate(metadata):
    if metadata.get('fallback')=='M1':return (metadata.get('m1') or {}).get('candidate')
    return metadata.get('candidate')


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--lease',required=True);args=parser.parse_args()
    done=read_json(ROOT/'accuracy/complete.json')
    if not done.get('passed') or done.get('requests')!=50:raise ValueError('Complete accuracy required')
    totals={m:Counter() for m in METHODS[1:]};requests={};n=0
    for rid,wanted in sorted(done['receipts_sha256'].items()):
        check_lease(args.lease);directory=ROOT/'accuracy/requests'/digest(rid)[:24]
        receipt=directory/'complete.json';record=read_json(receipt);path=directory/'events.parquet'
        if sha_file(receipt)!=wanted or sha_file(path)!=record['events_sha256']:raise ValueError('Input receipt changed')
        f=pq.ParquetFile(path);by_method={}
        for i in range(f.num_row_groups):
            table=f.read_row_group(i,columns=['method','decode_step','target_layer','metadata_json','recall_at_6',
                'exact_set','predicted_state_sha256','predicted_ids','a_centered_rmse','m_centered_rmse','sum_centered_rmse'])
            method=table.column('method')[0].as_py()
            if method in METHODS:
                if method in by_method:raise ValueError('Repeated method row group')
                by_method[method]=table.to_pylist()
        if set(by_method)!=set(METHODS) or any(len(v)!=1600 for v in by_method.values()):
            raise ValueError('Incomplete per-method request')
        sums={m:Counter() for m in METHODS[1:]}
        for rows in zip(*(by_method[m] for m in METHODS)):
            reference=rows[0];key=(reference['decode_step'],reference['target_layer'])
            if any((r['decode_step'],r['target_layer'])!=key for r in rows):raise ValueError('Unpaired event')
            if key[0]==0:continue
            base_meta=json.loads(reference['metadata_json']);base_candidate=candidate(base_meta)
            for method,row in zip(METHODS[1:],rows[1:]):
                counts=sums[method];counts['events']+=1
                delta=round(6*(row['recall_at_6']-reference['recall_at_6']))
                counts['recall_better' if delta>0 else 'recall_worse' if delta<0 else 'recall_equal']+=1
                edelta=int(row['exact_set'])-int(reference['exact_set'])
                counts['exact_better' if edelta>0 else 'exact_worse' if edelta<0 else 'exact_equal']+=1
                meta=json.loads(row['metadata_json'])
                if meta.get('fallback') is not None:counts['fallback']+=1
                if method.startswith('M2'):
                    same=candidate(meta)==base_candidate
                    counts['candidate_same' if same else 'candidate_changed']+=1
                    if same and (row['predicted_state_sha256']!=reference['predicted_state_sha256'] or
                                 set(row['predicted_ids'])!=set(reference['predicted_ids'])):
                        counts['same_candidate_state_or_id_mismatch']+=1
                    if not same:
                        counts['changed_recall_better' if delta>0 else 'changed_recall_worse' if delta<0 else 'changed_recall_equal']+=1
                        counts['changed_recall_delta_sixths']+=delta
        for method,c in sums.items():totals[method].update(c)
        requests[rid]={m:dict(v) for m,v in sums.items()};n+=1
        if n%10==0:print('diagnosed_requests',n,flush=True)
    if n!=50 or any(c['events']!=78750 for c in totals.values()):raise ValueError('Coverage incomplete')
    out={'passed':True,'accuracy_sha256':sha_file(ROOT/'accuracy/complete.json'),
         'source_sha256':sha_file(__file__),'counts':{m:dict(c) for m,c in totals.items()},
         'per_request':requests,'completed_at':now(),
         'scope':'post-hoc paired event counts; events within the same request are not independent'}
    dest=ROOT/'posthoc_20261102/event_diagnostics.json';dest.parent.mkdir(parents=True,exist_ok=True);atomic_json(dest,out)
    print(json.dumps({'passed':True,'requests':n,'output':str(dest),'sha256':sha_file(dest)}),flush=True)


if __name__=='__main__':main()
