"""Summarize the already committed CPU/GPU accuracy events by layer."""
import csv
import gzip
import json
from pathlib import Path

from .common import atomic_json, now
from .cpu_prefetch_accuracy import ROOT, space


def run():
    groups={}
    for marker in (ROOT/'accuracy/requests').glob('*/complete.json'):
        receipt=json.loads(marker.read_text())
        if receipt.get('passed') is not True:raise ValueError('Uncommitted accuracy request')
        with gzip.open(marker.parent/'events.jsonl.gz','rt') as stream:
            for row in map(json.loads,stream):
                key=(row['scope'],row['target_layer'])
                g=groups.setdefault(key,{'scope':key[0],'target_layer':key[1],'events':0,
                    'candidate_different':0,'fallback_different':0,'state_different':0,'top6_different':0,
                    'new_cpu_old_cpu_candidate_different':0,'new_cpu_old_cpu_state_different':0,
                    'new_cpu_old_cpu_top6_different':0,'prior_query_key_max_abs':None})
                g['events']+=1
                for field in ('candidate','fallback','state_sha256'):
                    dest={'candidate':'candidate_different','fallback':'fallback_different',
                          'state_sha256':'state_different'}[field]
                    g[dest]+=row['cpu_'+field]!=row['gpu_'+field]
                g['top6_different']+=set(row['cpu_ids'])!=set(row['gpu_ids'])
                g['new_cpu_old_cpu_candidate_different']+=row['cpu_candidate']!=row['old_cpu_candidate']
                g['new_cpu_old_cpu_state_different']+=row['cpu_state_sha256']!=row['old_cpu_state_sha256']
                g['new_cpu_old_cpu_top6_different']+=set(row['cpu_ids'])!=set(row['old_cpu_ids'])
                diff=row.get('prior_query_key_max_abs')
                if diff is not None:g['prior_query_key_max_abs']=max(diff,g['prior_query_key_max_abs'] or 0.)
    rows=sorted(groups.values(),key=lambda x:(x['scope'],x['target_layer']))
    if len(rows)!=50 or sum(x['events'] for x in rows)!=80000:raise ValueError('Incomplete event grid')
    space(1<<20);dest=ROOT/'accuracy/stage_differences.csv'
    with dest.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    atomic_json(ROOT/'accuracy/stage_differences.json',{'passed':True,'events':80000,
      'query_key_scope':'old same-input CPU/GPU paired replay; fresh raw GPU projection not rerun',
      'logit_scope':'fresh per-event CPU/GPU logits not retained; compare selection/state only',
      'at':now()})
    return rows


if __name__=='__main__':run()
