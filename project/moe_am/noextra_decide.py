"""Evaluate replay and true request comparisons in a guarded CPU worker."""
import argparse
import csv
import json
from pathlib import Path

from .common import BusinessBusy,atomic_json,check_lease,read_json,sha_file
from .noextra_finalize import paired_candidate
from .noextra_audit import ROOT
from .history_v2_budget import v2_budget


def decide(job):
    root=Path(job['output_dir']).resolve();version=job['version'];mode=job['mode']
    if root!=ROOT.resolve() or version not in ('B','C','D') or job.get('result_limit_bytes')!=24<<30:
        raise ValueError('Invalid candidate decision identity')
    check_lease(job['lease_path']);v2_budget(8<<20,limit_bytes=24<<30)
    if mode=='replay':
        folder=root/'benchmark'/('A-'+version);receipt=read_json(folder/'complete.json')
        if not receipt.get('passed') or receipt.get('requests')!=5 or receipt.get('rounds',0)<3:
            raise ValueError('Candidate replay incomplete')
        path=folder/'timing_summary.csv'
        if sha_file(path)!=receipt['outputs']['timing_summary.csv']:raise ValueError('Replay summary changed')
        with path.open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
        values={r['method']:float(r['mean_ms']) for r in rows if r['stage']=='both_token_wall' and r['layer']=='all'}
        if set(values)!={'A',version}:raise ValueError('Missing paired replay timing')
        result={'passed':True,'version':version,'replay_improved':values[version]<values['A'],
                'mean_token_ms':values,'replay_receipt_sha256':sha_file(folder/'complete.json')}
        output=root/'decisions'/(version+'_replay.json')
    elif mode=='request':
        suffix=job.get('trial_set','primary')
        if suffix not in ('primary','repeat1'):raise ValueError('Invalid request trial set')
        folder=root/'request'/version/('run' if suffix=='primary' else 'run_'+suffix)
        ids=read_json(root/'audit.json')['timing_request_ids'];result=paired_candidate(folder,ids)
        result.update(version=version,trial_set=suffix,request_run_rel=str(folder.relative_to(root)))
        output=root/'decisions'/(version+'_request_'+suffix+'.json')
    elif mode=='step':
        from .noextra_step_stats import paired_step
        folder=root/'request'/version/'step'
        ids=read_json(root/'audit.json')['timing_request_ids'];result=paired_step(folder,ids)
        result.update(version=version,request_step_rel=str(folder.relative_to(root)))
        output=root/'decisions'/(version+'_step.json')
    else:raise ValueError('Invalid decision mode')
    output.parent.mkdir(parents=True,exist_ok=True);check_lease(job['lease_path'])
    if output.exists():
        if read_json(output)!=result:raise ValueError('Saved paired decision differs from recomputation')
    else:atomic_json(output,result)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);a=p.parse_args()
    try: print(json.dumps(decide(read_json(a.job)),ensure_ascii=False))
    except BusinessBusy: raise SystemExit(75)


if __name__=='__main__':main()
