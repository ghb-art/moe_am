"""Verify the frozen GSM8K history inputs for the full-trajectory experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file
from .history_common import MODEL_PATH, MODEL_REVISION, RESULTS_ROOT
from .history_v2_budget import v2_budget

OLD=RESULTS_ROOT/'deepseek_history_prediction_v2'
NEW=RESULTS_ROOT/'gsm8k_full_trace_timing_v1'
LIMIT=24<<30


def verify(job):
    from .history_v2_pipeline import validate_inputs
    from .history_prediction import validate_calibration
    from .history_v2_finalize import validate_dataset
    from .joint_collector import verify_official_assets
    start=time.monotonic();lease=job['lease_path'];check_lease(lease)
    root=Path(job['output_dir']).resolve();old=Path(job['source_dir']).resolve();model=Path(job['model_path']).resolve()
    if root!=NEW.resolve() or old!=OLD.resolve() or model!=MODEL_PATH.resolve():
        raise ValueError('Experiment and pinned prior source paths must be exact')
    v2_budget(16<<20,limit_bytes=LIMIT)
    rows=validate_inputs(old,model);rows=[r for r in rows if r['dataset']=='gsm8k']
    if len(rows)!=50:raise ValueError('Previous GSM8K input count is not 50')
    collect=read_json(old/'collect/complete.json');audit=validate_calibration(old)
    if (collect.get('passed') is not True or collect.get('actual_cuda') is not True
        or collect.get('actual_official_checkpoint') is not True or audit.get('route_mode')!='native'):
        raise ValueError('Native actual collection/calibration is missing')
    prior=validate_dataset(old,'gsm8k',sha_file(old/'route_replay_audit.json'))
    if prior.get('mode')!='native':raise ValueError('Previous prediction route mode differs')
    proof=verify_official_assets({'model_key':'deepseek','model_path':str(model),'revision':MODEL_REVISION})
    if proof!=audit.get('official_asset_verification') or proof!=collect.get('official_asset_verification'):
        raise ValueError('Verified pinned model identity differs from the recorded traces')
    identities=[];total_decode=0
    for row in rows:
        check_lease(lease)
        stem='gsm8k_'+hashlib.sha256(row['id'].encode()).hexdigest()[:24]
        metadata=old/'trace_metadata'/(stem+'.json');m=read_json(metadata);raw=old/m['trace_path'];path=raw.resolve()
        if (raw.is_symlink() or not path.is_relative_to(old.resolve()) or not path.is_file()
                or m.get('passed') is not True or m.get('id')!=row['id'] or m.get('dataset')!='gsm8k'
                or m.get('input_ids')!=row['input_ids'] or m.get('document_group')!=row['document_group']
                or m.get('identity')!=collect.get('identity') or sha_file(path)!=m.get('trace_sha256')):
            raise ValueError('Existing native trace identity differs: '+row['id'])
        identities.append({'id':row['id'],'trace_path':str(path),'trace_sha256':m['trace_sha256'],
                           'metadata_path':str(metadata),'metadata_sha256':sha_file(metadata),
                           'n_decode':m['n_decode'],'prompt_length':m['prompt_length'],
                           'document_group':row['document_group']})
        total_decode+=m['n_decode']
    if total_decode!=3200:raise ValueError('Previously committed GSM8K decode count differs')
    chosen=random.Random(17).sample(sorted(r['id'] for r in rows),5)
    record={'passed':True,'schema':'gsm8k-full-trace-precheck-v1','model_revision':MODEL_REVISION,
            'model_proof':proof,'seed':17,'source_dir':str(old),'request_count':len(rows),'decode_tokens':total_decode,
            'requests_sha256':sha_file(old/'requests.jsonl'),'sampling_sha256':sha_file(old/'sampling_audit.json'),
            'collect_sha256':sha_file(old/'collect/complete.json'),
            'calibration_sha256':sha_file(old/'route_replay_audit.json'),
            'previous_evaluation_sha256':sha_file(old/'evaluation/gsm8k/complete.json'),
            'previous_output_sha256':prior['output_sha256'],'traces':identities,'timing_request_ids':chosen,
            'old_route_mode':'native','precheck_seconds':time.monotonic()-start,'recorded_at':now()}
    path=root/'precheck.json'
    if path.exists():
        existing=read_json(path)
        for key in ('model_revision','model_proof','seed','requests_sha256','sampling_sha256','collect_sha256',
                    'calibration_sha256','previous_evaluation_sha256','previous_output_sha256','traces','timing_request_ids'):
            if existing.get(key)!=record[key]:raise ValueError('Existing precheck identity differs: '+key)
        return existing
    check_lease(lease);v2_budget(16<<20,limit_bytes=LIMIT);atomic_json(path,record)
    print(json.dumps({'phase':'precheck_complete','request_count':50,'decode_tokens':total_decode,
                      'timing_request_ids':chosen}),flush=True)
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',required=True,type=Path);args=p.parse_args()
    try:verify(read_json(args.job))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
