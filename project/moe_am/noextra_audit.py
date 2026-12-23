"""Verify the previous experiment and recover the fixed real-request inputs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from .common import atomic_json,check_lease,now,read_json,sha_file
from .full_trace_precheck import NEW as PREVIOUS,OLD,LIMIT,verify
from .history_common import MODEL_PATH,MODEL_REVISION
from .history_v2_budget import v2_budget
from .noextra_inputs import prepare

ROOT=Path('/opt/moe/data/results/local_cross_layer_noextra_v1')


def audit(job):
    root=Path(job['output_dir']).resolve()
    if root!=ROOT.resolve() or Path(job['source_dir']).resolve()!=OLD.resolve() or Path(job['model_path']).resolve()!=MODEL_PATH.resolve():
        raise ValueError('Wrong experiment or source path')
    if job.get('result_limit_bytes')!=LIMIT or job.get('revision')!=MODEL_REVISION:
        raise ValueError('Wrong pinned revision or result budget')
    check_lease(job['lease_path']);v2_budget(32<<20,limit_bytes=LIMIT)
    if not (PREVIOUS/'precheck.json').is_file():
        raise ValueError('Previous precheck is missing; old result directory must remain read-only')
    pre=verify(dict(job,output_dir=str(PREVIOUS.resolve())))
    a=Path('/opt/moe/data/results/local_cross_layer_optimized_v1')
    prev=read_json(a/'complete.json');conf=read_json(a/'run_config.json')
    if not prev.get('passed') or prev.get('requests_accuracy')!=50 or prev.get('request_trials')!=45:
        raise ValueError('Prior completed A experiment required')
    for name,wanted in prev.get('outputs',{}).items():
        check_lease(job['lease_path'])
        if Path(name).name!=name or sha_file(a/name)!=wanted:raise ValueError('Previous result SHA mismatch: '+name)
    if len(prev.get('outputs',{}))<10:raise ValueError('Prior output inventory is incomplete')
    snapshot=root/'source_snapshot';manifest=read_json(snapshot/'manifest.json')
    if manifest.get('previous_source_mismatches'):raise ValueError('Original snapshot source mismatch')
    for entry in manifest['files']:
        check_lease(job['lease_path']);rel=Path(entry['path'])
        if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe snapshot path')
        if sha_file(snapshot/'files'/rel)!=entry['sha256']:raise ValueError('Snapshot source corrupted: '+str(rel))
    for name,wanted in conf['sources'].items():
        path=Path('/opt/moe/project/moe_am')/name
        if sha_file(path)!=wanted or sha_file(snapshot/'files/moe_am'/name)!=wanted:
            raise ValueError('Frozen A source differs: '+name)
    inputs=prepare(job)
    result={'passed':True,'recorded_at':now(),'model_revision':MODEL_REVISION,
      'previous_run_config_sha256':sha_file(a/'run_config.json'),'previous_complete_sha256':sha_file(a/'complete.json'),
      'previous_source_snapshot_sha256':sha_file(snapshot/'manifest.json'),'precheck_sha256':sha_file(PREVIOUS/'precheck.json'),
      'source_requests_sha256':pre['requests_sha256'],'trace_count':pre['request_count'],
      'decode_tokens':pre['decode_tokens'],'timing_request_ids':pre['timing_request_ids'],
      'original_inputs_receipt_sha256':sha_file(root/'inputs/complete.json'),'original_inputs_sha256':inputs['inputs_sha256'],
      'route_mode':pre['old_route_mode'],'base_image':conf['base_image'],'result_limit_bytes':LIMIT}
    path=root/'audit.json'
    if path.exists():
        previous=read_json(path)
        for key,value in result.items():
            if key!='recorded_at' and previous.get(key)!=value:raise ValueError('Audit identity changed: '+key)
        return previous
    check_lease(job['lease_path']);atomic_json(path,result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);a=p.parse_args()
    print(json.dumps(audit(read_json(a.job)),ensure_ascii=False))


if __name__=='__main__':main()
