"""GPU-guarded evaluator for a single v2 history dataset."""
import argparse
import json
from pathlib import Path

from .common import BusinessBusy, check_lease, read_json, sha_file
from .history_common import MODEL_REVISION
from .history_v2_budget import DEFAULT_LIMIT


def evaluate(job):
    import torch
    from safetensors.torch import load_file
    from .history_capture_v2 import GateBank, checked_trace, load_rows, runtime_precision, verify_official_assets
    from .history_v2_evaluation import COUNTS, evaluate_dataset
    root=Path(job['output_dir']).resolve();dataset=job['dataset'];lease=job['lease_path']
    if dataset not in COUNTS:raise ValueError('Unknown dataset')
    check_lease(lease)
    if job.get('revision')!=MODEL_REVISION or job.get('model_key')!='deepseek':
        raise ValueError('V2 must use the pinned DeepSeek checkpoint')
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0)!='NVIDIA L20':
        raise RuntimeError('Evaluation requires the original CUDA GPU')
    collect_path=root/'collect/complete.json';collect=read_json(collect_path)
    audit_path=root/'route_replay_audit.json';audit=read_json(audit_path)
    sampling=read_json(root/'sampling_audit.json');requests_path=root/'requests.jsonl'
    if (collect.get('passed') is not True or collect.get('actual_cuda') is not True
            or collect.get('actual_official_checkpoint') is not True or audit.get('passed') is not True
            or audit.get('route_mode') not in ('native','simplified')
            or audit.get('global_mode_applies_to_all_datasets_and_methods') is not True
            or audit.get('collection_complete_sha256')!=sha_file(collect_path)
            or audit.get('requests_sha256')!=sha_file(requests_path)
            or sampling.get('requests_sha256')!=sha_file(requests_path)):
        raise ValueError('Collection, global replay audit, or preflight is incomplete')
    proof=verify_official_assets(job)
    if proof!=audit.get('official_asset_verification') or audit.get('precision')!=runtime_precision():
        raise ValueError('Checkpoint or precision differs from calibrated run')
    rows=[r for r in load_rows(requests_path) if r['dataset']==dataset]
    if len(rows)!=COUNTS[dataset]:raise ValueError('V2 dataset request count differs')
    records=[]
    for row in rows:
        check_lease(lease);meta=checked_trace(root,row,collect['identity'])
        if meta is None:raise ValueError('Request is missing committed trace')
        trace=load_file(str(root/meta['trace_path']),device='cpu')
        records.append(dict(row,**trace,prompt_length=meta['prompt_length'],trace_sha256=meta['trace_sha256']))
    check_lease(lease);bank=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
    result=evaluate_dataset(records,bank,root/'evaluation'/dataset,mode=audit['route_mode'],
        seed=job['seed'],lease_path=lease,calibration_sha256=sha_file(audit_path),
        invalid_router_states=audit.get('invalid_router_states',[]),
        limit_bytes=job.get('result_limit_bytes',DEFAULT_LIMIT))
    print(json.dumps({'phase':'history_v2_dataset_evaluated','dataset':dataset,
                      'request_count':result['request_count'],'mode':result['mode']}),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',type=Path,required=True);args=p.parse_args()
    try:evaluate(read_json(args.job))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
