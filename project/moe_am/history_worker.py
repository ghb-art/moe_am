"""Load verified history traces and run one dataset's guarded evaluation."""
import argparse
import json
from pathlib import Path

from .common import BusinessBusy, check_lease, read_json, sha_file


def evaluate(job):
    import torch
    from safetensors.torch import load_file
    from .history_capture import GateBank, checked_trace, load_rows, runtime_precision, verify_official_assets
    from .history_evaluation import evaluate_dataset
    from .history_common import MODEL_REVISION

    root=Path(job['output_dir']).resolve(); dataset=job['dataset']; lease=job['lease_path']
    check_lease(lease)
    if job.get('revision')!=MODEL_REVISION or job.get('model_key')!='deepseek':
        raise ValueError('Evaluation must use the pinned DeepSeek checkpoint')
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0)!='NVIDIA L20':
        raise RuntimeError('Evaluation requires the original CUDA GPU')
    collect=read_json(root/'collect/complete.json')
    audit_path=root/'route_replay_audit.json';audit=read_json(audit_path)
    sampling=read_json(root/'sampling_audit.json')
    if (collect.get('passed') is not True or collect.get('actual_cuda') is not True
            or collect.get('actual_official_checkpoint') is not True or audit.get('passed') is not True
            or audit.get('route_mode') not in ('native','simplified')
            or audit.get('global_mode_applies_to_all_datasets_and_methods') is not True
            or audit.get('collection_complete_sha256')!=sha_file(root/'collect/complete.json')
            or audit.get('requests_sha256')!=sha_file(root/'requests.jsonl')
            or sampling.get('requests_sha256')!=sha_file(root/'requests.jsonl')
            or sampling.get('datasets',{}).get(dataset,{}).get('status')!='eligible'):
        raise ValueError('Collection, global replay audit, or dataset preflight is incomplete')
    proof=verify_official_assets(job)
    if proof!=audit.get('official_asset_verification') or audit.get('precision')!=runtime_precision():
        raise ValueError('Evaluation checkpoint or precision differs from the calibrated run')
    rows=[r for r in load_rows(root/'requests.jsonl') if r['dataset']==dataset]
    if len(rows)!=32:
        raise ValueError('Eligible dataset must have exactly32 fixed requests')
    records=[]
    for row in rows:
        check_lease(lease)
        meta=checked_trace(root,row,collect['identity'])
        if meta is None:
            raise ValueError('An eligible request is missing its committed trace')
        trace=load_file(str(root/meta['trace_path']),device='cpu')
        records.append(dict(row,**trace,prompt_length=meta['prompt_length'],
                            trace_sha256=meta['trace_sha256']))
    check_lease(lease)
    bank=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
    result=evaluate_dataset(records,bank,root/'evaluation'/dataset,mode=audit['route_mode'],
        seed=job['seed'],lease_path=lease,calibration_sha256=sha_file(audit_path),
        invalid_router_states=audit.get('invalid_router_states',[]))
    print(json.dumps({'phase':'history_dataset_evaluated','dataset':dataset,
                      'request_count':result['request_count'],'mode':result['mode']}),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',type=Path,required=True);args=parser.parse_args()
    try:evaluate(read_json(args.job))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
