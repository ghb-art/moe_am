"""Identity audit and small sidecars for the GSM8K five-core comparison.

The original trace, model and completed experiments are read-only inputs.  No
hidden activations are copied into this experiment's directory.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from .common import atomic_json, check_lease, now, read_json, sha_file
from .history_v2_budget import v2_budget

ROOT = Path('/opt/moe/data/results/deepseek_five_core_comparison_v1')
SOURCE = Path('/opt/moe/data/results/deepseek_history_prediction_v2')
MODEL = Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
PRECHECK = Path('/opt/moe/data/results/gsm8k_full_trace_timing_v1/precheck.json')
PROMPTS = Path('/opt/moe/data/results/local_cross_layer_noextra_v1/inputs/gsm8k_50.jsonl')
REFERENCE = Path('/opt/moe/data/results/local_cross_layer_optimized_v1')
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
PRECHECK_SHA = '7883cbc44e1724b559dcb06212234d064d166522421f8e9219754953b8ea1551'
PROMPTS_SHA = '421d06022f31c1d1e26200d6d88c7dac1bfe776d1578df8ad9f9979fa751174d'
TIMING_IDS = ['gsm8k:test:642','gsm8k:test:504','gsm8k:test:4',
              'gsm8k:test:426','gsm8k:test:363']
LIMIT = 24 << 30
NEW_LIMIT = 4 << 30
EXECUTION = Path('/opt/moe/data/execution/deepseek_five_core_comparison_v1')


def budget(additional=0):
    if type(additional) is not int or additional < 0:
        raise ValueError('Invalid additional budget')
    used = v2_budget(additional, limit_bytes=LIMIT)
    local = 0
    for directory in (ROOT, EXECUTION):
        if directory.exists():
            for path in directory.rglob('*'):
                try:
                    if path.is_file():local += path.stat().st_size
                except FileNotFoundError:
                    continue
    if local + additional > NEW_LIMIT:
        raise RuntimeError('Five-core 4 GiB result budget reached')
    return {'global_used':used, 'local_used':local, 'free':shutil.disk_usage(ROOT).free}


def _verified(path, expected):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or sha_file(path) != expected:
        raise ValueError('Source SHA mismatch: '+str(path))
    return path


def audit(lease):
    """Recheck identities for all 50 prior native traces and fixed prompts."""
    from .joint_collector import verify_official_assets
    check_lease(lease); budget(16 << 20)
    _verified(PRECHECK,PRECHECK_SHA); _verified(PROMPTS,PROMPTS_SHA)
    prior = read_json(PRECHECK); collect = read_json(SOURCE/'collect/complete.json')
    calibration = read_json(SOURCE/'route_replay_audit.json')
    if (prior.get('passed') is not True or prior.get('old_route_mode') != 'native'
            or prior.get('model_revision') != REVISION or prior.get('request_count') != 50
            or prior.get('decode_tokens') != 3200 or prior.get('timing_request_ids') != TIMING_IDS
            or collect.get('passed') is not True or collect.get('actual_cuda') is not True
            or calibration.get('passed') is not True or calibration.get('route_mode') != 'native'):
        raise ValueError('Prior native scientific identity differs')
    bindings = [('requests.jsonl','requests_sha256'),('sampling_audit.json','sampling_sha256'),
                ('collect/complete.json','collect_sha256'),('route_replay_audit.json','calibration_sha256'),
                ('evaluation/gsm8k/complete.json','previous_evaluation_sha256')]
    for rel,key in bindings:_verified(SOURCE/rel,prior[key])
    proof = verify_official_assets({'model_key':'deepseek','model_path':str(MODEL),'revision':REVISION})
    if proof != calibration.get('official_asset_verification') or proof != prior.get('model_proof'):
        raise ValueError('Pinned model proof differs')
    prompts = [json.loads(line) for line in PROMPTS.read_text().splitlines() if line.strip()]
    if len(prompts) != 50 or len({str(x['id']) for x in prompts}) != 50:
        raise ValueError('Input prompt identities incomplete')
    prompt_by_id = {str(x['id']):x for x in prompts}
    rows=[]
    for item in prior['traces']:
        check_lease(lease)
        trace=_verified(item['trace_path'],item['trace_sha256'])
        meta_path=_verified(item['metadata_path'],item['metadata_sha256'])
        if not trace.resolve().is_relative_to(SOURCE.resolve()) or not meta_path.resolve().is_relative_to(SOURCE.resolve()):
            raise ValueError('Trace escapes prior results directory')
        meta=read_json(meta_path); rid=str(item['id'])
        if (rid not in prompt_by_id or meta.get('id')!=rid or meta.get('passed') is not True
                or meta.get('trace_sha256')!=item['trace_sha256'] or meta.get('n_decode')!=item['n_decode']
                or meta.get('document_group')!=item['document_group']):
            raise ValueError('Input or trace metadata mismatch: '+rid)
        rows.append(dict(item))
    if len(rows)!=50 or sum(x['n_decode'] for x in rows)!=3200 or len({x['id'] for x in rows})!=50:
        raise ValueError('Incomplete GSM8K trace manifest')
    reference_names=['run_config.json','complete.json','equivalence/complete.json','accuracy/complete.json']
    references={name:sha_file(REFERENCE/name) for name in reference_names}
    config=read_json(REFERENCE/'run_config.json')
    if config.get('model_revision')!=REVISION or config.get('timing_request_ids')!=TIMING_IDS:
        raise ValueError('Prior local-method configuration differs')
    manifest={'schema':'five-core-source-audit-v1','passed':True,'model_revision':REVISION,
        'model_path':str(MODEL),'source_dir':str(SOURCE),'prompt_path':str(PROMPTS),
        'precheck_sha256':PRECHECK_SHA,'prompts_sha256':PROMPTS_SHA,
        'calibration_sha256':prior['calibration_sha256'],'collect_sha256':prior['collect_sha256'],
        'requests_sha256':prior['requests_sha256'],'previous_reference_sha256':references,
        'timing_request_ids':TIMING_IDS,'request_count':50,'decode_tokens':3200,
        'traces':rows,'model_proof':proof,'verified_at':now()}
    out=ROOT/'source_manifest.json'
    if out.exists():
        old=read_json(out)
        if {k:v for k,v in old.items() if k!='verified_at'} != {k:v for k,v in manifest.items() if k!='verified_at'}:
            raise ValueError('Existing five-core source manifest differs')
        return old
    check_lease(lease); atomic_json(out,manifest)
    return manifest


def prepare(lease):
    """Replay softmax on CUDA and collect only token embedding rows.

    The native full-probability comparison happens in the real-model smoke;
    producing these sidecars by itself does not claim that it passed.
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    check_lease(lease); budget(128 << 20)
    manifest=read_json(ROOT/'source_manifest.json')
    if manifest.get('passed') is not True or not torch.cuda.is_available():
        raise ValueError('Audited source and actual CUDA required')
    index=read_json(MODEL/'model.safetensors.index.json')['weight_map']
    weight_key='model.embed_tokens.weight'; shard=MODEL/index[weight_key]
    folder=ROOT/'sidecars';folder.mkdir(parents=True,exist_ok=True)
    done=[];started=time.monotonic()
    with safe_open(shard,framework='pt',device='cpu') as fp:
        embedding=fp.get_slice(weight_key)
        for item in manifest['traces']:
            check_lease(lease);budget(2 << 20)
            rid=item['id'];name=hashlib.sha256(rid.encode()).hexdigest()[:24]
            data_path=folder/(name+'.safetensors'); receipt_path=folder/(name+'.json')
            if receipt_path.exists():
                old=read_json(receipt_path)
                if (old.get('passed') is not True or old.get('request_id')!=rid
                        or old.get('trace_sha256')!=item['trace_sha256']
                        or not data_path.is_file() or sha_file(data_path)!=old.get('sha256')):
                    raise ValueError('Existing sidecar differs: '+rid)
                done.append(old);continue
            with safe_open(item['trace_path'],framework='pt',device='cpu') as original:
                logits=original.get_tensor('router_logits')
                token_ids=original.get_tensor('input_token_ids')
            if (logits.dtype!=torch.float32 or tuple(logits.shape)!=(item['n_decode'],26,64)
                    or tuple(token_ids.shape)!=(item['n_decode'],)):
                raise ValueError('Native trace logits or token shape differs: '+rid)
            # Native router applies FP32 softmax for one layer at a time. Use
            # the same single-event tensor shape until exact smoke verification.
            flat=logits.reshape(-1,64);out=torch.empty_like(flat)
            with torch.inference_mode():
                for j in range(len(flat)):
                    if j % 128 == 0:check_lease(lease)
                    out[j]=torch.nn.functional.softmax(flat[j:j+1].to('cuda:0'),dim=-1,dtype=torch.float32).cpu()[0]
                embeddings=torch.cat([embedding[int(token):int(token)+1] for token in token_ids],dim=0)
            if embeddings.dtype!=torch.bfloat16 or tuple(embeddings.shape)!=(item['n_decode'],2048):
                raise ValueError('Embedding checkpoint shape or dtype differs: '+rid)
            temporary=folder/(name+'.partial.safetensors')
            save_file({'probabilities':out.reshape(item['n_decode'],26,64).contiguous(),
                       'embeddings':embeddings.contiguous()},str(temporary))
            check_lease(lease);os.replace(temporary,data_path)
            receipt={'passed':True,'request_id':rid,'trace_sha256':item['trace_sha256'],
                'path':str(data_path),'sha256':sha_file(data_path),'steps':item['n_decode'],
                'softmax_device':'cuda:0','softmax_input_dtype':'float32','softmax_shape':[1,64],
                'embedding_checkpoint_key':weight_key,'embedding_dtype':'bfloat16','committed_at':now()}
            atomic_json(receipt_path,receipt);done.append(receipt)
    if len(done)!=50:raise ValueError('Sidecar count differs')
    result={'passed':True,'probability_native_smoke_verified':False,
        'source_manifest_sha256':sha_file(ROOT/'source_manifest.json'),
        'requests':50,'decode_tokens':sum(x['steps'] for x in done),
        'receipts':{Path(x['path']).stem:sha_file(folder/(Path(x['path']).stem+'.json')) for x in done},
        'elapsed_seconds':time.monotonic()-started,'completed_at':now()}
    check_lease(lease);atomic_json(ROOT/'sidecars.complete.json',result)
    return result


def main():
    import argparse
    from .common import BusinessBusy
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('audit','prepare'))
    parser.add_argument('--lease-path',required=True)
    args=parser.parse_args()
    try:
        result=audit(args.lease_path) if args.phase=='audit' else prepare(args.lease_path)
        print(json.dumps({'phase':args.phase,'passed':result.get('passed'),
                          'requests':result.get('request_count',result.get('requests'))},ensure_ascii=False),flush=True)
    except BusinessBusy:
        raise SystemExit(75)


if __name__=='__main__':
    main()
