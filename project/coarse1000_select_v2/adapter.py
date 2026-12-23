"""CPU-only real loader for independently sealed mixed-key selection.

No model forward or write happens on import. The owner must enforce the
existing platform lease and 2 CPU/4 GiB cgroup before invoking ``compute``.
"""
from __future__ import annotations

from pathlib import Path


def compute(config, *, guard, budget, checkpoint, resume_state):
    import torch
    import numpy as np
    from safetensors import safe_open
    from moe_am.common import read_json, sha_file
    from moe_am import coarse_1000_layer1 as study
    from moe_am import coarse1000_layer1_worker as old
    from moe_am.coarse1000_layer1_eval import validate_disjoint
    from moe_am.coarse1000_layer1_eval_worker import read_sidecar, embedding_table
    from moe_am.coarse1000_layer1_select_worker import source_pool
    from coarse1000_resume_v2 import resume, runner as continuation
    from .core import build_and_select

    if torch.cuda.is_initialized():
        raise RuntimeError('Selection must not initialize CUDA')
    guard(); budget(2 << 20)
    legacy=study.verify_config()
    if legacy['identity'] != config['legacy_identity']:
        raise ValueError('Original frozen run identity changed')
    resume_config=continuation.current_config()
    continuation.verify_snapshot(resume_config)
    owner=continuation.resume_receipt(resume_config)
    if (resume_config['identity'] != config['continuation_identity']
            or sha_file(continuation.RESULT / ('owner_receipt_'+resume_config['identity']+'.json'))
               != config['continuation_owner_sha256']):
        raise ValueError('Continued supplement owner identity changed')
    proof_path=continuation.RESULT / ('worker_complete_'+resume_config['identity']+'_'+owner['attempt_id']+'.json')
    result=read_json(proof_path)['result']
    binding=result['binding']
    build, validation=old.manifests()
    validate_disjoint(build,validation)
    rows_source=build['traces'];resume._manifest(rows_source)
    if (sha_file(old.BUILD)!=config['build_manifest_sha256']
            or sha_file(old.VALIDATION)!=config['validation_manifest_sha256']):
        raise ValueError('Sealed dataset manifest changed')
    # The smoke marker binds the exact setup and original model receipt SHA.
    smoke=study.verify_marker('smoke',legacy['identity'])[0]
    smoke_marker=read_json(smoke)
    setup=study.ROOT/'phases/smoke/setup.json'
    if smoke_marker['outputs'].get('phases/smoke/setup.json') != sha_file(setup):
        raise ValueError('Original smoke setup hash changed')
    smoke_setup=read_json(setup)
    model_receipt_sha=smoke_setup['official_proof']['receipt_sha256']
    if model_receipt_sha != config['model_receipt_sha256']:
        raise ValueError('Model receipt identity changed')
    old_identity={'model_revision':old.REVISION,'run_identity':legacy['identity'],'phase':'build_keys'}
    old_directory=study.ROOT/'supplement/build_keys'
    new_directory=study.ROOT/'supplement/build_keys_v2'
    new_receipts={x['id']:x for x in result['receipt_index']}
    fields_old=('decode_steps','input_token_ids','keys_a1','flags_1',
                'embedding_new_ids','embedding_new_keys','embedding_sha256')
    fields_new=('decode_steps','input_token_ids','keys_a1','keys_e1','flags_1','diagnostics_json')

    def to_arrays(tensors):
        return {key:value.numpy() for key,value in tensors.items()}

    def old_payload(row):
        guard()
        tensors,_=read_sidecar(old_directory,row['id'],old_identity,fields=fields_old,guard=guard)
        return tensors

    def load_legacy(row):
        return to_arrays(old_payload(row))

    def load_resumed(row):
        guard()
        item=new_receipts.get(row['id'])
        if item is None or item.get('source_sha256') != row['trace_sha256']:
            raise ValueError('Continuation request index differs')
        receipt_binding={**binding,'request_id':row['id'],'source_trace_sha256':row['trace_sha256']}
        found=old._existing_receipt(new_directory,row,receipt_binding,guard)
        if found is None or sha_file(found[1]) != item['receipt_sha256']:
            raise ValueError('Continuation request receipt changed')
        tensors,_=read_sidecar(new_directory,row['id'],receipt_binding,fields=fields_new,guard=guard)
        return to_arrays(tensors)

    def load_source(row):
        guard()
        path=Path(row['trace_path'])
        if (path.is_symlink() or not path.is_file() or
                not path.resolve().is_relative_to((old.BUILD.parent/'traces').resolve()) or
                sha_file(path)!=row['trace_sha256']):
            raise ValueError('Original source trace changed')
        with safe_open(str(path),framework='np') as f:
            return {name:f.get_tensor(name) for name in ('decode_steps','input_token_ids')}

    def bytes_tensor(tensor):
        return tensor.contiguous().view(torch.uint8).numpy().tobytes()

    def load_legacy_verified(row):
        tensors=old_payload(row)
        steps, ids=old._source_coordinates(row,guard)
        if not torch.equal(tensors['decode_steps'],steps) or not torch.equal(tensors['input_token_ids'],ids):
            raise ValueError('Original sidecar coordinates changed')
        new_ids,new_keys,hashes=(tensors[k] for k in
                                 ('embedding_new_ids','embedding_new_keys','embedding_sha256'))
        n=int(new_ids.numel())
        if (new_ids.dtype!=torch.int64 or tuple(new_ids.shape)!=(n,)
                or new_keys.dtype!=torch.float32 or tuple(new_keys.shape)!=(n,64)
                or hashes.dtype!=torch.uint8 or tuple(hashes.shape)!=(n,32)):
            raise ValueError('Legacy dictionary fragment shape differs')
        return {'decode_steps':steps.tolist(),'input_token_ids':ids.tolist(),
                'embedding_first_occurrences':[(int(t),bytes_tensor(hashes[i]),bytes_tensor(new_keys[i]))
                                               for i,t in enumerate(new_ids.tolist())]}

    # Read-only mmap; the checkpoint table is never copied into a persistent bank.
    with embedding_table(str(Path(study.MODEL).resolve()),model_receipt_sha,guard=guard) as (embedding,_):
        def checkpoint_embedding(token):
            guard()
            if not 0 <= token < embedding.shape[0]:
                raise ValueError('Legacy token outside embedding vocabulary')
            return bytes_tensor(embedding[token])
        catalog=resume.restore_prefix(rows_source,load_legacy_verified,checkpoint_embedding,guard)
        keys25, candidate_rows, counts=source_pool(rows_source,guard=guard)
        output,coverage=build_and_select(keys25=keys25,rows=candidate_rows,
            source_items=rows_source,source_counts=counts,legacy_catalog=catalog,
            load_legacy=load_legacy,load_resumed=load_resumed,load_source_coordinates=load_source,
            verified_evidence=config['evidence'],guard=guard,budget=budget,
            checkpoint=checkpoint,resume_state=resume_state)
    guard()
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU selection unexpectedly initialized CUDA')
    return output,coverage
