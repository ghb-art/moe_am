"""Read-only, source-bound mixed bank loader for the later validation owner.

No model forward or disk writes. Call only after the independently guarded
continuation, selection and values owners have been sealed and released.
"""
from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path


def _need(ok, reason):
    if not ok:raise ValueError(reason)


@contextmanager
def load_banks(*, guard):
    """Yield old/new banks aligned to exact u>=1 source coordinates.

    Four future histories may share these two immutable banks; only FIFO state
    is per arm. The resumed 89 requests use exact position-specific FP32 keys,
    including token 12 of the short failed request.
    """
    import torch
    from safetensors import safe_open
    from moe_am import coarse_1000_layer1 as study
    from moe_am import coarse1000_layer1_worker as old
    from moe_am import coarse1000_layer1_eval as core
    from moe_am.coarse1000_layer1_eval_worker import (read_sidecar, embedding_table,
        selection_coordinates, _checked_file)
    from moe_am.common import sha_file,read_json
    from coarse1000_resume_v2 import resume,runner as continuation
    from coarse1000_select_v2 import runner as select
    from coarse1000_values_v2 import runner as values
    from .bank import gather
    _need(callable(guard),'Explicit resource guard required')
    guard();legacy=study.verify_config()
    for stage in ('contracts','smoke'):
        _need(study.completed(stage,legacy),'Missing accepted original '+stage)
    prior=continuation.current_config();continuation.verify_snapshot(prior)
    owner=continuation.resume_receipt(prior)
    chosen=select.read_config();selected=select.verify_selection_receipt(chosen)
    val=values.read_config();values.verify_values_receipt(val)
    _need(prior['identity']==chosen['continuation_identity']==val['continuation_identity']
          and chosen['identity']==val['selection_identity']
          and selected['selection_sha256']==val['selection_sha256'], 'V2 identity chain differs')
    build,validation=old.manifests();core.validate_disjoint(build,validation)
    rows=build['traces'];resume._manifest(rows)
    source_sha=sha_file(old.BUILD)
    _need(source_sha==chosen['build_manifest_sha256']==val['build_manifest_sha256'], 'Build source differs')
    smoke=study.verify_marker('smoke',legacy['identity'])[0]
    setup=study.ROOT/'phases/smoke/setup.json';marker=read_json(smoke)
    _need(marker['outputs'].get('phases/smoke/setup.json')==sha_file(setup),'Smoke proof changed')
    receipt_sha=read_json(setup)['official_proof']['receipt_sha256']
    _need(receipt_sha==chosen['model_receipt_sha256'],'Model receipt differs')
    proof=continuation.RESULT/('worker_complete_'+prior['identity']+'_'+owner['attempt_id']+'.json')
    result=read_json(proof)['result'];binding=result['binding']
    old_identity={'model_revision':old.REVISION,'run_identity':legacy['identity'],'phase':'build_keys'}
    old_dir=study.ROOT/'supplement/build_keys';new_dir=study.ROOT/'supplement/build_keys_v2'
    index={x['id']:x for x in result['receipt_index']}
    def tensor_bytes(t):return t.contiguous().view(torch.uint8).numpy().tobytes()
    old_fields=('decode_steps','input_token_ids','keys_a1','flags_1',
                'embedding_new_ids','embedding_new_keys','embedding_sha256')
    new_fields=('decode_steps','input_token_ids','keys_a1','keys_e1','flags_1','diagnostics_json')
    def old_tensors(row):
        return read_sidecar(old_dir,row['id'],old_identity,fields=old_fields,guard=guard)[0]
    def legacy_fragment(row):
        t=old_tensors(row);steps,ids=old._source_coordinates(row,guard)
        _need(torch.equal(t['decode_steps'],steps) and torch.equal(t['input_token_ids'],ids),'Old coordinate differs')
        nt=t['embedding_new_ids'];kk=t['embedding_new_keys'];hh=t['embedding_sha256'];n=int(nt.numel())
        _need(nt.dtype==torch.int64 and tuple(nt.shape)==(n,) and kk.dtype==torch.float32
              and tuple(kk.shape)==(n,64) and hh.dtype==torch.uint8 and tuple(hh.shape)==(n,32),
              'Old dictionary fragment differs')
        return {'decode_steps':steps.tolist(),'input_token_ids':ids.tolist(),
                'embedding_first_occurrences':[(int(x),tensor_bytes(hh[i]),tensor_bytes(kk[i]))
                                               for i,x in enumerate(nt.tolist())]}
    def legacy(row):return {k:v.numpy() for k,v in old_tensors(row).items()}
    def resumed(row):
        item=index.get(row['id']);_need(item is not None and item['source_sha256']==row['trace_sha256'],
                                         'Continuation index differs')
        ident={**binding,'request_id':row['id'],'source_trace_sha256':row['trace_sha256']}
        found=old._existing_receipt(new_dir,row,ident,guard)
        _need(found is not None and sha_file(found[1])==item['receipt_sha256'],'Continuation receipt differs')
        t,_=read_sidecar(new_dir,row['id'],ident,fields=new_fields,guard=guard)
        return {k:v.numpy() for k,v in t.items()}
    def selected_values(row):
        ident=values.binding(val,row);found=old._existing_receipt(values.DATA,row,ident,guard)
        _need(found is not None,'Selected m0 receipt missing')
        t,_=read_sidecar(values.DATA,row['id'],ident,
                         fields=('decode_steps','input_token_ids','dense_m0'),guard=guard)
        return {'decode_steps':t['decode_steps'].numpy(),'input_token_ids':t['input_token_ids'].numpy(),
                'dense_m0':t['dense_m0'].contiguous().view(torch.uint16).numpy()}
    def source_ids(row):
        path=_checked_file(row['trace_path'],row['trace_sha256'],old.BUILD.parent/'traces',guard)
        with safe_open(str(path),framework='np') as f:return f.get_tensor('input_token_ids')
    guard();study.budget(2<<20)
    with embedding_table(str(Path(study.MODEL).resolve()),receipt_sha,guard=guard) as (embedding,embed_audit):
        def embedding_bytes(token):
            guard();_need(0<=token<embedding.shape[0],'Token outside vocabulary')
            return tensor_bytes(embedding[token])
        catalog=resume.restore_prefix(rows,legacy_fragment,embedding_bytes,guard)
        bank_data={}
        for name,path,is_old in (('baseline',old.OLD,True),('candidate',Path(selected['selection_path']),False)):
            guard();selection_sha=sha_file(path)
            _need(selection_sha==(val['baseline_sha256'] if is_old else selected['selection_sha256']),
                  'Selection SHA changed')
            coords=selection_coordinates(path,build,source_sha,old_prefix=is_old)
            side=gather(coords,rows,legacy_catalog=catalog,load_legacy=legacy,load_resumed=resumed,
                        load_values=selected_values,load_source_ids=source_ids,guard=guard)
            arrays,loaded,audit=core.load_reference_bank(path,side,old_prefix=is_old,guard=guard)
            _need(coords==loaded,'Bank coordinate order differs')
            bank_data[name]=(arrays,loaded,audit)
        guard();yield bank_data,build,validation,embed_audit,embedding
