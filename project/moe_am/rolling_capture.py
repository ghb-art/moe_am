"""Real native history capture using an engine-owned 13 GB demand cache.

This worker is inert on import and must be launched by the experiment guard.
No predictions are installed during history capture.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .rolling_budget import ROOT, budget


def stem(row):
    if row.get('dataset') not in ('gsm8k','math','code') or not isinstance(row.get('id'),str):
        raise ValueError('Invalid history identity')
    return row['dataset']+'_'+hashlib.sha256(row['id'].encode()).hexdigest()[:24]


def checked(root, row, identity):
    root=Path(root); name=stem(row); meta=root/'metadata'/(name+'.json')
    if not meta.exists(): return None
    data=read_json(meta); path=root/'traces'/(name+'.safetensors')
    if (data.get('passed') is not True or data.get('identity') != identity
            or data.get('id') != row['id'] or data.get('input_ids') != row['input_ids']
            or path.is_symlink() or not path.is_file() or sha_file(path) != data.get('trace_sha256')):
        raise ValueError('Saved history trace identity or hash differs')
    return data


@contextmanager
def demand_request(engine, model, layout, request_id):
    """Borrow one cold logical cache and explicitly retire it after completion."""
    import torch
    from .deepseek_13gb_assembly_v2 import CachedExpertForwardContext
    from .deepseek_segmented_cache_adapter import grouped_cached_experts_forward
    handle=engine.begin_request(request_id)
    try:
        with CachedExpertForwardContext(model,handle.cache,layout=layout,
                                        runner=grouped_cached_experts_forward):
            with torch.inference_mode():
                yield
        torch.cuda.synchronize()
        engine.end_request(handle,drain_predictor=lambda: True)
    except BaseException:
        if engine.active_request is handle:
            try:
                torch.cuda.synchronize()
                engine.abort_request(handle,drain_predictor=lambda: True)
            except BaseException as cleanup:
                model._expert_cache_poisoned=True
                raise RuntimeError('History request cleanup failed') from cleanup
        raise


def capture(model, engine, layout, spec, modules, row, job, identity, *, smoke=False):
    import torch
    from safetensors.torch import save_file
    from .adapters import input_device
    from .collector import generate_request, require
    from .history_capture_v2 import HistoryObserver, assemble
    from .joint_collector import bitwise_equal

    root=ROOT/('history_smoke' if smoke else 'history')
    existing=checked(root,row,identity)
    if existing is not None: return existing
    prompt=list(row['input_ids'])
    require(1<=len(prompt)<=512 and all(type(x) is int and 0<=x<model.config.vocab_size for x in prompt),
            'Saved native input IDs are invalid')
    tensor=torch.tensor([prompt],dtype=torch.int64)
    config={'seed':17,'max_new_tokens':9 if smoke else 65,'lease_path':job['lease_path']}
    original=None
    if smoke:
        with demand_request(engine,model,layout,row['id']+':unhooked'):
            original=generate_request(model,tensor,config)
    observer=HistoryObserver(model,spec,modules,len(prompt),lease_path=job['lease_path'],
                             validate_residual=smoke,chunk_steps=16)
    with demand_request(engine,model,layout,row['id']+':observed'):
        with observer:
            generated=generate_request(model,tensor,config,observer=observer)
    if smoke: require(original==generated,'Observation changed greedy token IDs')
    arrays=assemble(observer,spec,generated,len(prompt)); count=len(observer.input_token_ids)
    require(observer.route_checks==count*26,'Native Gate/expert argument coverage differs')
    gate_checks=residual_checks=0
    if smoke:
        require(count>0 and observer.residual_checks==count*27*2,'Smoke residual coverage is incomplete')
        with torch.inference_mode():
            device=input_device(model)
            for t in range(count):
                check_lease(job['lease_path'])
                for l in range(2,27):
                    x=arrays['router_residual'][t,l-2].to(device)
                    x=(x+arrays['ffn'][t,l-1].to(device))+arrays['a'][t,l].to(device)
                    require(bitwise_equal(x,arrays['router_residual'][t,l-1]),'Residual replay differs')
                    residual_checks+=1
                for l in range(1,27):
                    z=arrays['router_residual'][t,l-1].to(device).reshape(1,1,-1)
                    logits,weights,ids=modules[l][2].gate(modules[l][3](z))
                    require(bitwise_equal(logits.reshape(-1),arrays['router_logits'][t,l-1]) and
                            bitwise_equal(weights.reshape(-1),arrays['expert_weights'][t,l-1]) and
                            torch.equal(ids.reshape(-1).cpu(),arrays['expert_ids'][t,l-1]),
                            'Native Gate replay differs')
                    gate_checks+=1
    require(all(not value.requires_grad and value.device.type=='cpu' for value in arrays.values()),
            'Captured trace must be detached on CPU')
    eos=model.generation_config.eos_token_id
    eos_set=set(eos if isinstance(eos,list) else [eos]) if eos is not None else set()
    stop='eos' if generated[-1] in eos_set else 'max_new_tokens' if len(generated)==config['max_new_tokens'] else 'other'
    estimate=sum(x.numel()*x.element_size() for x in arrays.values())+(1<<20)
    check_lease(job['lease_path']);budget(estimate)
    folder=root/'traces';folder.mkdir(parents=True,exist_ok=True)
    name=stem(row);tmp=folder/('.'+name+'.partial'); target=folder/(name+'.safetensors')
    if tmp.exists(): tmp.unlink()  # An uncommitted file owned by this exact request.
    try:
        save_file(arrays,str(tmp))
        with tmp.open('rb') as f: os.fsync(f.fileno())
        check_lease(job['lease_path']);budget();tmp.replace(target)
    finally:
        if tmp.exists():tmp.unlink()
    result={'passed':True,'identity':identity,'id':row['id'],'dataset':row['dataset'],
            'document_group':row['document_group'],'input_ids':prompt,'prompt_length':len(prompt),
            'input_ids_sha256':row['input_ids_sha256'],'generated_token_ids':generated,
            'n_decode':count,'stop_reason':stop,'trace_path':str(target.relative_to(root)),
            'trace_sha256':sha_file(target),'native_router_expert_arguments_equal':True,
            'hook_generation_equal':True if smoke else None,'residual_checks':observer.residual_checks,
            'native_gate_replay_checks':gate_checks,'residual_trace_replay_checks':residual_checks,
            'native_bf16':True,'actual_cuda':True,'completed_at':now()}
    atomic_json(root/'metadata'/(name+'.json'),result)
    return result
