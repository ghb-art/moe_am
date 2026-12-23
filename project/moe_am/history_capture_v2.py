"""Separate v2 native BF16 DeepSeek decode capture and route calibration."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import tempfile
import uuid

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .adapters import hidden_input, input_device, tensor_output
from .collector import generate_request, json_native_info, require
from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from .joint_adapters import decoder_spec
from .joint_collector import JointDecodeObserver, bitwise_equal, load_native, verify_official_assets
from .joint_spec import MODELS
from .history_v2_contract import smoke_rows, validate_v2_prompt

SCHEMA = 'deepseek-history-trace-v2'


def validate_architecture(model, spec, modules, *, formal=True):
    rows = spec['layers']
    require(spec['model_key'] == 'deepseek', 'Only DeepSeek is permitted')
    require(bool(rows) and rows[0]['ffn_type'] == 'dense_ffn', 'Layer zero must be dense')
    require(all(r['ffn_type'] == 'moe' and hasattr(modules[r['layer']][2], 'shared_experts')
                for r in rows[1:]), 'All later native MLPs must be MoE with shared experts')
    require(all(r['layer'] == i for i,r in enumerate(rows)), 'Physical layers are not contiguous')
    if formal:
        require(len(rows) == 27 and spec['hidden_size'] == 2048, 'Unexpected DeepSeek physical architecture')
        require(all(r['num_experts'] == 64 and r['top_k'] == 6 for r in rows[1:]),
                'Unexpected native routed expert domain')
        config = model.config
        require(config.n_shared_experts == 2 and config.topk_method == 'greedy',
                'Unexpected DeepSeek routing/shared configuration')


class HistoryObserver(JointDecodeObserver):
    """Extend the previously verified observer with dense0, true z and logits."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.extra_current = {}
        self.extra_buffers = {}
        self.extra_chunks = []

    def __enter__(self):
        super().__enter__()
        self.handles.append(self.modules[0][2].register_forward_hook(self._dense_output))
        for row in self.spec['layers'][1:]:
            self.handles.append(self.modules[row['layer']][3].register_forward_pre_hook(
                self._router_residual(row['layer']), with_kwargs=True))
        return self

    def _root_pre(self, module, args, kwargs):
        self.extra_current = {}
        return super()._root_pre(module,args,kwargs)

    def _dense_output(self, module, args, output):
        if self.phase != 'decode':return
        value = tensor_output(output)
        require(value.shape == (1,1,self.spec['hidden_size']) and value.dtype == torch.bfloat16,
                'Dense layer0 output must be native BF16 [1,1,H]')
        require('m.0' not in self.extra_current,'Dense layer0 executed twice')
        self.extra_current['m.0'] = value.detach().reshape(-1).to('cpu',copy=True)

    def _router_residual(self, layer):
        def hook(module,args,kwargs):
            if self.phase != 'decode':return
            value = hidden_input(args,kwargs)
            require(value.shape == (1,1,self.spec['hidden_size']) and value.dtype == torch.bfloat16,
                    'Pre-norm router residual must be native BF16 [1,1,H]')
            key=f'r.{layer}'
            require(key not in self.extra_current, 'Router residual executed twice')
            self.extra_current[key] = value.detach().reshape(-1).to('cpu',copy=True)
        return hook

    def _router_output(self,row):
        def hook(module,args,output):
            if self.phase != 'decode':return
            layer,k,experts=row['layer'],row['top_k'],row['num_experts']
            require(isinstance(output,tuple) and len(output)==3,'Native router output contract changed')
            logits,weights,ids=output
            require(logits.dtype==torch.float32 and tuple(logits.shape)==(1,experts),
                    'Native DeepSeek logits must be FP32 [1,experts]')
            require(ids.dtype==torch.int64 and tuple(ids.shape)==(1,k) and weights.is_floating_point()
                    and weights.shape==ids.shape,'Native Top-K shape or dtype differs')
            require(bool(((ids>=0)&(ids<experts)).all()) and ids.unique().numel()==k,
                    'Native expert IDs must be unique and in range')
            require(bool((weights[torch.isfinite(weights)]>=0).all()),'Negative native routing weight')
            require(layer not in self.route_current,'Router executed twice in one decode state')
            # Preserve nonfinite native values for the calibration audit; they
            # are not silently converted into normal candidate observations.
            self.route_current[layer]=(ids.detach().clone(),weights.detach().clone())
            key=f'logits.{row["layer"]}'
            require(key not in self.extra_current,'Router emitted logits twice')
            self.extra_current[key]=logits.detach().reshape(-1).to('cpu',copy=True)
        return hook

    def _root_post(self,module,args,kwargs,output):
        if self.phase == 'decode':
            routed=[r['layer'] for r in self.spec['layers'] if r['ffn_type']=='moe']
            wanted={'m.0'} | {f'r.{l}' for l in routed} | {f'logits.{l}' for l in routed}
            require(set(self.extra_current)==wanted,'Dense/residual/logit outputs missing or repeated')
            for key,value in self.extra_current.items():self.extra_buffers.setdefault(key,[]).append(value)
            self.extra_current={}
        return super()._root_post(module,args,kwargs,output)

    def flush(self):
        if not self.buffer_steps:
            require(not self.extra_buffers,'Extra outputs lack matching decode steps')
            return super().flush()
        length=len(self.buffer_steps)
        require(all(len(v)==length for v in self.extra_buffers.values()),'Extra chunk decode count differs')
        extra={key:torch.stack(values).contiguous() for key,values in self.extra_buffers.items()}
        super().flush()
        self.extra_chunks.append(extra)
        self.extra_buffers.clear()


def assemble(observer, spec, generated, prompt_length):
    """Materialize one request only; all accumulated buffers already live on CPU."""
    n=len(observer.input_token_ids); rows=spec['layers']; layers=len(rows); hidden=spec['hidden_size']
    routed=[r for r in rows if r['ffn_type']=='moe']; k=routed[0]['top_k']; experts=routed[0]['num_experts']
    require(len(observer.memory_chunks)==len(observer.routing_memory_chunks)==len(observer.extra_chunks),
            'Aligned branch/route/extra chunks differ')
    if n:
        def joined(chunks,key):return torch.cat([c[key] for c in chunks],dim=0)
        a=torch.stack([joined(observer.memory_chunks,f'a.{l}') for l in range(layers)],dim=1)
        ffn=torch.stack([joined(observer.extra_chunks,'m.0')]+[joined(observer.memory_chunks,f'm.{r["layer"]}') for r in routed],dim=1)
        residual=torch.stack([joined(observer.extra_chunks,f'r.{r["layer"]}') for r in routed],dim=1)
        logits=torch.stack([joined(observer.extra_chunks,f'logits.{r["layer"]}') for r in routed],dim=1)
        ids=torch.stack([joined(observer.routing_memory_chunks,f'expert_ids.{r["layer"]}') for r in routed],dim=1)
        weights=torch.stack([joined(observer.routing_memory_chunks,f'expert_weights.{r["layer"]}') for r in routed],dim=1)
    else:
        a=torch.empty((0,layers,hidden),dtype=torch.bfloat16)
        ffn=torch.empty((0,layers,hidden),dtype=torch.bfloat16)
        residual=torch.empty((0,len(routed),hidden),dtype=torch.bfloat16)
        logits=torch.empty((0,len(routed),experts),dtype=torch.float32)
        ids=torch.empty((0,len(routed),k),dtype=torch.int64)
        weights=torch.empty((0,len(routed),k),dtype=torch.float32)
    require(all(x.dtype==torch.bfloat16 for x in (a,ffn,residual)), 'Native branch/residual dtype changed')
    require(ids.dtype==torch.int64 and weights.dtype==torch.float32 and logits.dtype==torch.float32,
            'Native DeepSeek routing dtype changed')
    require(observer.input_token_ids == generated[:-1] and len(generated)==n+1,'Decode/generation alignment differs')
    return dict(a=a.contiguous(),ffn=ffn.contiguous(),router_residual=residual.contiguous(),
                expert_ids=ids.contiguous(),expert_weights=weights.contiguous(),router_logits=logits.contiguous(),
                decode_steps=torch.arange(n,dtype=torch.int64),
                input_token_ids=torch.tensor(observer.input_token_ids,dtype=torch.int64),
                next_token_ids=torch.tensor(generated[1:],dtype=torch.int64),
                absolute_positions=torch.arange(n,dtype=torch.int64)+prompt_length)


def trace_stem(row):
    import hashlib
    dataset=row['dataset']
    require(dataset in ('c4','gsm8k','mbpp'), 'Invalid dataset identity')
    return dataset+'_'+hashlib.sha256(str(row['id']).encode()).hexdigest()[:24]


def checked_trace(root, row, identity):
    stem=trace_stem(row); meta=Path(root)/'trace_metadata'/(stem+'.json')
    if not meta.exists():return None
    data=read_json(meta)
    require(data.get('passed') is True and data.get('id')==str(row['id'])
            and data.get('dataset')==row['dataset'] and data.get('document_group')==row['document_group']
            and data.get('input_ids')==row['input_ids'] and data.get('identity')==identity,
            'Existing request trace identity changed')
    path=Path(root)/data['trace_path']
    require(path.resolve().is_relative_to(Path(root).resolve()) and not path.is_symlink()
            and path.is_file() and sha_file(path)==data['trace_sha256'], 'Committed trace file changed')
    return data


def capture_request(model, row, spec, modules, job, identity, *, smoke=False):
    from .history_v2_budget import v2_budget
    root=Path(job['output_dir'])/('smoke' if smoke else '')
    stem=trace_stem(row); existing=checked_trace(root,row,identity)
    if existing:return existing
    prompt=list(row['input_ids'])
    require(prompt and all(type(i) is int and 0<=i<model.config.vocab_size for i in prompt), 'Invalid supplied token IDs')
    if not job.get('engineering_fixture'):
        validate_v2_prompt(row,model.config.vocab_size)
    tensor=torch.tensor([prompt],dtype=torch.int64)
    generation_job=dict(seed=job.get('seed',17),max_new_tokens=job.get('smoke_max_new_tokens',9) if smoke else job.get('max_new_tokens',65),lease_path=job.get('lease_path'))
    original=generate_request(model,tensor,generation_job) if smoke else None
    observer=HistoryObserver(model,spec,modules,len(prompt),lease_path=job.get('lease_path'),
        validate_residual=smoke,chunk_steps=16)
    with observer:
        generated=generate_request(model,tensor,generation_job,observer=observer)
    if smoke:require(original==generated,'Native generation differs with hooks')
    arrays=assemble(observer,spec,generated,len(prompt)); count=len(observer.input_token_ids)
    if smoke:require(count>0,'Smoke request ended before a single decode; no validation possible')
    require(observer.route_checks==count*(len(spec['layers'])-1),'Native Gate/expert argument checks incomplete')
    replay_checks=gate_replay_checks=0
    if smoke:
        require(observer.residual_checks==count*len(spec['layers'])*2,'Native residual checks incomplete')
        device=input_device(model)
        with torch.inference_mode():
            for t in range(count):
                check_lease(job.get('lease_path'))
                for layer in range(2,len(spec['layers'])):
                    rebuilt=(arrays['router_residual'][t,layer-2].to(device)+arrays['ffn'][t,layer-1].to(device))
                    rebuilt=rebuilt+arrays['a'][t,layer].to(device)
                    require(bitwise_equal(rebuilt,arrays['router_residual'][t,layer-1]),
                            f'Smoke residual trace replay differs at t={t}, layer={layer}')
                    replay_checks+=1
                for layer in range(1,len(spec['layers'])):
                    z=arrays['router_residual'][t,layer-1].to(device).reshape(1,1,-1)
                    logits,weights,ids=modules[layer][2].gate(modules[layer][3](z))
                    require(bitwise_equal(logits.reshape(-1),arrays['router_logits'][t,layer-1])
                            and bitwise_equal(weights.reshape(-1),arrays['expert_weights'][t,layer-1])
                            and torch.equal(ids.reshape(-1).cpu(),arrays['expert_ids'][t,layer-1]),
                            f'Smoke native Gate/logits/weights replay differs at t={t}, layer={layer}')
                    gate_replay_checks+=1
    require(all(not x.requires_grad and x.device.type=='cpu' for x in arrays.values()),'Trace buffers must be detached on CPU')
    eos=model.generation_config.eos_token_id
    eos_set=set(eos if isinstance(eos,list) else [eos]) if eos is not None else set()
    stop='eos' if generated[-1] in eos_set else 'max_new_tokens' if len(generated)==generation_job['max_new_tokens'] else 'other'
    root.mkdir(parents=True,exist_ok=True);directory=root/'traces';directory.mkdir(exist_ok=True)
    estimate=sum(t.numel()*t.element_size() for t in arrays.values())+(1<<20)
    if not job.get('engineering_fixture'):v2_budget(estimate,limit_bytes=job.get('result_limit_bytes',16<<30))
    fd,tmp=tempfile.mkstemp(prefix='.'+stem+'.',suffix='.partial',dir=directory);os.close(fd)
    target=directory/(stem+'.safetensors')
    try:
        check_lease(job.get('lease_path'));save_file(arrays,tmp)
        with open(tmp,'rb') as stream:os.fsync(stream.fileno())
        check_lease(job.get('lease_path'))
        if not job.get('engineering_fixture'):v2_budget(limit_bytes=job.get('result_limit_bytes',16<<30))
        os.replace(tmp,target)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
    result=dict(passed=True,schema=SCHEMA,id=str(row['id']),dataset=row['dataset'],document_group=row['document_group'],
        input_ids=prompt,prompt_length=len(prompt),generated_token_ids=generated,n_decode=count,stop_reason=stop,
        trace_path=str(target.relative_to(root)),trace_sha256=sha_file(target),identity=identity,
        residual_checks=observer.residual_checks,route_checks=observer.route_checks,cache_checks=observer.cache_checks,
        residual_trace_replay_checks=replay_checks,native_gate_replay_checks=gate_replay_checks,
        native_router_expert_arguments_equal=True,hook_generation_equal=True if smoke else None,
        residual_checks_passed=True if smoke else None,actual_cuda=not bool(job.get('engineering_fixture')),
        written_at=now())
    check_lease(job.get('lease_path'));atomic_json(root/'trace_metadata'/(stem+'.json'),result)
    if not job.get('engineering_fixture'):v2_budget(limit_bytes=job.get('result_limit_bytes',16<<30))
    print(json.dumps({'phase':'history_request_committed','dataset':row['dataset'],'id':str(row['id']),
                      'n_decode':count,'mode':'smoke' if smoke else 'collect'}),flush=True)
    return result


def load_rows(path):
    rows=[]; ids=set()
    with Path(path).open() as f:
        for line in f:
            if not line.strip():continue
            row=json.loads(line)
            require(isinstance(row.get('id'),str) and isinstance(row.get('document_group'),str)
                    and isinstance(row.get('input_ids'),list) and row.get('dataset') in ('c4','gsm8k'),
                    'Prepared request row missing id/dataset/input_ids/document_group')
            key=(row['dataset'],row['id']);require(key not in ids,'Duplicate request identity')
            ids.add(key);rows.append(row)
    require(bool(rows),'No eligible prepared requests')
    return rows


def runtime_precision():
    return dict(torch=str(torch.__version__),cuda=torch.version.cuda,
        transformers=importlib.metadata.version('transformers'),safetensors=importlib.metadata.version('safetensors'),
        cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
        float32_matmul_precision=torch.get_float32_matmul_precision())


def capture_identity(job,spec,proof,mode):
    body=dict(schema=SCHEMA,mode=mode,model_repo=MODELS['deepseek']['repo'],model_revision=MODELS['deepseek']['revision'],
        model_path=str(Path(job['model_path']).resolve()),requests_sha256=sha_file(job['requests_path']),
        max_input_tokens=256, input_policy={'gsm8k':'full encoded input >64 tokens','c4':'first256 encoded tokens'},
        result_limit_bytes=job.get('result_limit_bytes',16<<30),
        max_new_tokens=job.get('smoke_max_new_tokens',9) if mode=='smoke' else job.get('max_new_tokens',65),
        seed=job.get('seed',17),dtype='bfloat16',attention_backend='eager',experts_backend='eager',
        gpu_memory_gib=job.get('gpu_memory_gib',34),cpu_memory_gib=job.get('cpu_memory_gib',48),
        model_source_sha256=spec['source_sha256'],official_asset_verification=proof,
        implementation_sha256={p.name:sha_file(p) for p in [Path(__file__),Path(__file__).with_name('history_v2_budget.py'),Path(__file__).with_name('history_v2_contract.py'),Path(__file__).with_name('collector.py'),
            Path(__file__).with_name('joint_collector.py'),Path(__file__).with_name('joint_adapters.py')]},
        precision=runtime_precision())
    return dict(sha256=digest(body),binding=body)


def run(job):
    require(job.get('model_key','deepseek')=='deepseek' and job.get('revision')==MODELS['deepseek']['revision'],
            'History collection requires the pinned DeepSeek checkpoint')
    require(job.get('seed',17)==17 and job.get('max_input_tokens',256)==256
            and job.get('max_new_tokens',65)==65 and job.get('smoke_max_new_tokens',9)==9,
            'History formal seed or generation configuration differs')
    mode=job.get('mode');require(mode in ('smoke','collect'),'Capture mode must be smoke or collect')
    rows=load_rows(job['requests_path'])
    require(read_json(Path(job['model_path'])/'config.json').get('scoring_func')=='softmax',
            'Official checkpoint scoring configuration differs')
    model,tokenizer,loading,proof=load_native(dict(job,model_key='deepseek'))
    del tokenizer
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    identity=capture_identity(job,spec,proof,mode)
    root=Path(job['output_dir'])/('smoke' if mode=='smoke' else 'collect')
    marker=root/'identity.json'
    if marker.exists():require(read_json(marker)==identity,'Capture identity changed on resume')
    else:atomic_json(marker,identity)
    # Validate each dataset's first native prompt, in fixed task order.
    selected=smoke_rows(rows) if mode=='smoke' else rows
    active_path=root/'active_request.json'
    if active_path.exists():
        previous=read_json(active_path)
        if previous.get('state')=='started':
            previous_row=next((r for r in selected if r['id']==previous.get('id') and r['dataset']==previous.get('dataset')),None)
            require(previous_row is not None and previous.get('identity_sha256')==identity['sha256'],
                    'Interrupted request identity differs')
            trace_root=Path(job['output_dir'])/('smoke' if mode=='smoke' else '')
            if checked_trace(trace_root,previous_row,identity) is None:
                failure=Path(job['output_dir'])/'failures'/trace_stem(previous_row)/(previous['attempt_id']+'.json')
                if not failure.exists():atomic_json(failure,dict(id=previous_row['id'],dataset=previous_row['dataset'],mode=mode,
                    error_type='InterruptedBeforeCommit',reason='Worker exited before request commit; inspect guard attempt for cause',
                    retry_same_request=True,recorded_at=now()))
    receipts=[]
    for row in selected:
        check_lease(job.get('lease_path'))
        active=dict(state='started',id=row['id'],dataset=row['dataset'],mode=mode,attempt_id=uuid.uuid4().hex,
                    identity_sha256=identity['sha256'],started_at=now())
        atomic_json(active_path,active)
        try:
            receipts.append(capture_request(model,row,spec,modules,job,identity,smoke=mode=='smoke'))
        except Exception as error:
            failure=Path(job['output_dir'])/'failures'/trace_stem(row)/(active['attempt_id']+'.json')
            atomic_json(failure,dict(id=row['id'],dataset=row['dataset'],mode=mode,
                error_type=type(error).__name__,reason=str(error),retry_same_request=True,recorded_at=now()))
            raise
        active.update(state='committed',completed_at=now());atomic_json(active_path,active)
    result=dict(passed=True,schema=SCHEMA,mode=mode,identity=identity,request_count=len(receipts),
        n_decode_total=sum(r['n_decode'] for r in receipts),requests_sha256=sha_file(job['requests_path']),
        native_router_expert_arguments_equal=True,cache_checks_passed=True,
        hook_generation_equal=True if mode=='smoke' else None,residual_checks_passed=True if mode=='smoke' else None,
        actual_cuda=True,actual_official_checkpoint=True,official_asset_verification=proof,
        actual_device_map=json_native_info(getattr(model,'hf_device_map',{})),
        model_layers=spec['layers'],precision=runtime_precision(),completed_at=now())
    check_lease(job.get('lease_path'));atomic_json(root/'complete.json',result)
    return result


class GateBank:
    """Only native per-layer norm/router modules; no FFN or language model."""
    def __init__(self, layers, device):
        self.layers=layers
        self.device=torch.device(device)

    @classmethod
    def from_checkpoint(cls, model_path, device='cuda'):
        from transformers import AutoConfig
        from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2RMSNorm, DeepseekV2TopkRouter
        root=Path(model_path);config=AutoConfig.from_pretrained(root,local_files_only=True,trust_remote_code=False)
        require(config.num_hidden_layers==27 and config.hidden_size==2048 and config.num_experts==64
                and config.num_experts_per_tok==6 and config.topk_method=='greedy', 'Checkpoint gate architecture differs')
        index=read_json(root/'model.safetensors.index.json')['weight_map']; values={};by_file={}
        for layer in range(1,27):
            for tail in ('post_attention_layernorm.weight','mlp.gate.weight'):
                key=f'model.layers.{layer}.{tail}'
                require(key in index and Path(index[key]).name==index[key], 'Checkpoint native gate parameter absent')
                by_file.setdefault(index[key],[]).append(key)
        for name,keys in by_file.items():
            with safe_open(root/name,framework='pt',device='cpu') as f:
                for key in keys:values[key]=f.get_tensor(key)
        layers={}
        for layer in range(1,27):
            norm=DeepseekV2RMSNorm(config.hidden_size,eps=config.rms_norm_eps).to(device=device,dtype=torch.bfloat16).eval()
            gate=DeepseekV2TopkRouter(config).to(device=device,dtype=torch.bfloat16).eval()
            nw=values[f'model.layers.{layer}.post_attention_layernorm.weight']
            gw=values[f'model.layers.{layer}.mlp.gate.weight']
            require(nw.dtype==gw.dtype==torch.bfloat16 and nw.shape==(2048,) and gw.shape==(64,2048),
                    'Checkpoint native norm/router weights differ')
            with torch.no_grad():norm.weight.copy_(nw.to(device));gate.weight.copy_(gw.to(device))
            layers[layer]=(norm,gate)
        return cls(layers,device)

    @torch.inference_mode()
    def project(self, layer, vector):
        norm,gate=self.layers[layer]
        x=torch.as_tensor(vector,device=self.device).to(torch.float32)
        return F.linear(x*norm.weight.to(torch.float32),gate.weight.to(torch.float32))

    @torch.inference_mode()
    def native_details(self,layer,z):
        norm,gate=self.layers[layer]
        x=torch.as_tensor(z,device=self.device)
        require(x.dtype==torch.bfloat16 and x.numel()==norm.weight.numel(), 'Native gate requires one BF16 residual vector')
        return gate(norm(x.reshape(1,1,-1)))

    @torch.inference_mode()
    def route(self,layer,z,mode):
        if mode=='native':
            return self.native_details(layer,z)[2].detach().reshape(-1).cpu()
        require(mode=='simplified','Unknown uniform router implementation')
        q=self.project(layer,torch.as_tensor(z,device=self.device).reshape(1,-1))
        return torch.topk(q,k=self.layers[layer][1].top_k,dim=-1,sorted=False).indices.detach().reshape(-1).cpu()


def _same_set(a,b):
    return torch.equal(torch.sort(a.detach().cpu().reshape(-1)).values,torch.sort(b.detach().cpu().reshape(-1)).values)


def _top6(scores,k):
    return torch.topk(scores,k=k,dim=-1,sorted=False).indices.reshape(-1)


def calibrate(job):
    """Audit native one-event arithmetic, then freeze one route mode globally."""
    require(job.get('model_key','deepseek')=='deepseek' and job.get('revision')==MODELS['deepseek']['revision'],
            'Calibration requires the pinned official DeepSeek checkpoint')
    check_lease(job.get('lease_path'))
    require(torch.cuda.is_available() and torch.cuda.get_device_name(0)=='NVIDIA L20', 'Calibration requires the original CUDA GPU')
    proof=verify_official_assets(dict(job,model_key='deepseek'))
    root=Path(job['output_dir']);complete=read_json(root/'collect/complete.json')
    require(complete.get('passed') is True and complete.get('actual_cuda') is True
            and complete.get('actual_official_checkpoint') is True, 'No completed actual native collection')
    require(complete.get('official_asset_verification')==proof, 'Calibration assets differ from native capture')
    require(complete.get('requests_sha256')==sha_file(job['requests_path']), 'Calibration input differs from capture')
    require(complete.get('precision')==runtime_precision(), 'CUDA precision settings differ from native capture')
    rows=load_rows(job['requests_path'])
    require(len(rows)==complete['request_count'],'Calibration request count differs')
    bank=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
    counts=dict(requests=0,decode_tokens=0,valid_router_states=0,invalid_router_states=0,
        residual_reconstruction_checks=0,native_logits_bitwise_different=0,native_weights_bitwise_different=0,
        native_weights_aligned_bitwise_different=0,native_order_different=0,native_set_different=0,simplified_set_different=0,
        native_softmax_vs_logits_set_different=0,remove_rms_bf16_vs_native_different=0,
        input_fp32_vs_bf16_no_rms_different=0,folded_vs_unfolded_fp32_different=0,
        native_boundary_softmax_ties=0,native_boundary_logit_ties=0)
    max_logit_error=0.;max_weight_error=0.;examples=[];invalid_states=[]
    with torch.inference_mode():
        for row in rows:
            check_lease(job.get('lease_path'))
            receipt=checked_trace(root,row,complete['identity'])
            require(receipt is not None, 'Committed trace missing during calibration')
            values=load_file(str(root/receipt['trace_path']),device='cpu')
            expected={'a','ffn','router_residual','expert_ids','expert_weights','router_logits',
                      'decode_steps','input_token_ids','next_token_ids','absolute_positions'}
            require(set(values)==expected,'Trace tensor registry differs')
            n=receipt['n_decode'];require(values['a'].shape==(n,27,2048) and values['ffn'].shape==(n,27,2048)
                and values['router_residual'].shape==(n,26,2048) and values['expert_ids'].shape==(n,26,6)
                and values['expert_weights'].shape==(n,26,6) and values['router_logits'].shape==(n,26,64),
                'Trace shapes differ from fixed DeepSeek model')
            require(values['decode_steps'].tolist()==list(range(n))
                and values['input_token_ids'].tolist()==receipt['generated_token_ids'][:-1]
                and values['next_token_ids'].tolist()==receipt['generated_token_ids'][1:]
                and values['absolute_positions'].tolist()==list(range(receipt['prompt_length'],receipt['prompt_length']+n)),
                'Trace token positions differ from generation')
            counts['requests']+=1;counts['decode_tokens']+=n
            for t in range(n):
                check_lease(job.get('lease_path'))
                for layer in range(2,27):
                    prev=values['router_residual'][t,layer-2].to(bank.device)
                    branch=values['ffn'][t,layer-1].to(bank.device)
                    attention=values['a'][t,layer].to(bank.device)
                    rebuilt=(prev+branch)+attention
                    actual=values['router_residual'][t,layer-1].to(bank.device)
                    counts['residual_reconstruction_checks']+=1
                    require(bitwise_equal(rebuilt,actual),f'BF16 residual replay differs: {row["id"]},t={t},layer={layer}')
                for layer in range(1,27):
                    z=values['router_residual'][t,layer-1].to(bank.device)
                    if not torch.isfinite(z).all():
                        counts['invalid_router_states']+=1
                        invalid_states.append(dict(dataset=row['dataset'],id=row['id'],decode_step=t,layer=layer,
                                                   reason='nonfinite_router_residual'))
                        continue
                    native_logits,native_weights,native_ids=bank.native_details(layer,z)
                    wanted_ids=values['expert_ids'][t,layer-1];wanted_weights=values['expert_weights'][t,layer-1]
                    wanted_logits=values['router_logits'][t,layer-1]
                    if (not torch.isfinite(native_logits).all() or not torch.isfinite(native_weights).all()
                            or not torch.isfinite(wanted_logits).all() or not torch.isfinite(wanted_weights).all()):
                        counts['invalid_router_states']+=1
                        invalid_states.append(dict(dataset=row['dataset'],id=row['id'],decode_step=t,layer=layer,
                                                   reason='nonfinite_native_router_output'))
                        continue
                    counts['valid_router_states']+=1
                    nl=native_logits.detach().reshape(-1).cpu();nw=native_weights.detach().reshape(-1).cpu();ni=native_ids.reshape(-1).cpu()
                    counts['native_logits_bitwise_different']+=int(not bitwise_equal(nl,wanted_logits))
                    counts['native_weights_bitwise_different']+=int(not bitwise_equal(nw,wanted_weights))
                    counts['native_order_different']+=int(not torch.equal(ni,wanted_ids))
                    counts['native_set_different']+=int(not _same_set(ni,wanted_ids))
                    max_logit_error=max(max_logit_error,float((nl-wanted_logits).abs().max()))
                    require(_same_set(ni,wanted_ids),f'Native gate replay differs: {row["id"]},t={t},layer={layer}')
                    native_order=torch.argsort(ni);wanted_order=torch.argsort(wanted_ids)
                    aligned_native=nw[native_order];aligned_wanted=wanted_weights[wanted_order]
                    counts['native_weights_aligned_bitwise_different']+=int(not bitwise_equal(aligned_native,aligned_wanted))
                    max_weight_error=max(max_weight_error,float((aligned_native-aligned_wanted).abs().max()))
                    norm,gate=bank.layers[layer];k=gate.top_k;w=gate.weight.float();gamma=norm.weight
                    native_scores=native_logits.softmax(-1,dtype=torch.float32)
                    counts['native_boundary_softmax_ties']+=int(torch.sort(native_scores.reshape(-1),descending=True).values[k-1]==torch.sort(native_scores.reshape(-1),descending=True).values[k])
                    counts['native_boundary_logit_ties']+=int(torch.sort(native_logits.reshape(-1),descending=True).values[k-1]==torch.sort(native_logits.reshape(-1),descending=True).values[k])
                    raw_top=_top6(native_logits,k)
                    counts['native_softmax_vs_logits_set_different']+=int(not _same_set(raw_top,ni))
                    no_rms_bf16=F.linear((z*gamma).float().reshape(1,-1),w).softmax(-1,dtype=torch.float32)
                    no_rms_fp32=bank.project(layer,z.reshape(1,-1)).softmax(-1,dtype=torch.float32)
                    folded=F.linear(z.float().reshape(1,-1),w*gamma.float()).softmax(-1,dtype=torch.float32)
                    counts['remove_rms_bf16_vs_native_different']+=int(not _same_set(_top6(no_rms_bf16,k),ni))
                    counts['input_fp32_vs_bf16_no_rms_different']+=int(not _same_set(_top6(no_rms_fp32,k),_top6(no_rms_bf16,k)))
                    counts['folded_vs_unfolded_fp32_different']+=int(not _same_set(_top6(folded,k),_top6(no_rms_fp32,k)))
                    candidate=bank.route(layer,z,'simplified')
                    if not _same_set(candidate,wanted_ids):
                        counts['simplified_set_different']+=1
                        if len(examples)<20:examples.append(dict(id=row['id'],dataset=row['dataset'],decode_step=t,layer=layer,
                            native=wanted_ids.tolist(),simplified=candidate.tolist()))
    require(counts['valid_router_states']>0,'No valid router states for calibration')
    audit=dict(passed=True,route_mode='native' if counts['simplified_set_different'] else 'simplified',
        global_mode_applies_to_all_datasets_and_methods=True,counts=counts,
        max_native_logits_absolute_difference=max_logit_error,max_native_weights_absolute_difference_expert_aligned=max_weight_error,
        invalid_router_states=invalid_states,simplified_mismatch_examples=examples,requests_sha256=sha_file(job['requests_path']),
        collection_complete_sha256=sha_file(root/'collect/complete.json'),official_asset_verification=proof,
        precision=runtime_precision(),native_single_event_device=str(bank.device),completed_at=now())
    check_lease(job.get('lease_path'));atomic_json(root/'route_replay_audit.json',audit)
    return audit


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',type=Path,required=True)
    args=parser.parse_args();job=read_json(args.job)
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(BusinessBusy('Experiment preempted')))
    try:
        result=calibrate(job) if job.get('mode')=='calibrate' else run(job)
        print(json.dumps(result,ensure_ascii=False),flush=True)
    except BusinessBusy:raise SystemExit(75)
    except Exception as error:
        if job.get('mode')=='calibrate':
            atomic_json(Path(job['output_dir'])/'route_replay_audit.failure.json',dict(
                passed=False,error_type=type(error).__name__,reason=str(error),recorded_at=now()))
        raise


if __name__=='__main__':main()
