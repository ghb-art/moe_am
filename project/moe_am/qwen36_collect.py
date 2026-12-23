"""Native Qwen3.6 text decode capture; no predicted states enter the model.

The source Qwen3.5 architecture is reused by the official Qwen3.6 checkpoint.
All outputs here have their own qwen36 identity. Heavy dependencies are lazy so
the controller can inspect this entry without importing Torch on the host.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import os
import time
import uuid

from .common import atomic_json,check_lease,digest,now,read_json,request_folder,sha_file

REPO='Qwen/Qwen3.6-35B-A3B'
REVISION='995ad96eacd98c81ed38be0c5b274b04031597b0'
SCHEMA='qwen36-native-decode-v1'
LAYERS,HIDDEN,EXPERTS,TOP_K=40,2048,256,8


def require(value,message):
    if not value:raise ValueError(message)


def request_identity(row,maximum):
    require(isinstance(row,dict) and isinstance(row.get('id'),str) and row['id'],'Request ID must be nonempty text')
    require(isinstance(row.get('prompt'),str) and row['prompt'].strip(),'Missing original question')
    ids=row.get('input_ids')
    require(isinstance(ids,list) and 0<len(ids)<=512 and all(type(x) is int and x>=0 for x in ids),
            'Expected original Qwen input IDs, at most512 tokens')
    require(isinstance(row.get('document_group'),str) and row['document_group'],'Missing document group')
    require(type(maximum) is int and 1<=maximum<=65,'Generation limit must be1..65')
    return digest({'id':row['id'],'prompt_sha256':hashlib.sha256(row['prompt'].encode()).hexdigest(),
        'input_ids':ids,'document_group':row['document_group'],'max_new_tokens':maximum,
        'model':REPO,'revision':REVISION,'schema':SCHEMA,'collector_sha256':sha_file(Path(__file__))})


def bitwise_equal(left,right):
    import torch
    return (left.dtype==right.dtype and left.shape==right.shape and
        torch.equal(left.detach().contiguous().view(torch.uint8).cpu(),
                    right.detach().contiguous().view(torch.uint8).cpu()))


def describe_model(model):
    from .adapters import decoder_spec
    spec,modules=decoder_spec(model,'qwen35')
    require(spec['hidden_size']==HIDDEN and len(modules)==LAYERS,'Qwen3.6 text geometry differs')
    spec=dict(spec,model_key='qwen36',repo=REPO,revision=REVISION)
    for row in spec['layers']:
        layer=row['layer'];gate=modules[layer][2].gate
        require(row['ffn_type']=='moe' and int(gate.num_experts)==EXPERTS and int(gate.top_k)==TOP_K,
                'Qwen3.6 native expert geometry differs')
        require(row['attention_type']==('full_attention' if (layer+1)%4==0 else 'linear_attention'),
                'Expected native3-linear/1-full attention schedule')
        row.update(num_experts=EXPERTS,top_k=TOP_K,gate_path=row['block_path']+'.mlp.gate',
                   norm_path=row['block_path']+'.post_attention_layernorm')
    return spec,modules


def parameter_placement(model):
    """Materialized storage and execution hooks are separate from device_map."""
    result={};seen=set();hooks={}
    for name,p in model.named_parameters():
        device=str(p.device);item=result.setdefault(device,{'parameters':0,'numel':0,'logical_bytes':0,'unique_materialized_storage_bytes':0})
        item['parameters']+=1;item['numel']+=p.numel();item['logical_bytes']+=p.numel()*p.element_size()
        if p.device.type!='meta':
            st=p.untyped_storage();key=(device,st.data_ptr(),st.nbytes())
            if key not in seen:seen.add(key);item['unique_materialized_storage_bytes']+=st.nbytes()
    for name,module in model.named_modules():
        hook=getattr(module,'_hf_hook',None)
        if hook is not None:
            hooks[name]={'class':type(hook).__name__,'execution_device':str(getattr(hook,'execution_device',None)),
                'offload':getattr(hook,'offload',None),'place_submodules':getattr(hook,'place_submodules',None)}
    return {'hf_device_map':{k:str(v) for k,v in (getattr(model,'hf_device_map',{}) or {}).items()},
        'parameter_devices':result,'execution_hooks':hooks,
        'note':'Meta parameters have no resident payload; device_map alone does not describe offload execution.'}


def load_native(model_path,lease):
    import torch
    from accelerate import infer_auto_device_map,init_empty_weights
    from transformers import AutoConfig,AutoModelForImageTextToText,AutoTokenizer
    from .collector import json_native_info
    require(lease,'Real Qwen collection requires the controller lease')
    check_lease(lease)
    require(torch.__version__=='2.11.0+cu130' and importlib.metadata.version('transformers')=='5.14.1',
            'Pinned Torch/Transformers runtime required')
    require(torch.cuda.is_available(),'Actual collection requires an admitted GPU')
    config=AutoConfig.from_pretrained(str(model_path),local_files_only=True,trust_remote_code=False)
    text=config.text_config
    require(config.model_type=='qwen3_5_moe' and text.num_hidden_layers==LAYERS and text.hidden_size==HIDDEN
            and text.num_experts==EXPERTS and text.num_experts_per_tok==TOP_K,'Official Qwen3.6 architecture differs')
    # Infer native block placement without allocating parameters. Keep the
    # unused vision tower on CPU, even if the generic auto plan chose GPU.
    with init_empty_weights():
        proto=AutoModelForImageTextToText.from_config(config,trust_remote_code=False)
        proto.tie_weights()
    plan=infer_auto_device_map(proto,max_memory={0:'30GiB','cpu':'48GiB'},dtype=torch.bfloat16,
        no_split_module_classes=['Qwen3_5MoeDecoderLayer','Qwen3_5MoeVisionBlock'])
    visual=[n for n,_ in proto.named_modules() if n=='model.visual']
    require(visual==['model.visual'],'Unexpected native vision tower path')
    plan={k:v for k,v in plan.items() if not (k=='model.visual' or k.startswith('model.visual.'))}
    plan['model.visual']='cpu'
    require(not any(str(v)=='disk' for v in plan.values()),'Disk offload is forbidden; CPU/GPU placement does not fit')
    require(any(v==0 or str(v).startswith('cuda') for v in plan.values()),'Auto placement assigned no GPU text work')
    del proto
    start=time.perf_counter()
    model,loading=AutoModelForImageTextToText.from_pretrained(str(model_path),dtype=torch.bfloat16,
        device_map=plan,max_memory={0:'30GiB','cpu':'48GiB'},attn_implementation='eager',
        experts_implementation='eager',local_files_only=True,trust_remote_code=False,output_loading_info=True,
        offload_state_dict=False,offload_buffers=False,low_cpu_mem_usage=True)
    require(not loading.get('missing_keys') and not loading.get('mismatched_keys') and not loading.get('error_msgs'),
            'Native checkpoint parameters failed to load')
    unexpected=list(loading.get('unexpected_keys',[]))
    require(all(n.startswith('mtp.') or '.mtp.' in n for n in unexpected),'Unexpected non-MTP checkpoint parameters')
    require(not getattr(model,'is_quantized',False),'Quantized model is outside this experiment')
    require(type(model).__name__=='Qwen3_5MoeForConditionalGeneration','Unexpected native model class')
    model.eval()
    tokenizer=AutoTokenizer.from_pretrained(str(model_path),local_files_only=True,trust_remote_code=False)
    spec,modules=describe_model(model)
    setup={'schema':SCHEMA,'model_key':'qwen36','repo':REPO,'model_revision':REVISION,'model_path':str(Path(model_path).resolve()),
        'model_class':type(model).__name__,'torch':torch.__version__,'transformers':importlib.metadata.version('transformers'),
        'dtype':'torch.bfloat16','attention':'eager','experts':'eager','seed':17,'batch_size':1,
        'config_sha256':sha_file(Path(model_path)/'config.json'),
        'weight_index_sha256':sha_file(Path(model_path)/'model.safetensors.index.json'),
        'collector_sha256':sha_file(Path(__file__)),'spec':spec,'loading':json_native_info(loading),
        'placement':parameter_placement(model),'requested_weight_memory':{'cuda:0':'30GiB','cpu':'48GiB'},
        'disk_offload':False,'offload_state_dict':False,'low_cpu_mem_usage':True,
        'load_wall_seconds':time.perf_counter()-start,'cuda_device':torch.cuda.get_device_name(0),
        'tf32':torch.backends.cuda.matmul.allow_tf32,'float32_matmul_precision':torch.get_float32_matmul_precision(),
        'vision_execution_forbidden':True,'mtp_execution_forbidden':True,'at':now()}
    setup['linear_attention_backends']={str(i):{n:getattr(getattr(module,n,None),'__module__','')+'.'+
        getattr(getattr(module,n,None),'__qualname__',type(getattr(module,n,None)).__name__)
        for n in ('causal_conv1d_update','chunk_gated_delta_rule','recurrent_gated_delta_rule')}
        for i,(_,module,_,_) in modules.items() if spec['layers'][i]['attention_type']=='linear_attention'}
    setup['identity']=digest({k:setup[k] for k in ('schema','model_key','repo','model_revision','model_path',
        'model_class','torch','transformers','dtype','attention','experts','seed','batch_size','config_sha256',
        'weight_index_sha256','collector_sha256','spec','requested_weight_memory','linear_attention_backends')})
    return model,tokenizer,spec,modules,setup


class NativeReplay:
    """Independent native classes avoid capture recursion and offloaded meta weights."""
    def __init__(self,modules,config,model_path):
        import torch
        from safetensors import safe_open
        root=Path(model_path);mapping=read_json(root/'model.safetensors.index.json')['weight_map']
        self.modules={};by_file={};weights={}
        for layer in range(LAYERS):
            for tail in ('post_attention_layernorm.weight','mlp.gate.weight'):
                key=f'model.language_model.layers.{layer}.{tail}'
                require(key in mapping,'Native calibration parameter is missing')
                name=mapping[key];require(Path(name).name==name,'Unsafe model shard name')
                by_file.setdefault(name,[]).append(key)
        for name,keys in by_file.items():
            with safe_open(str(root/name),framework='pt',device='cpu') as f:
                for key in keys:
                    value=f.get_tensor(key)
                    require(value.dtype==torch.bfloat16,'Native Norm/Gate checkpoint dtype differs')
                    weights[key]=value.clone()
        for layer,(_,_,mlp,norm) in modules.items():
            new_norm=type(norm)(HIDDEN,eps=norm.eps).to(dtype=torch.bfloat16).eval()
            new_gate=type(mlp.gate)(config).to(dtype=torch.bfloat16).eval()
            new_norm.load_state_dict({'weight':weights[f'model.language_model.layers.{layer}.post_attention_layernorm.weight']})
            new_gate.load_state_dict({'weight':weights[f'model.language_model.layers.{layer}.mlp.gate.weight']})
            self.modules[layer]=(new_norm,new_gate)
        self.checked=Counter();self.devices={}

    def compare(self,layer,z,h,output):
        norm,gate=self.modules[layer];device=output[0].device
        if next(gate.parameters()).device!=device:
            norm.to(device);gate.to(device)
        with __import__('torch').inference_mode():
            restored=norm(z.to(device));actual=h.to(device).reshape(restored.shape)
            require(bitwise_equal(restored,actual),f'Native Norm replay mismatch at layer{layer}')
            predicted=gate(restored)
            require(all(bitwise_equal(a,b) for a,b in zip(predicted,output)),f'Native Gate replay mismatch at layer{layer}')
        self.checked[layer]+=1;self.devices[layer]=str(device)

    def summary(self):
        return {'passed':True,'states_checked':sum(self.checked.values()),'by_layer':dict(self.checked),
            'devices':dict(self.devices),'all_replay_devices_cuda':bool(self.devices) and all(x.startswith('cuda') for x in self.devices.values()),
            'native_norm_logits_ids_weights_bitwise_equal':True,
            'effective_norm_gain':'1 + weight.float(), multiplied before BF16 cast',
            'norm_and_gate':'Independent native classes with original BF16 checkpoint parameters; no recursive capture hooks.'}


def _cache_payload(cache):
    import torch
    from .collector import cache_length
    rows=[]
    def visit(value,path):
        if isinstance(value,torch.Tensor):
            x=value.detach().contiguous().cpu();rows.append({'path':path,'shape':list(x.shape),'dtype':str(x.dtype),
                'sha256':hashlib.sha256(x.view(torch.uint8).numpy().tobytes()).hexdigest()})
        elif isinstance(value,(tuple,list)):
            for i,x in enumerate(value):visit(x,f'{path}.{i}')
        elif isinstance(value,dict):
            for k in sorted(value):visit(value[k],f'{path}.{k}')
    for i,layer in enumerate(cache.layers):
        for name in ('keys','values','conv_states','recurrent_states'):
            visit(getattr(layer,name,None),f'{i}.{name}')
    require(rows,'No actual cache tensors available for smoke fingerprint')
    return {'class':type(cache).__name__,'sequence_length':cache_length(cache),'tensors':rows}


class QwenObserver:
    def __init__(self,model,spec,modules,prompt_length,lease=None,*,replay=None,validate=True,chunk_steps=16):
        self.model,self.spec,self.modules=model,spec,modules
        self.prompt_length,self.lease,self.replay=prompt_length,lease,replay
        self.validate,self.chunk_steps=validate,chunk_steps
        self.handles=[];self.calls=0;self.phase=None;self.input_token_ids=[];self.cache=None
        self.cache_checks=[];self.current={};self.live={};self.routes={};self.consumed=set()
        self.pending=[];self.chunks=[];self.calibration_checks=0;self.residual_checks=0;self.route_checks=0
        self.route_devices={}

    def __enter__(self):
        self.handles.append(self.model.register_forward_pre_hook(self.root_pre,with_kwargs=True))
        self.handles.append(self.model.register_forward_hook(self.root_post,with_kwargs=True))
        self.handles.append(self.model.get_input_embeddings().register_forward_hook(self.embedding))
        for name,module in self.model.named_modules():
            if name=='model.visual' or any(p=='mtp' or p.startswith('mtp_') for p in name.split('.')):
                def reject(*unused):raise RuntimeError('Vision/MTP forward is outside the pure-text collection')
                self.handles.append(module.register_forward_pre_hook(reject))
        for layer,(block,attention,mlp,norm) in self.modules.items():
            self.handles.append(block.register_forward_pre_hook(self.block_pre(layer),with_kwargs=True))
            self.handles.append(attention.register_forward_hook(self.branch(layer,'a')))
            self.handles.append(norm.register_forward_pre_hook(self.norm_pre(layer),with_kwargs=True))
            self.handles.append(mlp.gate.register_forward_hook(self.gate_post(layer)))
            self.handles.append(mlp.experts.register_forward_pre_hook(self.experts_pre(layer),with_kwargs=True))
            self.handles.append(mlp.register_forward_hook(self.branch(layer,'ffn')))
            self.handles.append(block.register_forward_hook(self.block_post(layer)))
        return self

    def __exit__(self,*unused):
        for handle in self.handles:handle.remove()
        self.handles.clear();self.live.clear();self.routes.clear();self.current.clear()
        self.pending.clear();self.chunks.clear();self.cache=None;self.model=None;self.modules={};self.replay=None

    def root_pre(self,module,args,kwargs):
        import torch
        from .collector import cache_length
        check_lease(self.lease)
        ids=kwargs.get('input_ids',args[0] if args else None);cache=kwargs.get('past_key_values')
        require(isinstance(ids,torch.Tensor) and ids.ndim==2 and ids.shape[0]==1,'Expected batch1 input IDs')
        if self.calls==0:
            self.phase='prefill';require(ids.shape[1]==self.prompt_length and cache_length(cache)==0,'Request cache was not reset')
        else:
            self.phase='decode';require(ids.shape[1]==1,'Only true single-token decode is eligible')
            require(cache is self.cache and cache_length(cache)==self.prompt_length+self.calls-1,'Native cache identity/position changed')
            self.input_token_ids.append(int(ids[0,0]))
        self.current={};self.live={};self.routes={};self.consumed=set();self.calls+=1

    def embedding(self,module,args,output):
        if self.phase=='decode':
            import torch
            require(tuple(output.shape)==(1,1,HIDDEN) and output.dtype==torch.bfloat16,'Embedding shape/dtype differs')
            self.current['embedding']=output.detach().reshape(HIDDEN).cpu().clone()

    def block_pre(self,layer):
        def hook(module,args,kwargs):
            if self.phase=='decode':
                from .adapters import hidden_input
                self.live['x',layer]=hidden_input(args,kwargs).detach().clone()
        return hook

    def branch(self,layer,name):
        def hook(module,args,output):
            if self.phase=='decode':
                from .adapters import tensor_output
                import torch
                value=tensor_output(output)
                require(tuple(value.shape)==(1,1,HIDDEN) and value.dtype==torch.bfloat16,'Native branch must be BF16[1,1,2048]')
                key=name,layer;require(key not in self.current,'Branch executed twice')
                self.current[key]=value.detach().reshape(HIDDEN).cpu().clone()
                if self.validate:self.live[key]=value.detach().clone()
        return hook

    def norm_pre(self,layer):
        def hook(module,args,kwargs):
            if self.phase=='decode':
                from .adapters import hidden_input
                import torch
                z=hidden_input(args,kwargs)
                require(tuple(z.shape)==(1,1,HIDDEN) and z.dtype==torch.bfloat16,'Native pre-MoE state shape/dtype differs')
                if self.validate:
                    x=self.live['x',layer].to(z.device);a=self.live['a',layer].to(z.device)
                    require(bitwise_equal(x+a,z),f'Attention residual mismatch at layer{layer}');self.residual_checks+=1
                self.current['router_residual',layer]=z.detach().reshape(HIDDEN).cpu().clone()
                self.live['z',layer]=z.detach().clone()
        return hook

    def gate_post(self,layer):
        def hook(module,args,output):
            import torch
            if self.phase!='decode':return
            require(isinstance(output,tuple) and len(output)==3,'Native Gate contract changed')
            logits,weights,ids=output
            require(tuple(logits.shape)==(1,EXPERTS) and tuple(ids.shape)==(1,TOP_K)
                and weights.shape==ids.shape and ids.dtype==torch.int64,'Native router shape differs')
            require(ids.unique().numel()==TOP_K and bool(((ids>=0)&(ids<EXPERTS)).all()),'Duplicate/out-of-range native experts')
            require(bool(torch.isfinite(logits).all()) and bool(torch.isfinite(weights).all()) and bool((weights>=0).all()),'Nonfinite native router')
            require(layer not in self.routes,'Gate executed twice')
            device=str(logits.device)
            require(layer not in self.route_devices or self.route_devices[layer]==device,'Native Gate execution device changed inside a request')
            self.route_devices[layer]=device
            self.routes[layer]=(ids.detach().clone(),weights.detach().clone())
            self.current['expert_ids',layer]=ids.detach().reshape(TOP_K).cpu().clone()
            self.current['expert_weights',layer]=weights.detach().reshape(TOP_K).cpu().clone()
            self.current['router_logits',layer]=logits.detach().reshape(EXPERTS).cpu().clone()
            if self.replay is not None:
                h=args[0] if args else None;require(isinstance(h,torch.Tensor),'Native Gate input absent')
                self.replay.compare(layer,self.live['z',layer],h,output);self.calibration_checks+=1
        return hook

    def experts_pre(self,layer):
        def hook(module,args,kwargs):
            if self.phase!='decode':return
            ids=args[1] if len(args)>1 else kwargs.get('top_k_index')
            weights=args[2] if len(args)>2 else kwargs.get('top_k_weights')
            require(layer in self.routes and layer not in self.consumed,'Experts have no unique native Gate result')
            expected=self.routes[layer]
            require(bitwise_equal(ids,expected[0]) and bitwise_equal(weights,expected[1]),'Native Gate and expert arguments differ')
            self.consumed.add(layer);self.route_checks+=1
        return hook

    def block_post(self,layer):
        def hook(module,args,output):
            if self.phase=='decode' and self.validate:
                from .adapters import tensor_output
                value=tensor_output(output);z=self.live['z',layer].to(value.device);m=self.live['ffn',layer].to(value.device)
                require(bitwise_equal(z+m,value),f'MoE residual mismatch at layer{layer}');self.residual_checks+=1
        return hook

    def root_post(self,module,args,kwargs,output):
        import torch
        from .collector import cache_length
        cache=getattr(output,'past_key_values',None)
        require(cache is not None and cache_length(cache)==self.prompt_length+self.calls-1,'Native cache sequence failed')
        if self.cache is None:self.cache=cache
        else:require(cache is self.cache,'Native cache object replaced')
        linear=[]
        for row in self.spec['layers']:
            if row['attention_type']=='linear_attention':
                i=row['layer'];require(cache.has_previous_state(i),'Linear attention recurrent state absent')
                state=cache.layers[i];components={}
                for name in ('conv_states','recurrent_states'):
                    values=getattr(state,name,None)
                    values=list(values.values()) if isinstance(values,dict) else list(values) if isinstance(values,(tuple,list)) else [values]
                    require(values and all(isinstance(v,torch.Tensor) for v in values),'Missing conv/recurrent tensors')
                    components[name]=[{'shape':list(v.shape),'dtype':str(v.dtype)} for v in values]
                linear.append({'layer':i,**components})
        self.cache_checks.append({'phase':self.phase,'sequence_length':cache_length(cache),'linear_states':linear})
        if self.phase=='prefill':
            require(not self.current,'Prefill was captured as decode');return
        wanted={'embedding'}|{(n,l) for n in ('a','ffn','router_residual','expert_ids','expert_weights','router_logits') for l in self.modules}
        require(set(self.current)==wanted and self.consumed==set(self.modules),'Incomplete decode capture')
        token={name:torch.stack([self.current[name,l] for l in sorted(self.modules)]) for name in
            ('a','ffn','router_residual','expert_ids','expert_weights','router_logits')}
        token['embedding']=self.current['embedding'];self.pending.append(token)
        self.current.clear();self.live.clear();self.routes.clear();self.consumed.clear()
        if len(self.pending)>=self.chunk_steps:self.flush()

    def flush(self):
        if self.pending:
            import torch
            self.chunks.append({n:torch.stack([r[n] for r in self.pending]).contiguous() for n in self.pending[0]})
            self.pending.clear()

    def arrays(self):
        import torch
        self.flush()
        if self.chunks:return {n:torch.cat([p[n] for p in self.chunks],dim=0).contiguous() for n in self.chunks[0]}
        return {n:torch.empty(shape,dtype=dtype) for n,shape,dtype in (
            ('a',(0,LAYERS,HIDDEN),torch.bfloat16),('ffn',(0,LAYERS,HIDDEN),torch.bfloat16),
            ('router_residual',(0,LAYERS,HIDDEN),torch.bfloat16),('router_logits',(0,LAYERS,EXPERTS),torch.bfloat16),
            ('expert_ids',(0,LAYERS,TOP_K),torch.int64),('expert_weights',(0,LAYERS,TOP_K),torch.bfloat16),
            ('embedding',(0,HIDDEN),torch.bfloat16))}


def generate_native(model,ids,maximum,lease,observer=None,*,fingerprint=False):
    import torch
    from .adapters import input_device,reset_request_state
    from .collector import generation_config
    reset_request_state(model);torch.manual_seed(17);check_lease(lease)
    ids=ids.to(input_device(model));handle=None
    if observer is None:handle=model.register_forward_pre_hook(lambda *unused:check_lease(lease))
    try:
        with torch.inference_mode():
            output=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),generation_config=generation_config(model,maximum))
    finally:
        if handle is not None:handle.remove()
    generated=output.sequences[0,ids.shape[1]:].detach().cpu().tolist()
    require(1<=len(generated)<=maximum,'Unexpected generation length')
    if observer is not None:
        observer.flush();require(observer.calls==len(generated) and observer.input_token_ids==generated[:-1],
            'Captured decode inputs do not match native generation')
    cache=getattr(output,'past_key_values',None)
    result=_cache_payload(cache) if fingerprint else None
    return generated,result


def _resume(folder,row,identity):
    path=folder/'complete.json'
    if not path.exists():return None
    value=read_json(path)
    require(value.get('passed') and value.get('request_identity')==identity and value.get('id')==row['id'],'Existing request identity differs')
    for name,field in (('trace.safetensors','trace_sha256'),('metadata.json','metadata_sha256')):
        require(not (folder/name).is_symlink() and sha_file(folder/name)==value[field],'Committed request payload changed')
    require(Path(value['trace']['trace_path']).resolve()==(folder/'trace.safetensors').resolve()
            and Path(value['trace']['metadata_path']).resolve()==(folder/'metadata.json').resolve(),'Committed trace path changed')
    return value


def _save_trace(path,arrays):
    from safetensors.torch import save_file
    temp=Path(str(path)+'.partial.'+uuid.uuid4().hex)
    try:
        save_file(arrays,str(temp));os.replace(temp,path)
    finally:
        if temp.exists():temp.unlink()


def collect(model_path,requests,outdir,lease=None,smoke=False,maximum=65,budget=None):
    """Load one native model, then atomically commit each complete request.

    ``requests`` contains id/prompt/input_ids/document_group. ``budget`` is the
    controller's existing byte-reservation callback; no old results are deleted.
    """
    import torch
    require(lease,'Actual collection requires a live controller lease')
    require(isinstance(requests,list) and requests and len({r.get('id') for r in requests})==len(requests),'Unique requests required')
    maximum=min(maximum,9) if smoke else maximum
    identities={r['id']:request_identity(r,maximum) for r in requests}
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    reserve=lambda n=0:budget(n) if budget is not None else require(__import__('shutil').disk_usage(outdir).free>=(20<<30)+n,'Disk reserve reached')
    reserve();check_lease(lease)
    torch.set_num_threads(4);torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model,tokenizer,spec,modules,setup=load_native(model_path,lease)
    setup_path=outdir/'model_setup.json'
    if setup_path.exists():require(read_json(setup_path).get('identity')==setup['identity'],'Existing collection model/source identity differs')
    else:atomic_json(setup_path,setup)
    load_path=outdir/'model_loads'/('load_'+uuid.uuid4().hex+'.json');atomic_json(load_path,setup)
    replay=NativeReplay(modules,model.model.language_model.config,model_path)
    traces=[];receipts={};calibration=[]
    try:
        for index,row in enumerate(requests):
            folder=outdir/'requests'/request_folder(index,row['id']);identity=identities[row['id']]
            existing=_resume(folder,row,identity)
            if existing is not None:
                traces.append(existing['trace']);receipts[row['id']]=sha_file(folder/'complete.json')
                calibration.append(existing['calibration']);continue
            check_lease(lease);reserve(40<<20)
            require(tokenizer.encode(row['prompt'],add_special_tokens=True,truncation=False)==row['input_ids'],
                    'Prepared IDs are not the same original Qwen prompt encoding')
            ids=torch.tensor([row['input_ids']],dtype=torch.int64);prompt_length=ids.shape[1]
            reference_ids=reference_cache=passive_arrays=None
            if smoke:
                reference_ids,reference_cache=generate_native(model,ids,maximum,lease,fingerprint=True)
                with QwenObserver(model,spec,modules,prompt_length,lease,validate=False) as passive:
                    passive_ids,passive_cache=generate_native(model,ids,maximum,lease,passive,fingerprint=True)
                    passive_arrays=passive.arrays()
                require(reference_ids==passive_ids and reference_cache==passive_cache,'Passive capture changed greedy output or final cache')
            torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            with QwenObserver(model,spec,modules,prompt_length,lease,replay=replay,validate=True) as observer:
                generated,cache=generate_native(model,ids,maximum,lease,observer,fingerprint=smoke)
                arrays=observer.arrays()
                n=len(observer.input_token_ids)
                if smoke:
                    require(generated==reference_ids and cache==reference_cache,'Capture/audit hooks changed greedy generation or final cache')
                    require(all(bitwise_equal(arrays[k],passive_arrays[k]) for k in arrays),'Capture/calibration changed native branches or routes')
                require(n==len(generated)-1 and n<=maximum-1,'Decode count excludes native prefill')
                eos=model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos]) if eos is not None else set()
                require(not any(t in eos for t in observer.input_token_ids),'EOS was used as a later decode input')
                arrays.update(input_token_ids=torch.tensor(observer.input_token_ids,dtype=torch.int64),
                    next_token_ids=torch.tensor(generated[1:],dtype=torch.int64),decode_steps=torch.arange(n,dtype=torch.int64),
                    absolute_positions=torch.arange(prompt_length,prompt_length+n,dtype=torch.int64))
                trial_calibration={'id':row['id'],'passed':True,'states_checked':observer.calibration_checks,
                    'expected_states':n*LAYERS,'expert_argument_checks':observer.route_checks,
                    'residual_checks':observer.residual_checks,'evidence_sufficient':n>0,
                    'native_norm_gate_bitwise_equal':True,'native_gate_expert_arguments_bitwise_equal':True,
                    'devices':dict(observer.route_devices),
                    'all_replay_devices_cuda':bool(observer.route_devices) and all(v.startswith('cuda') for v in observer.route_devices.values())}
                require(observer.calibration_checks==observer.route_checks==n*LAYERS and observer.residual_checks==2*n*LAYERS,
                        'Calibration coverage is incomplete')
                metadata={'schema':SCHEMA,'model_key':'qwen36','repo':REPO,'model_revision':REVISION,
                    'request_identity':identity,'id':row['id'],'document_group':row['document_group'],
                    'prompt_sha256':hashlib.sha256(row['prompt'].encode()).hexdigest(),'prompt_length':prompt_length,
                    'prefill_token_ids':row['input_ids'],'input_token_ids':observer.input_token_ids,
                    'generated_token_ids':generated,'n_decode':n,'max_new_tokens':maximum,
                    'stop_reason':'eos' if generated[-1] in eos else 'length','smoke':smoke,
                    'hook_generation_equal':True if smoke else None,'smoke_coverage_sufficient':n>0 if smoke else None,
                    'native_branches_equal_to_passive_capture':True if smoke else None,
                    'cache_checks':observer.cache_checks,'cache_payload_final_equal':True if smoke else None,
                    'cache_validation_coverage':'Every-forward object identity/length and recurrent presence; smoke additionally fingerprints final KV/conv/recurrent tensors across capture-off/passive/audited runs.',
                    'calibration':trial_calibration,'torch_cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                    'torch_cuda_peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                    'capture_wall_seconds':time.perf_counter()-start,'model_setup_sha256':sha_file(outdir/'model_setup.json'),
                    'model_load_path':str(load_path.resolve()),'model_load_sha256':sha_file(load_path),
                    'at':now()}
            check_lease(lease);folder.mkdir(parents=True,exist_ok=True)
            reserve(sum(v.numel()*v.element_size() for v in arrays.values())+(1<<20))
            _save_trace(folder/'trace.safetensors',arrays);atomic_json(folder/'metadata.json',metadata)
            trace={'id':row['id'],'document_group':row['document_group'],'n_decode':n,
                'trace_path':str((folder/'trace.safetensors').resolve()),'trace_sha256':sha_file(folder/'trace.safetensors'),
                'metadata_path':str((folder/'metadata.json').resolve()),'metadata_sha256':sha_file(folder/'metadata.json')}
            atomic_json(folder/'complete.json',{'passed':True,'schema':SCHEMA,'id':row['id'],'request_identity':identity,
                'trace':trace,'trace_sha256':trace['trace_sha256'],'metadata_sha256':trace['metadata_sha256'],
                'calibration':trial_calibration,'at':now()})
            traces.append(trace);receipts[row['id']]=sha_file(folder/'complete.json');calibration.append(trial_calibration)
            del arrays,observer,passive_arrays,reference_cache
            print(json.dumps({'phase':'qwen36_request_committed','smoke':smoke,'requests':len(traces),
                'total':len(requests),'id':row['id'],'n_decode':n}),flush=True)
        aggregate={'passed':True,'model_key':'qwen36','model_revision':REVISION,'requests':len(traces),
            'n_decode':sum(t['n_decode'] for t in traces),'per_request':calibration,
            'states_checked':sum(x['states_checked'] for x in calibration),
            'replay_current_worker_only':replay.summary(),
            'all_completed_request_replay_devices_cuda':any(x['states_checked'] for x in calibration) and
                all(x['all_replay_devices_cuda'] for x in calibration if x['states_checked']),
            'native_norm_gate_bitwise_equal':True,
            'native_gate_expert_arguments_bitwise_equal':True,'at':now()}
        atomic_json(outdir/'native_calibration.json',aggregate)
        manifest={'passed':True,'schema':SCHEMA,'model_key':'qwen36','repo':REPO,'model_revision':REVISION,
            'traces':traces,'request_receipts':receipts,'native_calibration_sha256':sha_file(outdir/'native_calibration.json'),
            'model_setup_sha256':sha_file(outdir/'model_setup.json'),'smoke':smoke,'at':now()}
        atomic_json(outdir/'trace_manifest.json',manifest)
        atomic_json(outdir/'complete.json',{'passed':True,'manifest_sha256':sha_file(outdir/'trace_manifest.json'),
            'native_calibration_sha256':sha_file(outdir/'native_calibration.json'),'requests':len(traces),'at':now()})
        return manifest
    finally:
        replay.modules.clear();modules.clear();del replay,model
        torch.cuda.synchronize()
