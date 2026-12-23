"""Independent existing WildChat calibration; no GSM evaluation leakage."""
from pathlib import Path
import json,time,random
from .common import read_json,atomic_json,sha_file,check_lease
from .speculating_core import quasi,estimator_class

MANIFEST=Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1/collection/validation/trace_manifest.json')


def split():
    rows=read_json(MANIFEST)['traces'];groups={}
    for r in rows:groups.setdefault(r['category'],[]).append(r)
    train=[];valid=[]
    for category in sorted(groups):
        ordered=sorted(groups[category],key=lambda x:x['id'])
        if len(ordered)!=10:raise ValueError('Expected eight independent WildChat categories x10')
        train+=ordered[:8];valid+=ordered[8:]
    if len(train)!=64 or len(valid)!=16:raise ValueError('Calibration split changed')
    if {r['document_group'] for r in train}&{r['document_group'] for r in valid}:raise ValueError('Group leakage')
    return train,valid


def prepare(ctx,root):
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from safetensors.torch import save_file
    started=time.perf_counter();train,valid=split();data=[]
    for row in train+valid:
        check_lease(ctx.lease_path)
        if sha_file(row['trace_path'])!=row['trace_sha256']:raise ValueError('WildChat source changed')
        with safe_open(row['trace_path'],framework='pt',device='cpu') as f:
            data.append({k:f.get_tensor(k) for k in ('router_residual','router_logits','expert_ids','expert_weights')})
    train_n=sum(len(x['expert_ids']) for x in data[:64]);valid_n=sum(len(x['expert_ids']) for x in data[64:])
    z=torch.cat([d['router_residual'] for d in data]);ids=torch.cat([d['expert_ids'] for d in data]);weights=torch.cat([d['expert_weights'] for d in data]);logits=torch.cat([d['router_logits'] for d in data])
    defaults=torch.zeros(26,64,2048,dtype=torch.float32);counts=torch.zeros(26,64,dtype=torch.int64)
    numerical=[];native_checks=0
    with torch.inference_mode():
        # Exact original single-event shapes for native label replay.
        for request in data[:2]:
            for t in range(min(8,len(request['expert_ids']))):
                for l in range(1,27):
                    h=ctx.modules[l][3](request['router_residual'][t,l-1].to(ctx.model_stream.device).reshape(1,1,-1))
                    actual=ctx.modules[l][2].gate(h)
                    if (not torch.equal(actual[2].reshape(-1).cpu(),request['expert_ids'][t,l-1])
                            or not torch.equal(actual[0].reshape(-1).cpu(),request['router_logits'][t,l-1])):
                        raise ValueError('Native BF16 Gate calibration did not replay')
                    native_checks+=1
        # Unweighted routed-expert output means, conditional on selection.
        # Existing pinned masters and one idle engine slot, no weight copies.
        slot=ctx.expert_slot_engine.slots[0]
        for l in range(1,27):
            ctx.guard();h=ctx.modules[l][3](z[:train_n,l-1].to(ctx.model_stream.device)).reshape(-1,2048)
            experts=ctx.modules[l][2].experts
            for e in range(64):
                selected=(ids[:train_n,l-1]==e).any(-1).nonzero().reshape(-1)
                counts[l-1,e]=len(selected)
                if not len(selected):continue
                gu,down=slot
                gu.copy_(experts.gate_up_proj[e],non_blocking=True);down.copy_(experts.down_proj[e],non_blocking=True)
                current=h[selected.to(h.device)];g,u=F.linear(current,gu).chunk(2,-1)
                value=F.linear(experts.act_fn(g)*u,down)
                defaults[l-1,e]=(value.double().sum(0)/len(selected)).cpu().float()
                if e==0:
                    one=current[:1];g1,u1=F.linear(one,gu).chunk(2,-1);v=F.linear(experts.act_fn(g1)*u1,down)
                    numerical.append(dict(layer=l,batch_vs_single_max_abs=float((v.float()-value[:1].float()).abs().max())))
            print(json.dumps(dict(stage='default_vectors',layer=l,total=26)),flush=True)
        defaults_gpu=defaults.to(ctx.model_stream.device)
        features=torch.empty((len(z),25,2048),dtype=torch.bfloat16)
        for source in range(1,26):
            # All source IDs/weights belong to that same actual source layer.
            q=quasi(z[:,source-1].to(ctx.model_stream.device),defaults_gpu[source-1],
                ids[:,source-1].to(ctx.model_stream.device),weights[:,source-1].to(ctx.model_stream.device),ctx.modules[source+1][3])
            features[:,source-1]=q.cpu()
    root.mkdir(parents=True,exist_ok=True)
    save_file(dict(defaults=defaults,counts=counts),str(root/'defaults.safetensors'))
    save_file(dict(q=features,logits=logits[:,1:].contiguous(),ids=ids[:,1:].contiguous()),str(root/'estimator_data.safetensors'))
    receipt=dict(passed=True,train_requests=[r['id'] for r in train],validation_requests=[r['id'] for r in valid],
        train_unique_tokens=train_n,validation_unique_tokens=valid_n,train_examples=train_n*25,
        default_vector_definition='unweighted routed expert output conditional mean; FP64 sum/FP32 stored',
        shared_experts='preserved in real model; omitted from approximate default vector as original paper only specifies routed experts',
        mean_numerical_audit=numerical,native_gate_exact_checks=native_checks,
        training_scope='local pilot on existing independent WildChat, not paper4-5M unique-token training',
        seconds=time.perf_counter()-started,source_manifest_sha256=sha_file(MANIFEST),
        files={str(p):sha_file(p) for p in (root/'defaults.safetensors',root/'estimator_data.safetensors')})
    atomic_json(root/'complete.json',receipt);return receipt


def train(ctx,root):
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file,save
    started=time.perf_counter();receipt=read_json(root/'complete.json');n=receipt['train_unique_tokens']
    data=load_file(str(root/'estimator_data.safetensors'));torch.manual_seed(17)
    model=estimator_class()().to(ctx.model_stream.device)
    q=data['q'].to(ctx.model_stream.device).float();y=data['logits'].to(q.device)
    target_ids=data['ids'][n:].to(q.device)
    layers=torch.arange(2,27,device=q.device).repeat(n)
    train_x=q[:n].reshape(-1,2048);train_y=y[:n].reshape(-1,64)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    generator=torch.Generator(device='cpu').manual_seed(17);history=[];best=None;best_state=None
    for epoch in range(20):
        ctx.guard();model.train();order=torch.randperm(len(train_x),generator=generator);losses=[]
        for indices in order.split(512):
            i=indices.to(q.device);optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(train_x[i],layers[i])
            loss=F.kl_div(F.log_softmax(pred.float(),-1),F.softmax(train_y[i].float(),-1),reduction='batchmean')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
        model.eval();recalls=[]
        with torch.inference_mode():
            for l in range(25):
                ll=torch.full((len(q)-n,),l+2,device=q.device,dtype=torch.long)
                p=model(q[n:,l],ll).float().softmax(-1).topk(6,dim=-1,sorted=False).indices
                recalls.append(float((p.unsqueeze(-1)==target_ids[:,l,None,:]).any(-1).float().mean()))
        value=sum(recalls)/25;row=dict(epoch=epoch+1,loss=sum(losses)/len(losses),validation_recall=value,layer_recalls=recalls)
        history.append(row);print(json.dumps(dict(stage='train_estimator',epoch=epoch+1,validation_recall=value)),flush=True)
        if best is None or value>best:
            # Keep a single CPU best state; repeated67MB checkpoint writes can
            # queue behind the32MiB/s limit and delay same-filesystem lease
            # fsync. Write once after training, with bounded flush chunks.
            best=value;best_state={k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()}
    import os
    payload=save(best_state);temporary=root/'estimator_best.partial'
    with temporary.open('wb') as f:
        for offset in range(0,len(payload),4<<20):
            f.write(payload[offset:offset+(4<<20)]);f.flush();os.fsync(f.fileno())
    temporary.replace(root/'estimator_best.safetensors')
    result=dict(passed=True,unique_train_tokens=n,epochs=20,batch_size=512,learning_rate=3e-4,
        parameter_count=sum(p.numel() for p in model.parameters()),best_validation_recall=best,
        hybrid_targets=[2,3],hybrid_rule='a-priori first two predicted MoE layers; not selected on GSM evaluation',
        history=history,seconds=time.perf_counter()-started,checkpoint_sha256=sha_file(root/'estimator_best.safetensors'))
    atomic_json(root/'training.json',result)
    # Model/optimizer/data are transient. No compiled cache or training model
    # copies are retained during timing; inference model is loaded separately.
    return result
