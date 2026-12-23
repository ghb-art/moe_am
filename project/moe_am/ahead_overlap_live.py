"""Actual-model asynchronous ahead-distance timing, under external GPU guard.

The predictor is observational: its CPU-ready IDs never enter native routing.
Each request owns its snapshots and a bounded FIFO until fully drained.  A
consumer-ready result is compared with the GPU timestamp at expert entry; no
expert transfer is performed or claimed by this worker.
"""
from __future__ import annotations
import argparse
import gzip
import json
import random
import time
from pathlib import Path

from .ahead_overlap_core import span
from .ahead_overlap_queue import BoundedAheadQueue
from .ahead_overlap_replay import TARGETS, DISTANCES, make_index
from .common import atomic_json, check_lease, digest, now, read_json, sha_file

REV='604d5664dddd88a0433dbae533b7fe9472482de0'
PRIOR=Path('/opt/moe/data/results/deepseek_five_core_comparison_v1')
REPLAY=Path('/opt/moe/data/results/deepseek_ahead_overlap_v1')


def refs(rid):
    folder=REPLAY/'accuracy/requests'/digest(rid)[:24]
    receipt=read_json(folder/'complete.json');path=folder/'events.jsonl.gz'
    if not receipt.get('passed') or receipt['request_id']!=rid or sha_file(path)!=receipt['events_sha256']:
        raise ValueError('Ahead replay request receipt differs')
    rows={}
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for line in f:
            row=json.loads(line);key=(row['decode_step'],row['target_layer'],row['distance'])
            if key in rows:raise ValueError('Duplicate reference event')
            rows[key]=row
    return rows


class Predictor:
    def __init__(self,torch,gate,original,index,record,stream,a,m,lease,*,audit=False):
        from .local_single_graph import request_mapping
        from .local_split_core import empty_online
        self.torch,self.gate,self.original,self.index=torch,gate,original,index
        self.record,self.stream,self.a,self.m,self.lease=record,stream,a,m,lease
        self.audit=audit;self.results={};self.pending={};self.committed=-1
        allowed,offrank,onrank=request_mapping(original.index.coordinates,original.index.groups,
                                               record['id'],record['document_group'],64)
        device=gate.device
        self.allowed=torch.tensor(allowed,dtype=torch.bool,device=device)
        self.offrank=torch.tensor(offrank,dtype=torch.int64,device=device)
        self.onrank=torch.tensor(onrank,dtype=torch.int64,device=device)
        self.allowed_count=sum(allowed)
        # Full historical branches are one shared GPU copy, built by the owner.
        self.off_a=original.full_a;self.off_m=original.full_m
        self.online={target:empty_online(torch,64,64,2048,device) for target in TARGETS}
        self.distance=None

    def predict(self,item):
        from .local_single_fused import match_raw
        from .local_first_rms_ab_v1 import route_one
        from .five_core_evaluation import _tensor_sha
        torch=self.torch;check_lease(self.lease)
        if item.step-1!=self.committed or item.cutoff!=self.committed:
            raise ValueError('Live online history cutoff differs')
        payload=item.payload;target=item.target;source=item.source;d=target-source
        if self.distance is None:self.distance=d
        if d!=self.distance:raise ValueError('Distance cannot change during a request')
        with torch.inference_mode(),torch.cuda.stream(self.stream):
            self.stream.wait_event(payload['ready'])
            start=torch.cuda.Event(enable_timing=True);start.record(self.stream)
            norm,gate=self.gate.layers[target]
            _,found=match_raw(self.index[d,target],self.online[target],self.allowed,self.offrank,
                self.onrank,item.step,self.allowed_count,self.a[item.step,source],
                self.m[item.step,source-1],norm.weight,gate.weight,backend='triton')
            offline=torch.where(found.area==0,found.index,0).reshape(1)
            online=torch.where(found.area==1,found.index,0).reshape(1)
            state=payload['z']
            for branch,layer in span(source,target):
                off=(self.off_a if branch=='a' else self.off_m)[:,layer].index_select(0,offline).reshape(-1)
                on=(self.a if branch=='a' else self.m)[:,layer].index_select(0,online).reshape(-1)
                value=torch.where(found.area==0,off,on)
                state=state+value
            reason=torch.where((found.reason==0)&~torch.isfinite(state).all(),5,found.reason)
            state=torch.where(reason==0,state,payload['z'])
            ids=route_one(self.gate,target,state,'gamma_only')[2].reshape(-1)
            end=torch.cuda.Event(enable_timing=True);end.record(self.stream)
            delivered=ids.cpu().tolist()  # required consumer boundary
            ready_ns=time.perf_counter_ns()
            area,position,why=(int(x.item()) for x in (found.area,found.index,reason))
            if why: candidate=None
            elif area==0:
                rid,u=self.original.index.coordinates[position];candidate={'request_id':rid,'decode_step':u}
            elif area==1:
                if not 1<=position<item.step:raise ValueError('Online future history selected')
                candidate={'request_id':self.record['id'],'decode_step':position}
            else:raise ValueError('Unexpected matched area')
            self.pending[target]=(found.query_keys,found.query_valid)
            self.results[item.step,target]={'predicted_ids':delivered,'candidate':candidate,
                'fallback_code':why,'cpu_ready_ns':ready_ns,'gpu_start':start,'gpu_end':end,
                'state_sha256':_tensor_sha(state) if self.audit else None}

    def commit(self,item):
        from .local_single_fused_stage import stage_into_existing_slot
        torch=self.torch;check_lease(self.lease)
        if item.step!=self.committed+1 or set(self.pending)!=set(TARGETS):
            raise ValueError('Incomplete live query keys at commit')
        with torch.inference_mode(),torch.cuda.stream(self.stream):
            self.stream.wait_event(item.payload)
            for target in TARGETS:
                q,valid=self.pending[target]; dest=self.online[target]
                stage_into_existing_slot(dest,item.step,q,valid,self.a[item.step,target],self.m[item.step,target-1])
                finite=torch.ones((),dtype=torch.bool,device=self.gate.device)
                for branch,layer in span(target-self.distance,target):
                    finite=finite & torch.isfinite((self.a if branch=='a' else self.m)[item.step,layer]).all()
                dest.attention_value_valid[item.step]=dest.attention_value_valid[item.step] & finite
                dest.moe_value_valid[item.step]=dest.moe_value_valid[item.step] & finite
            self.pending.clear();self.committed=item.step


class Observer:
    def __init__(self,torch,model,modules,stream,lease,distance,actor,a,m,z,native):
        from .adapters import hidden_input,tensor_output
        self.torch,self.model,self.modules,self.stream,self.lease=torch,model,modules,stream,lease
        self.distance,self.actor,self.a,self.m,self.z,self.native=distance,actor,a,m,z,native
        self.hidden_input,self.tensor_output=hidden_input,tensor_output
        self.calls=0;self.step=-1;self.phase=None;self.handles=[];self.boundaries={};self.seen=set()
        self.prefill_start=self.prefill_end=self.decode_start=None
    def mark(self):
        e=self.torch.cuda.Event(enable_timing=True);e.record(self.stream);return e
    def pre(self,module,args,kwargs):
        check_lease(self.lease); ids=kwargs.get('input_ids',args[0] if args else None)
        if ids is None or ids.ndim!=2 or ids.shape[0]!=1:raise ValueError('Invalid batch')
        if self.calls==0:self.phase='prefill';self.prefill_start=time.perf_counter_ns()
        else:
            if ids.shape[1]!=1 or self.calls>64:raise ValueError('Invalid decode position')
            self.phase='decode';self.step=self.calls-1;self.seen=set()
            if self.calls==1:self.decode_start=time.perf_counter_ns()
        self.calls+=1
    def post(self,module,args,kwargs,output):
        if self.phase=='prefill':self.prefill_end=time.perf_counter_ns()
        elif self.actor:
            if self.seen!=set(TARGETS):raise ValueError('Missing prediction triggers')
            self.actor.publish(self.step,self.mark())
    def branch(self,name,layer):
        def hook(module,args,output):
            if self.phase=='decode' and self.actor:
                value=self.tensor_output(output)
                if tuple(value.shape)!=(1,1,2048) or value.dtype!=self.torch.bfloat16:
                    raise ValueError('Native branch shape differs')
                (self.a if name=='a' else self.m)[self.step,layer].copy_(value.reshape(-1),non_blocking=True)
        return hook
    def source(self,source):
        def hook(module,args,kwargs):
            if self.phase!='decode' or not self.actor:return
            target=source+self.distance
            if target in self.seen:raise ValueError('Repeated target prediction')
            trigger=self.mark();value=self.hidden_input(args,kwargs)
            self.z[self.step,target-4].copy_(value.reshape(-1),non_blocking=True)
            ready=self.mark();self.boundaries[self.step,target]={'trigger':trigger}
            self.actor.submit(self.step,target,{'z':self.z[self.step,target-4], 'ready':ready})
            self.seen.add(target)
        return hook
    def gate(self,layer):
        def hook(module,args,output):
            if self.phase!='decode':return
            ids=output[2].reshape(-1)
            self.native[self.step,layer-4].copy_(ids,non_blocking=True)
        return hook
    def experts(self,layer):
        def hook(module,args):
            if self.phase!='decode':return
            if self.actor:self.boundaries[self.step,layer]['experts']=self.mark()
        return hook
    def __enter__(self):
        self.handles=[self.model.register_forward_pre_hook(self.pre,with_kwargs=True),
                      self.model.register_forward_hook(self.post,with_kwargs=True)]
        for layer in range(27):
            _,a,m,norm=self.modules[layer]
            if self.actor:
                self.handles.extend((a.register_forward_hook(self.branch('a',layer)),
                                     m.register_forward_hook(self.branch('m',layer))))
                if layer+self.distance in TARGETS:
                    self.handles.append(norm.register_forward_pre_hook(self.source(layer),with_kwargs=True))
            if layer in TARGETS:
                self.handles.append(m.gate.register_forward_hook(self.gate(layer)))
                self.handles.append(m.experts.register_forward_pre_hook(self.experts(layer)))
        return self
    def __exit__(self,*unused):
        for h in self.handles:h.remove()
        self.handles.clear()


def trial(context, record, prompt, metadata, trace, method, *, maximum=65, audit=False):
    import torch
    from .adapters import input_device,reset_request_state
    from .collector import generation_config
    from .history_live_clock import GPUClockProbe,clock_origin_bounds,deadline_delta,take_cuda_anchor
    from .local_cross_layer_request import _stop_reason
    model,tok,modules,gate,original,index,lease=context
    device=gate.device;model_stream=torch.cuda.current_stream(device=device)
    prediction_stream=torch.cuda.Stream(device=device)
    distance=None if method=='pure' else int(method[1:])
    with torch.inference_mode():
        a=torch.empty((64,27,2048),dtype=torch.bfloat16,device=device)
        m=torch.empty_like(a);z=torch.empty((64,len(TARGETS),2048),dtype=torch.bfloat16,device=device)
        native=torch.empty((64,len(TARGETS),6),dtype=torch.int64,device=device)
        predictor=(None if distance is None else Predictor(torch,gate,original,index,record,
                    prediction_stream,a,m,lease,audit=audit))
        actor=(None if predictor is None else BoundedAheadQueue(record['id'],TARGETS,distance,
                    predictor.predict,predictor.commit,capacity=2048))
        observer=Observer(torch,model,modules,model_stream,lease,distance,actor,a,m,z,native)
        first=take_cuda_anchor(torch,model_stream);clock=GPUClockProbe(torch,device,interval_seconds=.1);clock.start()
        start=time.perf_counter_ns();closed=False
        try:
            ids=tok.encode(prompt,add_special_tokens=True,truncation=False)
            if ids!=metadata['input_ids']:raise ValueError('Input token IDs changed')
            x=torch.tensor([ids],dtype=torch.long,device=input_device(model))
            reset_request_state(model);torch.manual_seed(17)
            with observer:
                output=model.generate(input_ids=x,attention_mask=torch.ones_like(x),
                                      generation_config=generation_config(model,maximum))
                generated=output.sequences[0,len(ids):].detach().cpu().tolist()
                model_stream.synchronize(); text=tok.decode(generated,skip_special_tokens=True)
                text_ready=time.perf_counter_ns()
            steps=len(generated)-1
            if not 1<=steps<=64:raise ValueError('Invalid real decode count')
            queue_stats=None if actor is None else actor.drain(timeout=120)
            if actor is not None:prediction_stream.synchronize()
            complete=time.perf_counter_ns();samples=clock.close();closed=True
            last=take_cuda_anchor(torch,model_stream)
            if clock.error:raise RuntimeError('Clock probe failed') from clock.error
            calibration=clock_origin_bounds(first,last,intermediate=samples)
            expected=trace['input_token_ids'][:steps].tolist()+[int(trace['next_token_ids'][steps-1])]
            if generated!=expected:raise ValueError('Native generated tokens changed')
            if not torch.equal(native[:steps].cpu(),trace['expert_ids'][:steps,3:26]):
                raise ValueError('Native routing changed')
            if audit and actor is not None:
                if not torch.equal(a[:steps].cpu(),trace['a'][:steps]) or not torch.equal(m[:steps].cpu(),trace['ffn'][:steps]):
                    raise ValueError('Real branch outputs changed')
                for t in range(steps):
                    for target in TARGETS:
                        source=target-distance
                        if not torch.equal(z[t,target-4].cpu(),trace['router_residual'][t,source-1]):
                            raise ValueError('Real source residual changed')
            events=[]
            if predictor is not None:
                reference=refs(record['id'])
                timing={(t,l):(submitted,started,ready) for t,l,submitted,started,ready in actor.times}
                for (step,target), result in sorted(predictor.results.items()):
                    old=reference[step,target,distance]
                    if (result['candidate']!=old['candidate'] or set(result['predicted_ids'])!=set(old['predicted_ids'])
                            or (audit and result['state_sha256']!=old['state_sha256'])):
                        raise ValueError('Live prediction differs from replay '+str((step,target,distance)))
                    marker=observer.boundaries[step,target]
                    deadline=deadline_delta(first,marker['experts'],calibration,result['cpu_ready_ns'])
                    latency=deadline_delta(first,marker['trigger'],calibration,result['cpu_ready_ns'])
                    submitted,worker_start,worker_end=timing[step,target]
                    events.append({'step':step,'target_layer':target,'distance':distance,
                        'candidate':result['candidate'],'predicted_ids':result['predicted_ids'],
                        'recall_at_6':len(set(result['predicted_ids']) & set(old['truth_ids']))/6,
                        'full_set_hit':set(result['predicted_ids'])==set(old['truth_ids']),
                        'expert_deadline_status':deadline['classification'],
                        'expert_slack_low_ms':None if deadline['delta_low_ns'] is None else deadline['delta_low_ns']/1e6,
                        'expert_slack_high_ms':None if deadline['delta_high_ns'] is None else deadline['delta_high_ns']/1e6,
                        'prediction_latency_low_ms':None if latency['delta_high_ns'] is None else -latency['delta_high_ns']/1e6,
                        'prediction_latency_high_ms':None if latency['delta_low_ns'] is None else -latency['delta_low_ns']/1e6,
                        'cpu_queue_wait_ms':(worker_start-submitted)/1e6,
                        'cpu_worker_wall_ms':(worker_end-worker_start)/1e6,
                        'gpu_stream_span_ms':result['gpu_start'].elapsed_time(result['gpu_end'])})
                if len(events)!=steps*len(TARGETS):raise ValueError('Missing delivered predictions')
            return {'method':method,'request_id':record['id'],'passed':True,'decode_forwards':steps,
                'generated_token_ids':generated,'stop_reason':_stop_reason(generated,model.generation_config.eos_token_id,maximum),
                'prefill_ms':(observer.prefill_end-observer.prefill_start)/1e6,
                'decode_wall_ms':(text_ready-observer.decode_start)/1e6,
                'text_ready_ms':(text_ready-start)/1e6,'tail_drain_ms':(complete-text_ready)/1e6,
                'complete_ms':(complete-start)/1e6,'queue':queue_stats,'clock':calibration,
                'events':events,'audit_branch_bitwise':bool(audit and actor is not None),
                'actual_expert_transfers_performed':False,'text_length':len(text)}
        finally:
            if not closed:clock.close()
            if actor is not None and actor.worker.is_alive():
                # A live worker implies its slots cannot be reused. Exit this
                # experimental process; the controller must verify release.
                raise RuntimeError('Prediction worker did not drain; worker process must terminate')


def main():
    import torch
    from .five_core_evaluation import load_context,load_request_record
    from .five_core_live import assemble_input
    from .history_capture_v2 import validate_architecture
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    from .gamma_async_report import REQUEST_IDS
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);args=p.parse_args()
    job=read_json(args.job);check_lease(job['lease_path'])
    prior=read_json(REPLAY/'report/complete.json')
    if not prior.get('passed') or prior['identity']!=job['replay_identity']:
        raise ValueError('Completed replay identity required')
    _,records,gate,invalid,binding=load_context(dict(job,output_dir=str(PRIOR)),'local_first')
    if invalid or len(records)!=50:raise ValueError('Original request binding invalid')
    started=time.perf_counter_ns()
    original,index=make_index(records,gate,job['lease_path'])
    ordered=sorted(records,key=lambda r:str(r['id']))
    original.full_a=torch.cat([r['a'][1:] for r in ordered],0).to(gate.device)
    original.full_m=torch.cat([r['ffn'][1:] for r in ordered],0).to(gate.device)
    index_ms=(time.perf_counter_ns()-started)/1e6
    started=time.perf_counter_ns()
    model,tok,_,proof=load_native(dict(job,model_key='deepseek',revision=REV))
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    load_ms=(time.perf_counter_ns()-started)/1e6
    placement={str(d):sum(p.numel()*p.element_size() for p in model.parameters() if p.device==d)
               for d in {p.device for p in model.parameters()}}
    if set(placement)!={'cuda:0'}:raise ValueError('Full GPU model placement required')
    manifest=read_json(PRIOR/'source_manifest.json')
    items={r['id']:r for r in manifest['traces']}
    prompts={r['id']:r for r in (json.loads(s) for s in Path(manifest['prompt_path']).read_text().splitlines() if s.strip())}
    byid={r['id']:r for r in records};prepared={}
    for rid in REQUEST_IDS:
        meta=read_json(items[rid]['metadata_path']);inp=assemble_input(prompts[rid],items[rid],meta)
        prepared[rid]=(byid[rid],inp,meta,load_request_record(byid[rid]))
    root=Path(job['output_dir']);stage=job['stage']
    if stage not in ('smoke','timing'):raise ValueError('Unknown stage')
    ctx=(model,tok,modules,gate,original,index,job['lease_path'])
    atomic_json(root/stage/'setup.json',{'identity':job['identity'],'placement_bytes':placement,
        'history_build_ms':index_ms,'model_load_ms':load_ms,'runtime':torch.__version__,
        'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'proof':proof,'binding':binding})
    methods=['pure','d1','d2','d3'];random.Random(17).shuffle(methods)
    if stage=='smoke':schedule=[(rid,0,m) for rid in REQUEST_IDS[:2] for m in methods]
    else:schedule=[(rid,round_,(methods[(i+round_)%4:]+methods[:(i+round_)%4]))
                   for round_ in range(3) for i,rid in enumerate(REQUEST_IDS)]
    if stage=='timing':schedule=[(rid,round_,method) for rid,round_,ordered_methods in schedule for method in ordered_methods]
    for rid,round_,method in schedule:
        check_lease(job['lease_path']);key=digest([rid,round_,method])[:24]
        dest=root/stage/'trials'/key;receipt=dest/'complete.json'
        if receipt.exists():
            saved=read_json(receipt)
            if saved['identity']!=job['identity'] or sha_file(dest/'trial.json')!=saved['trial_sha256']:
                raise ValueError('Trial receipt differs')
            continue
        record,inp,meta,trace=prepared[rid]
        # Warm up the actual path with the same prompt, then reset request state.
        trial(ctx,record,inp['prompt'],meta,trace,method,maximum=9,audit=(stage=='smoke'))
        data=trial(ctx,record,inp['prompt'],meta,trace,method,
                   maximum=9 if stage=='smoke' else 65,audit=(stage=='smoke'))
        data['round']=round_;dest.mkdir(parents=True,exist_ok=True)
        atomic_json(dest/'trial.json',data)
        atomic_json(receipt,{'identity':job['identity'],'passed':True,'request_id':rid,
            'method':method,'round':round_,'trial_sha256':sha_file(dest/'trial.json'),'completed_at':now()})
        print(json.dumps({'stage':stage,'request':rid,'round':round_,'method':method}),flush=True)
    atomic_json(root/stage/'complete.json',{'identity':job['identity'],'passed':True,
        'trials':len(schedule),'completed_at':now()})


if __name__=='__main__':main()
