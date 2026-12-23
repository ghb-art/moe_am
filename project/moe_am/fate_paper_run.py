"""Bounded real-model quantization, calibration and same-round Fate experiment."""
from pathlib import Path
import gzip,json,random,statistics,time
from types import SimpleNamespace
from .common import atomic_json,read_json,check_lease,now,sha_file
from .fate_paper_policy import shallow_counts,budget_n


def build(job,guard):
    import torch
    from .deepseek_13gb_assembly_v2 import configure_allocator_cap,load_fixed_deepseek_cpu,move_nonrouted_to_cuda
    from .gamma_13g_experiment_v2 import _probe,memory_plan,REVISION
    from .cuda_driver_uuid import verify_current_cuda_uuid
    from .joint_adapters import decoder_spec
    from .fate_paper_quant import Masters
    from .fate_paper_live import Inputs
    from .cache_ablation_gpu import _apply_precision
    _apply_precision(torch);torch.set_num_threads(1);torch.manual_seed(17)
    plan=memory_plan();probe=_probe()
    cap=configure_allocator_cap(torch,'cuda:0',plan,admitted=True,expected_torch_git=probe['torch_git_commit'])
    torch.cuda.current_stream();verify_current_cuda_uuid(torch,guard.latest['uuid'])
    started=time.perf_counter();model,tokenizer,layout,proof=load_fixed_deepseek_cpu(job['model_path'],revision=REVISION,plan=plan,allocator_receipt=cap)
    move_nonrouted_to_cuda(model,layout,'cuda:0',plan=plan,allocator_receipt=cap,observe=guard)
    spec,modules=decoder_spec(model,'deepseek')
    masters=Masters();quant=masters.build(model,layout,guard,lambda row:print(json.dumps(row),flush=True))
    M=torch.cuda.current_stream();C=torch.cuda.Stream();H=torch.cuda.Stream()
    pool=Inputs(torch,M,C)
    gates={l:modules[l][2].gate.weight.detach().cpu().float().contiguous() for l in range(1,27)}
    # One scratch +KV/workspace/headroom explicitly reserved before deriving cache slots.
    fixed=torch.cuda.memory_allocated();reserve=900_000_000+800_000_000+400_000_000
    n=min(1664,int((11_000_000_000-fixed-reserve)//masters.per_expert[4]))
    if n<26 or min(shallow_counts(n).values())<1:raise RuntimeError('Paper cache budget does not support this model')
    arena=torch.empty((n,masters.per_expert[4]),device=M.device,dtype=torch.uint8)
    result=SimpleNamespace(torch=torch,model=model,tokenizer=tokenizer,modules=modules,masters=masters,
        pool=pool,gates=gates,arena=arena,M=M,C=C,H=H,layout=layout,lease=job['lease_path'],guard=guard,slots=n)
    result.setup=dict(proof=proof,quantization=quant,setup_seconds=time.perf_counter()-started,
        slots=n,per_expert_bytes=masters.per_expert,cache_payload_bytes=arena.numel(),
        fixed_allocated_bytes=fixed,reserve_bytes=reserve,common_input_gpu_bytes=pool.pg.numel()*2+pool.dg.numel()*2,
        CPU_gate_bytes=sum(x.numel()*4 for x in gates.values()),method='Official HQQ optimize=True, group4=64/group2=32, axis0, BF16 metadata',
        source_revision=REVISION,torch=torch.__version__)
    return result


def execution(ctx,method,*,profile=False,counts=None,preload=True):
    from .fate_paper_cache import PackedTransfer,create_caches
    from .fate_paper_live import Execution
    if counts is None:
        if method=='lod':counts={l:6 for l in range(1,27)}
        elif method=='fate':counts=shallow_counts(ctx.slots)
        else:
            q,r=divmod(ctx.slots,26);counts={l:q+(l<=r) for l in range(1,27)}
    state=SimpleNamespace(phase='setup',step=-1,rid='setup')
    transport=PackedTransfer(ctx.masters,ctx.H,state)
    _,caches=create_caches(ctx.torch,ctx.masters,counts,transport,arc=method=='fate',arena=ctx.arena)
    run=Execution(ctx.torch,ctx.model,ctx.modules,ctx.masters,caches,transport,pool=ctx.pool,gates=ctx.gates,lease=ctx.lease,method=method)
    transport.state=run;run.profile=profile
    start=time.perf_counter()
    if preload and method!='lod':
        for l,n in counts.items():
            ctx.guard()
            for e in range(n):
                lease=caches[l].acquire((l,e));event=ctx.torch.cuda.Event();event.record(ctx.M);caches[l].release(lease,event)
    ctx.H.synchronize();ctx.M.synchronize();run.initial_load_seconds=time.perf_counter()-start
    run.counts=counts;run.install();return run


def request(ctx,run,item,*,maximum=65,audit=False,forward_only=False):
    import torch
    from .adapters import reset_request_state,input_device
    from .collector import generation_config
    from .local_cross_layer_request import _stop_reason
    started=time.perf_counter_ns();check_lease(ctx.lease);ctx.guard()
    ids=ctx.tokenizer.encode(item['prompt'],add_special_tokens=True,truncation=False)
    if ids!=item['input_ids']:raise ValueError('Input changed')
    x=torch.tensor([ids],device=input_device(ctx.model));reset_request_state(ctx.model);torch.manual_seed(17)
    run.start_request(item['id'],audit=audit)
    with torch.inference_mode():
        if forward_only:
            output=ctx.model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False)
            scores=output.logits[0,-1].float().detach().cpu();generated=[];text=''
        else:
            output=ctx.model.generate(input_ids=x,attention_mask=torch.ones_like(x),generation_config=generation_config(ctx.model,maximum))
            generated=output.sequences[0,len(ids):].detach().cpu().tolist();text=ctx.tokenizer.decode(generated,skip_special_tokens=True)
    ctx.M.synchronize();model_done=time.perf_counter_ns();text_ready,complete=run.finish_request()
    d=max(0,len(generated)-1)
    computations=[]
    for raw in run.computations:
        r={k:v for k,v in raw.items() if k not in ('begin','end')}
        if raw['begin'] is not None:r['gpu_compute_ms']=raw['begin'].elapsed_time(raw['end'])
        computations.append(r)
    result=dict(id=item['id'],method=run.method,input_ids=ids,generated_token_ids=generated,text=text,
        decode_steps=d,request_ms=(complete-started)/1e6,text_ready_ms=(text_ready-started)/1e6,
        tail_ms=(complete-text_ready)/1e6,prefill_ms=((run.decode_start if d else model_done)-started)/1e6,
        decode_ms=(model_done-run.decode_start)/1e6 if d else None,
        stop_reason=None if forward_only else _stop_reason(generated,ctx.model.generation_config.eos_token_id,maximum),
        truth=run.truth,predictions=list(run.predictor.rows),transfers=[r for r,_ in run.transport.records],computations=computations,
        audits=run.audit_checks,queue_peak=run.predictor.peak,int2_rate=run.int2_rate,
        gpu_allocated=torch.cuda.memory_allocated(),gpu_reserved=torch.cuda.memory_reserved(),
        gpu_peak_allocated=torch.cuda.max_memory_allocated(),gpu_peak_reserved=torch.cuda.max_memory_reserved())
    if run.profile:
        result['profile']={name:[{k:v for k,v in x.items() if k not in ('begin','end')}|{'ms':x['begin'].elapsed_time(x['end'])}
            for x in rows] for name,rows in [('attention',run.attention),('gate',run.gates_times),('shared',run.shared)]}
    if forward_only:result['answer_scores']=scores
    ctx.guard();return result


def calibrate_budget(ctx,root,items):
    run=execution(ctx,'lru',profile=True)
    try:r=request(ctx,run,items[0],maximum=9)
    finally:run.close()
    values=[]
    for t in range(r['decode_steps']):
        for l in range(2,27):
            moe=sum(x['gpu_compute_ms'] for x in r['computations'] if x['phase']=='decode' and x['step']==t and x['layer']==l-1)
            other=sum(x['ms'] for name in ('attention','gate','shared') for x in r['profile'][name]
                if x['phase']=='decode' and x['step']==t and x['layer']==(l-1 if name=='shared' else l))
            values.append(dict(step=t,target=l,T_ms=moe+other))
    copy=[];source=ctx.masters.layers[1,4][0];dest=ctx.arena[0]
    for i in range(8):
        with ctx.torch.cuda.stream(ctx.H):
            a=ctx.torch.cuda.Event(enable_timing=True);b=ctx.torch.cuda.Event(enable_timing=True)
            a.record(ctx.H);dest.copy_(source,non_blocking=True);b.record(ctx.H)
        b.synchronize()
        if i>=3:copy.append(a.elapsed_time(b))
    T=statistics.mean(x['T_ms'] for x in values);io=statistics.median(copy);n=budget_n(T,io)
    result=dict(passed=True,T_ms=T,expert_copy_ms=io,prefetch_n=n,per_event=values,transfer_samples_ms=copy,
        scope='Actual single-token attention/Gate/shared Events plus expert compute+dequant Events after acquire; CPU gaps may remain, no demand-copy wait included inside expert compute Events')
    atomic_json(root/'calibration_budget.json',result);return n


def calibrate_quality(ctx,root,calibration,n):
    # Independent MMLU dev questions; the 5 system timing requests are untouched.
    records=read_json(root/'mmlu.json')['items'];labels={k:ctx.tokenizer.encode(' '+k,add_special_tokens=False) for k in 'ABCD'}
    if any(len(v)!=1 for v in labels.values()):raise ValueError('MMLU answer encoding is not single Token')
    outcomes=[]
    for setting in ('bf16',0.,.25,.5):
        run=execution(ctx,'fate');run.budgets={l:n for l in range(1,27)}
        run.int2_rate=0 if setting=='bf16' else setting;run.bf16_reference=setting=='bf16'
        if setting=='bf16':run.enabled=False
        correct=0;examples=[]
        try:
            for record in records:
                ids=ctx.tokenizer.encode(record['prompt'],add_special_tokens=True,truncation=False)
                r=request(ctx,run,dict(record,input_ids=ids),forward_only=True)
                scores=r.pop('answer_scores');chosen=max('ABCD',key=lambda k:float(scores[labels[k][0]]))
                correct+=chosen==record['answer'];examples.append(dict(id=record['id'],chosen=chosen,answer=record['answer']))
        finally:run.close()
        row=dict(setting=setting,correct=correct,total=len(records),accuracy=correct/len(records),examples=examples)
        outcomes.append(row);atomic_json(root/'quality_calibration_progress.json',outcomes)
        print(json.dumps(dict(stage='quality_calibration',setting=setting,correct=correct,total=len(records))),flush=True)
    baseline=outcomes[0]['accuracy'];eligible=[r['setting'] for r in outcomes[1:] if baseline-r['accuracy']<=.01]
    chosen=max(eligible) if eligible else 0.
    result=dict(passed=True,selected_int2_rate=chosen,baseline_accuracy=baseline,outcomes=outcomes,
        observed_one_percentage_point_condition=bool(eligible),scope='32 MMLU dev samples; empirical calibration, not a population quality guarantee')
    atomic_json(root/'calibration_quality.json',result);return chosen


def save(path,value):
    path.parent.mkdir(exist_ok=True,parents=True)
    temporary=path.with_name('.'+path.name+'.partial')
    with temporary.open('wb') as f,gzip.GzipFile(fileobj=f,mode='wb',mtime=0) as z:
        z.write(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode())
    temporary.replace(path)


def cache_state(run):
    result={}
    for l,c in run.caches.items():
        c.transport.stream.synchronize()
        entry=dict(clock=c._clock,slots=[dict(key=s.key,touched=s.touched,generation=s.generation,
            first_actual=getattr(s,'first_actual',False)) for s in c._slots])
        if c.arc is not None:entry['arc']=dict(p=c.arc.p,**{n:list(getattr(c.arc,n)) for n in ('t1','t2','b1','b2')})
        result[l]=entry
    return result


def restore(run,state):
    for l,entry in state.items():
        c=run.caches[int(l)]
        for s,w in zip(c._slots,entry['slots']):
            key=None if w['key'] is None else tuple(w['key'])
            if key is not None:
                token=c.transport.start(s.value,key);token.synchronize();s.key=key;c._by_key[key]=s
            s.touched=w['touched'];s.generation=w['generation'];s.first_actual=w['first_actual']
        c._clock=entry['clock']
        if c.arc is not None:
            c.arc.p=entry['arc']['p']
            for n in ('t1','t2','b1','b2'):
                q=getattr(c.arc,n)
                for key in entry['arc'][n]:q[tuple(key)]=None


def run(job,guard):
    from .fate_paper import ROOT
    ctx=build(job,guard)
    if (ROOT/'setup.json').exists():
        if read_json(ROOT/'setup.json')['quantization']['hashes']!=ctx.setup['quantization']['hashes']:
            raise ValueError('Quantized master values changed during resume')
    else:atomic_json(ROOT/'setup.json',ctx.setup)
    items=read_json(ROOT/'inputs.json')['requests']
    if not (ROOT/'calibration_budget.json').exists():
        # First compare the unchanged BF16 mathematical path with old real generation.
        base=execution(ctx,'lru');base.bf16_reference=True
        try:
            for item in items[:2]:
                r=request(ctx,base,item,maximum=9)
                if r['generated_token_ids']!=item['generated_token_ids'][:9]:raise ValueError('Native BF16 adapter changed generation')
        finally:base.close()
        n=calibrate_budget(ctx,ROOT,items)
    else:n=read_json(ROOT/'calibration_budget.json')['prefetch_n']
    rate=read_json(ROOT/'calibration_quality.json')['selected_int2_rate'] if (ROOT/'calibration_quality.json').exists() else calibrate_quality(ctx,ROOT,None,n)
    for method in ('lod','lru','fate'):
        if (ROOT/'smoke'/f'{method}_complete.json').exists():continue
        trial=execution(ctx,method);trial.budgets={l:n for l in range(1,27)};trial.int2_rate=rate if method=='fate' else 0.
        try:
            for item in items[:2]:
                r=request(ctx,trial,item,maximum=9,audit=True)
                save(ROOT/'smoke'/f'{method}_{item["id"].split(":")[-1]}.json.gz',r)
        finally:trial.close()
        atomic_json(ROOT/'smoke'/f'{method}_complete.json',dict(passed=True,requests=2))
    # Release only model-owned routed BF16 masters after the BF16 quality comparison.
    for l in range(1,27):
        module=ctx.modules[l][2].experts
        for part in ('gate_up_proj','down_proj'):module._parameters[part]=ctx.torch.nn.Parameter(ctx.torch.empty_like(module._parameters[part],device='meta'),requires_grad=False)
    for group in ctx.layout['groups']:
        if group['routed']:group['value']=None
    ctx.layout['experts'].clear()
    order=['lod','lru','fate'];random.Random(17).shuffle(order);receipts=[]
    for round_index in range(3):
        for method in order[round_index:]+order[:round_index]:
            block=[]
            for index in range(5):
                item=items[(index+round_index)%5];key=f'{round_index}_{method}_{item["id"].split(":")[-1]}'
                path=ROOT/'trials'/(key+'.json.gz');proof=path.with_suffix('.receipt.json')
                if not proof.exists():break
                sealed=read_json(proof)
                if sha_file(path)!=sealed['sha256'] or sealed['identity']!=job['identity']:raise ValueError('Committed request changed')
                block.append(sealed)
            receipts.extend(block)
            if len(block)==5:continue
            warm_path=ROOT/'warmups'/f'{round_index}_{method}.json.gz'
            restore_path=Path(block[-1]['path']) if block else warm_path if warm_path.exists() else None
            run=execution(ctx,method,preload=restore_path is None);run.budgets={l:n for l in range(1,27)};run.int2_rate=rate if method=='fate' else 0.
            try:
                if restore_path is not None:
                    with gzip.open(restore_path,'rt') as f:restore(run,json.load(f)['cache_state'])
                else:
                    warm=request(ctx,run,items[0],maximum=9,audit=True);warm['cache_state']=cache_state(run);save(warm_path,warm)
                for index in range(len(block),5):
                    item=items[(index+round_index)%5];key=f'{round_index}_{method}_{item["id"].split(":")[-1]}'
                    path=ROOT/'trials'/(key+'.json.gz')
                    ctx.torch.cuda.reset_peak_memory_stats()
                    r=request(ctx,run,item,audit=False);r.update(round=round_index,counts=run.counts,initial_load_seconds=run.initial_load_seconds,cache_state=cache_state(run))
                    save(path,r);receipt=dict(path=str(path),sha256=sha_file(path),method=method,round=round_index,id=item['id'],identity=job['identity'])
                    atomic_json(path.with_suffix('.receipt.json'),receipt)
                    receipts.append(receipt);atomic_json(ROOT/'progress.json',dict(completed=len(receipts),total=45,last=receipt))
                    print(json.dumps(dict(stage='timing',completed=len(receipts),total=45,method=method,id=item['id'])),flush=True)
            finally:run.close()
    result=dict(passed=True,trials=receipts,at=now(),resources_closed=True,peak_sample_bytes=guard.max_device_used_bytes)
    atomic_json(ROOT/'measure_complete.json',result);return result
