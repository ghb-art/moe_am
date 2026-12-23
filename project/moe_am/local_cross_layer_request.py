"""Guarded serial, real-request timing for the local cross-layer experiment.

This module does not launch a worker. The caller must provide an admitted lease,
resource-constrained container and the campaign's independently verified inputs.
"""
from __future__ import annotations
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

from .common import atomic_json, check_lease, digest, read_json, sha_file

REVISION='604d5664dddd88a0433dbae533b7fe9472482de0'
METHODS=('pure','baseline','optimized_local')


def _load_rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _text_sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _atomic_jsonl(path, rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.'+path.name+'.partial')
    with tmp.open('w',encoding='utf-8') as stream:
        for row in rows:stream.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n')
        stream.flush();os.fsync(stream.fileno())
    os.replace(tmp,path)


def _check_selected_input(text, original, tokenizer):
    if not isinstance(text,str) or not text.strip() or _text_sha(text)!=original['text_sha256']:
        raise ValueError('Official GSM8K question text SHA mismatch')
    ids=tokenizer.encode(text,add_special_tokens=True,truncation=False)
    if ids!=original['input_ids']:
        raise ValueError('Official GSM8K token IDs mismatch')
    if original.get('truncated'):
        raise ValueError('This request timing protocol requires the complete question')
    return {'id':original['id'],'prompt':text,'text_sha256':original['text_sha256'],
            'input_ids_sha256':original['input_ids_sha256'],'source':original['source']}


def prepare_inputs(job):
    """Recover only fixed public questions in an admitted CPU/network job."""
    from .history_data import _task_records, _tokenizer
    from .history_v2_budget import v2_budget
    if (not job.get('lease_path') or job.get('model_key')!='deepseek' or job.get('revision')!=REVISION or
        job.get('result_limit_bytes')!=24<<30 or
        Path(job['output_dir']).resolve()!=Path('/opt/moe/data/results/local_cross_layer_optimized_v1').resolve()):
        raise ValueError('Prepared questions require the guarded, fixed experiment identity')
    check_lease(job['lease_path']);v2_budget(1<<20,limit_bytes=job['result_limit_bytes'])
    precheck=read_json(job['precheck_path'])
    source=Path(job['source_dir']);path=source/'requests.jsonl'
    if sha_file(path)!=precheck['requests_sha256'] or not precheck['passed']:
        raise ValueError('Input source precheck identity mismatch')
    ids=precheck['timing_request_ids']; rows={x['id']:x for x in _load_rows(path) if x['dataset']=='gsm8k'}
    if len(ids)!=5 or len(set(ids))!=5 or any(i not in rows for i in ids):
        raise ValueError('Frozen five-request manifest invalid')
    tok,tokenizer_proof=_tokenizer(job['model_path'])
    output=Path(job['output_dir'])/'request';target=output/'inputs.jsonl';audit_path=output/'inputs.audit.json'
    if target.is_file() and audit_path.is_file():
        existing=read_json(audit_path);saved=_load_rows(target)
        if (not existing.get('passed') or existing.get('requests_sha256')!=sha_file(path) or
            existing.get('inputs_sha256')!=sha_file(target) or existing.get('tokenizer')!=tokenizer_proof or
            [x.get('id') for x in saved]!=ids):
            raise ValueError('Prepared input receipt changed; refusing to overwrite it')
        for item in saved:
            if _check_selected_input(item['prompt'],rows[item['id']],tok)!=item:
                raise ValueError('Prepared official input identity changed')
        return existing
    # An orphaned input file is harmless: the next complete atomic commit supersedes it.
    records,receipt=_task_records('gsm8k',job['lease_path']);selected={}
    for text,source_row,identity in records:
        check_lease(job['lease_path'])
        if identity in ids:
            if source_row!=rows[identity]['source']:raise ValueError('Question source row differs')
            selected[identity]=_check_selected_input(text,rows[identity],tok)
    if set(selected)!=set(ids):raise ValueError('Unable to recover all five official questions')
    output=Path(job['output_dir'])/'request';v2_budget(1<<20,limit_bytes=job['result_limit_bytes']);output.mkdir(parents=True,exist_ok=True)
    target=output/'inputs.jsonl';_atomic_jsonl(target,[selected[i] for i in ids])
    audit={'passed':True,'request_ids':ids,'source_revision':'740312add88f781978c0658806c59bc2815b9866',
           'source_receipt':receipt,'requests_sha256':sha_file(path),'tokenizer':tokenizer_proof,
           'inputs_sha256':sha_file(target),'input_text_and_token_ids_verified':True}
    check_lease(job['lease_path']);v2_budget(limit_bytes=job['result_limit_bytes']);atomic_json(output/'inputs.audit.json',audit)
    return audit


def _timing_order(round_index):
    n=round_index%len(METHODS)
    return METHODS[n:]+METHODS[:n]


def _stop_reason(generated,eos,max_new):
    values=set(eos if isinstance(eos,(tuple,list)) else [eos]) if eos is not None else set()
    if generated and generated[-1] in values:return 'eos'
    if len(generated)==max_new:return 'max_new_tokens'
    return 'other'


class SerialObserver:
    """Branch hooks execute predictions synchronously and never replace outputs."""
    def __init__(self,model,spec,modules,method,bank,predictor,lease,verify_inputs=False,expected_trace=None):
        import torch
        from .adapters import hidden_input,tensor_output
        self.torch=torch;self.hidden_input=hidden_input;self.tensor_output=tensor_output
        self.model=model;self.spec=spec;self.modules=modules;self.method=method;self.verify_inputs=verify_inputs
        self.bank=bank;self.predictor=predictor;self.lease=lease;self.handles=[];self.calls=0
        self.expected_trace=expected_trace;self.smoke_checks={'a':0,'ffn':0,'residual':0,'logits':0,'weights':0,'ids':0}
        self.phase=None;self.z={};self.step=-1;self.input_ids=[];self.ready={};self.prediction_count=0;self.target_count=0
        self.prefill_start_ns=None;self.first_ready_ns=None;self.prefill_start_event=None;self.prefill_end_event=None
    def mark(self):
        event=self.torch.cuda.Event(enable_timing=True);event.record();return event
    def pre(self,module,args,kwargs):
        check_lease(self.lease)
        ids=kwargs.get('input_ids',args[0] if args else None)
        if not isinstance(ids,self.torch.Tensor) or ids.ndim!=2 or ids.shape[0]!=1:raise RuntimeError('Invalid input batch')
        if self.calls==0:
            self.phase='prefill';self.prefill_start_ns=time.perf_counter_ns();self.prefill_start_event=self.mark()
        else:
            if ids.shape[1]!=1:raise RuntimeError('Real decode requires one input token')
            if self.calls==1:
                self.torch.cuda.current_stream().synchronize();self.first_ready_ns=time.perf_counter_ns()
            self.phase='decode';self.step=self.calls-1;self.z={}
            if self.verify_inputs:self.input_ids.append(ids.detach().clone().reshape(-1))
            if self.predictor is not None:
                self.predictor.begin_token(self.step)
        self.calls+=1
    def post(self,module,args,kwargs,output):
        if self.phase=='prefill':self.prefill_end_event=self.mark()
        elif self.phase=='decode' and self.predictor is not None:
            self.predictor.finish_token()
    def verify(self,kind,layer,value):
        if self.expected_trace is None:return
        keys={'a':'a','ffn':'ffn','residual':'router_residual','logits':'router_logits','weights':'expert_weights','ids':'expert_ids'}
        index=layer-1 if kind in ('residual','logits','weights','ids') else layer
        expected=self.expected_trace[keys[kind]][self.step,index].reshape(-1)
        actual=value.detach().reshape(-1).cpu()
        if actual.dtype!=expected.dtype or not self.torch.equal(actual,expected):
            raise RuntimeError(f'Smoke native trace mismatch at step={self.step}, layer={layer}, kind={kind}')
        self.smoke_checks[kind]+=1
    def attention(self,layer):
        def hook(module,args,output):
            if self.phase=='decode':
                value=self.tensor_output(output).detach();self.verify('a',layer,value)
                if layer>=1:self.predictor.reveal('a',layer,value)
        return hook
    def norm(self,layer):
        def hook(module,args,kwargs):
            if self.phase!='decode':return
            target=layer+1;z=self.hidden_input(args,kwargs).detach();self.verify('residual',layer,z)
            if layer==26:return
            self.z[target]=z
            self.bank.route(target,z,'native') if self.method=='baseline' else self.predictor.first(target,z)
            self.ready[target]=1;self.prediction_count+=1
            return None
        return hook
    def moe(self,layer):
        def hook(module,args,output):
            if self.phase!='decode':return
            value=self.tensor_output(output).detach();self.verify('ffn',layer,value)
            if self.predictor is not None and layer<=25:
                self.predictor.reveal('m',layer,value)
            if 1<=layer<=25:
                target=layer+1;z=self.z.pop(target)
                if self.method=='baseline':self.bank.route(target,z+value,'native')
                else:self.predictor.correct(target,z,value)
                if self.ready.get(target)!=1:raise RuntimeError('Correction preceded first prediction')
                self.ready[target]=2;self.prediction_count+=1
        return hook
    def gate(self,layer):
        def hook(module,args,output):
            if self.phase=='decode':
                if self.expected_trace is not None:
                    if not isinstance(output,tuple) or len(output)!=3:raise RuntimeError('Native gate output contract changed')
                    self.verify('logits',layer,output[0]);self.verify('weights',layer,output[1]);self.verify('ids',layer,output[2])
                if layer==1:return
                if self.ready.pop(layer,None)!=2:raise RuntimeError('Target router encountered before both serial results')
                self.target_count+=1
        return hook
    def __enter__(self):
        self.handles=[self.model.register_forward_pre_hook(self.pre,with_kwargs=True),self.model.register_forward_hook(self.post,with_kwargs=True)]
        if self.method!='pure':
            for layer,(_,attn,mlp,norm) in self.modules.items():
                if self.predictor is not None and (1<=layer<=26 or self.expected_trace is not None):self.handles.append(attn.register_forward_hook(self.attention(layer)))
                if (layer<=25 and (self.predictor is not None or layer>=1)) or (layer==26 and self.expected_trace is not None):self.handles.append(mlp.register_forward_hook(self.moe(layer)))
                if 1<=layer<=25 or (layer==26 and self.expected_trace is not None):self.handles.append(norm.register_forward_pre_hook(self.norm(layer),with_kwargs=True))
                if 2<=layer<=26 or (layer==1 and self.expected_trace is not None):self.handles.append(mlp.gate.register_forward_hook(self.gate(layer)))
        return self
    def __exit__(self,*unused):
        for handle in self.handles:handle.remove()


def _trial(model,tokenizer,spec,modules,bank,predictor,row,prompt,meta,method,lease,maximum,verify_inputs=False):
    import torch
    from .adapters import input_device,reset_request_state
    from .collector import generation_config
    started=time.perf_counter_ns();ids=tokenizer.encode(prompt,add_special_tokens=True,truncation=False)
    tensor=torch.tensor([ids],dtype=torch.long,device=input_device(model));reset_request_state(model);torch.manual_seed(17)
    observer=SerialObserver(model,spec,modules,method,bank,predictor,lease,verify_inputs,
                            expected_trace=row if verify_inputs and method=='optimized_local' else None)
    with torch.inference_mode(),observer:
        output=model.generate(input_ids=tensor,attention_mask=torch.ones_like(tensor),generation_config=generation_config(model,maximum))
        generated=output.sequences[0,len(ids):].detach().cpu().tolist()
        torch.cuda.current_stream().synchronize();generation_end=time.perf_counter_ns()
    text=tokenizer.decode(generated,skip_special_tokens=True);finished=time.perf_counter_ns()
    # Validation is intentionally outside the end-to-end request wall boundary.
    if ids!=row['input_ids'] or _text_sha(prompt)!=row['text_sha256']:
        raise ValueError('Actual timed input differs')
    observed=torch.cat(observer.input_ids).cpu().tolist() if observer.input_ids else []
    if (generated!=meta['generated_token_ids'][:maximum] or observer.calls!=len(generated) or
            (verify_inputs and observed!=generated[:-1])):
        raise RuntimeError('Real model generated tokens or decode boundaries differ from the audited original')
    reason=_stop_reason(generated,model.generation_config.eos_token_id,maximum)
    if maximum==65 and reason!=meta['stop_reason']:raise RuntimeError('Real model stop reason differs')
    if method!='pure' and (observer.prediction_count!=(len(generated)-1)*25*2 or observer.target_count!=(len(generated)-1)*25):
        raise RuntimeError('Missing prediction or native target gate boundaries')
    if observer.expected_trace is not None:
        wanted={k:(len(generated)-1)*(27 if k in ('a','ffn') else 26) for k in observer.smoke_checks}
        if observer.smoke_checks!=wanted:raise RuntimeError('Incomplete bitwise native trace smoke checks')
    prefill=(observer.first_ready_ns-observer.prefill_start_ns)/1e6 if observer.first_ready_ns else None
    decode=(generation_end-observer.first_ready_ns)/1e6 if observer.first_ready_ns else None
    result={'request_id':row['id'],'method':method,'generated_token_ids':generated,'stop_reason':reason,
            'real_decode_forwards':len(generated)-1,'bitwise_native_smoke_checks':observer.smoke_checks if observer.expected_trace is not None else None,
            'prefill_first_token_ready_wall_ms':prefill,
            'prefill_gpu_ms':observer.prefill_start_event.elapsed_time(observer.prefill_end_event),
            'decode_wall_ms':decode,'decode_ms_per_token':decode/(len(generated)-1) if decode is not None and len(generated)>1 else None,
            'request_wall_ms':(finished-started)/1e6,'input_prepare_wall_ms':(observer.prefill_start_ns-started)/1e6,
            'output_text_prepare_wall_ms':(finished-generation_end)/1e6,'output_text_sha256':_text_sha(text),
            'target_on_time_fraction':1.0 if observer.prediction_count else None,
            'target_timing_interpretation':'serial blocking; CPU result is returned before native target gate is invoked',
            'exact_cpu_gpu_remaining_ms':None,'exact_cpu_gpu_remaining_reason':'CPU and GPU clocks not calibrated in serial request timing',
            'boundary_synchronization':'one current-stream wait before first decode; same in every method'}
    return result,observer.prediction_count


def _array_bytes(value):
    if isinstance(value,dict):return sum(_array_bytes(v) for v in value.values())
    if isinstance(value,(list,tuple)):return sum(_array_bytes(v) for v in value)
    return int(getattr(value,'nbytes',0))


def _trial_key(request_id,method,round_index):
    return hashlib.sha256((request_id+'\0'+method+'\0'+str(round_index)).encode()).hexdigest()[:24]


def _write_csv(path,rows):
    rows=list(rows);path=Path(path);tmp=path.with_name('.'+path.name+'.partial')
    with tmp.open('w',encoding='utf-8',newline='') as stream:
        if rows:
            keys=list(dict.fromkeys(k for row in rows for k in row))
            writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(rows)
        stream.flush();os.fsync(stream.fileno())
    os.replace(tmp,path)


def _check_trial(path,identity,request_id,method,round_index):
    data=read_json(path)
    if (data.get('identity')!=identity or data.get('passed') is not True or
        (data.get('request_id'),data.get('method'),data.get('round'))!=(request_id,method,round_index)):
        raise ValueError('Existing trial receipt does not match this run')
    return data


def run_request_benchmark(job):
    """Execute one guarded worker; never start it without a live GPU lease."""
    import gc
    import resource
    import torch
    from .history_capture_v2 import GateBank,validate_architecture
    from .history_live_b import _device_map,_load_records
    from .history_v2_budget import v2_budget
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    from .local_cross_layer_index import SharedLocalIndex
    wall_start=time.perf_counter_ns()
    if not job.get('lease_path'):raise ValueError('Real request worker requires a GPU guard lease')
    check_lease(job['lease_path'])
    if (job.get('model_key')!='deepseek' or job.get('revision')!=REVISION or job.get('seed')!=17 or
        Path(job['output_dir']).resolve()!=Path('/opt/moe/data/results/local_cross_layer_optimized_v1').resolve()):
        raise ValueError('Incorrect independent experiment identity')
    if job.get('result_limit_bytes')!=24<<30:raise ValueError('24 GiB result budget required')
    mode=job.get('mode')
    if mode not in ('smoke','run'):raise ValueError('Expected smoke or run')
    precheck=read_json(job['precheck_path']);base=Path(job['output_dir'])/'request';audit=read_json(base/'inputs.audit.json')
    if (not precheck.get('passed') or precheck.get('old_route_mode')!='native' or
        not audit.get('passed') or audit.get('inputs_sha256')!=sha_file(base/'inputs.jsonl') or
        audit.get('requests_sha256')!=precheck['requests_sha256']):raise ValueError('Input or native calibration audit changed')
    inputs={r['id']:r for r in _load_rows(base/'inputs.jsonl')}
    start=time.perf_counter_ns();records,metas,ids=_load_records(job,precheck);disk_seconds=(time.perf_counter_ns()-start)/1e9
    records_by_id={r['id']:r for r in records}
    if set(inputs)!=set(ids):raise ValueError('Prepared question IDs differ from fixed sample')
    identity=digest({'precheck_sha':sha_file(job['precheck_path']),'inputs_sha':sha_file(base/'inputs.jsonl'),
        'revision':REVISION,'mode':mode,'source_sha':sha_file(__file__),
        'index_sha':sha_file(Path(__file__).with_name('local_cross_layer_index.py')),'ids':ids,'methods':METHODS})
    exp_root=Path(job['output_dir'])
    eq_path=exp_root/'equivalence'/'complete.json';acc_path=exp_root/'accuracy'/'complete.json'
    eq=read_json(eq_path);acc=read_json(acc_path)
    if (not eq.get('passed') or eq.get('requests')!=50 or not acc.get('passed') or acc.get('requests')!=50
        or acc.get('equivalence_sha256')!=sha_file(eq_path) or acc.get('events')!=eq.get('events')):
        raise ValueError('All-request equivalence and accuracy must pass before timing')
    if not isinstance(acc.get('outputs'),dict) or not acc['outputs']:
        raise ValueError('Accuracy artifact inventory missing')
    for name,expected_sha in acc['outputs'].items():
        path=acc_path.parent/name
        if Path(name).name!=name or not path.is_file() or sha_file(path)!=expected_sha:
            raise ValueError('Committed accuracy artifact differs')
    if mode=='run':
        smoke=read_json(base/'smoke'/'complete.json')
        if not smoke.get('passed') or smoke.get('source_sha')!=sha_file(__file__) or smoke.get('inputs_sha')!=sha_file(base/'inputs.jsonl') or smoke.get('index_sha')!=sha_file(Path(__file__).with_name('local_cross_layer_index.py')):
            raise ValueError('Matching serial request smoke is required')
        smoke_trials=smoke.get('trial_receipts',{})
        if not isinstance(smoke_trials,dict) or len(smoke_trials)!=3:raise ValueError('Serial smoke trial inventory incomplete')
        bitwise=False
        for name,wanted in smoke_trials.items():
            if Path(name).name!=name:raise ValueError('Unsafe serial smoke trial path')
            path=base/'smoke'/'trials'/name
            if sha_file(path)!=wanted:raise ValueError('Serial smoke trial changed')
            trial=read_json(path)
            if trial.get('method')=='optimized_local':
                n=trial.get('real_decode_forwards',0);counts=trial.get('bitwise_native_smoke_checks')
                bitwise=(n>0 and counts=={k:n*(27 if k in ('a','ffn') else 26) for k in ('a','ffn','residual','logits','weights','ids')})
        if not bitwise:raise ValueError('Real live branch/residual/native router bitwise smoke absent')
    results_dir=base/mode;(results_dir/'trials').mkdir(parents=True,exist_ok=True)
    v2_budget(16<<20,limit_bytes=job['result_limit_bytes'])
    started=time.perf_counter_ns();model,tokenizer,loading,proof=load_native(job);model_seconds=(time.perf_counter_ns()-started)/1e9
    if proof!=precheck['model_proof']:raise ValueError('Official native model identity differs')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    bank=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
    started=time.perf_counter_ns();index=SharedLocalIndex(records,bank,lease_path=job['lease_path']);index_seconds=(time.perf_counter_ns()-started)/1e9
    setup={'passed':True,'identity':identity,'model_load_seconds':model_seconds,'trace_load_seconds':disk_seconds,
           'offline_index_build_seconds':index_seconds,'actual_parameter_device_counts':_device_map(model),
           'model_proof':proof,'source_trace_count':len(records),'consumer':'cpu','execution':'serial',
           'raw_history_tensor_bytes':sum(v.numel()*v.element_size() for r in records for v in r.values() if isinstance(v,torch.Tensor)),
           'shared_index_bytes':_array_bytes(index.keys),
           'peak_process_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
           'cuda_allocated_bytes':torch.cuda.memory_allocated(0),'cuda_reserved_bytes':torch.cuda.memory_reserved(0),
           'measurement_note':'predictor blocks the native model; GPU boundary synchronized once after prefill for all methods'}
    check_lease(job['lease_path']);atomic_json(results_dir/'setup.json',setup)
    selected=ids[:1] if mode=='smoke' else ids;rounds=1 if mode=='smoke' else 3
    committed=[];warmup_seconds=0.0
    for request_id in selected:
        check_lease(job['lease_path']);row=records_by_id[request_id];meta=metas[request_id];prompt=inputs[request_id]['prompt']
        # Each warmup and timed trial receives a new online buffer with the same offline identity pool.
        remaining=any(not (results_dir/'trials'/(_trial_key(request_id,method,r)+'.json')).exists()
                      for r in range(rounds) for method in METHODS)
        if mode=='run' and remaining:
            warmup_start=time.perf_counter_ns()
            for method in METHODS:
                check_lease(job['lease_path']);pred=index.for_request(row,capacity=64) if method=='optimized_local' else None
                _trial(model,tokenizer,spec,modules,bank,pred,row,prompt,meta,method,job['lease_path'],9)
                del pred;gc.collect()
            warmup_seconds+=(time.perf_counter_ns()-warmup_start)/1e9
        for round_index in range(rounds):
            for method in _timing_order(round_index):
                check_lease(job['lease_path']);key=_trial_key(request_id,method,round_index);target=results_dir/'trials'/(key+'.json')
                if target.exists():
                    _check_trial(target,identity,request_id,method,round_index);committed.append(target);continue
                v2_budget(2<<20,limit_bytes=job['result_limit_bytes'])
                build_start=time.perf_counter_ns()
                pred=index.for_request(row,capacity=64) if method=='optimized_local' else None
                per_request_build_ms=(time.perf_counter_ns()-build_start)/1e6 if pred is not None else None
                memory=({'offline_bytes':_array_bytes(pred.offline),'online_bytes':_array_bytes(pred.online)} if pred is not None else None)
                torch.cuda.reset_peak_memory_stats(0)
                result,event_count=_trial(model,tokenizer,spec,modules,bank,pred,row,prompt,meta,method,job['lease_path'],9 if mode=='smoke' else 65,verify_inputs=(mode=='smoke'))
                result.update(round=round_index,mode=mode,identity=identity,passed=True,
                              prediction_event_count=event_count,request_index_build_ms=per_request_build_ms,request_index_memory=memory,
                              peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0),
                              process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                              detailed_event_profiling='separate replay; not enabled in request hot path')
                check_lease(job['lease_path']);v2_budget(limit_bytes=job['result_limit_bytes']);atomic_json(target,result)
                committed.append(target);del pred;gc.collect()
    rows=[read_json(path) for path in committed]
    for row in rows:
        expected=metas[row['request_id']]
        if row['generated_token_ids']!=expected['generated_token_ids'][:9 if mode=='smoke' else 65]:raise RuntimeError('Committed output differs')
    if len(rows)!=len(selected)*rounds*len(METHODS):raise RuntimeError('Missing request timing trial')
    references={(r['request_id'],r['round'],r['method']):r for r in rows}
    for row in rows:
        key=(row['request_id'],row['round'])
        pure=references[(*key,'pure')];baseline=references[(*key,'baseline')]
        row['relative_pure_request_ms']=row['request_wall_ms']-pure['request_wall_ms']
        row['relative_baseline_request_ms']=row['request_wall_ms']-baseline['request_wall_ms']
    _write_csv(results_dir/'request_latency.csv',rows)
    setup.update(warmup_seconds_this_invocation=warmup_seconds,
                 total_worker_wall_seconds=(time.perf_counter_ns()-wall_start)/1e9,
                 completion_process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    atomic_json(results_dir/'setup.json',setup)
    receipt={'passed':True,'identity':identity,'source_sha':sha_file(__file__),
             'index_sha':sha_file(Path(__file__).with_name('local_cross_layer_index.py')),
             'inputs_sha':sha_file(base/'inputs.jsonl'),'trials':len(rows),'request_ids':selected,'rounds':rounds,
             'request_latency_sha256':sha_file(results_dir/'request_latency.csv'),
             'trial_receipts':{p.name:sha_file(p) for p in committed},'full_token_ids_equal':True,
             'gpu_clocks': 'exact CPU/GPU remaining time unmeasured',
             'scope':'serial model-request timing only'}
    check_lease(job['lease_path']);v2_budget(limit_bytes=job['result_limit_bytes']);atomic_json(results_dir/'complete.json',receipt)
    return receipt


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',required=True,help='JSON job written by the protected controller')
    args=parser.parse_args();job=read_json(args.job)
    result=prepare_inputs(job) if job.get('mode')=='prepare' else run_request_benchmark(job)
    print(json.dumps(result,ensure_ascii=False,sort_keys=True))


if __name__=='__main__':main()
