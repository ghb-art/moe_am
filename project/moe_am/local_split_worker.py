"""Audited replay evaluator and real smoke, never a performance benchmark."""
from __future__ import annotations
import argparse
import contextlib
import gzip
import json
from pathlib import Path
import time
import unittest
import uuid
from .common import atomic_json,check_lease,digest,now,read_json,sha_file
from .local_split_prediction import ROOT,EXECUTION,verify

def write_rows(path,rows):
    import os
    path=Path(path);tmp=path.with_name('.'+path.name+'.partial')
    with tmp.open('wb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as f:
            for row in rows:f.write((json.dumps(row,separators=(',',':'),allow_nan=False)+'\n').encode())
        raw.flush();os.fsync(raw.fileno())
    os.replace(tmp,path)

def load_descriptors(job):
    from .five_core_evaluation import load_context
    from .gamma_async_experiment import PRIOR
    old={'output_dir':str(PRIOR),'model_path':job['model_path'],'model_key':'deepseek',
         'revision':job['model_revision'],'lease_path':job['lease_path']}
    _,records,_,invalid,binding=load_context(old,'local_first',load_gate=False)
    if invalid or len(records)!=50:raise ValueError('Audited fifty-request native labels required')
    return records,binding

class Recorder:
    """Evaluator owns labels; prediction is sealed before truth is read."""
    def __init__(self,inner,trace,record,mode,refs=None,expected=None):
        self.inner=inner;self.trace=trace;self.record=record;self.mode=mode;self.refs=refs;self.expected=expected
        self.rows=[];self.step=None
        self.sidecar_sha=sha_file(record['sidecar_file'])
    def begin_token(self,step):self.inner.begin_token(step);self.step=step
    def reveal(self,*args,**kwargs):return self.inner.reveal(*args,**kwargs)
    def first(self,layer,z):
        from .five_core_evaluation import _tensor_sha
        value=self.inner.first(layer,z)
        sealed={'predicted_ids':list(value['ids']),'predicted_state_sha256':_tensor_sha(value['state']),
                'attention':dict(value['attention']),'ffn':dict(value['ffn']),
                'global_fallback_reason':value['global_fallback_reason']}
        if self.mode=='joint' and layer>=2 and self.refs is not None:
            ref=self.refs[self.step,layer]
            if (sealed['attention']['candidate']!=ref['candidate'] or sealed['ffn']['candidate']!=ref['candidate']
                    or sealed['global_fallback_reason']!=ref['fallback_reason']
                    or sealed['predicted_state_sha256']!=ref['predicted_state_sha256']
                    or set(sealed['predicted_ids'])!=set(ref['predicted_experts'])):
                raise ValueError('Joint control candidate/fallback/BF16 state/Top6 changed: '+str((self.record['id'],self.step,layer)))
        if self.expected is not None:
            e=self.expected[self.step,layer]
            for key in ('predicted_ids','predicted_state_sha256','attention','ffn','global_fallback_reason'):
                if sealed[key]!=e[key]:raise ValueError('Real smoke prediction differs from causal replay: '+key)
        # Label access deliberately follows prediction and state sealing.
        truth=self.trace['expert_ids'][self.step,layer-1].reshape(-1).tolist()
        hits=len(set(truth)&set(sealed['predicted_ids']))
        a=sealed['attention'];m=sealed['ffn']
        row={'request_id':self.record['id'],'dataset':'gsm8k','method':self.mode,
            'decode_step':self.step,'target_layer':layer,'scope':'cold_start' if self.step==0 else 'main',
            'input_token_id':int(self.trace['input_token_ids'][self.step]),
            'absolute_position':int(self.trace['absolute_positions'][self.step]),
            **sealed,'truth_ids':truth,'hits':hits,'recall_at_6':hits/6,'exact_set':hits==6,
            'raw_candidates':value['raw_candidates'],'query_a_source':value['query_a_source'],'query_m_source':value['query_m_source'],
            'same_history_row':a['candidate']==m['candidate'] if a['candidate'] is not None and m['candidate'] is not None else None,
            'source_trace_sha256':self.record['trace_sha256'],
            'source_sidecar_file':self.record['sidecar_file'],'source_sidecar_sha256':self.sidecar_sha}
        self.rows.append(row)
        return value
    def finish_token(self):return self.inner.finish_token()

def replay(bank,record,trace,mode,refs):
    import torch
    from .local_single_graph_serial import SerialOrigin
    origin=SerialOrigin();inner=bank.for_request(record,mode,origin);rec=Recorder(inner,trace,record,mode,refs)
    steps=len(trace['a'])
    with torch.inference_mode():
        for t in range(steps):
            check_lease(bank.lease)
            with origin.scope('root_pre'):rec.begin_token(t)
            rec.reveal('e',0,trace['embeddings'][t].to(bank.device))
            with origin.scope('attention',0):rec.reveal('a',0,trace['a'][t,0].to(bank.device))
            for layer in range(1,27):
                z=(trace['embeddings'][t]+trace['a'][t,0]) if layer==1 else trace['router_residual'][t,layer-2]
                with origin.scope('norm_pre',layer-1):rec.first(layer,z.to(bank.device))
                with origin.scope('moe',layer-1):rec.reveal('ffn',layer-1,trace['ffn'][t,layer-1].to(bank.device))
                with origin.scope('attention',layer):rec.reveal('a',layer,trace['a'][t,layer].to(bank.device))
            with origin.scope('root_post'):rec.finish_token()
    torch.cuda.synchronize(bank.device)
    if len(rec.rows)!=steps*26 or inner.step is not None:raise ValueError('Replay target coverage incomplete')
    return rec.rows

def native_smoke(ctx,bank,record,meta,trace,mode,refs,expected):
    import torch
    from .adapters import input_device,reset_request_state
    from .collector import generation_config
    from .local_split_live import SplitObserver
    from .local_single_graph_serial import SerialOrigin,origin_observer_class
    from .gamma_async_trial import NativeGateCapture
    from .local_cross_layer_request import _stop_reason
    origin=SerialOrigin();Observer=origin_observer_class(SplitObserver,origin)
    predictor=None if mode=='pure' else Recorder(bank.for_request(record,mode,origin),trace,record,mode,refs,expected)
    ids=ctx.tokenizer.encode(record['prompt'],add_special_tokens=True,truncation=False)
    if ids!=meta['input_ids']:raise ValueError('Original prompt/token IDs changed')
    inputs=torch.tensor([ids],dtype=torch.long,device=input_device(ctx.model));reset_request_state(ctx.model);torch.manual_seed(17)
    observer=Observer(ctx.model,ctx.spec,ctx.modules,'pure' if mode=='pure' else 'local_first',predictor,ctx.lease_path,
        expected_trace=trace,expected_embeddings=trace['embeddings'],verify_inputs=True)
    with torch.inference_mode(),contextlib.ExitStack() as stack:
        stack.enter_context(observer)
        native=stack.enter_context(NativeGateCapture(torch,ctx.model,ctx.modules,observer,ctx.native_ids,ctx.model_stream))
        output=ctx.model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),generation_config=generation_config(ctx.model,9))
        generated=output.sequences[0,len(ids):].detach().cpu().tolist();ctx.model_stream.synchronize()
        steps=len(generated)-1;native_sha=native.validate(trace['expert_ids'],steps)
    if generated!=meta['generated_token_ids'][:9] or steps!=8:raise ValueError('Native generation/smoke length changed')
    if observer.dense_residual_checks!=steps or observer.embedding_checks!=steps:raise ValueError('Layer0 input/embedding smoke coverage')
    if predictor is not None and (len(predictor.rows)!=steps*26 or observer.target_count!=steps*26):raise ValueError('Real 26-target prediction count')
    for kind,count in observer.smoke_checks.items():
        wanted=steps*(27 if kind in ('a','ffn') else 26)
        if count!=wanted:raise ValueError('Incomplete native bitwise checks: '+kind)
    if observer.calls!=9 or len(observer.cache_checks)!=9:raise ValueError('Native cache observation coverage')
    return {'passed':True,'request_id':record['id'],'method':mode,'generated_ids':generated,
        'stop_reason':_stop_reason(generated,ctx.model.generation_config.eos_token_id,9),
        'decode_steps':steps,'predictions':len(predictor.rows) if predictor else 0,
        'dense_norm_input_bitwise_checks':observer.dense_residual_checks,'embedding_checks':observer.embedding_checks,
        'native_bitwise_checks':observer.smoke_checks,'native_ids_sha256':native_sha,'cache':observer.cache_checks},predictor.rows if predictor else []

def run(job):
    c=verify()
    if job['identity']!=c['identity']:raise ValueError('Worker identity changed')
    check_lease(job['lease_path']);stage=job['stage'];start=time.perf_counter_ns()
    attempt=ROOT/stage/'attempts'/uuid.uuid4().hex;attempt.mkdir(parents=True);outputs={}
    def add(p):outputs[str(p.relative_to(ROOT))]=sha_file(p)
    def seal(summary):
        summary.update(passed=True,identity=c['identity'],stage=stage,phase_wall_ms=(time.perf_counter_ns()-start)/1e6)
        p=attempt/'summary.json';atomic_json(p,summary);add(p)
        d={'passed':True,'identity':c['identity'],'stage':stage,'attempt':str(attempt.relative_to(ROOT)),
           'outputs':outputs,'completed_at':now()}
        atomic_json(ROOT/stage/'complete.json',d);return d
    if stage=='contracts':
        tests=unittest.defaultTestLoader.loadTestsFromName('tests.test_local_split_prediction')
        result=unittest.TextTestRunner(verbosity=2).run(tests)
        if not result.wasSuccessful() or result.skipped:raise ValueError('Scientific CPU contracts failed')
        return seal({'tests':result.testsRun,'skipped':0})
    if stage=='report':
        from .local_split_report import report
        for p in report():add(p)
        return seal({'reported':True})
    from .five_core_evaluation import load_request_record
    import torch
    if stage=='prepare':
        records,binding=load_descriptors(job);audits=[]
        for d in records:
            check_lease(job['lease_path']);r=load_request_record(d)
            z0=r['embeddings']+r['a'][:,0]; rebuilt=(z0+r['ffn'][:,0])+r['a'][:,1]
            if (z0.dtype!=torch.bfloat16 or not torch.isfinite(z0).all()
                    or not torch.equal(rebuilt,r['router_residual'][:,0])):
                raise ValueError('All-trajectory BF16 layer0 reconstruction failed: '+d['id'])
            if tuple(r['a'].shape[1:])!=(27,2048) or tuple(r['expert_ids'].shape[1:])!=(26,6):raise ValueError('Native geometry changed')
            audits.append({'request_id':d['id'],'decode_steps':len(z0),'z0_reconstruction_validated_via_z1':True,
                'native_z0_directly_recorded':False,'trace_file':d['trace_file'],'trace_sha256':d['trace_sha256'],
                'embedding_sidecar':d['sidecar_file'],'sidecar_sha256':sha_file(d['sidecar_file'])})
        p=attempt/'data_audit.json';atomic_json(p,{'binding':binding,'requests':audits});add(p)
        return seal({'requests':50,'decode_steps':sum(x['decode_steps'] for x in audits),'layer0_all_bitwise':True})
    from .gamma_fullgpu_tail_v1 import _build,PRIOR
    from .gamma_async_experiment import _full_reference
    from .gamma_gc_worker_v1 import cleanup
    from .local_split_core import SplitBank
    records,prepared,ctx,setup=_build(job)
    p=attempt/'setup.json';atomic_json(p,setup);add(p)
    if stage=='reproduce':
        from .gamma_gc_worker_v1 import replay as legacy_replay
        results=[];legacy_replay.method='B-S'
        for i,d in enumerate(records):
            r=load_request_record(d);refs=_full_reference(PRIOR,d['id'])['gpu']
            receipt,rows=legacy_replay(ctx,d,r,refs,None);cleanup(ctx)
            p=attempt/(str(i)+'.json');atomic_json(p,receipt);add(p);results.append(receipt)
            print(json.dumps({'stage':stage,'requests':i+1,'of':50}),flush=True)
        return seal({'requests':50,'events':sum(x['events'] for x in results),'all_exact':True,'requests_audit':results})
    bank=SplitBank(ctx,records)
    p=attempt/'index_memory.json';atomic_json(p,bank.memory);add(p)
    if stage=='smoke':
        from .gamma_async_report import REQUEST_IDS
        audits=[]
        for rid in REQUEST_IDS[:2]:
            d,meta=prepared[rid];trace=load_request_record(d);refs=_full_reference(PRIOR,rid)['gpu']
            for mode in ('pure','joint','split'):
                expected=None
                if mode!='pure':
                    expected={(e['decode_step'],e['target_layer']):e for e in replay(bank,d,trace,mode,refs)}
                    cleanup(ctx)
                audit,rows=native_smoke(ctx,bank,d,meta,trace,mode,refs,expected)
                cleanup(ctx);audits.append(audit)
                p=attempt/(mode+'_'+rid.split(':')[-1]+'.events.jsonl.gz');write_rows(p,rows);add(p)
                print(json.dumps({'stage':stage,'request_id':rid,'method':mode,'passed':True}),flush=True)
        return seal({'requests':2,'audits':audits,'native_forward_unchanged':True,'layer0_norm_pre_directly_verified':True})
    if stage!='accuracy':raise ValueError('Unknown stage')
    receipts=[]
    for i,d in enumerate(records):
        check_lease(job['lease_path']);trace=load_request_record(d);refs=_full_reference(PRIOR,d['id'])['gpu']
        destination=ROOT/'accuracy/requests'/digest(d['id'])[:24];destination.mkdir(parents=True,exist_ok=True)
        if (destination/'complete.json').exists():
            old=read_json(destination/'complete.json')
            if old['identity']!=c['identity'] or old['request_id']!=d['id']:raise ValueError('Request resume identity')
            for name,wanted in old['outputs'].items():
                if sha_file(destination/name)!=wanted:raise ValueError('Request resume output changed')
                add(destination/name)
            add(destination/'complete.json');receipts.append(old);continue
        done={}
        for mode in ('joint','split'):
            rows=replay(bank,d,trace,mode,refs);cleanup(ctx)
            p=destination/(mode+'.events.jsonl.gz');write_rows(p,rows);add(p);done[p.name]=sha_file(p)
        rec={'passed':True,'identity':c['identity'],'request_id':d['id'],'events_per_method':len(trace['a'])*26,
             'outputs':done,'trace_sha256':d['trace_sha256'],'completed_at':now()}
        atomic_json(destination/'complete.json',rec);add(destination/'complete.json');receipts.append(rec)
        print(json.dumps({'stage':stage,'requests':i+1,'of':50,'events_per_method':rec['events_per_method']}),flush=True)
    return seal({'requests':50,'events_per_method':sum(r['events_per_method'] for r in receipts),
                 'joint_2_26_exact':True,'requests_receipts':receipts,'performance_measured':False})

def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);a=p.parse_args()
    print(json.dumps(run(read_json(a.job)),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
