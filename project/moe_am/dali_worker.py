"""Native gate-input calibration and causal accuracy replay; no generation."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import unittest
import uuid

from .common import atomic_json,check_lease,digest,now,read_json,sha_file
from .dali_accuracy import ROOT,EXECUTION,REVISION,complete,verify


def records(job):
    from .five_core_evaluation import load_context
    from .gamma_async_experiment import PRIOR
    request={'output_dir':str(PRIOR),'model_path':job['model_path'],'model_key':'deepseek',
             'revision':REVISION,'lease_path':job['lease_path']}
    _,items,_,invalid,binding=load_context(request,'direct',load_gate=False)
    if invalid or len(items)!=50 or sum(x['n_decode'] for x in items)!=3200:
        raise ValueError('Expected fifty valid native trajectories')
    return items,binding


def folder(rid):return digest(rid)[:24]


def state_sha(tensor):
    import torch
    return hashlib.sha256(tensor.detach().reshape(-1).contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def save_tensor(path,values):
    from safetensors.torch import save_file
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name('.'+path.name+'.partial')
    save_file({k:v.detach().cpu().contiguous() for k,v in values.items()},str(tmp));os.replace(tmp,path)


def gate_bank(job):
    import torch
    from safetensors import safe_open
    from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2RMSNorm
    from .history_capture_v2 import GateBank,runtime_precision
    from .noextra_precision import settings
    previous=read_json('/opt/moe/data/results/deepseek_history_prediction_v2/route_replay_audit.json')
    if runtime_precision()!=previous['precision'] or not torch.cuda.is_available():
        raise ValueError('Native GPU precision/settings differ from trajectory calibration')
    current=settings();frozen=read_json('/opt/moe/data/results/local_cross_layer_noextra_v1/precision_settings.json')
    if current!=frozen['settings']:raise ValueError('Reduction settings differ')
    bank=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
    config=read_json(Path(job['model_path'])/'config.json')
    norm0=DeepseekV2RMSNorm(config['hidden_size'],eps=config['rms_norm_eps']).to('cuda:0',dtype=torch.bfloat16).eval()
    index=read_json(Path(job['model_path'])/'model.safetensors.index.json')['weight_map']
    key='model.layers.0.post_attention_layernorm.weight'
    with safe_open(Path(job['model_path'])/index[key],framework='pt',device='cpu') as f:w=f.get_tensor(key)
    if w.dtype!=torch.bfloat16 or tuple(w.shape)!=(2048,):raise ValueError('Layer0 norm differs')
    with torch.no_grad():norm0.weight.copy_(w.to('cuda:0'))
    return bank,norm0,{'runtime_precision':runtime_precision(),'reduction':current,
                       'gpu':torch.cuda.get_device_name(0),'torch_threads':torch.get_num_threads()}


def normalized_truth(record,bank,norm0,lease,*,verify_native):
    import torch
    from .five_core_evaluation import load_request_record
    x=load_request_record(record);n=len(x['a'])
    if n!=64 or x['a'].dtype!=torch.bfloat16:raise ValueError('Unexpected trace geometry')
    z0=x['embeddings']+x['a'][:,0]
    if not torch.equal((z0+x['ffn'][:,0])+x['a'][:,1],x['router_residual'][:,0]):
        raise ValueError('Dense0 BF16 reconstruction mismatch')
    z=torch.cat([z0[:,None,:],x['router_residual']],dim=1).to('cuda:0')
    h=torch.empty((n,27,2048),dtype=torch.bfloat16,device='cuda:0')
    lg=torch.empty((n,26,64),dtype=torch.float32,device='cuda:0') if verify_native else None
    wt=torch.empty((n,26,6),dtype=torch.float32,device='cuda:0') if verify_native else None
    ids=torch.empty((n,26,6),dtype=torch.long,device='cuda:0') if verify_native else None
    with torch.inference_mode():
        for l in range(27):
            check_lease(lease);norm=norm0 if l==0 else bank.layers[l][0]
            for t in range(n):
                y=norm(z[t,l].reshape(1,1,-1)).reshape(-1)
                if y.dtype!=torch.bfloat16:raise ValueError('Native norm dtype changed')
                h[t,l]=y
                if verify_native and l:
                    a,b,c=bank.layers[l][1](y.reshape(1,1,-1))
                    lg[t,l-1]=a.reshape(-1);wt[t,l-1]=b.reshape(-1);ids[t,l-1]=c.reshape(-1)
    h=h.cpu()
    if not bool(torch.isfinite(h).all()):raise ValueError('Nonfinite native norm input')
    if verify_native:
        if not torch.equal(lg.cpu(),x['router_logits']):raise ValueError('Native logits differ')
        if not torch.equal(wt.cpu(),x['expert_weights']):raise ValueError('Native expert weights differ')
        if not torch.equal(ids.cpu(),x['expert_ids']):raise ValueError('Native expert IDs differ')
    return x,h


def load_calibration(items,identity):
    from safetensors.torch import load_file
    sums={};counts={}
    for r in items:
        p=ROOT/'calibrate/requests'/folder(r['id']);d=read_json(p/'complete.json')
        if (not d.get('passed') or d['identity']!=identity or d['request_id']!=r['id']
                or d['trace_sha256']!=r['trace_sha256'] or sha_file(p/'sum.safetensors')!=d['sum_sha256']):
            raise ValueError('Calibration request receipt mismatch')
        x=load_file(str(p/'sum.safetensors'));sums[r['id']]=x['sum'];counts[r['id']]=d['count']
    return sums,counts


def eligible(items,current):
    return [r for r in items if r['id']!=current['id'] and r['document_group']!=current['document_group']]


def fixed_sum(items,current,sums,counts):
    import torch
    selected=eligible(items,current)
    if not selected:raise ValueError('No eligible offline calibration requests')
    total=torch.zeros_like(next(iter(sums.values())));count=0
    for r in selected:total+=sums[r['id']];count+=counts[r['id']]
    if count<=0:raise ValueError('Empty calibration set')
    return total,count,selected


def run_replay(record,x,h,items,sums,counts,bank,lease,*,smoke=False):
    import torch
    from .dali_core import CausalMeans
    total,count,selected=fixed_sum(items,record,sums,counts)
    # Independent scalar accumulation of per-request sufficient statistics.
    if smoke:
        ref=torch.stack([sums[r['id']] for r in selected],0).sum(0)
        if not torch.equal(ref,total):raise ValueError('Offline sum differs from direct reference')
    predictor=CausalMeans(total,count);rows=[];fixed=[];n=len(h)
    if smoke:direct_online=[]
    for t in range(n):
        check_lease(lease);predictor.begin(t);sealed=[]
        for l in range(1,27):
            source=h[t,l-1];proposals,description=predictor.predict_inputs(l,source)
            if t==0:fixed.append(description['fixed_residual'].clone())
            if smoke:
                ref=total[l-1].clone()
                for old in direct_online:ref+=old[l-1].double()
                ref=(ref/(count+len(direct_online))).bfloat16()
                if not torch.equal(ref,description['online_residual']):raise ValueError('Online mean differs from direct reference')
            predicted={}
            for method,proposal in proposals.items():
                if proposal.dtype!=torch.bfloat16:raise ValueError('Proposal dtype differs')
                with torch.inference_mode():
                    logits,weights,ids=bank.layers[l][1](proposal.to('cuda:0').reshape(1,1,-1))
                vals=ids.reshape(-1).cpu().tolist()
                if len(vals)!=6 or len(set(vals))!=6 or not bool(torch.isfinite(logits).all()):
                    raise ValueError('Invalid native target Gate result')
                predicted[method]={'predicted_ids':vals,'input_sha256':state_sha(proposal)}
            sealed.append((l,proposals,description,predicted))
        # Only after every target is sealed may the evaluator inspect current true targets.
        for l,proposals,description,predicted in sealed:
            truth=x['expert_ids'][t,l-1].tolist();true_h=h[t,l].float();norm=float(true_h.norm())
            if norm==0 or not bool(torch.isfinite(true_h).all()):raise ValueError('Invalid true gate input')
            for method,proposal in proposals.items():
                pred=proposal.float();pn=float(pred.norm())
                if pn==0:raise ValueError('Zero predicted gate input')
                hits=len(set(predicted[method]['predicted_ids'])&set(truth))
                predicted[method].update(recall_at_6=hits/6,exact_set=hits==6,
                    cosine=float(torch.dot(pred,true_h)/(pn*norm)),
                    relative_l2=float((pred-true_h).norm()/(norm+1e-8)))
            rows.append({'request_id':record['id'],'decode_step':t,'target_layer':l,
                'scope':'cold_start' if t==0 else 'main','input_token_id':int(x['input_token_ids'][t]),
                'absolute_position':int(x['absolute_positions'][t]),'truth_ids':truth,
                'offline_count':description['offline_count'],'online_count':description['online_count'],
                'offline_request_ids':[r['id'] for r in selected] if t==0 and l==1 else None,
                'fixed_residual_sha256':state_sha(description['fixed_residual']),
                'online_residual_sha256':state_sha(description['online_residual']),
                'source_sha256':state_sha(source if False else h[t,l-1]),'methods':predicted})
        # Target values are exposed to the causal predictor only when the token completes.
        delta=h[t,1:].float()-h[t,:-1].float()
        predictor.commit(delta)
        if smoke and t>=1:direct_online.append(delta.clone())
    return rows,torch.stack(fixed),{'offline_count':count,'offline_ids':[r['id'] for r in selected],
                                     'online_count_after_finish':predictor.online_count}


def write_rows(path,rows):
    tmp=path.with_name('.'+path.name+'.partial');path.parent.mkdir(parents=True,exist_ok=True)
    with tmp.open('wb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as f:
            for row in rows:f.write((json.dumps(row,separators=(',',':'),allow_nan=False)+'\n').encode())
        raw.flush();os.fsync(raw.fileno())
    os.replace(tmp,path)


def run(job):
    import torch
    c=verify();check_lease(job['lease_path']);stage=job['stage']
    if job['identity']!=c['identity']:raise ValueError('Worker identity mismatch')
    attempt=ROOT/stage/'attempts'/uuid.uuid4().hex;attempt.mkdir(parents=True);outputs={}
    def add(p):outputs[str(p.relative_to(ROOT))]=sha_file(p)
    def seal(payload):
        p=attempt/'summary.json';atomic_json(p,{'passed':True,**payload});add(p)
        d={'passed':True,'identity':c['identity'],'stage':stage,'attempt':str(attempt.relative_to(ROOT)),
           'outputs':outputs,'completed_at':now()};atomic_json(ROOT/stage/'complete.json',d);return d
    if stage=='report':
        from .dali_report import report
        for p in report():add(p)
        return seal({'reported':True})
    if stage=='prepare':
        tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_dali_core'))
        if not tests.wasSuccessful() or tests.skipped:raise ValueError('Causal contract tests failed')
        items,binding=records(job);manifest=[]
        for r in items:
            check_lease(job['lease_path']);manifest.append({k:r[k] for k in
                ('id','document_group','n_decode','trace_file','trace_sha256','sidecar_file')})
        p=attempt/'source_manifest.json';atomic_json(p,{'items':manifest,'binding':binding});add(p)
        return seal({'requests':50,'decode_tokens':3200,'tests':tests.testsRun})
    for required in ('prepare',):
        if complete(required) is None:raise ValueError('Prerequisite stage missing')
    items,binding=records(job);bank,norm0,setup=gate_bank(job)
    setup_path=attempt/'setup.json';atomic_json(setup_path,setup);add(setup_path)
    if stage=='calibrate':
        receipts=[]
        for i,r in enumerate(items):
            check_lease(job['lease_path']);dest=ROOT/'calibrate/requests'/folder(r['id']);p=dest/'complete.json'
            if p.exists():
                d=read_json(p)
                if not d['passed'] or d['identity']!=c['identity'] or d['trace_sha256']!=r['trace_sha256'] or sha_file(dest/'sum.safetensors')!=d['sum_sha256']:
                    raise ValueError('Stale calibration receipt')
            else:
                x,h=normalized_truth(r,bank,norm0,job['lease_path'],verify_native=True)
                delta=(h[:,1:].float()-h[:,:-1].float()).double();summed=delta[1:].sum(0)
                save_tensor(dest/'sum.safetensors',{'sum':summed})
                d={'passed':True,'identity':c['identity'],'request_id':r['id'],'trace_sha256':r['trace_sha256'],
                   'count':len(h)-1,'native_gate_states':len(h)*26,'sum_sha256':sha_file(dest/'sum.safetensors')}
                atomic_json(p,d);del x,h,delta,summed
            receipts.append(d);add(p);add(dest/'sum.safetensors')
            print(json.dumps({'stage':stage,'complete_requests':i+1,'total':50}),flush=True)
        return seal({'requests':50,'native_gate_states':sum(x['native_gate_states'] for x in receipts),
                     'reference_checks':'native logits, weights and ordered IDs bitwise'})
    if complete('calibrate') is None:raise ValueError('Calibration missing')
    sums,counts=load_calibration(items,c['identity'])
    if stage=='smoke':
        from .gamma_async_report import REQUEST_IDS
        audits=[]
        for rid in REQUEST_IDS[:2]:
            r=next(x for x in items if x['id']==rid)
            x,h=normalized_truth(r,bank,norm0,job['lease_path'],verify_native=True)
            rows,fixed,meta=run_replay(r,x,h,items,sums,counts,bank,job['lease_path'],smoke=True)
            if len(rows)!=64*26:raise ValueError('Smoke coverage differs')
            audits.append({'request_id':rid,'events':len(rows),'native_gate_states':64*26,
                           'online_and_fixed_independent_oracle':True,**meta})
            print(json.dumps({'stage':stage,'request':rid,'events':len(rows)}),flush=True)
        return seal({'requests':2,'results':audits})
    if stage=='accuracy':
        if complete('smoke') is None:raise ValueError('Smoke missing')
        from safetensors.torch import load_file
        receipts=[]
        for i,r in enumerate(items):
            check_lease(job['lease_path']);dest=ROOT/'accuracy/requests'/folder(r['id']);p=dest/'complete.json'
            if p.exists():
                d=read_json(p)
                if (not d['passed'] or d['identity']!=c['identity'] or d['trace_sha256']!=r['trace_sha256']
                        or sha_file(dest/'events.jsonl.gz')!=d['events_sha256']
                        or sha_file(dest/'fixed_means.safetensors')!=d['fixed_means_sha256']):raise ValueError('Stale accuracy receipt')
            else:
                x,h=normalized_truth(r,bank,norm0,job['lease_path'],verify_native=False)
                rows,fixed,meta=run_replay(r,x,h,items,sums,counts,bank,job['lease_path'])
                if len(rows)!=64*26:raise ValueError('Full layer/event coverage missing')
                dest.mkdir(parents=True,exist_ok=True);write_rows(dest/'events.jsonl.gz',rows)
                save_tensor(dest/'fixed_means.safetensors',{'means':fixed})
                d={'passed':True,'identity':c['identity'],'request_id':r['id'],'trace_sha256':r['trace_sha256'],
                   'events':len(rows),'events_sha256':sha_file(dest/'events.jsonl.gz'),
                   'fixed_means_sha256':sha_file(dest/'fixed_means.safetensors'),**meta}
                atomic_json(p,d);del x,h,rows,fixed
            receipts.append(d);add(p);add(dest/'events.jsonl.gz');add(dest/'fixed_means.safetensors')
            print(json.dumps({'stage':stage,'complete_requests':i+1,'total':50}),flush=True)
        return seal({'requests':50,'events_per_method':sum(x['events'] for x in receipts),'methods':['zero','fixed','online']})
    raise ValueError('Unexpected stage')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);a=p.parse_args()
    print(json.dumps(run(read_json(a.job)),ensure_ascii=False),flush=True)
