"""GPU sampled selection and full-population coverage; each phase has an owned lease."""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import time
from pathlib import Path

from moe_am.common import check_lease, digest, read_json, sha_file
from moe_am.coarse1000_layer1_select_worker import _atomic_replace, _publish_exact
from . import runtime, selection_provider as provider
from .loader import load_pool
from .sampling import sample_rows

RESULT = runtime.ROOT / 'selection'


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def publish(path, value, *, guard):
    _publish_exact(path, encode(value), guard=guard, budget=runtime.budget)



def gpu_contract(guard):
    """Compare the actual GPU score and coverage kernels to scalar FP64."""
    import numpy as np
    from .sampling import CATEGORIES
    from .selector import SampledGreedy
    from .coverage import coverage
    rows=[{'request_id':f'{cat}-{r}', 'decode_step':d, 'category':cat,
           'document_group':f'{cat}-{r}'}
          for cat in CATEGORIES for r in range(2) for d in (1,2)]
    rows.sort(key=lambda x:(x['request_id'],x['decode_step']))
    rng=np.random.default_rng(1701);keys={}
    for branch in ('a','m'):
        x=rng.normal(size=(3,len(rows),64)).astype(np.float32)
        x/=np.linalg.norm(x,axis=-1,keepdims=True)
        keys[branch]=x
    sample=sample_rows(rows,np.ones(len(rows),bool),layers=3,minimum_per_class=1,
                       candidate_per_request=2,query_per_request=1)
    engine=SampledGreedy(keys,rows,sample,device='cuda',guard=guard,query_block=7,
                         candidate_block=5,batch_size=7)
    candidates=[0,3,7,11];gpu=engine.gains(candidates)
    reference=[]
    for local in candidates:
        c=sample['candidate_indices'][local]; gain=0.
        for pos,q in enumerate(sample['query_indices']):
            if rows[q]['request_id']==rows[c]['request_id'] or rows[q]['document_group']==rows[c]['document_group']:
                continue
            for layer in range(3):
                dot=sum(float(np.dot(keys[b][layer,q].astype(np.float64),
                                     keys[b][layer,c].astype(np.float64))) for b in ('a','m'))
                gain+=max(0.,dot*.25+.5)*sample['query_weights'][pos]
        reference.append(gain)
    gain_error=float(np.max(np.abs(gpu-np.asarray(reference))))
    selected=[i for i,row in enumerate(rows) if row['decode_step']==1]
    actual=coverage(keys,rows,np.ones(len(rows),bool),selected,device='cuda',guard=guard,
                    query_block=7,candidate_block=5)
    joint=[];layer_values=[[] for _ in range(3)]
    for i,q in enumerate(rows):
        possible=[]
        for j in selected:
            r=rows[j]
            if r['category']!=q['category'] or r['request_id']==q['request_id'] or r['document_group']==q['document_group']:
                continue
            vals=[]
            for layer in range(3):
                parts=[]
                for b in ('a','m'):
                    a=keys[b][layer,i].astype(np.float64);v=keys[b][layer,j].astype(np.float64)
                    parts.append(float(a@v/(np.linalg.norm(a)*np.linalg.norm(v))))
                vals.append(sum(parts)/2.)
            possible.append(vals)
        joint.append(max(sum(v)/3 for v in possible))
        for layer in range(3):layer_values[layer].append(max(v[layer] for v in possible))
    errors=[abs(actual['overall']['mean']-float(np.mean(joint)))]
    errors += [abs(actual['by_layer'][i]['mean']-float(np.mean(v))) for i,v in enumerate(layer_values)]
    coverage_error=max(errors); tolerance=1e-5
    if gain_error>tolerance or coverage_error>tolerance or actual['overall']['missing']!=0:
        raise RuntimeError('GPU selector/coverage scalar reference failed')
    return {'passed':True,'gpu':True,'gain_candidates':len(candidates),'query_rows':len(sample['query_indices']),
            'coverage_source_rows':len(rows),'coverage_selected_rows':len(selected),'layers':3,
            'gain_max_abs_error':gain_error,'coverage_max_abs_error':coverage_error,
            'absolute_tolerance':tolerance,'reference':'independent scalar FP64; GPU FP32 TF32 disabled'}


def phase(phase_name, lease):
    import torch
    from coarse1000_select_v2 import runner as old
    from safetensors import safe_open
    from safetensors.torch import save
    from .selector import SampledGreedy
    from .coverage import coverage

    config = provider.read_config()
    check_lease(lease); runtime.budget(0)
    monitor = runtime.memory_guard(lease)
    def guard():
        monitor(); check_lease(lease)
    try:
        # The verified adapter requires a pristine, uninitialized CUDA runtime.
        started=time.monotonic()
        pool=load_pool(old.read_config(),guard=guard,budget=runtime.budget)
        prep=time.monotonic()-started
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        torch.backends.cuda.matmul.allow_tf32 = False
        # In addition to sampled device-wide monitoring, limit allocator use.
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., (3 << 30)/total))
        rows,keys,valid=pool['rows'],pool['keys'],pool['valid_mask']
        RESULT.mkdir(parents=True,exist_ok=True)
        checkpoint_path=RESULT/'checkpoint.safetensors'
        if phase_name=='select':
            contract=gpu_contract(guard)
            contract['run_identity']=config['identity']
            _atomic_replace(RESULT/'gpu_contract.json',encode(contract),guard=guard,budget=runtime.budget)
            sample=sample_rows(rows,valid)
            sample_doc={'schema':'sampled-input-v1','run_identity':config['identity'],
                        'source_manifest_sha256':config['build_manifest_sha256'],'sample':sample}
            sample_hash=digest(sample_doc)
            publish(RESULT/'sample.json',sample_doc,guard=guard)
            engine=SampledGreedy(keys,rows,sample,device='cuda',guard=guard)
            state=None; past=0.0
            if checkpoint_path.exists():
                if checkpoint_path.is_symlink():raise RuntimeError('Unsafe checkpoint')
                with safe_open(checkpoint_path,framework='pt',device='cpu') as sf:
                    meta=sf.metadata() or {}
                    if meta.get('run_identity')!=config['identity'] or meta.get('sample_sha256')!=sample_hash:
                        raise RuntimeError('Checkpoint identity differs')
                    state=json.loads(meta['state']); state['best']=sf.get_tensor('best')
                    past=float(meta['elapsed_seconds'])
            if state is not None and len(state['steps']) == 100 and not (RESULT/'pilot100.json').exists():
                pilot={'schema':'sampled-selection-pilot-v1','run_identity':config['identity'],
                       'selected_count':100,'cumulative_selection_seconds':past,
                       'candidate_evaluations':state['candidate_evaluations'],
                       'source_load_seconds_this_attempt':prep,'checkpoint_sha256':sha_file(checkpoint_path),
                       'definition':'selection compute plus checkpoint overhead across resumed attempts; excludes source loading and downtime'}
                publish(RESULT/'pilot100.json',pilot,guard=guard)
            active_start=time.monotonic()
            def checkpoint(state):
                elapsed=past+time.monotonic()-active_start
                body=dict(state); tensor=body.pop('best')
                metadata={'run_identity':config['identity'],'sample_sha256':sample_hash,
                          'elapsed_seconds':repr(elapsed),'state':json.dumps(body,sort_keys=True,separators=(',',':'))}
                _atomic_replace(checkpoint_path,save({'best':tensor.contiguous()},metadata=metadata),guard=guard,budget=runtime.budget)
                if len(state['steps']) == 100:
                    pilot={'schema':'sampled-selection-pilot-v1','run_identity':config['identity'],
                           'selected_count':100,'cumulative_selection_seconds':elapsed,
                           'candidate_evaluations':state['candidate_evaluations'],
                           'source_load_seconds_this_attempt':prep,'checkpoint_sha256':sha_file(checkpoint_path),
                           'definition':'selection compute plus checkpoint overhead across resumed attempts; excludes source loading and downtime'}
                    publish(RESULT/'pilot100.json',pilot,guard=guard)
            result=engine.run(capacity=1000,quota=25,resume=state,checkpoint=checkpoint)
            representatives=[]
            for step,index in zip(result['steps'],result['selected_indices']):
                row=dict(rows[index]);row.update(selection_rank=step['selection_rank'],source_pool_row=index,
                                                 selection_gain=float(step['gain']))
                representatives.append(row)
            if not representatives: raise RuntimeError('No usable representatives')
            audit=pool['audit']
            source_counts={k:v for k,v in audit['source_counts'].items() if k!='by_request'}
            output={'schema':'coarse1000-sampled-selection-result-v1','passed':True,
                    'model_revision':provider.REVISION,'source_manifest_sha256':config['build_manifest_sha256'],
                    'binding':config['identity'],'run_identity':config['identity'],
                    'selected_count':len(representatives),'representatives':representatives,
                    'selected_by_category':result['selected_by_category'],
                    'source_count':len(rows),'valid_count':int(valid.sum()),'invalid_count':int(len(valid)-valid.sum()),
                    'population':audit['population'],'source_counts':source_counts,'join_audit':audit['join'],
                    'layers':list(range(1,27)), 'attention_values_axis':list(range(1,27)),
                    'ffn_values_axis':list(range(0,26)), 'reference_similarity':.15,
                    'reference_is_admission_threshold':False, 'capacity':1000,'quota':25,
                    'selection_method':'stochastic 128-candidate coverage gain, 8 candidate and 4 query rows per request',
                    'not_self_contained':True,'original_bank_modified':False,
                    'sample_sha256':sample_hash,'candidate_evaluations':result['candidate_evaluations'],
                    'zero_discarded':result['zero_discarded'],'zero_batches':result['zero_batches'],
                    'numerical_policy':result['precision']}
            publish(RESULT/'gpu_result.json',output,guard=guard)
            del engine
        elif phase_name=='coverage':
            selection_path=RESULT/'gpu_result.json'
            if selection_path.is_symlink(): raise RuntimeError('Unsafe selection')
            selection=read_json(selection_path)
            if selection.get('run_identity')!=config['identity'] or selection.get('passed') is not True:
                raise RuntimeError('Selection identity differs')
            chosen=[]
            for rank,rep in enumerate(selection['representatives']):
                i=rep['source_pool_row']
                if type(i)!=int or not 0<=i<len(rows) or rep['selection_rank']!=rank or any(
                        rep.get(k)!=rows[i].get(k) for k in ('request_id','decode_step','category','document_group','trace_sha256')):
                    raise RuntimeError('Representative source differs')
                chosen.append(i)
            report=coverage(keys,rows,valid,chosen,device='cuda',guard=guard)
            report.update(run_identity=config['identity'],selection_sha256=sha_file(selection_path),
                          elapsed_seconds=time.monotonic()-started)
            packed=gzip.compress(encode(report),mtime=0)
            _publish_exact(RESULT/'coverage.json.gz',packed,guard=guard,budget=runtime.budget)
        else: raise ValueError('Unknown phase')
        torch.cuda.synchronize();guard()
        del pool,keys,rows,valid
        gc.collect()
        monitor.stop()
    except BaseException:
        # Context is about to exit; owner verifies actual GPU context release.
        try: monitor.stop()
        except BaseException: pass
        raise


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('select','coverage'))
    parser.add_argument('--lease',required=True)
    args=parser.parse_args()
    phase(args.phase,args.lease)


if __name__=='__main__':main()
