"""Guarded 80k GPU-key audit of CBLAS candidate; never a live benchmark.

Both paths share the exact GPU-built offline keys. The native path is an audit
adapter which redundantly computes NumPy attention once; timings are invalid.
NumPy warning/raise translation is known to differ and is NOT declared solved.
"""
from __future__ import annotations
import hashlib
import io
import json
import math
import os
import uuid
from pathlib import Path

from .common import BusinessBusy,atomic_json,check_lease,read_json
from .local_single_benchmark import _commit,_inputs,_receipt,_reference,_stage_receipt,compare_event
from .local_single_cpu_benchmark import LAYERS,REQUIRED_SOURCES
from .local_single_cpu_blas_safe_v3 import borrow_cached_request
from .local_single_cpu_blas_cached import CachedSearch
from .local_single_cpu_blas_search import sha256
from .local_single_cpu_core import CpuGateBank
from .local_single_cpu_prestage import PrestagedCpuHistory
from .local_single_cpu_score_equivalence import differences
from .local_single_pipeline import budget,validate_config,verify

ROOT=Path('/opt/moe/data/results/local_single_cpu_blas_cached80k_v1')
STAGE='cpu_blas_cached80k_v1'
PRIOR=Path('/opt/moe/data/results/local_single_cpu_blas_search_v1/real_score_audit.json')
PRIOR_RECEIPT=Path('/opt/moe/data/execution/local_single_cpu_blas_search_v1/real_complete.json')
PRIOR_CONTRACTS=Path('/opt/moe/data/execution/local_single_cpu_blas_search_v1/contracts_complete.json')
SAFE_RECEIPT=Path('/opt/moe/data/execution/local_single_cpu_blas_safe_v3/tests/complete.json')
V5_RECEIPT=Path('/opt/moe/data/results/local_single_cpu_blas80k_v5/receipts/cpu_blas80k_v5.json')
EXTRA=frozenset({'moe_am/local_single_cpu_blas_cached80k_v1.py','moe_am/local_single_cpu_blas_safe_v3.py',
    'moe_am/local_single_cpu_blas_cached.py','moe_am/native/local_single_cpu_blas_cached.cpp',
    'moe_am/local_single_cpu_blas_candidate.py',
    'moe_am/local_single_cpu_blas_search.py','moe_am/native/local_single_cpu_blas_search.cpp',
    'tests/test_local_single_cpu_blas_candidate.py'})


def offline_digest(offline):
    """Hash existing arrays in place; no extra history/key array is made."""
    h=hashlib.sha256()
    for layer in sorted(offline):
        h.update(str(layer).encode())
        for key in ('a','old','value_a','value_m'):
            values=offline[layer][key];values=values if isinstance(values,tuple) else (values,)
            for value in values:
                if not value.flags.c_contiguous:raise ValueError('Offline audit key is not contiguous')
                h.update(memoryview(value).cast('B'))
    return h.hexdigest()


def combined_differences(left,right):
    """Compare actual C++ masked scores to NumPy operation/rounding bits."""
    import numpy as np
    out=[]
    for area in ('offline','online'):
        ref=left['audit'][area];actual=right['audit'][area]['masked_scores']
        a,m=ref['attention_scores'],ref['moe_scores']
        expected=None if a is None or m is None else np.float32(.5)*(a+m)
        if expected is not None:expected[~ref['valid_mask']]=-np.inf
        if (expected is None)!=(actual is None):out.append(area+'_masked_score_presence')
        elif expected is not None and not np.array_equal(expected.view(np.uint32),actual.view(np.uint32)):
            out.append(area+'_masked_score_bits')
    return out


def bf16_bit_differences(left,right):
    """Compare signed zero/NaN payloads as bits, not float equality."""
    import torch
    out=[]
    for field in ('state','selected_a','selected_m'):
        a,b=left.get(field),right.get(field)
        if (a is None)!=(b is None):out.append(field+'_presence')
        elif a is not None:
            if a.dtype!=torch.bfloat16 or b.dtype!=torch.bfloat16 or a.shape!=b.shape:
                out.append(field+'_dtype_or_shape')
            elif not torch.equal(a.detach().reshape(-1).view(torch.int16),b.detach().reshape(-1).view(torch.int16)):
                out.append(field+'_bf16_bits')
    return out


def save_mismatch(folder,*,rid,step,layer,fields,left,right):
    """Retain auditable exact score/mask/state bits for the first mismatch."""
    import numpy as np
    import torch
    folder.mkdir(parents=True,exist_ok=True);arrays={}
    for label,result in (('baseline',left),('candidate',right)):
        for area in ('offline','online'):
            for key,value in result['audit'][area].items():
                if key=='row_coordinates' or value is None:continue
                if isinstance(value,np.ndarray):arrays[f'{label}_{area}_{key}']=value
        for key in ('state','selected_a','selected_m'):
            tensor=result.get(key)
            if tensor is not None:
                arrays[label+'_'+key]=tensor.detach().cpu().reshape(-1).view(torch.int16).numpy()
    temp=folder/'mismatch_arrays.npz.partial';target=folder/'mismatch_arrays.npz'
    with temp.open('wb') as handle:
        np.savez_compressed(handle,**arrays);handle.flush();os.fsync(handle.fileno())
    temp.replace(target)
    def safe(value):
        return str(value) if isinstance(value,float) and not math.isfinite(value) else value
    atomic_json(folder/'mismatch.json',{'request_id':rid,'decode_step':step,'target_layer':layer,
        'fields':fields,'arrays_sha256':sha256(target),
        'baseline':{k:safe(left.get(k)) for k in ('ids','candidate','fallback_reason','raw_candidates','valid_candidates','score')},
        'candidate':{k:safe(right.get(k)) for k in ('ids','candidate','fallback_reason','raw_candidates','valid_candidates','score')}})


def save_event_exception(folder,*,rid,step,layer,phase,error):
    """Persist only safe coordinates and a short error; never overwrite proof."""
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'event_exception.json'
    if path.exists():raise RuntimeError('Prior exception evidence already exists')
    atomic_json(path,{'request_id':rid,'decode_step':step,'target_layer':layer,
        'phase':phase,'exception_type':type(error).__name__,'exception_message':str(error)[:1000],
        'npz_retained':False,'note':'This is an execution exception, not a numeric mismatch artifact.'})


def require_unblocked_request(folder):
    """Do not overwrite evidence, including a file interrupted before rename."""
    for name in ('mismatch.json','mismatch_arrays.npz','mismatch_arrays.npz.partial','event_exception.json'):
        path=folder/name
        if path.exists() or path.is_symlink():
            raise RuntimeError('Existing mismatch evidence retained; diagnose before retry: '+name)
    # common.atomic_json uses tempfile.mkstemp(prefix='.' + filename), whose
    # random suffix consists of eight lowercase letters, digits or underscores.
    # Check only its actual names; unrelated backup files must not block.
    if folder.exists():
        for path in folder.iterdir():
            for prefix in ('.event_exception.json','.mismatch.json'):
                suffix=path.name[len(prefix):] if path.name.startswith(prefix) else ''
                if len(suffix)==8 and all(c in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in suffix):
                    raise RuntimeError('Existing mismatch evidence retained; diagnose before retry: '+path.name)


def evaluate_event(left,right,z,reference,*,rid,step,layer,folder,context=None):
    """Preserve the original failure object if first/routing/comparison raises."""
    phase='baseline_first'
    try:
        if context is not None:context['phase']=phase
        a=left.first(layer,z)
        phase='candidate_first'
        if context is not None:context['phase']=phase
        b=right.first(layer,z)
        phase='numerical_comparison'
        if context is not None:context['phase']=phase
        diff=differences(a,b)+combined_differences(a,b)+bf16_bit_differences(a,b)
        phase='previous_reference'
        if context is not None:context['phase']=phase
        _,_,reference_diff=compare_event(step,layer,a,reference)
        if reference_diff:diff.extend('old_reference_'+x for x in reference_diff)
        return a,b,diff
    except BusinessBusy:
        # Business preemption is retryable; never create request-blocking proof.
        raise
    except BaseException as error:
        try:save_event_exception(folder,rid=rid,step=step,layer=layer,phase=phase,error=error)
        except BaseException as write_error:
            if hasattr(error,'add_note'):error.add_note('Could not persist event exception: '+repr(write_error))
        raise


def prior_gate(config):
    data=read_json(PRIOR);receipt=read_json(PRIOR_RECEIPT);contracts=read_json(PRIOR_CONTRACTS)
    if (any(config.get('inputs',{}).get(str(path))!=sha256(path) for path in (PRIOR,PRIOR_RECEIPT,PRIOR_CONTRACTS))
            or receipt.get('passed') is not True or receipt.get('result_sha256')!=sha256(PRIOR)
            or contracts.get('passed') is not True or contracts.get('gpu_requested') is not False
            or contracts.get('source_sha256',{}).get('/opt/moe/project/moe_am/local_single_cpu_blas_search.py')!=sha256(Path('/opt/moe/project/moe_am/local_single_cpu_blas_search.py'))
            or contracts.get('source_sha256',{}).get('/opt/moe/project/moe_am/native/local_single_cpu_blas_search.cpp')!=sha256(Path('/opt/moe/project/moe_am/native/local_single_cpu_blas_search.cpp'))
            or config.get('inputs',{}).get(str(PRIOR))!=sha256(PRIOR)
            or data.get('passed') is not True or data.get('bitwise_score_and_choice_parity') is not True
            or data.get('mismatched_events')!=0 or data.get('events')!=12):
        raise ValueError('Bound 12-event native score parity gate did not pass')
    library=Path(data['build']['library'])
    if library.is_symlink() or sha256(library)!=data['build']['library_sha256']:
        raise ValueError('Compiled native library differs from bound audit')
    safe=read_json(SAFE_RECEIPT);v5=read_json(V5_RECEIPT)
    if (config.get('inputs',{}).get(str(SAFE_RECEIPT))!=sha256(SAFE_RECEIPT)
            or config.get('inputs',{}).get(str(V5_RECEIPT))!=sha256(V5_RECEIPT)
            or safe.get('passed') is not True or safe.get('gpu_requested') is not False
            or v5.get('passed') is not True or v5.get('requests')!=50 or v5.get('events')!=80000):
        raise ValueError('Cached native contracts or v5 GPU-key audit missing')
    for path,expected in safe['source_sha256'].items():
        if sha256(Path(path))!=expected:raise ValueError('Cached native tested source differs')
    cached=Path(safe['build']['library'])
    if (cached.is_symlink() or sha256(cached)!=safe['build']['library_sha256']
            or config.get('inputs',{}).get(str(cached))!=sha256(cached)):
        raise ValueError('Cached native library differs from guarded build')
    return data,cached


def _run(job,context):
    if (job.get('stage')!=STAGE or job.get('gpu') is not True or not job.get('lease_path')
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve() or ROOT.is_symlink()):
        raise ValueError('Expected separately guarded GPU-key audit')
    config=read_json(job['run_config_path']);verify(config,ROOT)
    if (config.get('identity')!=job.get('identity') or not (set(REQUIRED_SOURCES)|set(EXTRA)).issubset(config['sources'])):
        raise ValueError('GPU-key audit source identity incomplete')
    _,execution,_,_=validate_config(config['config'])
    context['identity_verified']=True
    check_lease(job['lease_path']);budget(64<<20,execution=execution)
    prior,library=prior_gate(config)
    import gc
    import numpy as np
    import torch
    from safetensors import safe_open
    records,gpu_gate,manifest,_,_,binding,precision,settings=_inputs(dict(job,stage='accuracy'))
    cpu_gate=CpuGateBank.from_checkpoint(job['model_path'])
    baseline=PrestagedCpuHistory(records,cpu_gate,history_gate=gpu_gate,layers=LAYERS,lease_path=job['lease_path'])
    torch.cuda.synchronize();gpu_gate=None;gc.collect()
    base=ROOT/STAGE;base.mkdir(parents=True,exist_ok=True);outputs=[];requests=[]
    with CachedSearch(library,expected_openblas_sha256=prior['blas']['mapped_openblas_sha256']) as engine:
        for record in records:
            rid=str(record['id']);context.update(request_id=rid,decode_step=None,target_layer=None,phase='request_admission')
            check_lease(job['lease_path']);budget(4<<20,execution=execution)
            token=hashlib.sha256(rid.encode()).hexdigest()[:24]
            folder=base/'requests'/token;identity=hashlib.sha256((job['identity']+':'+STAGE+':'+token).encode()).hexdigest()
            require_unblocked_request(folder)
            done=_receipt(folder/'complete.json',identity)
            if done is None:
                reference,reference_sha=_reference(rid,64)
                with safe_open(record['trace_file'],framework='pt',device='cpu') as source:
                    residual=source.get_tensor('router_residual')
                if residual.shape[0]!=64 or record['a'].shape[0]!=64:raise ValueError('Expected 64 decode states')
                left=baseline.for_request(record,capacity=64,audit=True)
                right=borrow_cached_request(left,engine)
                if right.offline is not left.offline:raise RuntimeError('Offline key storage was duplicated')
                digest_before=offline_digest(left.offline);count=0
                # An explicit all-ignore audit is the only policy under which
                # this experimental native branch can execute. This is NOT
                # the policy of an unmodified real actor or a speed result.
                with np.errstate(all='ignore'):
                    for step in range(64):
                        context.update(decode_step=step,target_layer=None,phase='token_admission')
                        check_lease(job['lease_path'])
                        left.begin_token(step);right.begin_token(step)
                        left.reveal('m',0,record['ffn'][step,0]);right.reveal('m',0,left.current[('ffn',0)])
                        for layer in LAYERS:
                            context.update(target_layer=layer,phase='reveal_attention')
                            left.reveal('a',layer-1,record['a'][step,layer-1])
                            right.reveal('a',layer-1,left.current[('a',layer-1)])
                            z=residual[step,layer-2]
                            a,b,diff=evaluate_event(left,right,z,reference,rid=rid,step=step,layer=layer,folder=folder,context=context)
                            if diff:
                                error=ValueError('CBLAS event differs: '+json.dumps(diff))
                                try:save_mismatch(folder,rid=rid,step=step,layer=layer,fields=diff,left=a,right=b)
                                except BaseException as write_error:
                                    if hasattr(error,'add_note'):error.add_note('Could not persist mismatch arrays: '+repr(write_error))
                                raise error
                            count+=1
                            context['phase']='reveal_moe'
                            left.reveal('m',layer-1,record['ffn'][step,layer-1])
                            right.reveal('m',layer-1,left.current[('ffn',layer-1)])
                        context.update(target_layer=None,phase='token_commit')
                        left.reveal('a',max(LAYERS),record['a'][step,max(LAYERS)])
                        right.reveal('a',max(LAYERS),left.current[('a',max(LAYERS))])
                        left.finish_token();right.finish_token()
                if count!=1600 or offline_digest(left.offline)!=digest_before:
                    raise ValueError('Event coverage or immutable shared offline keys differ')
                result={'request_id':rid,'events':count,'mismatches':0,'reference_sha256':reference_sha,
                        'shared_offline_keys_sha256':digest_before}
                folder.mkdir(parents=True,exist_ok=True);atomic_json(folder/'summary.json',result)
                done=_commit(folder,identity,{'request_id':rid},['summary.json'])
                del left,right;gc.collect()
            result=read_json(folder/'summary.json')
            if result.get('request_id')!=rid or result.get('events')!=1600 or result.get('mismatches')!=0:
                raise ValueError('Committed request audit differs')
            requests.append(result);outputs += [folder/'complete.json']+[folder/name for name in done['outputs']]
        blas=engine.description
    if len(requests)!=50 or sum(r['events'] for r in requests)!=80000:raise ValueError('80k audit incomplete')
    report={'passed':True,'compared_score_mask_candidate_state_top6_bit_parity':True,'events':80000,'requests':50,
        'mismatches':0,'prior_12_event_audit_sha256':sha256(PRIOR),'blas':blas,'precision':precision,
        'precision_settings':settings,'source':binding,'history':'Original GPU-projected offline key construction; shared arrays between both audit paths.',
        'warning_semantics':'Native CBLAS does not translate NumPy warning/raise. This audit uses all=ignore to exercise the native path. Other caller policies use original NumPy fallback; full behavioral equivalence is not established.',
        'score_comparison_scope':'Offline unmasked scores and masks cover all rows; online unmasked and masked score comparisons cover u>=1. Online u=0 is ineligible and its uninitialized raw score is not compared; NumPy warning/raise difference remains unresolved.',
        'exception_scope':'Event exception coordinates cover only baseline_first, candidate_first, numerical_comparison and previous_reference phases when writable; begin/reveal/finish and other errors remain in worker logs. NPZ is only attempted for numerical mismatch.',
        'preemption_scope':'Caught BusinessBusy receives attempt-specific audit when writable; hard guard termination is documented only by guard attempt logs.',
        'performance_scope':'Audit only; native consumes the first-stage cached NumPy attention scores. No performance or real-forward claim.',
        'memory_scope':'Offline arrays/values shared; separate 64-slot online masks/keys and candidate score arrays are audit-only extra memory.'}
    preemptions=collect_preemption_evidence(base,job['identity'])
    report['caught_business_preemptions']=len(preemptions)
    path=base/'summary.json';atomic_json(path,report);outputs.append(path)
    outputs.extend(preemptions)
    return _stage_receipt(job,outputs,requests=50,events=80000)


def save_preemption(context,error):
    """Keep retryable business preemption outside request-blocking artifacts."""
    if context.get('identity_verified') is not True:return None
    attempt=context['attempt_id'];directory=ROOT/STAGE/'attempts'/attempt
    if directory.is_symlink():raise ValueError('Unsafe attempt directory')
    directory.mkdir(parents=True,exist_ok=True);path=directory/'business_busy.json'
    if path.exists():raise RuntimeError('Attempt preemption evidence already exists')
    atomic_json(path,{'stage':STAGE,'attempt_id':attempt,'job_identity':context['job_identity'],
        'lease_path_sha256':context['lease_path_sha256'],'request_id':context.get('request_id'),
        'decode_step':context.get('decode_step'),'target_layer':context.get('target_layer'),
        'phase':context.get('phase'),'exception_type':type(error).__name__,
        'exception_message':str(error)[:1000],'retryable':True,
        'note':'Caught business preemption only; guard hard terminations are separate attempt logs.'})
    return path


def collect_preemption_evidence(base,identity):
    """Bind all caught preemptions from this scientific identity on success."""
    found=[];directory=Path(base)/'attempts'
    if not directory.exists():return found
    if directory.is_symlink():raise ValueError('Unsafe attempt evidence directory')
    for path in sorted(directory.glob('*/business_busy.json')):
        if path.is_symlink() or path.parent.is_symlink():raise ValueError('Unsafe attempt evidence path')
        data=read_json(path)
        if (len(path.parent.name)!=32 or any(c not in '0123456789abcdef' for c in path.parent.name)
                or data.get('stage')!=STAGE or data.get('job_identity')!=identity
                or data.get('attempt_id')!=path.parent.name or data.get('retryable') is not True
                or data.get('exception_type')!='BusinessBusy'):
            raise ValueError('Attempt preemption evidence identity differs')
        found.append(path)
    return found


def run(job):
    context={'identity_verified':False,'attempt_id':uuid.uuid4().hex,
             'job_identity':job.get('identity'),
             'lease_path_sha256':hashlib.sha256(str(job.get('lease_path')).encode()).hexdigest(),
             'phase':'admission','request_id':None,'decode_step':None,'target_layer':None}
    try:return _run(job,context)
    except BusinessBusy as error:
        try:save_preemption(context,error)
        except BaseException as write_error:
            if hasattr(error,'add_note'):error.add_note('Could not persist preemption audit: '+repr(write_error))
        raise

def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True)
    try:run(read_json(parser.parse_args().job))
    except BusinessBusy:raise SystemExit(75)

if __name__=='__main__':main()
