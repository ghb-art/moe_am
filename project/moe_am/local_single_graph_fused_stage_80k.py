"""Guarded full-panel trace audit for serial same-stream Graph vs old final.

This is a causal replay of saved native traces, not a real-forward benchmark.
No performance, new model-output, or cross-dataset inference is made.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import uuid
from .common import BusinessBusy,atomic_json,check_lease,now,read_json,sha_file
from .five_core_prepare import TIMING_IDS
from .local_single_benchmark import _commit,_inputs,_receipt,_reference,_stage_receipt,compare_event
from .local_single_graph_serial_smoke import REQUIRED_SOURCES as PRIOR_SOURCES
from .local_single_pipeline import budget,check_worker_receipt,validate_config,verify
from .local_single_graph import SingleLayerGraph

ROOT=Path('/opt/moe/data/results/local_single_graph_fused_stage_80k_v1')
SMOKE=Path('/opt/moe/data/results/local_single_graph_serial_smoke_v1')
FINAL=Path('/opt/moe/data/results/local_single_final_benchmark_v1')
SERIAL80K=Path('/opt/moe/data/results/local_single_graph_serial_80k_v1')
FUSEDPROBE=Path('/opt/moe/data/results/local_single_fused_stage_probe_v1')
STAGE='graph_fused_stage_80k'
LAYERS=tuple(range(2,27))
EXTRA=frozenset({'moe_am/local_single_graph_fused_stage_80k.py','tests/test_local_single_graph_fused_stage_80k.py','moe_am/local_single_fused_stage.py','moe_am/local_single_graph_fused_stage.py'})
REQUIRED_SOURCES=PRIOR_SOURCES|EXTRA

SLOT_FIELDS=('attention_key','old_moe_key','attention_value','moe_value',
             'attention_valid','old_moe_valid','attention_value_valid','moe_value_valid')


def slot_equal(a,b):
    """Bit comparison includes signed zeros and BF16/FP32 NaN payloads."""
    import torch
    if a.dtype!=b.dtype or tuple(a.shape)!=tuple(b.shape):return False
    if a.dtype==torch.bfloat16:return torch.equal(a.reshape(-1).view(torch.int16),b.reshape(-1).view(torch.int16))
    if a.dtype==torch.float32:return torch.equal(a.reshape(-1).view(torch.int32),b.reshape(-1).view(torch.int32))
    return torch.equal(a,b)


def save_stage_mismatch(folder,*,rid,step,layer,differences,original,fused):
    """Retain both raw slot values before refusing this request."""
    from safetensors.torch import save_file
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    temporary=folder/'mismatch.safetensors.partial';target=folder/'mismatch.safetensors'
    if any(p.exists() or p.is_symlink() for p in (temporary,target,folder/'mismatch.json')):
        raise RuntimeError('Prior mismatch evidence already exists')
    tensors={prefix+'_'+name:values[name].detach().cpu().contiguous()
             for prefix,values in (('original',original),('fused',fused)) for name in SLOT_FIELDS}
    save_file(tensors,str(temporary));temporary.replace(target)
    atomic_json(folder/'mismatch.json',{'request_id':rid,'decode_step':step,'target_layer':layer,
        'phase':'stage_slot_bit_comparison','differences':differences,'tensor_sha256':sha_file(target)})


class CheckedStageGraph(SingleLayerGraph):
    """Diagnostic: original stage, snapshot, then fused stage and bit audit."""
    def stage(self):
        import torch
        from .local_single_fused_stage import stage_into_existing_slot
        try:
            # Run the exact original causal/schedule checks and writes first.
            super().stage();u=self.schedule.step
            with torch.cuda.stream(self.stream):
                original={name:getattr(self.online,name)[u].detach().clone() for name in SLOT_FIELDS}
                stage_into_existing_slot(self.online,u,self.out['query_keys'],self.out['query_valid'],
                    self.current[('a',self.layer)],self.current[('ffn',self.layer-1)])
                fused={name:getattr(self.online,name)[u] for name in SLOT_FIELDS}
                differences=[name for name in SLOT_FIELDS if not slot_equal(original[name],fused[name])]
            if differences:
                error=ValueError('Graph fused stage slot bits differ: '+json.dumps(differences))
                try:save_stage_mismatch(self.audit_folder,rid=self.owner_request[0],step=u,layer=self.layer,
                                         differences=differences,original=original,fused=fused)
                except BaseException as failure:error.add_note('Could not retain slot mismatch: '+repr(failure))
                raise error
            self.audit_stage_checks=getattr(self,'audit_stage_checks',0)+1
        except BaseException:
            self.poisoned=True;self.schedule.poison();raise


def validate_job(job):
    if (job.get('stage')!=STAGE or job.get('gpu') is not True or not job.get('lease_path')
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve() or ROOT.is_symlink()):
        raise ValueError('Expected a separately guarded serial Graph 80k audit')
    return True


def validate_priors(config):
    inputs=config.get('inputs',{});sources=config.get('sources',{});result={}
    for root,stage,summary in ((SMOKE,'serial_graph_smoke','serial_graph_smoke/summary.json'),
                               (FINAL,'final_accuracy','accuracy/summary.json'),
                               (SERIAL80K,'serial_graph_80k','serial_graph_80k/summary.json'),
                               (FUSEDPROBE,'fused_stage_probe','fused_stage_probe/summary.json')):
        run=root/'run_config.json';old=read_json(run);verify(old,root)
        receipt=check_worker_receipt(root,stage,old['identity']);path=root/summary;data=read_json(path)
        for item in (run,receipt,path):
            if item.is_symlink() or inputs.get(str(item))!=sha_file(item):
                raise ValueError('Prior evidence is not SHA-bound: '+str(item))
        for name,digest in old['sources'].items():
            if sources.get(name)!=digest:raise ValueError('Prior scientific source differs: '+name)
        if stage=='serial_graph_smoke':
            if (data.get('passed') is not True or data.get('real_requests')!=2
                    or data.get('real_decode_tokens')!=16 or data.get('prediction_events')!=400
                    or data.get('prediction_mismatches')!=0 or data.get('per_token_cutoff_checked') is not True
                    or len(data.get('requests',[]))!=2
                    or any(x.get('decode_steps')!=8 or x.get('events')!=200 or x.get('token_ids_equal') is not True
                           or x.get('completed_cutoff_all_layers')!=8 for x in data['requests'])):
                raise ValueError('Serial Graph native smoke evidence incomplete')
        elif stage=='serial_graph_80k':
            if data.get('passed') is not True or any(data.get(k)!=v for k,v in {'requests':50,'events':80000,'mismatches':0,'cutoff_checks':80000}.items()):raise ValueError('Serial Graph full audit incomplete')
        elif stage=='fused_stage_probe':
            if (data.get('passed') is not True or data.get('prediction_mismatch_events')!=0 or data.get('old_reference_difference_events')!=0 or len(data.get('private_stage_events',[]))!=75 or data.get('staged_row_mismatches')!=[]):raise ValueError('Fused stage probe incomplete')
        else:
            if (data.get('requests')!=50 or data.get('events_including_first_decode')!=80000
                    or data.get('mismatch_events_including_first_decode')!=0 or data.get('exact_event_equivalence') is not True):
                raise ValueError('Original final 80k evidence incomplete')
        result[stage]={'identity':old['identity'],'receipt_sha256':sha_file(receipt),'summary_sha256':sha_file(path)}
    return result


def require_recoverable(folder):
    folder=Path(folder)
    for name in ('mismatch.json','mismatch.safetensors','mismatch.safetensors.partial','event_exception.json'):
        path=folder/name
        if path.exists() or path.is_symlink():raise RuntimeError('Prior audit failure evidence retained: '+name)
    if folder.exists():
        for path in folder.iterdir():
            for prefix in ('.mismatch.json','.event_exception.json'):
                suffix=path.name[len(prefix):] if path.name.startswith(prefix) else ''
                if len(suffix)==8 and all(c in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in suffix):
                    raise RuntimeError('Interrupted failure evidence retained: '+path.name)


def validate_request_receipt(folder,identity,rid):
    folder=Path(folder);require_recoverable(folder)
    receipt=_receipt(folder/'complete.json',identity)
    if receipt is None:return None
    summary=read_json(folder/'summary.json')
    if (receipt.get('request_id')!=rid or summary.get('request_id')!=rid or summary.get('events')!=1600
            or summary.get('mismatches')!=0 or summary.get('cutoff_checks')!=1600
            or summary.get('prior_reference_checks')!=1600 or summary.get('slot_bit_checks')!=1600
            or summary.get('slot_mismatches')!=0):
        raise ValueError('Committed serial Graph request coverage differs')
    return receipt


def validate_full_panel(requests,expected_ids):
    expected=list(expected_ids)
    if (len(expected)!=50 or len(set(expected))!=50 or not isinstance(requests,list) or len(requests)!=50
            or {x.get('request_id') for x in requests}!=set(expected)):
        raise ValueError('Full request identity coverage differs')
    for value in requests:
        if (value.get('events')!=1600 or value.get('mismatches')!=0 or value.get('cutoff_checks')!=1600
                or value.get('prior_reference_checks')!=1600 or value.get('slot_bit_checks')!=1600
                or value.get('slot_mismatches')!=0):
            raise ValueError('Request event/cutoff/reference coverage differs')
    if sum(value['events'] for value in requests)!=80000:raise ValueError('Full 80k coverage differs')
    return True


def compare_predictions(final,graph):
    import torch
    differences=[]
    for key in ('candidate','fallback_reason','raw_candidates','valid_candidates'):
        if final.get(key)!=graph.get(key):differences.append(key)
    a,b=final.get('ids'),graph.get('ids')
    if (not isinstance(a,list) or not isinstance(b,list) or len(a)!=6 or len(b)!=6
            or len(set(a))!=6 or len(set(b))!=6 or any(type(x) is not int or not 0<=x<64 for x in a+b)
            or a!=b):
        differences.append('ordered_top6')
    a,b=final.get('state'),graph.get('state')
    if (not isinstance(a,torch.Tensor) or not isinstance(b,torch.Tensor) or a.dtype!=torch.bfloat16
            or b.dtype!=torch.bfloat16 or tuple(a.shape)!=tuple(b.shape)
            or not torch.equal(a.detach().reshape(-1).view(torch.int16),b.detach().reshape(-1).view(torch.int16))):
        differences.append('bf16_state_bits')
    return differences


def validate_cutoff(graph,final,step):
    if (type(step) is not int or not 0<=step<64 or graph.schedule.step!=step
            or graph.schedule.completed!=step or final.inner.completed!=step
            or final.inner._active_step!=step):raise ValueError('Host token cutoff differs')
    completed=int(graph.completed_d.item());raw=int(graph.raw_d.item())
    if completed!=step or raw!=graph.allowed_count+max(0,step-1):
        raise ValueError('Graph device dynamic cutoff differs from causal history')
    return True


def save_failure(folder,rid,step,layer,phase,error):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);path=folder/'event_exception.json'
    if path.exists() or path.is_symlink():raise RuntimeError('Preserved audit failure exists')
    atomic_json(path,{'request_id':rid,'decode_step':step,'target_layer':layer,'phase':phase,
                      'exception_type':type(error).__name__,'message':str(error)[:1000],
                      'note':'Execution error; numerical mismatch has a separate tensor artifact.'})


def save_mismatch(folder,rid,step,layer,fields,left,right):
    import torch
    from safetensors.torch import save_file
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    temp=folder/'mismatch.safetensors.partial';target=folder/'mismatch.safetensors'
    tensors={}
    for name,result in (('final',left),('graph',right)):
        state=result.get('state')
        if isinstance(state,torch.Tensor):tensors[name+'_state']=state.detach().cpu().contiguous()
    if tensors:
        save_file(tensors,str(temp));temp.replace(target)
    def fields_for(value):return {k:value.get(k) for k in ('ids','candidate','fallback_reason','raw_candidates','valid_candidates')}
    atomic_json(folder/'mismatch.json',{'request_id':rid,'decode_step':step,'target_layer':layer,
        'fields':fields,'final':fields_for(left),'graph':fields_for(right),
        'tensor_sha256':sha_file(target) if tensors else None})


def evaluate_event(final,serial,layer,z,reference,*,rid,step,folder,context):
    """Compare strict final-vs-graph; preserve coordinates and original errors."""
    captured=[];old_callback=serial.bridge.callback
    serial.bridge.callback=lambda t,l,s,result:captured.append((t,l,s,result))
    phase='final_first'
    try:
        context['phase']=phase;left=final.first(layer,z)
        phase='serial_graph_first';context['phase']=phase;serial.first(layer,z)
        if len(captured)!=1 or captured[0][:3]!=(step,layer,'first'):
            raise ValueError('Serial Graph callback coordinate differs')
        right=captured[0][3];phase='comparison';context['phase']=phase
        fields=compare_predictions(left,right)
        _,_,old_diff=compare_event(step,layer,right,reference)
        fields.extend('old_reference_'+x for x in old_diff)
        if fields:
            error=ValueError('Serial Graph event differs: '+json.dumps(fields))
            try:save_mismatch(folder,rid,step,layer,fields,left,right)
            except BaseException as write_error:error.add_note('Mismatch evidence write failed: '+repr(write_error))
            raise error
        return True
    except BusinessBusy:raise
    except BaseException as error:
        # Numerical mismatch already has its own immutable evidence.
        if not (Path(folder)/'mismatch.json').exists() and not (Path(folder)/'mismatch.safetensors').exists():
            try:save_failure(folder,rid,step,layer,phase,error)
            except BaseException as write_error:error.add_note('Exception evidence write failed: '+repr(write_error))
        raise
    finally:serial.bridge.callback=old_callback


def save_preemption(context,error):
    if context.get('identity_verified') is not True:return None
    directory=ROOT/STAGE/'attempts'/context['attempt_id']
    if directory.is_symlink():raise ValueError('Unsafe attempt evidence directory')
    directory.mkdir(parents=True,exist_ok=True);path=directory/'business_busy.json'
    if path.exists() or path.is_symlink():raise RuntimeError('Attempt preemption evidence already exists')
    atomic_json(path,{'stage':STAGE,'attempt_id':context['attempt_id'],'job_identity':context['identity'],
        'request_id':context.get('request_id'),'decode_step':context.get('decode_step'),
        'target_layer':context.get('target_layer'),'phase':context.get('phase'),
        'exception_type':type(error).__name__,'message':str(error)[:1000],'retryable':True,
        'note':'Caught BusinessBusy only; guard hard termination is in the guard attempt log.'})
    return path


def collect_preemptions(base,identity):
    directory=Path(base)/'attempts'
    if not directory.exists():return []
    if directory.is_symlink():raise ValueError('Unsafe attempt evidence directory')
    result=[]
    for path in sorted(directory.glob('*/business_busy.json')):
        if path.is_symlink() or path.parent.is_symlink():raise ValueError('Unsafe attempt evidence')
        value=read_json(path);name=path.parent.name
        if (len(name)!=32 or any(c not in '0123456789abcdef' for c in name) or value.get('attempt_id')!=name
                or value.get('stage')!=STAGE or value.get('job_identity')!=identity
                or value.get('exception_type')!='BusinessBusy' or value.get('retryable') is not True):
            raise ValueError('Preemption attempt identity differs')
        result.append(path)
    return result


def _run(job,context):
    validate_job(job)
    config=read_json(job['run_config_path']);verify(config,ROOT)
    if config.get('identity')!=job.get('identity') or not REQUIRED_SOURCES.issubset(config['sources']):
        raise ValueError('Serial Graph 80k source identity incomplete')
    context['identity_verified']=True
    _,execution,_,_=validate_config(config['config']);check_lease(job['lease_path']);budget(64<<20,execution=execution)
    priors=validate_priors(config)
    from .local_single_incremental_async import configure_private_cache,cache_inventory
    cache,cache_before=configure_private_cache(ROOT)
    import gc,torch
    from .five_core_evaluation import load_request_record,_device_tensor
    from .local_single_final_adapter import FinalHistory
    from .local_single_graph import SingleLayerGraph
    from .local_single_graph_serial import SerialOrigin,SerialGraphRequest,bind_graphs_to_model_stream
    from .local_single_graph_live_smoke import memory
    try:
        records,gate,manifest,_,_,binding,precision,settings=_inputs(dict(job,stage='accuracy'))
    except BaseException as original:
        try:torch.cuda.current_stream().synchronize()
        except BaseException as drain_error:raise original from drain_error
        raise
    if len(records)!=50:raise ValueError('Exactly 50 saved requests are required')
    model_stream=torch.cuda.current_stream(device=gate.device)
    capture_stream=torch.cuda.Stream(device=gate.device);capture_stream.wait_stream(model_stream)
    start_memory=memory(torch)
    first=next(r for r in records if str(r['id'])==TIMING_IDS[0]);graphs={};captures=[]
    base=ROOT/STAGE;base.mkdir(parents=True,exist_ok=True);outputs=[];requests=[]
    try:
        # Include history setup in the same failure/BusinessBusy drain scope
        # as graph capture; it may enqueue CUDA work before lease revocation.
        with torch.cuda.stream(capture_stream):
            history=FinalHistory(records,gate,layers=LAYERS,capacity=64,lease_path=job['lease_path'],backend='triton')
            setup=torch.cuda.Event(enable_timing=False);setup.record(capture_stream)
        capture_stream.synchronize();after_history=memory(torch)
        with torch.inference_mode():
            for layer in LAYERS:
                check_lease(job['lease_path']);budget(2<<20,execution=execution)
                if torch.cuda.mem_get_info(0)[0]<(1<<30):raise RuntimeError('Serial Graph capture safety reserve reached')
                graph=CheckedStageGraph(history.index,gate,layer,stream=capture_stream,setup_ready=setup,capacity=64)
                graph.reset_request(str(first['id']),str(first['document_group']))
                captures.append({'layer':layer,**graph.capture()});graphs[layer]=graph
        ownership=bind_graphs_to_model_stream(graphs,capture_stream,model_stream);after_graphs=memory(torch)
        for descriptor in sorted(records,key=lambda x:str(x['id'])):
            rid=str(descriptor['id']);context.update(request_id=rid,decode_step=None,target_layer=None,phase='request_admission')
            check_lease(job['lease_path']);budget(4<<20,execution=execution)
            token=hashlib.sha256(rid.encode()).hexdigest()[:24];folder=base/'requests'/token
            identity=hashlib.sha256((job['identity']+':'+STAGE+':'+token).encode()).hexdigest()
            done=validate_request_receipt(folder,identity,rid)
            if done is None:
                for graph in graphs.values():graph.audit_folder=folder
                stage_before={layer:getattr(graph,'audit_stage_checks',0) for layer,graph in graphs.items()}
                record=load_request_record(descriptor);reference,reference_sha=_reference(rid,64)
                if (int(descriptor['n_decode'])!=64 or record['a'].shape[0]!=64
                        or record['ffn'].shape[0]!=64 or record['router_residual'].shape[0]!=64
                        or len(reference)!=1600):raise ValueError('Frozen request trace coverage differs')
                origin=SerialOrigin();final=history.for_request(record,audit=True)
                serial=SerialGraphRequest(graphs,history.index.coordinates,record,torch,model_stream,origin,
                                          audit_callback=lambda *_:None)
                count=0;seen=set()
                try:
                    with torch.inference_mode():
                        for step in range(64):
                            context.update(decode_step=step,target_layer=None,phase='token_admission')
                            check_lease(job['lease_path'])
                            # The evaluator owns the complete current trace;
                            # methods receive only a branch when its original
                            # native hook would have made it available.
                            values={k:_device_tensor(record[k][step],gate.device) for k in ('a','ffn','router_residual')}
                            final.begin_token(step)
                            with origin.scope('root_pre'):serial.begin_token(step)
                            final.reveal('m',0,values['ffn'][0])
                            with origin.scope('moe',0):serial.reveal('m',0,values['ffn'][0])
                            for layer in LAYERS:
                                context.update(target_layer=layer,phase='attention_reveal')
                                final.reveal('a',layer-1,values['a'][layer-1])
                                with origin.scope('attention',layer-1):serial.reveal('a',layer-1,values['a'][layer-1])
                                context['phase']='cutoff';validate_cutoff(graphs[layer],final,step)
                                z=values['router_residual'][layer-2]
                                with origin.scope('norm_pre',layer-1):
                                    evaluate_event(final,serial,layer,z,reference,rid=rid,step=step,
                                                   folder=folder,context=context)
                                if (step,layer) in seen:raise ValueError('Duplicate audited event')
                                seen.add((step,layer));count+=1
                                context['phase']='moe_reveal';final.reveal('m',layer-1,values['ffn'][layer-1])
                                with origin.scope('moe',layer-1):serial.reveal('m',layer-1,values['ffn'][layer-1])
                            context.update(target_layer=None,phase='token_publication')
                            final.reveal('a',26,values['a'][26])
                            with origin.scope('attention',26):serial.reveal('a',26,values['a'][26])
                            final.finish_token()
                            with origin.scope('root_post'):serial.finish_token()
                            if (final.inner.completed!=step+1 or any(g.schedule.completed!=step+1
                                    or g.schedule.step is not None or g.current for g in graphs.values())):
                                raise ValueError('Token history publication is incomplete')
                            del values
                    if count!=1600 or seen!=set(reference):raise ValueError('Request 1600-event coverage differs')
                    if any(getattr(graph,'audit_stage_checks',0)-stage_before[layer]!=64 for layer,graph in graphs.items()):raise ValueError('Request slot-bit coverage differs')
                    model_stream.synchronize()
                except BusinessBusy:raise
                except BaseException as error:
                    if not any((folder/name).exists() for name in
                               ('mismatch.json','mismatch.safetensors','mismatch.safetensors.partial','event_exception.json')):
                        try:save_failure(folder,rid,context.get('decode_step'),context.get('target_layer'),context['phase'],error)
                        except BaseException as write_error:error.add_note('Failure evidence write failed: '+repr(write_error))
                    raise
                result={'request_id':rid,'events':count,'mismatches':0,'cutoff_checks':count,'slot_bit_checks':1600,'slot_mismatches':0,
                        'prior_reference_checks':len(seen),'prior_reference_sha256':reference_sha,
                        'source_trace_sha256':descriptor['trace_sha256']}
                folder.mkdir(parents=True,exist_ok=True);atomic_json(folder/'summary.json',result)
                done=_commit(folder,identity,{'request_id':rid},['summary.json'])
                del serial,final,record;gc.collect()
            result=read_json(folder/'summary.json');requests.append(result)
            outputs.extend([folder/'complete.json']+[folder/name for name in done['outputs']])
        validate_full_panel(requests,[str(x['id']) for x in records])
        model_stream.synchronize()
    except BaseException as original:
        for graph in graphs.values():graph.poisoned=True;graph.schedule.poison()
        errors=[]
        for stream in (model_stream,capture_stream):
            try:stream.synchronize()
            except BaseException as exc:errors.append(exc)
        if errors:raise original from errors[0]
        raise
    result={'passed':True,'requests':50,'events':80000,'mismatches':0,'cutoff_checks':80000,'slot_bit_checks':80000,'slot_mismatches':0,
        'slot_fields':list(SLOT_FIELDS),'slot_check_scope':'Original then fused helper into same unpublished slot; diagnostic temporary clones and sync, not a performance measurement.',
        'ordered_top6_candidate_fallback_counts_bf16_bitwise_match':True,
        'model':'fixed DeepSeek-V2-Lite','layers':list(LAYERS),'source':binding,'precision':precision,
        'precision_settings':settings,'prior':priors,'per_request':requests,'capture_metrics':captures,
        'capture_to_model_stream':ownership,'history_index_bytes':history.offline_bytes,
        'graph_arena_unique_bytes':sum(x['arena_unique_storage_bytes'] for x in captures),
        'memory_before_history':start_memory,'memory_after_history':after_history,'memory_after_graphs':after_graphs,
        'memory_after_audit':memory(torch),'cache_before':cache_before,'cache_after':cache_inventory(cache,with_sha=True),
        'scope':'Causal saved-trace replay, evaluator-simulated hook origins; not a new live model run or timing.',
        'unmeasured':'Raw projection/match score bit patterns and native model forward are not re-measured here.',
        'capture_peak_scope':'Each capture resets peak; per-layer numbers are interval peaks, not lifetime peak.'}
    preemptions=collect_preemptions(base,job['identity']);result['caught_business_preemptions']=len(preemptions)
    path=base/'summary.json';atomic_json(path,result);outputs.append(path);outputs.extend(preemptions)
    return _stage_receipt(job,outputs,requests=50,events=80000,mismatches=0,cutoff_checks=80000,slot_bit_checks=80000,slot_mismatches=0)


def run(job):
    context={'identity_verified':False,'attempt_id':uuid.uuid4().hex,'identity':job.get('identity'),
             'request_id':None,'decode_step':None,'target_layer':None,'phase':'admission'}
    try:return _run(job,context)
    except BusinessBusy as error:
        try:save_preemption(context,error)
        except BaseException as write_error:error.add_note('Could not persist preemption audit: '+repr(write_error))
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True,type=Path)
    job=read_json(parser.parse_args().job)
    try:run(job)
    except BusinessBusy:raise SystemExit(75)
    except Exception as error:
        atomic_json(Path(job['output_dir'])/'serial_graph_80k_error.json',{'stage':job.get('stage'),
            'identity':job.get('identity'),'error_type':type(error).__name__,'error':str(error),'time':now()})
        raise


if __name__=='__main__':main()
