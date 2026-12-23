"""Guarded pinned packet D2H real-generation diagnostic smoke."""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
from pathlib import Path

from .common import BusinessBusy,atomic_json,check_lease,now,read_json,sha_file
from .five_core_live import _load_diagnostic
from .five_core_prepare import REVISION
from .local_single_async_benchmark import compare_recorded_predictions
from .local_single_benchmark import _commit,_inputs,_receipt,_stage_receipt
from .local_single_cpu_benchmark import LAYERS,TIMING_IDS,REQUIRED_SOURCES,_csv,_trial,assemble_input
from .local_single_cpu_packet import CpuPacketCloneObserver,make_cpu_packet_actor
from .local_single_cpu_native_ids import native_ids_python
from .local_single_cpu_packet_benchmark import validate_packet_smoke
from .local_single_cpu_native_ids_benchmark import validate_native_ids_smoke
from .local_single_aten_router_benchmark import validate_aten_smoke
from .local_single_cpu_pinned_packet import pinned_packet_actor
from .local_single_pipeline import PRIOR,budget,validate_config,verify

ROOT=Path('/opt/moe/data/results/local_single_cpu_pinned_packet_smoke_v1')
CPU_EXECUTION=Path('/opt/moe/data/execution/local_single_aten_router_v1')
EXTRA=frozenset({'moe_am/local_single_cpu_packet.py','moe_am/local_single_cpu_packet_smoke.py',
    'moe_am/local_single_cpu_native_ids.py','moe_am/local_single_cpu_native_ids_smoke.py',
    'moe_am/local_single_cpu_native_ids_benchmark.py','tests/test_local_single_cpu_native_ids_benchmark.py',
    'moe_am/local_single_thread_audit.py',
    'moe_am/native/local_single_aten_router.cpp','moe_am/local_single_aten_router.py',
    'moe_am/local_single_aten_router_cpu_worker.py','moe_am/local_single_aten_router_tests.py',
    'moe_am/local_single_cpu_pinned_packet.py','tests/test_local_single_cpu_pinned_packet.py',
    'moe_am/local_single_cpu_pinned_packet_smoke.py','tests/test_local_single_cpu_pinned_packet_smoke.py',
    'moe_am/local_single_aten_router_benchmark.py','tests/test_local_single_aten_router_benchmark.py',
    'tests/test_local_single_aten_router.py','moe_am/local_single_aten_router_smoke.py',
    'tests/test_local_single_aten_router_smoke.py',
    'tests/test_local_single_cpu_native_ids.py','tests/test_local_single_cpu_native_ids_smoke.py',
    'moe_am/local_single_cpu_packet_benchmark.py','tests/test_local_single_cpu_packet_benchmark.py',
    'tests/test_local_single_cpu_packet.py','tests/test_local_single_cpu_packet_smoke.py',
    'moe_am/local_single_cpu_prestage.py','moe_am/local_single_cpu_staged.py',
    'moe_am/local_single_cpu_prestage_benchmark.py'})


@contextlib.contextmanager
def packet_transport(enabled):
    from . import local_single_async,local_single_cpu_actor
    previous_observer,previous_factory=local_single_async.SingleDecodeObserver,local_single_cpu_actor.make_cpu_actor
    if enabled:
        local_single_async.SingleDecodeObserver=CpuPacketCloneObserver
        local_single_cpu_actor.make_cpu_actor=make_cpu_packet_actor
    try:
        yield
    finally:
        local_single_async.SingleDecodeObserver=previous_observer
        local_single_cpu_actor.make_cpu_actor=previous_factory


@contextlib.contextmanager
def id_validation(enabled):
    """Process-local diagnostic substitution, restored before next trial."""
    from . import history_evaluation
    previous=history_evaluation._native_ids
    if enabled:history_evaluation._native_ids=native_ids_python
    try:yield
    finally:history_evaluation._native_ids=previous


class RouteAuditGate:
    """Capture the actual native CPU router logits/weights, never alter them."""
    def __init__(self,inner):self.inner,self.rows=inner,[]
    def __getattr__(self,name):return getattr(self.inner,name)
    def route(self,layer,state,mode):
        import torch
        from .five_core_evaluation import _tensor_sha
        if mode!='native':raise ValueError('Only native-order CPU routing is supported')
        logits,weights,ids=self.inner.native_details(layer,state)
        experts=self.inner.layers[layer][1].shape[0]
        if (state.dtype!=torch.bfloat16 or logits.dtype!=torch.float32
                or weights.dtype!=torch.float32 or ids.dtype!=torch.int64
                or tuple(logits.shape)!=(1,1,experts)
                or tuple(weights.shape)!=(1,1,self.inner.top_k)
                or tuple(ids.shape)!=(1,1,self.inner.top_k)):
            raise ValueError('Unexpected native CPU router dtype or shape')
        def bits(x):return x.detach().reshape(-1).contiguous().cpu().view(torch.int32).tolist()
        self.rows.append({'layer':layer,'bf16_state_sha256':_tensor_sha(state),
            'logits_fp32_bits':bits(logits),'weights_fp32_bits':bits(weights),
            'route_ids_ordered':ids.detach().reshape(-1).cpu().tolist()})
        return ids.reshape(-1)


@contextlib.contextmanager
def audit_history_gate(history):
    previous=history.gate;audited=RouteAuditGate(previous);history.gate=audited
    try:yield audited
    finally:history.gate=previous


def load_aten_backend(config):
    """Load only the fixed-image CPU-tested binary bound into this run."""
    import importlib.util
    import torch
    cpu=CPU_EXECUTION/'worker_complete.json';receipt=CPU_EXECUTION/'tests/complete.json'
    for path in (cpu,receipt):
        if path.is_symlink() or config.get('inputs',{}).get(str(path))!=sha_file(path):
            raise ValueError('CPU ATen evidence is not bound: '+str(path))
    info=read_json(cpu);done=read_json(receipt)
    if (info.get('passed') is not True or info.get('gpu_requested') is not False
            or info.get('cuda_initialized') is not False or info.get('tests_run')!=3
            or info.get('skipped')!=0 or done.get('passed') is not True
            or done.get('worker_receipt_sha256')!=sha_file(cpu)
            or info.get('torch')!=torch.__version__):
        raise ValueError('CPU ATen contract is incomplete or runtime differs')
    for name,digest in info.get('source_sha256',{}).items():
        if config.get('sources',{}).get(name)!=digest:
            raise ValueError('CPU-tested ATen source differs: '+name)
    so=Path(info['extension'])
    if (so.is_symlink() or not so.resolve().is_relative_to((CPU_EXECUTION/'build').resolve())
            or config.get('inputs',{}).get(str(so))!=sha_file(so)
            or info['build_files'][so.name]['sha256']!=sha_file(so)):
        raise ValueError('CPU-tested ATen binary differs')
    spec=importlib.util.spec_from_file_location('moe_local_aten_router_v1',so)
    backend=importlib.util.module_from_spec(spec);spec.loader.exec_module(backend)
    return backend,{'cpu_receipt_sha256':sha_file(receipt),'worker_receipt_sha256':sha_file(cpu),
                    'extension_sha256':sha_file(so),'cpu_test_threads':info['torch_intraop']}


def _full_route_row(layer,state,norm,logits,probabilities,weights,ids):
    import torch
    from .five_core_evaluation import _tensor_sha
    if (state.dtype!=torch.bfloat16 or norm.dtype!=torch.bfloat16 or norm.numel()!=2048
            or tuple(logits.shape)!=(1,1,64) or logits.dtype!=torch.float32
            or tuple(probabilities.shape)!=(1,1,64) or probabilities.dtype!=torch.float32
            or tuple(weights.shape)!=(1,1,6) or weights.dtype!=torch.float32
            or tuple(ids.shape)!=(1,1,6) or ids.dtype!=torch.int64):
        raise ValueError('ATen route diagnostic dtype or shape differs')
    def bits(x):return x.detach().reshape(-1).contiguous().cpu().view(torch.int32).tolist()
    return {'layer':layer,'bf16_state_sha256':_tensor_sha(state),'norm_bf16_sha256':_tensor_sha(norm),
            'logits_fp32_bits':bits(logits),'probabilities_fp32_bits':bits(probabilities),
            'weights_fp32_bits':bits(weights),'route_ids_ordered':ids.detach().reshape(-1).cpu().tolist()}


class FullReferenceRouteAudit:
    def __init__(self,inner):self.inner,self.rows=inner,[]
    def __getattr__(self,name):return getattr(self.inner,name)
    def route(self,layer,state,mode):
        import torch
        if mode!='native':raise ValueError('Only native routing supported')
        logits,weights,ids=self.inner.native_details(layer,state)
        # The reference logits/weights are actual route results; recomputing
        # the normalization and softmax here is exclusively diagnostic.
        norm=self.inner.norm(layer,state)
        probabilities=logits.softmax(dim=-1,dtype=torch.float32)
        self.rows.append(_full_route_row(layer,state,norm,logits,probabilities,weights,ids))
        return ids.reshape(-1)


@contextlib.contextmanager
def audit_selected(history,method,backend):
    from . import history_evaluation
    from .local_single_aten_router import native_ids_aten
    previous_gate,previous_ids=history.gate,history_evaluation._native_ids
    if method=='cpu_packet_native':
        audit=FullReferenceRouteAudit(previous_gate);history.gate=audit
    elif method=='cpu_packet_aten':
        audit=type('Rows',(),{})();audit.rows=[]
        def actual_route(gate,layer,state,mode,top_k,expert_count):
            # The returned IDs are from the production route_ids call. The
            # second call is diagnostic only, allowing all hidden values to
            # be compared without instrumenting or changing that call.
            ids=native_ids_aten(gate,layer,state,mode,top_k,expert_count,backend=backend)
            gamma,weight=gate.layers[layer]
            norm,logits,probabilities,weights,detail_ids=backend.route_details(
                gamma,weight,state,gate.epsilon,gate.top_k,gate.routed_scaling_factor)
            row=_full_route_row(layer,state,norm,logits,probabilities,weights,detail_ids)
            if row['route_ids_ordered']!=ids:raise ValueError('ATen production and diagnostic IDs differ')
            audit.rows.append(row);return ids
        history_evaluation._native_ids=actual_route
    else:raise ValueError('Unknown ATen smoke method')
    try:yield audit
    finally:
        history.gate=previous_gate;history_evaluation._native_ids=previous_ids


def normalize_captured(rows):
    from .five_core_evaluation import _tensor_sha
    output=[];seen=set()
    for row in rows:
        key=(row['step'],row['layer'])
        if key in seen:raise ValueError('Duplicate captured CPU prediction')
        seen.add(key)
        output.append({'step':row['step'],'layer':row['layer'],
            'ids':[int(x) for x in row['ids']],'candidate':row['candidate'],
            'fallback_reason':row['fallback_reason'],'raw_candidates':row['raw_candidates'],
            'valid_candidates':row['valid_candidates'],'bf16_state_sha256':_tensor_sha(row['state'])})
    return sorted(output,key=lambda row:(row['step'],row['layer']))


def compare_captured(left,right,*,steps=8):
    expected={(step,layer) for step in range(steps) for layer in LAYERS}
    for rows in (left,right):
        if len(rows)!=len(expected) or {(r['step'],r['layer']) for r in rows}!=expected:
            raise ValueError('Captured prediction coordinates incomplete')
    mismatches=[]
    for old,new in zip(left,right):
        if (old['step'],old['layer'])!=(new['step'],new['layer']):
            raise ValueError('Captured predictions have inconsistent order')
        fields=[name for name in ('ids','candidate','fallback_reason','raw_candidates',
                 'valid_candidates','bf16_state_sha256','norm_bf16_sha256','logits_fp32_bits','probabilities_fp32_bits','weights_fp32_bits',
                 'route_ids_ordered') if old[name]!=new[name]]
        if fields:mismatches.append({'step':old['step'],'layer':old['layer'],'fields':fields})
    return mismatches


def validate_transfer_stats(trial,method):
    queue=trial.get('queue') or {};stats=queue.get('pinned_d2h')
    if method=='cpu_packet_aten':
        if stats is not None:raise ValueError('Baseline unexpectedly uses pinned staging')
        return
    if method!='cpu_packet_aten_pinned' or not isinstance(stats,dict):
        raise ValueError('Pinned staging statistics missing')
    steps=trial['real_decode_forwards']
    if (stats.get('pinned_storage_bytes')!=12288 or stats.get('pinned_slots')!=3
            or stats.get('d2h_packet_groups')!=steps*26
            or stats.get('nonblocking_copies')!=steps*77
            or stats.get('completion_event_waits')!=steps*26
            or stats.get('active_at_finish') is not False or stats.get('audit_enabled') is not True
            or stats.get('audit_bitwise_checks')!=steps*77):
        raise ValueError('Pinned staging capacity, copy/wait counts or drain differs')


def run(job):
    if (job.get('stage')!='cpu_pinned_packet_smoke' or job.get('gpu') is not True
            or not job.get('lease_path') or Path(job.get('output_dir','')).resolve()!=ROOT.resolve()
            or ROOT.is_symlink()):
        raise ValueError('Expected guarded pinned packet smoke in dedicated directory')
    config=read_json(job['run_config_path'])
    if (config.get('identity')!=job.get('identity') or
            Path(config['config']['output_dir']).resolve()!=ROOT.resolve() or
            not (set(REQUIRED_SOURCES)|set(EXTRA)).issubset(config.get('sources',{}))):
        raise ValueError('Pinned packet smoke source identity incomplete')
    verify(config,ROOT);_,execution,_,_=validate_config(config['config'])
    check_lease(job['lease_path']);budget(64<<20,execution=execution)
    packet_prior=validate_packet_smoke(config)
    native_ids_prior=validate_native_ids_smoke(config)
    aten_prior=validate_aten_smoke(config)
    from .local_single_cpu_prestage_benchmark import enforce_predictions,validate_smoke
    prior=validate_smoke(config)
    backend,cpu_contract=load_aten_backend(config)
    import torch
    from .history_capture_v2 import validate_architecture
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    from .local_single_async_v2 import ReusablePredictionStream
    from .local_single_cpu_core import CpuGateBank
    from .local_single_cpu_prestage import PrestagedCpuHistory
    records,gpu_gate,manifest,prompts,items,_,precision,settings=_inputs(dict(job,stage='smoke'))
    cpu_gate=CpuGateBank.from_checkpoint(job['model_path'])
    history=PrestagedCpuHistory(records,cpu_gate,history_gate=gpu_gate,layers=LAYERS,lease_path=job['lease_path'])
    torch.cuda.synchronize()
    model,tokenizer,_,proof=load_native({'model_key':'deepseek','model_path':job['model_path'],
                                         'revision':REVISION,'lease_path':job['lease_path']})
    if proof!=manifest['model_proof']:raise ValueError('Model proof differs')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    gpu_gate=None;gc.collect();torch.cuda.synchronize()
    stream=ReusablePredictionStream(torch,device='cuda:0')
    base=ROOT/'cpu_pinned_packet_smoke';base.mkdir(parents=True,exist_ok=True)
    reports=[];outputs=[];request_steps={}
    for rid in TIMING_IDS[:2]:
        meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
        record,_=_load_diagnostic(items[rid],plain,PRIOR)
        per_method={};per_steps={}
        for method in ('cpu_packet_aten','cpu_packet_aten_pinned'):
            check_lease(job['lease_path']);budget(8<<20,execution=execution)
            token=hashlib.sha256(json.dumps([rid,method],separators=(',',':')).encode()).hexdigest()[:24]
            folder=base/'trials'/token;identity=hashlib.sha256((job['identity']+':'+token).encode()).hexdigest()
            done=_receipt(folder/'complete.json',identity)
            if done is None:
                with packet_transport(True), pinned_packet_actor(method=='cpu_packet_aten_pinned',audit=True), audit_selected(history,'cpu_packet_aten',backend) as audited:
                    trial,events,clock,captured,maintenance=_trial(model,tokenizer,spec,modules,history,record,
                        prompts[rid]['prompt'],meta,method='cpu_async',maximum=65,lease=job['lease_path'],
                        round_index=0,prediction_stream=stream,diagnostic=True)
                steps=trial['real_decode_forwards']
                if steps<1 or trial['token_ids_equal'] is not True or trial.get('stop_reason_equal') is not True:
                    raise ValueError('Complete real generation, stop reason or decode coverage differs')
                validate_transfer_stats(trial,method)
                quality=compare_recorded_predictions(rid,events,steps);enforce_predictions(quality)
                if (len(events)!=steps*len(LAYERS) or any(e.get('native_gpu_trigger_to_gate_entry_ms') is None
                        or e.get('native_gpu_gate_interval_ms') is None for e in events)):
                    raise ValueError('All per-layer trigger and target gate markers are required')
                predictions=normalize_captured(captured)
                if len(predictions)!=steps*len(LAYERS) or len(audited.rows)!=len(predictions):
                    raise ValueError('Captured predictions or actual native route outputs are incomplete')
                for prediction,route in zip(predictions,audited.rows):
                    if (prediction['layer']!=route['layer'] or prediction['bf16_state_sha256']!=route['bf16_state_sha256']
                            or prediction['ids']!=route['route_ids_ordered']):
                        raise ValueError('Captured predictor state or IDs differ from the actual CPU route')
                    prediction.update({k:route[k] for k in ('norm_bf16_sha256','logits_fp32_bits','probabilities_fp32_bits','weights_fp32_bits','route_ids_ordered')})
                trial['reference_quality']=quality;trial['transport']=method
                trial['note']='Diagnostic real forward; do not interpret as production timing.'
                folder.mkdir(parents=True,exist_ok=True)
                atomic_json(folder/'request.json',trial);atomic_json(folder/'clock.json',clock)
                atomic_json(folder/'predictions.json',predictions)
                _csv(folder/'events.csv',events);_csv(folder/'maintenance.csv',maintenance)
                done=_commit(folder,identity,{'request_id':rid,'method':method},
                             ['request.json','clock.json','predictions.json','events.csv','maintenance.csv'])
            per_method[method]=read_json(folder/'predictions.json')
            saved=read_json(folder/'request.json');reports.append(saved)
            if saved.get('token_ids_equal') is not True or saved.get('stop_reason_equal') is not True:
                raise ValueError('Committed complete generation or stop reason differs')
            validate_transfer_stats(saved,method)
            per_steps[method]=saved['real_decode_forwards']
            outputs += [folder/'complete.json']+[folder/name for name in done['outputs']]
            stream.require_idle();gc.collect()
        if len(set(per_steps.values()))!=1:raise ValueError('Real decode lengths differ across ID implementations')
        request_steps[rid]=next(iter(per_steps.values()))
        differences=compare_captured(per_method['cpu_packet_aten'],per_method['cpu_packet_aten_pinned'],steps=request_steps[rid])
        if differences:raise RuntimeError('Pinned transport differs from packet baseline: '+json.dumps(differences[:8]))
    result={'passed':True,'trials':len(reports),'requests':2,'decode_steps_per_request':request_steps,
        'complete_generation_and_stop_reason_verified':True,
        'compared_events':sum(request_steps.values())*len(LAYERS),'candidate_state_norm_logits_probability_weights_top6_mismatches':0,
        'all_native_branch_gate_and_token_checks_passed':True,'all_actors_drained':True,
        'identical_trigger_and_gate_entry_exit_markers':True,
        'transport_note':'Per-branch ready dependencies consolidated into E0 packet readiness; per-layer timing markers retained.',
        'prestage_smoke':prior,'packet_smoke':packet_prior,'native_ids_prior':native_ids_prior,'aten_prior':aten_prior,
        'cpu_contract':cpu_contract,'precision':precision,'precision_settings':settings,
        'requests_detail':reports,
        'note':'Both methods use same ATen router. Pinned staging changes D2H transfer only; extra route-details calls are diagnostic. Timings are not performance results.'}
    if len(reports)!=4:raise RuntimeError('Expected two methods for each of two requests')
    path=base/'summary.json';atomic_json(path,result);outputs.append(path)
    return _stage_receipt(job,outputs,trials=4,compared_events=result['compared_events'],mismatches=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True,type=Path)
    args=parser.parse_args();job=read_json(args.job)
    try:run(job)
    except BusinessBusy:raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir'])/'cpu_pinned_packet_smoke_error.json',{'stage':job.get('stage'),
            'identity':job.get('identity'),'error_type':type(exc).__name__,'error':str(exc),'time':now()})
        raise


if __name__=='__main__':main()
