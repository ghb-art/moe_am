"""Guarded real-forward equivalence smoke for CPU composite-packet transport."""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
from pathlib import Path

from .common import BusinessBusy,atomic_json,check_lease,now,read_json
from .five_core_live import _load_diagnostic
from .five_core_prepare import REVISION
from .local_single_async_benchmark import compare_recorded_predictions
from .local_single_benchmark import _commit,_inputs,_receipt,_stage_receipt
from .local_single_cpu_benchmark import LAYERS,TIMING_IDS,REQUIRED_SOURCES,_csv,assemble_input
from .local_single_inline_v3_trial import _trial
from .local_single_cpu_packet import make_cpu_packet_actor
from .local_single_inline_v3 import InlinePacketObserver
from .local_single_pipeline import PRIOR,budget,validate_config,verify

ROOT=Path('/opt/moe/data/results/local_single_inline_v3_smoke_v1')
EXTRA=frozenset({'moe_am/local_single_cpu_packet.py','moe_am/local_single_inline_v3.py','moe_am/local_single_inline_v3_smoke.py','moe_am/local_single_inline_v3_probe.py','moe_am/local_single_inline_v3_trial.py',
    'tests/test_local_single_cpu_packet.py','tests/test_local_single_inline_v3.py',
    'moe_am/local_single_cpu_prestage.py','moe_am/local_single_cpu_staged.py',
    'moe_am/local_single_cpu_prestage_benchmark.py'})


@contextlib.contextmanager
def packet_transport(enabled):
    from . import local_single_async,local_single_cpu_actor,local_single_cpu_benchmark
    from .local_single_inline_v3_probe import NativeAuditProbe, ProbedInlineObserver, state
    previous_audit=local_single_cpu_benchmark.SerialMethodObserver
    local_single_cpu_benchmark.SerialMethodObserver=NativeAuditProbe
    state.reset()
    previous_observer,previous_factory=local_single_async.SingleDecodeObserver,local_single_cpu_actor.make_cpu_actor
    if enabled:
        local_single_async.SingleDecodeObserver=ProbedInlineObserver
        local_single_cpu_actor.make_cpu_actor=make_cpu_packet_actor
    try:
        yield
    finally:
        local_single_async.SingleDecodeObserver=previous_observer
        local_single_cpu_actor.make_cpu_actor=previous_factory
        local_single_cpu_benchmark.SerialMethodObserver=previous_audit


def normalize_captured(rows):
    from .five_core_evaluation import _tensor_sha
    output=[];seen=set()
    for row in rows:
        key=(row['step'],row['layer'])
        if key in seen:raise ValueError('Duplicate captured CPU prediction')
        seen.add(key)
        output.append({'step':row['step'],'layer':row['layer'],
            'ids':sorted(int(x) for x in row['ids']),'candidate':row['candidate'],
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
                 'valid_candidates','bf16_state_sha256') if old[name]!=new[name]]
        if fields:mismatches.append({'step':old['step'],'layer':old['layer'],'fields':fields})
    return mismatches


def run(job):
    if (job.get('stage')!='inline_v3_smoke' or job.get('gpu') is not True
            or not job.get('lease_path') or Path(job.get('output_dir','')).resolve()!=ROOT.resolve()
            or ROOT.is_symlink()):
        raise ValueError('Expected guarded CPU packet smoke in dedicated directory')
    config=read_json(job['run_config_path'])
    if (config.get('identity')!=job.get('identity') or
            Path(config['config']['output_dir']).resolve()!=ROOT.resolve() or
            not (set(REQUIRED_SOURCES)|set(EXTRA)).issubset(config.get('sources',{}))):
        raise ValueError('CPU packet smoke source identity incomplete')
    verify(config,ROOT);_,execution,_,_=validate_config(config['config'])
    check_lease(job['lease_path']);budget(64<<20,execution=execution)
    from .local_single_cpu_prestage_benchmark import enforce_predictions,validate_smoke
    prior=validate_smoke(config)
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
    base=ROOT/'inline_v3_smoke';base.mkdir(parents=True,exist_ok=True)
    reports=[];outputs=[]
    for rid in TIMING_IDS[:2]:
        meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
        record,_=_load_diagnostic(items[rid],plain,PRIOR)
        per_method={}
        for method in ('cpu_original','inline_packet'):
            check_lease(job['lease_path']);budget(2<<20,execution=execution)
            token=hashlib.sha256(json.dumps([rid,method],separators=(',',':')).encode()).hexdigest()[:24]
            folder=base/'trials'/token;identity=hashlib.sha256((job['identity']+':'+token).encode()).hexdigest()
            done=_receipt(folder/'complete.json',identity)
            if done is None:
                with packet_transport(method=='inline_packet'):
                    trial,events,clock,captured,maintenance=_trial(model,tokenizer,spec,modules,history,record,
                        prompts[rid]['prompt'],meta,method='cpu_async',maximum=9,lease=job['lease_path'],
                        round_index=0,prediction_stream=stream,diagnostic=True)
                if trial['real_decode_forwards']!=8 or trial['token_ids_equal'] is not True:
                    raise ValueError('Real decode or generated token coverage differs')
                quality=compare_recorded_predictions(rid,events,8);enforce_predictions(quality)
                if (len(events)!=8*len(LAYERS) or any(e.get('native_gpu_trigger_to_gate_entry_ms') is None
                        or e.get('native_gpu_gate_interval_ms') is None for e in events)):
                    raise ValueError('All per-layer trigger and target gate markers are required')
                from .local_single_inline_v3_probe import state
                cache_audit, marker_audit = state.finish(enabled=(method=='inline_packet'), steps=8)
                predictions=normalize_captured(captured)
                if len(predictions)!=8*len(LAYERS):raise ValueError('Captured events are incomplete')
                trial['reference_quality']=quality;trial['transport']=method
                trial['note']='Diagnostic real forward; do not interpret as production timing.'
                folder.mkdir(parents=True,exist_ok=True)
                atomic_json(folder/'request.json',trial);atomic_json(folder/'clock.json',clock)
                atomic_json(folder/'predictions.json',predictions)
                atomic_json(folder/'cache_audit.json',cache_audit)
                atomic_json(folder/'marker_audit.json',marker_audit)
                _csv(folder/'events.csv',events);_csv(folder/'maintenance.csv',maintenance)
                done=_commit(folder,identity,{'request_id':rid,'method':method},
                             ['request.json','clock.json','predictions.json','events.csv','maintenance.csv','cache_audit.json','marker_audit.json'])
            per_method[method]=read_json(folder/'predictions.json')
            per_method[method+'_cache']=read_json(folder/'cache_audit.json')
            per_method[method+'_markers']=read_json(folder/'marker_audit.json')
            reports.append(read_json(folder/'request.json'))
            outputs += [folder/'complete.json']+[folder/name for name in done['outputs']]
            stream.require_idle();gc.collect()
        differences=compare_captured(per_method['cpu_original'],per_method['inline_packet'])
        if differences:raise RuntimeError('Inline packet differs from original: '+json.dumps(differences[:8]))
        if per_method['cpu_original_cache'] != per_method['inline_packet_cache']:
            raise RuntimeError('Native KV cache contents differ')
        if per_method['inline_packet_markers'].get('passed') is not True:
            raise RuntimeError('Original and inline marker ordering not verified')
    result={'passed':True,'trials':len(reports),'requests':2,'decode_steps_per_request':8,
        'compared_events':2*8*len(LAYERS),'candidate_state_top6_mismatches':0,
        'all_native_branch_gate_and_token_checks_passed':True,'all_actors_drained':True,
        'native_cache_contents_equal_for_fresh_independent_generation':True,
        'cache_scope':'empty prefill input and subsequent same cache identity for normal independent generate; no arbitrary dirty-cache reset claim',
        'inline_and_native_marker_order_measured':True,
        'transport_note':'Per-branch ready dependencies consolidated into E0 packet readiness; per-layer timing markers retained.',
        'prestage_smoke':prior,'precision':precision,'precision_settings':settings,'requests_detail':reports,
        'note':'Diagnostic only; times are not performance results.'}
    if len(reports)!=4:raise RuntimeError('Expected two methods for each of two requests')
    path=base/'summary.json';atomic_json(path,result);outputs.append(path)
    return _stage_receipt(job,outputs,trials=4,compared_events=result['compared_events'],mismatches=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True,type=Path)
    args=parser.parse_args();job=read_json(args.job)
    try:run(job)
    except BusinessBusy:raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir'])/'inline_smoke_error.json',{'stage':job.get('stage'),
            'identity':job.get('identity'),'error_type':type(exc).__name__,'error':str(exc),'time':now()})
        raise


if __name__=='__main__':main()
