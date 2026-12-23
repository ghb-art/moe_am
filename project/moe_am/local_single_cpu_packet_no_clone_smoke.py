"""Guarded CPU packet no-clone real-forward and lifetime smoke."""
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
from .local_single_cpu_benchmark import LAYERS,TIMING_IDS,REQUIRED_SOURCES,_csv,_trial,assemble_input
from .local_single_cpu_packet import CpuPacketCloneObserver,make_cpu_packet_actor
from .local_single_cpu_packet_no_clone import CpuPacketNoCloneObserver
from .local_single_cpu_packet_benchmark import validate_packet_smoke
from .local_single_no_clone_smoke import _diagnostic_owner
from .local_single_pipeline import PRIOR,budget,validate_config,verify

ROOT=Path('/opt/moe/data/results/local_single_cpu_packet_no_clone_smoke_v1')
PACKET_SMOKE=Path('/opt/moe/data/results/local_single_cpu_packet_smoke_v1')
EXTRA=frozenset({'moe_am/local_single_cpu_packet.py','moe_am/local_single_cpu_packet_smoke.py',
    'moe_am/local_single_cpu_packet_no_clone.py','moe_am/local_single_cpu_packet_no_clone_smoke.py',
    'tests/test_local_single_cpu_packet_no_clone.py','tests/test_local_single_cpu_packet_no_clone_smoke.py',
    'tests/test_local_single_cpu_packet.py','tests/test_local_single_cpu_packet_smoke.py',
    'moe_am/local_single_cpu_packet_benchmark.py','tests/test_local_single_cpu_packet_benchmark.py',
    'moe_am/local_single_cpu_prestage.py','moe_am/local_single_cpu_staged.py',
    'moe_am/local_single_cpu_prestage_benchmark.py'})


@contextlib.contextmanager
def packet_transport(mode,*,source_sha,observers):
    from . import local_single_async,local_single_cpu_actor
    if mode not in ('cpu_packet_clone','cpu_packet_no_clone'):
        raise ValueError('Invalid CPU no-clone smoke transport')
    previous_observer,previous_factory=local_single_async.SingleDecodeObserver,local_single_cpu_actor.make_cpu_actor
    class BoundNoClone(CpuPacketNoCloneObserver):
        def __init__(self,model,spec,modules,actor,*,target_layers,lease_path=None):
            super().__init__(model,spec,modules,actor,target_layers=target_layers,
                prediction_stream=actor._packet_stream,revision=REVISION,lease_path=lease_path,
                diagnostic_source_sha256=source_sha,audit_snapshots=True)
            self._diagnostic_authorized=False
            observers.append(self)
        def _pre(self,module,args,kwargs):
            if self.calls==0 and not self._diagnostic_authorized:
                self.authorize_readonly_diagnostic(_diagnostic_owner(self));self._diagnostic_authorized=True
            return super()._pre(module,args,kwargs)
    local_single_async.SingleDecodeObserver=(BoundNoClone if mode=='cpu_packet_no_clone' else CpuPacketCloneObserver)
    local_single_cpu_actor.make_cpu_actor=make_cpu_packet_actor
    try:
        yield
    finally:
        local_single_async.SingleDecodeObserver=previous_observer
        local_single_cpu_actor.make_cpu_actor=previous_factory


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
                 'valid_candidates','bf16_state_sha256') if old[name]!=new[name]]
        if fields:mismatches.append({'step':old['step'],'layer':old['layer'],'fields':fields})
    return mismatches


def run(job):
    if (job.get('stage')!='cpu_packet_no_clone_smoke' or job.get('gpu') is not True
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
    packet_prior=validate_packet_smoke(config)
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
    base=ROOT/'cpu_packet_no_clone_smoke';base.mkdir(parents=True,exist_ok=True)
    reports=[];outputs=[]
    for rid in TIMING_IDS[:2]:
        meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
        record,_=_load_diagnostic(items[rid],plain,PRIOR)
        per_method={}
        for method in ('cpu_packet_clone','cpu_packet_no_clone'):
            check_lease(job['lease_path']);budget(2<<20,execution=execution)
            token=hashlib.sha256(json.dumps([rid,method],separators=(',',':')).encode()).hexdigest()[:24]
            folder=base/'trials'/token;identity=hashlib.sha256((job['identity']+':'+token).encode()).hexdigest()
            done=_receipt(folder/'complete.json',identity)
            if done is None:
                observers=[]
                with packet_transport(method,source_sha=config['sources']['moe_am/five_core_live.py'],observers=observers):
                    trial,events,clock,captured,maintenance=_trial(model,tokenizer,spec,modules,history,record,
                        prompts[rid]['prompt'],meta,method='cpu_async',maximum=9,lease=job['lease_path'],
                        round_index=0,prediction_stream=stream,diagnostic=True)
                if method=='cpu_packet_no_clone':
                    if len(observers)!=1:raise RuntimeError('Expected one audited no-clone observer')
                    observer=observers[0];audit=observer.verify_snapshots_after_drain()
                    if audit.get('passed') is not True or audit.get('snapshots')!=8*(26+26+25):
                        raise RuntimeError('No-clone CPU source snapshot changed before D2H drain')
                    audit['source_receipt']=observer.source_receipt
                    trial['no_clone_snapshot_audit']=audit
                    observer.audit_pairs.clear();observer.actor=None;observer.prediction_stream=None
                    observers.clear()
                elif observers:raise RuntimeError('Clone trial unexpectedly used no-clone observer')
                if trial['real_decode_forwards']!=8 or trial['token_ids_equal'] is not True:
                    raise ValueError('Real decode or generated token coverage differs')
                quality=compare_recorded_predictions(rid,events,8);enforce_predictions(quality)
                if (len(events)!=8*len(LAYERS) or any(e.get('native_gpu_trigger_to_gate_entry_ms') is None
                        or e.get('native_gpu_gate_interval_ms') is None for e in events)):
                    raise ValueError('All per-layer trigger and target gate markers are required')
                predictions=normalize_captured(captured)
                if len(predictions)!=8*len(LAYERS):raise ValueError('Captured events are incomplete')
                trial['reference_quality']=quality;trial['transport']=method
                trial['note']='Diagnostic real forward; do not interpret as production timing.'
                folder.mkdir(parents=True,exist_ok=True)
                atomic_json(folder/'request.json',trial);atomic_json(folder/'clock.json',clock)
                atomic_json(folder/'predictions.json',predictions)
                _csv(folder/'events.csv',events);_csv(folder/'maintenance.csv',maintenance)
                done=_commit(folder,identity,{'request_id':rid,'method':method},
                             ['request.json','clock.json','predictions.json','events.csv','maintenance.csv'])
            per_method[method]=read_json(folder/'predictions.json')
            reports.append(read_json(folder/'request.json'))
            outputs += [folder/'complete.json']+[folder/name for name in done['outputs']]
            stream.require_idle();gc.collect()
        differences=compare_captured(per_method['cpu_packet_clone'],per_method['cpu_packet_no_clone'])
        if differences:raise RuntimeError('CPU packet differs from original: '+json.dumps(differences[:8]))
    result={'passed':True,'trials':len(reports),'requests':2,'decode_steps_per_request':8,
        'compared_events':2*8*len(LAYERS),'candidate_state_top6_mismatches':0,
        'all_native_branch_gate_and_token_checks_passed':True,'all_actors_drained':True,
        'identical_trigger_and_gate_entry_exit_markers':True,
        'transport_note':'Per-branch ready dependencies consolidated into E0 packet readiness; per-layer timing markers retained.',
        'prestage_smoke':prior,'packet_smoke':packet_prior,'precision':precision,'precision_settings':settings,
        'no_clone_snapshot_audits':[r['no_clone_snapshot_audit'] for r in reports if r['transport']=='cpu_packet_no_clone'],
        'requests_detail':reports,
        'note':'Diagnostic only; times are not performance results.'}
    if len(reports)!=4:raise RuntimeError('Expected two methods for each of two requests')
    if (len(result['no_clone_snapshot_audits'])!=2 or
            any(not a.get('passed') or a.get('snapshots')!=616 for a in result['no_clone_snapshot_audits'])):
        raise RuntimeError('Two post-drain 616-snapshot no-clone audits are mandatory')
    path=base/'summary.json';atomic_json(path,result);outputs.append(path)
    return _stage_receipt(job,outputs,trials=4,compared_events=result['compared_events'],mismatches=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True,type=Path)
    args=parser.parse_args();job=read_json(args.job)
    try:run(job)
    except BusinessBusy:raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir'])/'cpu_packet_no_clone_smoke_error.json',{'stage':job.get('stage'),
            'identity':job.get('identity'),'error_type':type(exc).__name__,'error':str(exc),'time':now()})
        raise


if __name__=='__main__':main()
