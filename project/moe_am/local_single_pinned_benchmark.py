"""Guarded benchmark of smoke-validated bounded pinned CPU ID delivery.

Only the pinned audited DeepSeek V2 Lite eager forward is supported. Diagnostic
smoke uses post-drain snapshot clones; formal trials categorically disable that
mode. No model routing, cache, or produced token is changed by predictions.
"""
from __future__ import annotations

import argparse
import gc
import functools
import threading
import json
from pathlib import Path
import weakref

from .common import BusinessBusy,atomic_json,check_lease,now,read_json,sha_file
from .local_single_no_clone import REVISION
from .local_single_packet import prepare_packet
from .local_single_pinned_delivery import PinnedPacketObserver,PinnedPacketActor,PinnedIdDelivery
from .history_live_queue import QueueOverflow
from .local_single_no_clone_smoke import _diagnostic_owner

ROOT=Path('/opt/moe/data/results/local_single_pinned_benchmark_v1')
PINNED_SMOKE=Path('/opt/moe/data/results/local_single_pinned_smoke_v1')
PACKET=Path('/opt/moe/data/results/local_single_packet_v1')
NOCLONE=Path('/opt/moe/data/results/local_single_no_clone_smoke_v2')
INCREMENTAL=Path('/opt/moe/data/results/local_single_incremental_probe_v1')
STAGES={'pinned_benchmark':'async_benchmark'}
EXTRA=frozenset(('moe_am/local_single_no_clone.py','moe_am/local_single_no_clone_v2.py',
    'moe_am/local_single_pinned_smoke.py','moe_am/local_single_pinned_delivery.py',
    'tests/test_local_single_pinned_delivery.py','tests/test_local_single_pinned_smoke.py',
    'moe_am/local_single_pinned_benchmark.py','tests/test_local_single_pinned_benchmark.py',
    'moe_am/local_single_packet_smoke.py','moe_am/local_single_packet.py','tests/test_local_single_packet.py'))
NOCLONE_SOURCES=('moe_am/local_single_no_clone.py','moe_am/local_single_no_clone_v2.py')
INCREMENTAL_SOURCES=('moe_am/local_single_incremental.py','moe_am/local_single_final_adapter.py',
    'moe_am/local_single_final_kernel.py','moe_am/local_single_fused.py','moe_am/local_single_device.py')


def _verified_prior(root,receipt_name,summary_name,config):
    receipt_path=root/'receipts'/receipt_name
    summary_path=root/summary_name
    inputs=config.get('inputs',{})
    for path in (receipt_path,summary_path,root/'run_config.json'):
        if path.is_symlink() or not path.is_file() or inputs.get(str(path))!=sha_file(path):
            raise ValueError('Prior evidence must be immutable and SHA-bound: '+str(path))
    receipt=read_json(receipt_path)
    if receipt.get('passed') is not True or receipt.get('outputs',{}).get(summary_name)!=sha_file(summary_path):
        raise ValueError('Prior receipt does not bind its passing summary')
    return receipt,read_json(summary_path),read_json(root/'run_config.json')


def _verify_pinned_smoke(config):
    receipt,summary,prior=_verified_prior(PINNED_SMOKE,'pinned_smoke.json',
                                           'async_smoke/summary.json',config)
    path=PINNED_SMOKE/'pinned_candidate/smoke_audit.json'
    if (path.is_symlink() or not path.is_file() or config.get('inputs',{}).get(str(path))!=sha_file(path)
            or receipt.get('outputs',{}).get('pinned_candidate/smoke_audit.json')!=sha_file(path)):
        raise ValueError('Pinned smoke audit is not bound by config and receipt')
    audit=read_json(path);pool=audit.get('actual_pinned_pool_overflow_probe') or {}
    if (receipt.get('trials')!=6 or receipt.get('exact_reference_equivalence') is not True
            or summary.get('trial_count')!=6 or summary.get('prediction_reference_events')!=400
            or summary.get('prediction_mismatches')!=0 or summary.get('method')!='incremental_final_async'
            or summary.get('backend_requested')!='triton' or summary.get('silent_backend_fallback_allowed') is not False
            or audit.get('passed') is not True or audit.get('snapshot_audit_requests')!=2
            or audit.get('snapshot_mismatches')!=0 or audit.get('prediction_mismatches')!=0
            or pool.get('passed') is not True or pool.get('overflow_rejected') is not True):
        raise ValueError('Complete pinned real-model smoke and overflow evidence is required')
    for name,digest in prior.get('sources',{}).items():
        if config.get('sources',{}).get(name)!=digest:
            raise ValueError('Benchmark source differs from pinned smoke: '+name)
    return receipt


def _prepare_bound_smoke_summary():
    source=PINNED_SMOKE/'async_smoke/summary.json';destination=ROOT/'async_smoke/summary.json'
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        if destination.is_symlink() or sha_file(destination)!=sha_file(source):
            raise ValueError('Existing pinned smoke summary differs')
    else:
        temporary=destination.with_name('.summary.json.partial')
        if temporary.is_symlink():raise ValueError('Unsafe pinned smoke summary temporary')
        temporary.write_bytes(source.read_bytes());temporary.replace(destination)


def _validate(job,base):
    if (job.get('stage') not in STAGES or job.get('gpu') is not True
            or not job.get('lease_path')
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve() or ROOT.is_symlink()):
        raise ValueError('Expected a guarded combined no-clone stage in its dedicated directory')
    config=read_json(job['run_config_path']);sources=config.get('sources',{})
    required=set(EXTRA)|set(base.REQUIRED_SOURCES)
    if (config.get('identity')!=job.get('identity') or not required.issubset(sources)
            or Path(config['config']['output_dir']).resolve()!=ROOT.resolve()):
        raise ValueError('Combined worker source identity is incomplete')
    from .local_single_pipeline import verify,budget
    check_lease(job['lease_path']);verify(config,ROOT);budget(1<<20)
    nr,ns,ncfg=_verified_prior(NOCLONE,'noclone_smoke.json','noclone_smoke/snapshot_audit.json',config)
    ir,isum,icfg=_verified_prior(INCREMENTAL,'incremental_probe.json','incremental_probe/summary.json',config)
    if (nr.get('exact_reference_equivalence') is not True or nr.get('snapshot_mismatches')!=0
            or ns.get('passed') is not True or ns.get('requests')!=2
            or any(not x.get('passed') or x.get('snapshots')!=616 for x in ns.get('snapshot_audits',[]))
            or len(ns.get('snapshot_audits',[]))!=2):
        raise ValueError('No-clone native immutability smoke evidence is incomplete')
    if (ir.get('backend')!='final' or ir.get('prediction_mismatch_events')!=0
            or ir.get('staged_row_mismatches')!=0 or isum.get('passed') is not True
            or isum.get('events')!=75):
        raise ValueError('Incremental final-commit equivalence evidence is incomplete')
    for name,prior in [(x,ncfg) for x in NOCLONE_SOURCES]+[(x,icfg) for x in INCREMENTAL_SOURCES]:
        if sources.get(name)!=prior.get('sources',{}).get(name):
            raise ValueError('Combined source differs from validated prior: '+name)
    packet_receipt,packet_audit,packet_config=_verified_prior(
        PACKET,'packet_smoke.json','packet_candidate/smoke_audit.json',config)
    if (packet_receipt.get('exact_reference_equivalence') is not True
            or packet_audit.get('passed') is not True or packet_audit.get('snapshot_audit_requests')!=2
            or packet_audit.get('snapshot_mismatches')!=0 or packet_audit.get('prediction_mismatches')!=0):
        raise ValueError('Passing packet native smoke is required')
    for name in ('moe_am/local_single_packet.py','moe_am/local_single_packet_smoke.py'):
        if sources.get(name)!=packet_config.get('sources',{}).get(name):
            raise ValueError('Pinned smoke differs from validated packet source: '+name)
    _verify_pinned_smoke(config)
    return sources['moe_am/five_core_live.py']


def make_reference_audit(request,callback,step,layer,value):
    """Build a post-delivery comparison without moving CPU-ready earlier."""
    def audit(ids):
        import torch
        torch.cuda.set_device(request.bank.index.device)
        area,index,reason,count=(int(x.item()) for x in
            (value['area'],value['index'],value['reason'],value['match'].valid_candidates))
        reasons={0:None,1:'zero_query',2:'nonfinite_query',3:'no_history',
                 4:'no_valid_candidate',5:'nonfinite_composed_state'}
        if reason not in reasons:raise ValueError('Unknown routed fallback reason')
        candidate=None
        if area==0:
            rid,u=request.bank.index.coordinates[index]
            candidate={'request_id':rid,'decode_step':u}
        elif area==1:
            candidate={'request_id':request.inner.request_id,'decode_step':index}
        elif area!=-1:
            raise ValueError('Unknown candidate area')
        callback(step,layer,'first',{'ids':ids,'candidate':candidate,
            'fallback_reason':reasons[reason],'raw_candidates':value['raw_candidates'],
            'valid_candidates':count,'state':value['state']})
        return {'candidate':candidate,'fallback_reason':reasons[reason]}
    return audit


def pool_overflow_probe(torch):
    """Prove actual pinned pool exhaustion fails without discarding first ID."""
    stream=torch.cuda.current_stream();release=threading.Event();waiting=threading.Event()
    class HeldEvent:
        def __init__(self):self.event=torch.cuda.Event(enable_timing=False)
        def record(self,where):self.event.record(where)
        def synchronize(self):
            self.event.synchronize();waiting.set()
            if not release.wait(10):raise RuntimeError('Pool probe release timed out')
    pool=PinnedIdDelivery(stream,capacity=1,event_factory=HeldEvent)
    try:
        ids=torch.arange(6,device=stream.device,dtype=torch.int64)
        pool.submit(ids,{'test':'first'})
        if not waiting.wait(10):raise RuntimeError('Pinned pool probe consumer did not begin')
        overflow=False
        try:pool.submit(ids,{'test':'must_not_submit'})
        except QueueOverflow:overflow=True
        if not overflow:raise RuntimeError('Full pinned pool silently accepted work')
    finally:
        release.set()
        rows,stats=pool.finish()
    if len(rows)!=1 or rows[0]['ids']!=list(range(6)) or stats['submitted']!=1 or stats['completed']!=1:
        raise RuntimeError('Pinned pool overflow dropped or changed prior work')
    return {'passed':True,'overflow_rejected':True,'delivered':len(rows),
            'stats':stats,'note':'diagnostic host gate; not a timing result'}


def _prediction_trial_reports(outputs):
    """Read receipt-bound trials, including previous attempts after resume."""
    rows=[]
    for path in outputs:
        path=Path(path)
        if path.name!='request.json' or 'trials' not in path.parts:continue
        data=read_json(path)
        if data.get('method')=='incremental_final_async':rows.append(data)
    return rows


def run(job):
    from . import local_single_async as async_module
    from . import local_single_incremental_async as base
    from .local_single_pipeline import check_worker_receipt
    diagnostic_sha=_validate(job,base)
    smoke=False
    _prepare_bound_smoke_summary()
    observed=[];snapshot_reports=[];observer_modes=[]
    old_observer,old_actor,old_trial,old_receipt,old_check,old_checked,old_audit,old_compare=(async_module.SingleDecodeObserver,
        async_module.make_cuda_actor,base._trial,base._stage_receipt,base.check_worker_receipt,
        base.CheckedFusedRequest,base.AuditPredictor,base.compare_recorded_predictions)

    def compare(*args,**kwargs):
        quality=old_compare(*args,**kwargs)
        if quality.get('mismatch_events_including_first')!=0:
            raise ValueError('Pinned prediction Top6 differs from frozen reference')
        return quality

    class DeviceChecked(old_checked):
        def first_device(self,layer,z):
            import time
            before=base.cache_inventory(self.cache) if self.audit_events is not None else None
            started=time.perf_counter_ns()
            value=self.inner.first_device(layer,z)
            if value['projection'].backend!='triton' or value['match'].backend!='triton':
                raise RuntimeError('Explicit Triton fused path did not execute')
            if self.audit_events is not None:
                after=base.cache_inventory(self.cache)
                self.audit_events.append({'decode_step':self.inner.step,'target_layer':layer,
                    'cpu_submit_wall_ms_including_audit_and_possible_jit':(time.perf_counter_ns()-started)/1e6,
                    'cache_before':before,'cache_after':after,
                    'note':'GPU submission only, not CPU ID ready or isolated compiler time'})
            return value

    class AuditDeviceProxy(old_audit):
        def first_device(self,layer,z):
            return self.predictor.first_device(layer,z)
        def make_delivery_audit(self,step,layer,value):
            return make_reference_audit(self.predictor.inner,self.callback,step,layer,value)

    class BoundObserver(PinnedPacketObserver):
        def __init__(self,model,spec,modules,actor,*,target_layers,lease_path=None):
            super().__init__(model,spec,modules,actor,target_layers=target_layers,
                prediction_stream=actor._packet_stream,revision=REVISION,lease_path=lease_path,
                diagnostic_source_sha256=diagnostic_sha,audit_snapshots=smoke)
            self._diagnostic_authorized=False
            # Smoke needs the reference until post-drain comparison. Formal
            # timing keeps only a weak reference and creates NO snapshot clone.
            observed.append(self if smoke else weakref.ref(self))
            observer_modes.append({'audit_snapshots':self.audit_snapshots,'no_clone_main_path':True,'packet_messages_per_token':27})

        def _pre(self,module,args,kwargs):
            if smoke and self.calls==0 and not self._diagnostic_authorized:
                self.authorize_readonly_diagnostic(_diagnostic_owner(self))
                self._diagnostic_authorized=True
            return super()._pre(module,args,kwargs)

    def actor_factory(predictor,stream,**kwargs):
        from .local_single_incremental import IncrementalFinalRequest
        if (not isinstance(predictor,DeviceChecked)
                or not isinstance(predictor.inner,IncrementalFinalRequest)):
            raise ValueError('Pinned smoke requires its audited incremental-final predictor')
        delivery=PinnedIdDelivery(stream,capacity=64)
        try:
            actor=PinnedPacketActor(predictor,delivery=delivery,
                prepare=functools.partial(prepare_packet,stream),**kwargs)
        except BaseException:
            delivery.finish();raise
        actor._packet_stream=stream
        return actor

    def trial(*args,**kwargs):
        begin=len(observed);summary,events,clock=old_trial(*args,**kwargs)
        method=kwargs.get('method');new=observed[begin:]
        if method=='incremental_final_async':
            if len(new)!=1:raise RuntimeError('Expected one no-clone observer per prediction request')
            if smoke:
                observer=new[0];report=observer.verify_snapshots_after_drain()
                expected=summary['real_decode_forwards']*(26+26+25)
                if (not report['passed'] or report['snapshots']!=expected
                        or summary.get('token_ids_equal') is not True
                        or (summary.get('diagnostic_event_counts') or {}).get('mismatches')!=0
                        or not (summary.get('incremental_private_staging_and_publish') or {}).get('passed')):
                    raise RuntimeError('Combined native/immutability/staging smoke failed')
                delivery=(summary.get('queue') or {}).get('pinned_delivery') or {}
                predictions=summary['real_decode_forwards']*25
                if (delivery.get('submitted')!=predictions or delivery.get('completed')!=predictions
                        or delivery.get('capacity')!=64 or delivery.get('pinned_storage_bytes')!=64*6*8):
                    raise RuntimeError('Pinned ID pool did not deliver and drain every event')
                report.update({'request_id':summary['request_id'],'source_receipt':observer.source_receipt})
                snapshot_reports.append(report);summary['noclone_snapshot_audit']=report
                # Actual actor/streams are already drained by old_trial. Drop
                # diagnostic ownership before no-index Pure checks its memory.
                observer.audit_pairs.clear();observer.actor=None;observer.prediction_stream=None
                del observed[begin:]
            else:
                ref=new[0]
                if ref() is not None:
                    gc.collect()
                    if ref() is not None:
                        raise RuntimeError('Formal no-clone observer outlived drained trial')
                if observer_modes[-1]['audit_snapshots'] is not False:
                    raise RuntimeError('Diagnostic snapshots are forbidden in formal timing')
                delivery=(summary.get('queue') or {}).get('pinned_delivery') or {}
                predictions=summary['real_decode_forwards']*25
                if (delivery.get('submitted')!=predictions or delivery.get('completed')!=predictions
                        or delivery.get('capacity')!=64 or delivery.get('pinned_storage_bytes')!=64*6*8):
                    raise RuntimeError('Pinned ID pool did not fully drain')
            summary.update({'observer':'pinned_v1','private_incremental_stage':True,
                'prediction_kernel':'final_triton','diagnostic_snapshot_clones':bool(smoke),
                'model_scope':'fixed audited DeepSeek V2 Lite eager implementation'})
        elif new:raise RuntimeError('A Pure control unexpectedly created a no-clone observer')
        return summary,events,clock

    def receipt(inner_job,outputs,**fields):
        prediction_rows=_prediction_trial_reports(outputs)
        if smoke:
            audits=[x.get('noclone_snapshot_audit') for x in prediction_rows]
            if (len(prediction_rows)!=2 or len(audits)!=2
                    or any(not isinstance(x,dict) or not x.get('passed') or x.get('snapshots')!=616 for x in audits)
                    or any(x.get('observer')!='pinned_v1' or x.get('diagnostic_snapshot_clones') is not True
                           for x in prediction_rows)
                    or fields.get('trials')!=6
                    or fields.get('prediction_mismatches')!=0 or fields.get('exact_reference_equivalence') is not True):
                raise RuntimeError('Combined smoke lacks exact native/reference and snapshot checks')
            import torch
            pool=pool_overflow_probe(torch)
            metadata={'passed':True,'snapshot_audit_requests':2,'snapshot_mismatches':0,
                'prediction_mismatches':0,'snapshot_audits':audits,
                'actual_pinned_pool_overflow_probe':pool,
                'timing_warning':'smoke includes snapshots, post-delivery comparison and synchronization'}
            name='smoke_audit.json'
        else:
            if (any(x['audit_snapshots'] for x in observer_modes) or len(prediction_rows)!=15
                    or any(x.get('observer')!='pinned_v1' or x.get('diagnostic_snapshot_clones') is not False
                           or (x.get('reference_quality') or {}).get('mismatch_events_including_first')!=0
                           or (x.get('queue') or {}).get('pinned_delivery',{}).get('completed')!=x['real_decode_forwards']*25
                           for x in prediction_rows)):
                raise RuntimeError('Formal timing included a diagnostic snapshot observer')
            metadata={'passed':True,'formal_audit_snapshots':False,'formal_clone_snapshots':False,
                'verified_prediction_trials':len(prediction_rows),
                'observer_constructions_this_attempt':len(observer_modes),
                'native_generation_and_prediction_drain':'included in each request endpoint'}
            name='benchmark_audit.json'
        metadata.update({'method':'pinned_incremental_final_async','prediction_stream':'one reusable bounded actor stream',
            'model_scope':'pinned DeepSeek V2 Lite eager source; other implementations unsupported','completed_at':now()})
        path=Path(inner_job['output_dir'])/'pinned_candidate'/name
        path.parent.mkdir(parents=True,exist_ok=True);atomic_json(path,metadata)
        fields.update({'observer':'pinned_v1','method':'pinned_incremental_final_async',
                       'formal_snapshot_clones':False if not smoke else None})
        return old_receipt(dict(inner_job,stage=job['stage']),list(outputs)+[path,ROOT/'async_smoke/summary.json'],**fields)

    def check(root,stage,identity):
        if stage=='async_smoke':return PINNED_SMOKE/'receipts/pinned_smoke.json'
        return check_worker_receipt(root,stage,identity)

    try:
        async_module.SingleDecodeObserver=BoundObserver;async_module.make_cuda_actor=actor_factory
        base._trial=trial;base._stage_receipt=receipt;base.check_worker_receipt=check
        base.CheckedFusedRequest=DeviceChecked;base.AuditPredictor=AuditDeviceProxy
        base.compare_recorded_predictions=compare
        return base.run(dict(job,stage=STAGES[job['stage']]))
    finally:
        async_module.SingleDecodeObserver,async_module.make_cuda_actor=old_observer,old_actor
        base._trial,base._stage_receipt,base.check_worker_receipt=old_trial,old_receipt,old_check
        base.CheckedFusedRequest,base.AuditPredictor=old_checked,old_audit
        base.compare_recorded_predictions=old_compare


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',type=Path,required=True)
    args=parser.parse_args();job=read_json(args.job)
    try:
        result=run(job)
        print(json.dumps({'stage':job['stage'],'passed':result['passed']},ensure_ascii=False),flush=True)
    except BusinessBusy:raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir'])/'pinned_candidate_error.json',{
            'stage':job.get('stage'),'identity':job.get('identity'),
            'error_type':type(exc).__name__,'error':str(exc),'time':now()})
        raise


if __name__=='__main__':main()
