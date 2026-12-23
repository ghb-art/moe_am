"""Guarded native-forward smoke for the pinned no-clone V2 observer.

Runs the previously validated async smoke machinery in a separate process and
result directory. Diagnostic snapshots intentionally use clones and explicit
post-drain synchronization; this stage is not a performance measurement.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import BusinessBusy, atomic_json, now, read_json
from .local_single_no_clone import REVISION,make_no_clone_actor
from .local_single_no_clone_v2 import NoCloneObserverV2

ROOT=Path('/opt/moe/data/results/local_single_no_clone_smoke_v1')
REQUIRED=frozenset(('moe_am/local_single_no_clone.py','moe_am/local_single_no_clone_v2.py',
    'moe_am/local_single_no_clone_smoke.py','tests/test_local_single_no_clone.py',
    'tests/test_local_single_no_clone_v2.py','tests/test_local_single_no_clone_smoke.py'))


def _diagnostic_owner(observer):
    """Find the one real native smoke observer installed after ours."""
    owners=[]
    for fn in getattr(observer.model,'_forward_pre_hooks',{}).values():
        candidate=getattr(fn,'__self__',None)
        if (candidate is not None and type(candidate).__module__=='moe_am.five_core_live'
                and type(candidate).__name__=='SerialMethodObserver' and candidate.model is observer.model
                and candidate.predictor is None and candidate.method=='pure'):
            owners.append(candidate)
    if len(owners)!=1:
        raise RuntimeError('Expected exactly one explicitly reviewed native diagnostic observer')
    return owners[0]


def _source_identity(job,base):
    if (job.get('stage')!='noclone_smoke' or job.get('gpu') is not True
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve() or ROOT.is_symlink()):
        raise ValueError('Expected a guarded no-clone smoke in its dedicated directory')
    config=read_json(job['run_config_path']);sources=config.get('sources',{})
    required=set(REQUIRED)|set(base.REQUIRED_SOURCES)
    if config.get('identity')!=job.get('identity') or not required.issubset(sources):
        raise ValueError('No-clone smoke requires all immutable observer/actor/model sources')
    return sources['moe_am/five_core_live.py']


def run(job):
    from . import local_single_async as async_module
    from . import local_single_fused_async as base
    expected_diagnostic_sha=_source_identity(job,base)
    registry=[];snapshot_reports=[]
    old_observer,old_actor,old_trial,old_receipt=(async_module.SingleDecodeObserver,
        async_module.make_cuda_actor,base._trial,base._stage_receipt)

    class BoundNoCloneObserver(NoCloneObserverV2):
        def __init__(self,model,spec,modules,actor,*,target_layers,lease_path=None):
            super().__init__(model,spec,modules,actor,target_layers=target_layers,
                prediction_stream=actor._noclone_stream,revision=REVISION,lease_path=lease_path,
                diagnostic_source_sha256=expected_diagnostic_sha,audit_snapshots=True)
            self._diagnostic_authorized=False
            registry.append(self)

        def _pre(self,module,args,kwargs):
            if self.calls==0 and not self._diagnostic_authorized:
                self.authorize_readonly_diagnostic(_diagnostic_owner(self))
                self._diagnostic_authorized=True
            return super()._pre(module,args,kwargs)

    def actor_factory(predictor,stream,**kwargs):
        return make_no_clone_actor(predictor,stream,**kwargs)

    def trial(*args,**kwargs):
        count=len(registry)
        summary,events,clock=old_trial(*args,**kwargs)
        method=kwargs.get('method')
        new=registry[count:]
        if method=='fused_async':
            if len(new)!=1 or kwargs.get('diagnostic') is not True:
                raise RuntimeError('No-clone trial must have one diagnostic observer')
            observer=new[0]
            report=observer.verify_snapshots_after_drain()
            expected=summary['real_decode_forwards']*(26+26+25)
            if (not report['passed'] or report['snapshots']!=expected
                    or summary.get('token_ids_equal') is not True
                    or (summary.get('diagnostic_event_counts') or {}).get('mismatches') != 0):
                raise RuntimeError('No-clone native/reference/immutability smoke failed')
            report.update({'request_id':summary['request_id'],'source_receipt':observer.source_receipt,
                           'consumer_stream_is_recorded':True,'no_clone_main_path':True})
            snapshot_reports.append(report)
            summary['noclone_v2_snapshot_audit']=report
        elif new:
            raise RuntimeError('A pure control unexpectedly installed a no-clone observer')
        return summary,events,clock

    def receipt(inner_job,outputs,**fields):
        if (len(snapshot_reports)!=2 or fields.get('trials')!=6
                or fields.get('prediction_mismatches')!=0
                or fields.get('exact_reference_equivalence') is not True):
            raise RuntimeError('No-clone smoke lacks two exact native/immutability trials')
        report={'passed':True,'method':'noclone_fused_async_v2','requests':len(snapshot_reports),
            'snapshot_audits':snapshot_reports,'native_branches_router_token_checks':'passed by native diagnostic',
            'cpu_prediction_id_reference_mismatches':0,
            'timing_warning':'all snapshot clones and post-drain sync are diagnostic; latency not measured',
            'model_scope':'pinned reviewed DeepSeek eager decoder only','completed_at':now()}
        path=Path(inner_job['output_dir'])/'noclone_smoke'/'snapshot_audit.json'
        path.parent.mkdir(parents=True,exist_ok=True);atomic_json(path,report)
        fields.update({'method':'noclone_fused_async_v2','snapshot_audit_requests':len(snapshot_reports),
                       'snapshot_mismatches':0})
        return old_receipt(dict(inner_job,stage='noclone_smoke'),list(outputs)+[path],**fields)

    try:
        async_module.SingleDecodeObserver=BoundNoCloneObserver
        async_module.make_cuda_actor=actor_factory
        base._trial=trial;base._stage_receipt=receipt
        return base.run(dict(job,stage='async_smoke'))
    finally:
        async_module.SingleDecodeObserver,async_module.make_cuda_actor=old_observer,old_actor
        base._trial,base._stage_receipt=old_trial,old_receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',type=Path,required=True)
    args=parser.parse_args();job=read_json(args.job)
    try:
        result=run(job)
        print(json.dumps({'stage':'noclone_smoke','passed':result['passed']},ensure_ascii=False),flush=True)
    except BusinessBusy:raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir'])/'noclone_smoke_error.json',{
            'stage':job.get('stage'),'identity':job.get('identity'),
            'error_type':type(exc).__name__,'error':str(exc),'time':now()})
        raise


if __name__=='__main__':main()
