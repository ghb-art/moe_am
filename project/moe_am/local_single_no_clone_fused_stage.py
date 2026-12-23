"""Independent guarded no-clone + fused private-stage + final async worker.

Earlier unfused staging remains an untouched control. This variant requires a
separate passing fused-stage trace probe, its own real native smoke and frozen
source identity before any formal benchmark. No GPU work is started on import.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import BusinessBusy,atomic_json,now,read_json,sha_file
from . import local_single_no_clone_combined as combined
from .local_single_fused_stage import FusedStageHistory
from .local_single_final_adapter import FinalHistory

ROOT=Path('/opt/moe/data/results/local_single_no_clone_fused_stage_v1')
PRIOR=Path('/opt/moe/data/results/local_single_fused_stage_probe_v1')
STAGES={'fused_stage_noclone_smoke':'noclone_combo_smoke',
        'fused_stage_noclone_benchmark':'noclone_combo_benchmark'}
EXTRA=frozenset(('moe_am/local_single_no_clone_fused_stage.py',
    'tests/test_local_single_no_clone_fused_stage.py','moe_am/local_single_fused_stage.py',
    'moe_am/local_single_fused_stage_probe.py','tests/test_local_single_fused_stage.py'))


def _validate_stage(job):
    if (job.get('stage') not in STAGES or job.get('gpu') is not True
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve() or ROOT.is_symlink()):
        raise ValueError('Expected guarded fused-stage no-clone work in dedicated directory')
    config=read_json(job['run_config_path']);sources=config.get('sources',{})
    if config.get('identity')!=job.get('identity') or not EXTRA.issubset(sources):
        raise ValueError('Fused-stage source identity is incomplete')
    receipt,summary,previous=combined._verified_prior(PRIOR,'fused_stage_probe.json',
                                                      'fused_stage_probe/summary.json',config)
    if (receipt.get('passed') is not True or receipt.get('backend')!='final'
            or receipt.get('events')!=75 or receipt.get('prediction_mismatch_events')!=0
            or receipt.get('staged_row_mismatches')!=0 or summary.get('passed') is not True):
        raise ValueError('Fused-stage real-trajectory equivalence has not passed')
    name='moe_am/local_single_fused_stage.py'
    if sources.get(name)!=previous.get('sources',{}).get(name):
        raise ValueError('Fused-stage implementation differs from validated prior')
    return config


def run(job):
    from . import local_single_incremental_async as base
    from . import local_single_pipeline as pipeline
    _validate_stage(job)
    previous_root,previous_extra=combined.ROOT,combined.EXTRA
    previous_history,previous_trial,previous_receipt=base.IncrementalFinalHistory,base._trial,base._stage_receipt
    previous_check=pipeline.check_worker_receipt
    external_stage=job['stage']

    class FusedStageFinalHistory(previous_history):
        def __init__(self,records,gate,**kwargs):
            self.final_history=FinalHistory(records,gate,**kwargs)
            self.incremental_history=FusedStageHistory(self.final_history)
        def memory_manifest(self):
            result=super().memory_manifest()
            result['staging_backend']='triton_fused_stage'
            return result

    def trial(*args,**kwargs):
        summary,events,clock=previous_trial(*args,**kwargs)
        summary['staging_backend']=('triton_fused_stage' if kwargs.get('method')=='incremental_final_async'
                                    else 'none')
        summary['experiment_variant']='noclone_fused_stage_final_async'
        return summary,events,clock

    def receipt(inner_job,outputs,**fields):
        root=Path(inner_job['output_dir'])
        # These are not per-request receipt-bound files; annotate before the
        # stage receipt hashes them. Request files were tagged at creation.
        for path in map(Path,outputs):
            if path.name=='summary.json' and path.parent.name in ('async_smoke','async_benchmark'):
                data=read_json(path);data['staging_backend']='triton_fused_stage'
                data['observer']='noclone_v2';data['experiment_variant']='noclone_fused_stage_final_async'
                atomic_json(path,data)
            if path.name in ('smoke_audit.json','benchmark_audit.json') and path.parent.name=='noclone_combined':
                data=read_json(path);data['staging_backend']='triton_fused_stage'
                data['method']='noclone_fused_stage_final_async';atomic_json(path,data)
        fields.update({'staging_backend':'triton_fused_stage','observer':'noclone_v2',
                       'method':'noclone_fused_stage_final_async'})
        return previous_receipt(dict(inner_job,stage=external_stage),outputs,**fields)

    def check(root,stage,identity):
        return previous_check(root,'fused_stage_noclone_smoke' if stage=='noclone_combo_smoke' else stage,identity)

    try:
        combined.ROOT=ROOT;combined.EXTRA=frozenset(previous_extra)|EXTRA
        base.IncrementalFinalHistory=FusedStageFinalHistory;base._trial=trial;base._stage_receipt=receipt
        pipeline.check_worker_receipt=check
        return combined.run(dict(job,stage=STAGES[external_stage]))
    finally:
        combined.ROOT,combined.EXTRA=previous_root,previous_extra
        base.IncrementalFinalHistory,base._trial,base._stage_receipt=previous_history,previous_trial,previous_receipt
        pipeline.check_worker_receipt=previous_check


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',type=Path,required=True)
    args=parser.parse_args();job=read_json(args.job)
    try:
        result=run(job);print(json.dumps({'stage':job['stage'],'passed':result['passed']}),flush=True)
    except BusinessBusy:raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir'])/'fused_stage_noclone_error.json',{
            'stage':job.get('stage'),'identity':job.get('identity'),
            'error_type':type(exc).__name__,'error':str(exc),'time':now()})
        raise


if __name__=='__main__':main()
