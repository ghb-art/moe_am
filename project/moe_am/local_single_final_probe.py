"""Guarded real-trace probe for the final-reduction Triton candidate.

Reuses the existing validated GPU-trace probe in this worker process only;
the frozen earlier implementation and results are never edited. This stage is
diagnostic, not a full-model request latency benchmark.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .common import BusinessBusy, atomic_json, now, read_json


def _error_summary(samples,field):
    values=[float(x[field]['max_abs']) for x in samples if x[field].get('max_abs') is not None
            and math.isfinite(float(x[field]['max_abs']))]
    return {'measured_events':len(values),'max_abs':max(values) if values else None,
            'exact_zero':sum(x==0. for x in values),
            'greater_than_1e_7':sum(x>1e-7 for x in values),
            'greater_than_1e_5':sum(x>1e-5 for x in values),
            'greater_than_1e_3':sum(x>1e-3 for x in values)}


def probe(job):
    if job.get('stage')!='final_probe' or job.get('gpu') is not True:
        raise ValueError('Expected guarded final_probe GPU stage')
    from . import local_single_fused_adapter as adapter
    from . import local_single_fused_probe as original
    from .local_single_final_adapter import FinalHistory
    previous_history,previous_receipt=adapter.FusedHistory,original._stage_receipt

    def receipt(inner_job,outputs,**fields):
        path=Path(inner_job['output_dir'])/'fused_probe'/'fused_probe.json'
        report=read_json(path)
        report['candidate_method']='final_reduction_and_bf16_gather'
        report['numeric_error_summary']={
            'projection_fp32_error':_error_summary(report['samples'],'projection_fp32_error'),
            'normalized_key_error':_error_summary(report['samples'],'normalized_key_error')}
        atomic_json(path,report)
        fields['candidate_method']='final_reduction_and_bf16_gather'
        return previous_receipt(dict(inner_job,stage='final_probe'),outputs,**fields)

    try:
        adapter.FusedHistory=FinalHistory
        original._stage_receipt=receipt
        return original.probe(dict(job,stage='fused_probe'))
    finally:
        adapter.FusedHistory,original._stage_receipt=previous_history,previous_receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',type=Path,required=True)
    args=parser.parse_args();job=read_json(args.job)
    try:
        result=probe(job)
        print(json.dumps({'stage':'final_probe','passed':result['passed']},ensure_ascii=False),flush=True)
    except BusinessBusy:
        raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir'])/'final_probe_error.json',{
            'stage':job.get('stage'),'identity':job.get('identity'),'error_type':type(exc).__name__,
            'error':str(exc),'time':now()})
        raise


if __name__=='__main__':main()
