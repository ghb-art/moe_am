"""Guarded serial same-worker final/incremental/fused-stage comparison.

Never substitutes its prediction for the model's native expert choices.
The independent validation stage must pass before benchmark runs.
"""
from __future__ import annotations
import argparse
import contextlib
import csv
import json
import os
from pathlib import Path
import statistics

from .common import BusinessBusy,atomic_json,check_lease,now,read_json
from .local_single_pipeline import budget,check_worker_receipt,verify
from .local_single_final_retest_v3 import gate_bank_manifest

ROOT=Path('/opt/moe/data/results/local_single_incremental_serial_v2')
VALIDATION='incremental_serial_validate'
STAGE='incremental_serial_benchmark'
METHODS=('pure','final','incremental','fused_stage')


def require_validation(job):
    check_worker_receipt(ROOT,VALIDATION,job['identity'])
    receipt=read_json(ROOT/'receipts'/f'{VALIDATION}.json')
    if (receipt.get('smoke',{}).get('native_checks_passed') is not True
            or receipt.get('smoke',{}).get('native_kv_cache_bitwise_equal') is not True):
        raise ValueError('Native real-forward smoke failed')
    for name in ('incremental','fused_stage'):
        for phase,requests,events in (('smoke',2,400),('accuracy',50,80000)):
            item=receipt.get(phase,{}).get(name,{})
            if (item.get('requests')!=requests or item.get('events')!=events
                    or item.get('mismatches')!=0):
                raise ValueError('Incomplete or nonzero-mismatch validation: '+phase+'/'+name)
    return receipt


def timing_report(paths):
    """Read fixed-capacity existing timer rows after timing, not in hot path."""
    grouped={name:[] for name in METHODS};seen=set();trials={name:set() for name in METHODS}
    for path in paths:
        with Path(path).open(newline='',encoding='utf-8') as stream:
            for row in csv.DictReader(stream):
                method=row['method']; key=(method,row['request_id'],row['round'],row['decode_step'])
                if method not in grouped or key in seen:raise ValueError('Duplicate or unknown token timing row')
                seen.add(key);trials[method].add((row['request_id'],row['round']))
                grouped[method].append(row)
    if any(len(trials[name])!=20 or not grouped[name] for name in METHODS):
        raise ValueError('Four methods require five requests times four complete trials')
    result={}
    for name,rows in grouped.items():
        def mean(field):
            values=[float(r[field]) for r in rows if r.get(field) not in ('',None)]
            return statistics.mean(values) if values else None
        result[name]={'tokens':len(rows),'trials':len(trials[name]),
            'mean_branch_reveal_cpu_wall_ms':mean('branch_reveal_ms'),
            'mean_token_finish_cpu_wall_ms':mean('commit_ms'),
            'mean_per_token_prediction_calls_cpu_ready_wall_ms':mean('predict_calls_wall_ms'),
            'mean_independent_token_wall_ms':mean('whole_token_wall_ms')}
    return {'methods':result,
        'scope':'Existing host intervals: reveal includes early staging submission; finish includes publication or original staging. GPU operations are asynchronous and may complete in later waits. Independent token wall interleaves native model work; request wall includes final GPU completion. No subinterval is a GPU execution duration or proof that cost was eliminated.'}


@contextlib.contextmanager
def bridge(core,job,gate_inventory):
    from .local_single_final_adapter import FinalHistory
    from .local_single_incremental import IncrementalHistory
    from .local_single_fused_stage import FusedStageHistory
    original=(core.METHODS,core._history,core._stage_receipt)
    _,_,receipt=original
    core.METHODS=METHODS
    def history(records,gate,method,lease):
        if method=='pure':return None
        if method not in METHODS:raise ValueError('Unexpected serial method')
        final=FinalHistory(records,gate,layers=core.LAYERS,capacity=64,lease_path=lease,backend='triton')
        return final if method=='final' else IncrementalHistory(final) if method=='incremental' else FusedStageHistory(final)
    def stage_receipt(job_arg,outputs,**fields):
        if fields.get('trials')!=80:raise ValueError('Expected 80 balanced complete-request trials')
        token_paths=[p for p in outputs if Path(p).name=='tokens.csv']
        if len(token_paths)!=80:raise ValueError('Missing token timing files')
        report=timing_report(token_paths)
        path=ROOT/'benchmark'/'staging_timing_summary.json'
        metadata=ROOT/'benchmark'/'serial_scope.json'
        check_lease(job_arg['lease_path']);budget(1<<20)
        atomic_json(path,report)
        atomic_json(metadata,{'gate_bank':gate_inventory,'methods':list(METHODS),
            'model_execution':'serial with CPU-ready predicted expert IDs; predictions do not replace native routing',
            'sampling':'five fixed requests, four rounds, cyclic four-method order; 80 request trials',
            'timing':'History is reconstructed when methods switch, with each construction outside request; one warmup per method is also outside request. Per-request predictor initialization is inside request.',
            'accuracy':'Full 80k per candidate and real 2x8 smoke are separate prerequisite evidence; formal request timings validate generated IDs, stop and event count, not per-event prediction state.',
            'gpu_memory':'Pure does not construct final history, but CPU records and independent GPU GateBank remain resident. No weak-reference storage release proof; allocated/reserved/peak include model and cached allocator state.',
            'score_workspace':'Not independently measured. Do not infer GPU peak from logical storage sizes.',
            'completed_at':now()})
        return receipt(job_arg,list(outputs)+[path,metadata],**fields)
    core._history,core._stage_receipt=history,stage_receipt
    try:yield
    finally:core.METHODS,core._history,core._stage_receipt=original


def run(job):
    if (job.get('stage')!=STAGE or job.get('gpu') is not True or not job.get('lease_path')
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve() or ROOT.is_symlink()
            or job.get('rounds')!=4):
        raise ValueError('Expected guarded four-round serial benchmark')
    config=read_json(job['run_config_path']);verify(config,ROOT)
    if config.get('identity')!=job.get('identity'):raise ValueError('Run identity differs')
    require_validation(job);check_lease(job['lease_path']);budget(64<<20)
    cache=ROOT/'triton_cache'
    if cache.is_symlink():raise ValueError('Unsafe compiler cache')
    cache.mkdir(parents=True,exist_ok=True);os.environ['TRITON_CACHE_DIR']=str(cache)
    from . import local_single_benchmark as core
    context=core._inputs(dict(job,stage='benchmark'))
    gate_inventory=gate_bank_manifest(context[1])
    with bridge(core,job,gate_inventory):return core.benchmark(job,context)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True,type=Path)
    job=read_json(parser.parse_args().job)
    try:result=run(job);print(json.dumps({'stage':job['stage'],'passed':result['passed']}),flush=True)
    except BusinessBusy:raise SystemExit(75)
    except Exception as error:
        atomic_json(ROOT/'last_benchmark_error.json',{'stage':job.get('stage'),'identity':job.get('identity'),
            'type':type(error).__name__,'message':str(error),'time':now()})
        raise


if __name__=='__main__':main()
