"""Independent guarded full-panel worker for final-kernel local prediction.

The earlier fused experiment is read-only. Existing verified causal smoke,
accuracy and complete-request machinery is reused via process-local factories;
all new identities, artifacts and private compiler cache explicitly say final.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import json
import os
from pathlib import Path
import time

from .common import BusinessBusy, atomic_json, check_lease, now, read_json
from .local_single_pipeline import budget, check_worker_receipt
from .local_single_fused_benchmark import _cache_inventory, _SmokeHistory, _SmokeRequest

ROOT=Path('/opt/moe/data/results/local_single_final_benchmark_v1')
STAGES={'final_smoke':'smoke','final_accuracy':'accuracy','final_benchmark':'benchmark'}
REQUIRED_SOURCES=frozenset((
    'moe_am/local_single_final_benchmark.py','moe_am/local_single_final_adapter.py',
    'moe_am/local_single_final_kernel.py','moe_am/local_single_fused_benchmark.py',
    'moe_am/local_single_fused_adapter.py','moe_am/local_single_fused.py',
    'moe_am/local_single_benchmark.py','moe_am/local_single_adapter.py',
    'moe_am/local_single_device.py','moe_am/local_single_reference.py',
    'moe_am/five_core_live.py','moe_am/five_core_evaluation.py','moe_am/five_core_methods.py'))


def _validate_job(job):
    if (job.get('stage') not in STAGES or job.get('gpu') is not True
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve() or ROOT.is_symlink()):
        raise ValueError('Expected a guarded GPU stage in the dedicated final-kernel result directory')
    check_lease(job.get('lease_path'));budget(64 << 20)
    config=read_json(job['run_config_path'])
    if config.get('identity')!=job.get('identity'):raise ValueError('Pipeline identity mismatch')
    absent=sorted(REQUIRED_SOURCES-set(config.get('sources',{})))
    if absent:raise ValueError('Frozen scientific source inventory missing: '+', '.join(absent))
    if job['stage'] in ('final_accuracy','final_benchmark'):
        check_worker_receipt(ROOT,'final_smoke',job['identity'])
    if job['stage']=='final_benchmark':
        check_worker_receipt(ROOT,'final_accuracy',job['identity'])
    if importlib.util.find_spec('triton') is None:
        raise RuntimeError('Triton missing; no final-kernel benchmark or fallback was run')
    return config


def _annotate_accuracy(root):
    base=Path(root)/'accuracy'
    for marker in sorted((base/'requests').rglob('complete.json')):
        receipt=read_json(marker);summary=read_json(marker.parent/'summary.json')
        if summary.get('method') not in (None,'final') or receipt.get('method') not in (None,'final'):
            raise ValueError('Accuracy request belongs to another method')
        # Bound summaries stay immutable so interruption remains resumable.
        receipt['method']='final';receipt['backend']='triton';atomic_json(marker,receipt)
    summary_path=base/'summary.json';summary=read_json(summary_path)
    summary.update({'method':'final','backend':'triton','trigger':'E0','predictions_per_target':1})
    atomic_json(summary_path,summary)
    path=base/'accuracy_by_request_layer.csv'
    with path.open(newline='',encoding='utf-8') as stream:
        reader=csv.DictReader(stream);rows=list(reader);fields=list(reader.fieldnames or [])
    if 'method' not in fields:fields.insert(0,'method')
    for row in rows:row['method']='final'
    tmp=path.with_name('.'+path.name+'.partial')
    with tmp.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    os.replace(tmp,path)


@contextlib.contextmanager
def _bridge(core,job,cache,event_log,trial_log):
    from .local_single_final_adapter import FinalHistory, FinalRequest
    original=(core.METHODS,core._history,core.run_trial,core._stage_receipt)
    _,old_history,old_trial,old_receipt=original
    stage=job['stage'];core.METHODS=('pure','local_first','final')

    def history(records,gate,method,lease):
        if method in ('final','device'):
            value=FinalHistory(records,gate,layers=core.LAYERS,capacity=64,lease_path=lease,backend='triton')
            return _SmokeHistory(value,cache,event_log,lease) if stage=='final_smoke' else value
        return old_history(records,gate,method,lease)

    def trial(*args,**kwargs):
        predictor=args[4] if len(args)>4 else kwargs.get('predictor')
        inside=getattr(core,'RequestInsideTimer',())
        is_final=(isinstance(predictor,(FinalRequest,_SmokeRequest)) or
                  (isinstance(predictor,inside) and isinstance(predictor.history,FinalHistory)))
        if not is_final:return old_trial(*args,**kwargs)
        before=_cache_inventory(cache);start=time.perf_counter_ns()
        result=old_trial(*args,**kwargs)
        elapsed=(time.perf_counter_ns()-start)/1e6;after=_cache_inventory(cache)
        maximum=kwargs.get('maximum',65)
        trial_log.append({'method':'final','phase':'smoke' if stage=='final_smoke' else
            ('warmup' if maximum==9 else 'formal'),'maximum_new_tokens':maximum,
            'request_id':result[0]['request_id'],'round':kwargs.get('round_index'),
            'outer_wall_ms_not_main_request_timer':elapsed,'cache_before':before,'cache_after':after})
        return result

    def receipt(job_arg,outputs,**fields):
        if stage=='final_accuracy':
            _annotate_accuracy(job_arg['output_dir'])
            fields.update({'method':'final','backend':'triton','trigger':'E0'})
        metadata={'stage':stage,'method':'final','backend_requested':'triton',
            'compiler_cache_dir':str(cache),'cache_snapshot':_cache_inventory(cache,with_sha=True),
            'cache_note':'metadata/file growth is observed, not verified compiler invocation counts',
            'diagnostic_smoke_events':event_log,'final_trial_outside_timer':trial_log,
            'timing_note':'smoke timing includes auditing/JIT; formal request timer is unmodified',
            'pure_residency_note':'Pure owns no final device history; frozen CPU source records and common GateBank remain loaded',
            'completed_at':now()}
        path=Path(job_arg['output_dir'])/'stage_metadata'/(stage+'.json')
        path.parent.mkdir(parents=True,exist_ok=True)
        check_lease(job_arg['lease_path']);budget(32 << 20);atomic_json(path,metadata)
        return old_receipt(job_arg,list(outputs)+[path],**fields)

    core._history,core.run_trial,core._stage_receipt=history,trial,receipt
    try:yield
    finally:core.METHODS,core._history,core.run_trial,core._stage_receipt=original


def run(job):
    from . import local_single_benchmark as core
    _validate_job(job)
    cache=ROOT/'triton_cache'
    if cache.is_symlink():raise ValueError('Compiler cache directory cannot be a symlink')
    cache.mkdir(parents=True,exist_ok=True);os.environ['TRITON_CACHE_DIR']=str(cache)
    context=core._inputs(dict(job,stage=STAGES[job['stage']]))
    events=[];trials=[]
    with _bridge(core,job,cache,events,trials):
        return getattr(core,STAGES[job['stage']])(job,context)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',type=Path,required=True)
    args=parser.parse_args();job=read_json(args.job)
    try:
        result=run(job)
        print(json.dumps({'stage':job['stage'],'passed':result['passed']},ensure_ascii=False),flush=True)
    except BusinessBusy:
        raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir'])/'final_benchmark_error.json',{
            'stage':job.get('stage'),'identity':job.get('identity'),
            'error_type':type(exc).__name__,'error':str(exc),'time':now()})
        raise


if __name__=='__main__':main()
