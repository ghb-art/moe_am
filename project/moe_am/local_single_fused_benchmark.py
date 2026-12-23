"""Guarded full-panel worker for the Triton single-local predictor.

Reuses the prior checked smoke, accuracy and serial request machinery inside a
single worker process, without editing those sources or their old outputs.
GPU execution is authorized only by local_single_pipeline and its lease.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file
from .local_single_pipeline import budget, check_worker_receipt

ROOT = Path('/opt/moe/data/results/local_single_fused_benchmark_v1')
STAGES = {'fused_smoke':'smoke','fused_accuracy':'accuracy','fused_benchmark':'benchmark'}
REQUIRED_SOURCES = frozenset((
    'moe_am/local_single_fused_benchmark.py', 'moe_am/local_single_fused_adapter.py',
    'moe_am/local_single_fused.py', 'moe_am/local_single_benchmark.py',
    'moe_am/local_single_adapter.py', 'moe_am/local_single_device.py',
    'moe_am/local_single_reference.py', 'moe_am/five_core_live.py',
    'moe_am/five_core_evaluation.py', 'moe_am/five_core_methods.py',
))


def _cache_inventory(cache, *, with_sha=False):
    """Inspect only this run's private compiler cache; never delete it."""
    cache=Path(cache); files=[]
    if cache.exists():
        for path in sorted(cache.rglob('*')):
            if path.is_symlink():
                raise ValueError('Compiler cache cannot contain symlinks')
            if path.is_file():
                row={'path':str(path.relative_to(cache)),'bytes':path.stat().st_size}
                if with_sha: row['sha256']=sha_file(path)
                files.append(row)
    return {'file_count':len(files),'bytes':sum(x['bytes'] for x in files),
            'metadata_json_files':sum(x['path'].endswith('.json') for x in files),
            **({'files':files} if with_sha else {})}


def _validate_job(job):
    if (job.get('stage') not in STAGES or job.get('gpu') is not True
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve()
            or ROOT.is_symlink()):
        raise ValueError('Expected a guarded GPU stage in the dedicated fused result directory')
    check_lease(job.get('lease_path')); budget(64 << 20)
    config=read_json(job['run_config_path'])
    if config.get('identity')!=job.get('identity'):
        raise ValueError('Pipeline identity mismatch')
    absent=sorted(REQUIRED_SOURCES-set(config.get('sources',{})))
    if absent:
        raise ValueError('Frozen scientific source inventory missing: '+', '.join(absent))
    if job.get('stage') in ('fused_accuracy','fused_benchmark'):
        check_worker_receipt(ROOT,'fused_smoke',job['identity'])
    if job.get('stage')=='fused_benchmark':
        check_worker_receipt(ROOT,'fused_accuracy',job['identity'])
    if importlib.util.find_spec('triton') is None:
        raise RuntimeError('Triton missing; no fused benchmark or fallback was run')
    return config


class _SmokeRequest:
    """Smoke-only per-event cache observer; never used in formal timing."""
    def __init__(self,inner,cache,events,request_id,lease):
        self.inner,self.cache,self.events,self.request_id,self.lease=inner,cache,events,request_id,lease

    def __getattr__(self,name):
        return getattr(self.inner,name)

    def first(self,layer,z,**kwargs):
        check_lease(self.lease)
        before=_cache_inventory(self.cache)
        start=time.perf_counter_ns()
        result=self.inner.first(layer,z,**kwargs)
        elapsed=(time.perf_counter_ns()-start)/1e6
        after=_cache_inventory(self.cache)
        if result.get('projection_backend')!='triton' or result.get('match_backend')!='triton':
            raise RuntimeError('Fused smoke silently used a different backend')
        self.events.append({'request_id':self.request_id,'decode_step':self.inner.step,'target_layer':layer,
            'cpu_ready_ms_including_smoke_audit_and_possible_jit':elapsed,
            'cache_bytes_before':before['bytes'],'cache_bytes_after':after['bytes'],
            'metadata_before':before['metadata_json_files'],'metadata_after':after['metadata_json_files'],
            'metadata_change':after['metadata_json_files']-before['metadata_json_files']})
        return result


class _SmokeHistory:
    def __init__(self,inner,cache,events,lease):
        self.inner,self.cache,self.events,self.lease=inner,cache,events,lease

    def __getattr__(self,name): return getattr(self.inner,name)

    def for_request(self,record,*,audit=False):
        return _SmokeRequest(self.inner.for_request(record,audit=audit),self.cache,
                             self.events,str(record['id']),self.lease)


def _annotate_accuracy(root):
    """Bind the explicit fused method to per-request resumable artifacts."""
    base=Path(root)/'accuracy'
    for marker in sorted((base/'requests').rglob('complete.json')):
        receipt=read_json(marker); summary_path=marker.parent/'summary.json'
        summary=read_json(summary_path)
        if summary.get('method') not in (None,'fused') or receipt.get('method') not in (None,'fused'):
            raise ValueError('Existing accuracy request belongs to another method')
        # Never rewrite a receipt-bound per-request summary: interruption
        # between a summary write and marker write would break resumption.
        receipt['method']='fused';receipt['backend']='triton'
        atomic_json(marker,receipt)
    summary_path=base/'summary.json';summary=read_json(summary_path)
    summary.update({'method':'fused','backend':'triton','trigger':'E0','predictions_per_target':1})
    atomic_json(summary_path,summary)
    path=base/'accuracy_by_request_layer.csv'
    with path.open(newline='',encoding='utf-8') as stream:
        reader=csv.DictReader(stream);rows=list(reader);fields=list(reader.fieldnames or [])
    if 'method' not in fields: fields.insert(0,'method')
    for row in rows: row['method']='fused'
    temp=path.with_name('.'+path.name+'.partial')
    with temp.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    os.replace(temp,path)


@contextlib.contextmanager
def _bridge(core, job, cache, event_log, trial_log):
    """Install process-local adapters, restoring globals even on failure."""
    from .local_single_fused_adapter import FusedHistory, FusedRequest
    old_methods,old_history,old_trial,old_receipt=core.METHODS,core._history,core.run_trial,core._stage_receipt
    stage=job['stage']
    core.METHODS=('pure','local_first','fused')

    def history(records,gate,method,lease):
        # core.accuracy asks for its prior candidate named 'device'; this is
        # explicitly bound to FusedHistory and relabelled in all receipts.
        if method in ('fused','device'):
            fused=FusedHistory(records,gate,layers=core.LAYERS,capacity=64,lease_path=lease,backend='triton')
            return _SmokeHistory(fused,cache,event_log,lease) if stage=='fused_smoke' else fused
        return old_history(records,gate,method,lease)

    def trial(*args,**kwargs):
        predictor=args[4] if len(args)>4 else kwargs.get('predictor')
        # Formal timing defers request-state construction until after the
        # request clock starts. Identify that proxy by its *history*, without
        # touching its not-yet-initialized inner request via __getattr__.
        inside_timer=getattr(core,'RequestInsideTimer',())
        is_fused=(isinstance(predictor,(FusedRequest,_SmokeRequest)) or
                  (isinstance(predictor,inside_timer) and isinstance(predictor.history,FusedHistory)))
        if not is_fused:
            return old_trial(*args,**kwargs)
        before=_cache_inventory(cache);start=time.perf_counter_ns()
        result=old_trial(*args,**kwargs)
        elapsed=(time.perf_counter_ns()-start)/1e6;after=_cache_inventory(cache)
        maximum=kwargs.get('maximum',65)
        trial_log.append({'method':'fused','phase':'smoke' if stage=='fused_smoke' else
            ('warmup' if maximum==9 else 'formal'), 'maximum_new_tokens':maximum,
            'request_id':result[0]['request_id'], 'round':kwargs.get('round_index'),
            'outer_wall_ms_not_main_request_timer':elapsed,
            'cache_before':before,'cache_after':after})
        return result

    def receipt(job_arg,outputs,**fields):
        if stage=='fused_accuracy':
            _annotate_accuracy(job_arg['output_dir'])
            fields.update({'method':'fused','backend':'triton','trigger':'E0'})
        if stage=='fused_benchmark':
            fields['methods']=[dict(x,method='fused' if x.get('method')=='device' else x.get('method'))
                               for x in fields.get('methods',[])]
        cache_state=_cache_inventory(cache,with_sha=True)
        metadata={'stage':stage,'method':'fused','backend_requested':'triton',
            'compiler_cache_dir':str(cache),'cache_snapshot':cache_state,
            'cache_note':'metadata/file growth is observed, not proof of compiler invocation counts',
            'diagnostic_smoke_events':event_log,'fused_trial_outside_timer':trial_log,
            'timing_note':'smoke event timing includes auditing/JIT and is not formal; formal request timer remains unchanged',
            'pure_residency_note':'Pure constructs no fused device history; frozen CPU source records and common GateBank remain loaded',
            'completed_at':now()}
        meta=Path(job_arg['output_dir'])/'stage_metadata'/(stage+'.json')
        meta.parent.mkdir(parents=True,exist_ok=True)
        check_lease(job_arg['lease_path']);budget(32 << 20);atomic_json(meta,metadata)
        return old_receipt(job_arg,list(outputs)+[meta],**fields)

    core._history,core.run_trial,core._stage_receipt=history,trial,receipt
    try:
        yield
    finally:
        core.METHODS,core._history,core.run_trial,core._stage_receipt=old_methods,old_history,old_trial,old_receipt


def run(job):
    from . import local_single_benchmark as core
    _validate_job(job)
    cache=ROOT/'triton_cache'
    if cache.is_symlink():raise ValueError('Compiler cache directory cannot be a symlink')
    cache.mkdir(parents=True,exist_ok=True)
    os.environ['TRITON_CACHE_DIR']=str(cache)
    context=core._inputs(dict(job,stage=STAGES[job['stage']]))
    event_log=[];trial_log=[]
    with _bridge(core,job,cache,event_log,trial_log):
        return getattr(core,STAGES[job['stage']])(job,context)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',type=Path,required=True)
    args=parser.parse_args();job=read_json(args.job)
    try:
        result=run(job)
        print(json.dumps({'stage':job['stage'],'passed':result['passed']},ensure_ascii=False),flush=True)
    except BusinessBusy:
        raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir'])/'fused_benchmark_error.json',{
            'stage':job.get('stage'),'identity':job.get('identity'),
            'error_type':type(exc).__name__,'error':str(exc),'time':now()})
        raise


if __name__=='__main__':main()
