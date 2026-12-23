"""Faithful original full-GPU replay with low-allocation GC observation.

Original model, history, Graphs, five-arm ordering, warmup and per-trial commit
are reused verbatim. The first capture adds only a bounded numeric GC callback;
no prediction/CUDA wrappers, extra sampler, GC policy or allocator cap is used.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import gzip
import json
from pathlib import Path
import time
import uuid

from .common import atomic_json, check_lease, now, read_json, sha_file

ROOT=Path('/opt/moe/data/results/gamma_fullgpu_tail_v1')
EXECUTION=Path('/opt/moe/data/execution/gamma_fullgpu_tail_v1')
PRIOR=Path('/opt/moe/data/results/deepseek_gamma_async_system_v1')
REVISION='604d5664dddd88a0433dbae533b7fe9472482de0'


def protocol():
    return {'model_placement':'original all model parameters CUDA:0; no CPU expert offload, no demand LRU, no 13G allocator cap',
        'smoke':{'requests':2,'methods':['Pure','A-S','B-S','B-A','B-C'],'max_new_tokens':9,
                 'native_bitwise_a_m_z_gate_and_prediction_state':True},
        'reproduce':{'requests':5,'rounds':3,'trials':75,'max_new_tokens':65,
                     'warmup_trials':25,'warmup_max_new_tokens':9,
                     'ordering':'exact original frozen_schedule(seed17); original per-trial commits',
                     'telemetry':'numeric GC callbacks only; no per-prediction wrappers and no new sampler'},
        'diagnose':{'requests':['gsm8k:test:642','gsm8k:test:426'],'rounds':3,
                    'methods':['B-S'],'gc_modes':['default','deferred'],
                    'trials':12,'max_new_tokens':65,'warmup_trials':2,'warmup_max_new_tokens':9,
                    'telemetry':'optional numeric main-thread prediction and resource observations',
                    'maintenance':'deferred mode times full GC before and after old trial; restores original GC state'},
        'seed':17,'torch_threads':4,'cpu_quota':4,'host_memory_bytes':64<<30,
        'original_clock_interval_seconds':.25,'original_rss_interval_seconds':.1,
        'new_run_budget_bytes':512<<20,'max_telemetry_bytes':8<<20}


def full_placement(model, expected_bytes=31_412_968_448):
    distribution={}
    for p in model.parameters():
        key=str(p.device)
        distribution[key]=distribution.get(key,0)+p.numel()*p.element_size()
    if distribution!={'cuda:0':expected_bytes}:
        raise ValueError('Actual parameters do not reproduce old all-GPU placement: '+str(distribution))
    if getattr(model,'is_quantized',False):
        raise ValueError('Quantized model is forbidden')
    return distribution


def _gzip_rows(path,rows):
    with gzip.open(path,'wt',encoding='utf-8') as fp:
        for row in rows:
            fp.write(json.dumps(row,separators=(',',':'))+'\n')


def _build(job):
    from . import gamma_async_experiment as old
    import torch
    config=read_json(PRIOR/'system_config.json')
    records,prepared,binding,precision=old._load_inputs({**job,'identity':config['identity']})
    old_request=read_json(PRIOR/'request/complete.json')
    original_setup=read_json(PRIOR/old_request['attempt']/'setup.json')
    if precision!=original_setup['precision']:
        raise ValueError('Live numerical precision/software differs from original full-GPU request')
    context,setup=old._build(job,records)
    placement=full_placement(context.model)
    fraction=torch.cuda.get_per_process_memory_fraction(0)
    if fraction!=1.0:
        raise ValueError('Full-GPU reproduction inherited an allocator fraction cap')
    if torch.get_num_threads()!=4:
        raise ValueError('Original four-thread setting differs')
    setup['fullgpu_tail_audit']={'parameter_devices':placement,
        'buffers':{str(b.device):sum(v.numel()*v.element_size() for v in context.model.buffers() if str(v.device)==str(b.device))
                   for b in context.model.buffers()},
        'allocator_fraction':fraction,'native_generate_has_instance_override':'generate' in vars(context.model),
        'gc_enabled':gc.isenabled(),'gc_threshold':list(gc.get_threshold()),
        'old_identity':config['identity'],'binding':binding,'precision':precision,
        'scope':'No CPU expert cache or offload; no 13GB allocator configuration called'}
    if setup['fullgpu_tail_audit']['native_generate_has_instance_override']:
        raise ValueError('Unexpected cached/overridden model.generate')
    return records,prepared,context,setup


def _deferred_gc(enabled, record):
    """Context manager used only by the explicit later intervention stage."""
    from contextlib import contextmanager
    @contextmanager
    def policy():
        was=gc.isenabled()
        before=time.perf_counter_ns()
        try:
            if enabled:
                record['collected_before']=gc.collect(2)
                gc.disable()
            record['before_ms']=(time.perf_counter_ns()-before)/1e6 if enabled else 0.0
            yield
        finally:
            after=time.perf_counter_ns()
            try:
                if enabled:
                    record['collected_after']=gc.collect(2)
            finally:
                if was:gc.enable()
                else:gc.disable()
                record['after_ms']=(time.perf_counter_ns()-after)/1e6 if enabled else 0.0
                record['state_restored']=gc.isenabled()==was
    return policy()


def run(job):
    from .gamma_fullgpu_tail_controller_v1 import verify_config,run_budget
    from .gamma_async_experiment import _full_reference,_commit_trial
    from .gamma_async_report import METHODS,REQUEST_IDS,frozen_schedule,_trial_index
    from .gamma_async_trial import run_trial
    from .five_core_evaluation import load_request_record
    from .local_single_benchmark import _reference
    from .gamma_fullgpu_tail_telemetry_v1 import Telemetry,instrument,ResourceSampler
    from safetensors import safe_open
    config=verify_config(job)
    if config['protocol']!=protocol():
        raise ValueError('Frozen full-GPU protocol changed')
    check_lease(job['lease_path'])
    stage=job['stage']
    records,prepared,ctx,setup=_build(job)
    attempt=ROOT/stage/'attempts'/uuid.uuid4().hex
    attempt.mkdir(parents=True,exist_ok=False)
    atomic_json(attempt/'setup.json',setup)
    oldrefs={};refs={};labels={}
    ids=REQUEST_IDS[:2] if stage=='smoke' else REQUEST_IDS
    for rid in ids:
        rec,metadata=prepared[rid]
        with safe_open(rec['trace_file'],framework='pt',device='cpu') as fp:
            labels[rid]=fp.get_tensor('expert_ids')
        oldrefs[rid]=_reference(rid)[0]
        refs[rid]=_full_reference(PRIOR,rid)
    # In reproduction only GC records are used. Keep numeric storage fixed and
    # allocate before warmup; no accumulating dictionaries or diagnostic APIs.
    telemetry=Telemetry(event_capacity=1,gc_capacity=65_536,resource_capacity=1,api_capacity=1) if stage!='diagnose' else Telemetry()
    telemetry.reset(0,0)
    outputs={};summaries=[];order=[];warm=[]
    def add(path):
        outputs[str(path.relative_to(ROOT))]=sha_file(path)
    def do(rid,method,rnd,maximum,diagnostic=False):
        check_lease(job['lease_path']);run_budget(additional=8<<20)
        rec,metadata=prepared[rid]
        expected=None if method=='Pure' else (oldrefs[rid] if method=='A-S' else refs[rid]['cpu' if method=='B-C' else 'gpu'])
        trace=load_request_record(rec) if diagnostic else None
        return run_trial(ctx,method=method,round_index=rnd,record=rec,prompt=rec['prompt'],
                         metadata=metadata,native_reference=labels[rid],maximum=maximum,
                         diagnostic_trace=trace,reference_predictions=expected)

    if stage=='smoke':
        for rid in ids:
            for method in METHODS:
                trial,events=do(rid,method,0,9,diagnostic=True)
                marker=_commit_trial(attempt,trial,events,job['identity']);summaries.append(trial)
                for p in (marker,marker.parent/'trial.json',marker.parent/'events.jsonl.gz'):add(p)
        if len(summaries)!=10:
            raise RuntimeError('Two-request five-arm native smoke incomplete')
    elif stage=='reproduce':
        # Match the old warmup, complete formal order, and immediate original
        # commits. No GC collect/disable/freeze, resource thread or wrappers.
        with instrument(telemetry):
            for i,rid in enumerate(REQUEST_IDS):
                for j,method in enumerate(METHODS):
                    telemetry.request=i;telemetry.trial=-(i*len(METHODS)+j+1)
                    trial,_=do(rid,method,0,9)
                    warm.append({'request_id':rid,'method':method,'decode_forwards':trial['decode_forwards']})
            telemetry.request=-1;telemetry.trial=-1
            atomic_json(attempt/'warmup.json',{'passed':True,'trials':warm})
            sequence=0
            for batch in frozen_schedule():
                rid=batch['request_id']
                for method in batch['order']:
                    telemetry.request=REQUEST_IDS.index(rid);telemetry.trial=sequence
                    trial,events=do(rid,method,batch['round'],65)
                    telemetry.request=-1;telemetry.trial=-1
                    marker=_commit_trial(attempt,trial,events,job['identity']);summaries.append(trial)
                    # Only scalar trial tag and the old event objects exist in
                    # the measured path; extra GC serialization occurs later.
                    for p in (marker,marker.parent/'trial.json',marker.parent/'events.jsonl.gz'):add(p)
                    sequence+=1
                    telemetry.assert_healthy()
        _trial_index(summaries)
        order=[{'request_id':b['request_id'],'round':b['round'],'method':m}
               for b in frozen_schedule() for m in b['order']]
        add(attempt/'warmup.json')
    elif stage=='diagnose':
        # Explicit causal followup, not part of the faithful reproduction.
        from .gamma_async_experiment import trial_key
        selected=protocol()['diagnose']['requests']
        for rid in selected:
            do(rid,'B-S',0,9)
        sequence=0
        for rnd in range(3):
            for rid in selected:
                modes=('default','deferred') if rnd%2==0 else ('deferred','default')
                for mode in modes:
                    telemetry.reset(REQUEST_IDS.index(rid),sequence)
                    maintenance={}
                    started=time.perf_counter_ns()
                    with instrument(telemetry,prediction_spans=True,trial_module=__import__('moe_am.gamma_async_trial',fromlist=['run_trial'])):
                        with ResourceSampler(telemetry):
                            with _deferred_gc(mode=='deferred',maintenance):
                                trial,events=do(rid,'B-S',rnd,65)
                    inclusive=(time.perf_counter_ns()-started)/1e6
                    sub=attempt/mode
                    marker=_commit_trial(sub,trial,events,job['identity']);summaries.append(trial)
                    audit=marker.parent/'causal_audit.json'
                    atomic_json(audit,{'mode':mode,'gc_maintenance':maintenance,
                        'inclusive_diagnostic_ms':inclusive,'telemetry':telemetry.inventory()})
                    for name,rows in (('gc.jsonl.gz',telemetry.gc_rows()),('spans.jsonl.gz',telemetry.event_rows()),
                                      ('resources.jsonl.gz',telemetry.resource_rows())):
                        p=marker.parent/name;_gzip_rows(p,rows);add(p)
                    for p in (marker,marker.parent/'trial.json',marker.parent/'events.jsonl.gz',audit):add(p)
                    sequence+=1
        if len(summaries)!=12:
            raise RuntimeError('Controlled GC followup coverage incomplete')
    else:
        raise ValueError('Unexpected full-GPU stage')
    telemetry.assert_healthy()
    if stage=='reproduce':
        p=attempt/'gc_events.jsonl.gz';_gzip_rows(p,telemetry.gc_rows());add(p)
    atomic_json(attempt/'trials.json',summaries)
    atomic_json(attempt/'trial_order.json',order)
    atomic_json(attempt/'summary.json',{'passed':True,'identity':job['identity'],'stage':stage,
        'trials':len(summaries),'telemetry':telemetry.inventory(),'source_sha256':sha_file(__file__),
        'limitations':['Instrumentation can change the timing of GC; it cannot establish the exact historical unrecorded cause.',
                       'Reproduction adds no new per-prediction wrapper or sampling thread.',
                       'Only the explicit diagnose stage changes GC timing and adds observations.'],
        'completed_at':now()})
    for p in (attempt/'setup.json',attempt/'trials.json',attempt/'trial_order.json',attempt/'summary.json'):add(p)
    check_lease(job['lease_path']);run_budget(additional=1<<20)
    result={'passed':True,'stage':stage,'identity':job['identity'],
        'attempt':str(attempt.relative_to(ROOT)),'outputs':outputs,'completed_at':now()}
    atomic_json(ROOT/stage/'complete.json',result)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True)
    args=parser.parse_args();print(json.dumps(run(read_json(args.job)),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
