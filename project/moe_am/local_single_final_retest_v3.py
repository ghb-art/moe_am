"""Independent guarded repeat of the frozen serial final-kernel benchmark.

The old scientific implementation is reused without mutation. New real smoke
is fail-closed on native traces and every diagnostic prediction. Formal trials
retain the original timing path: generated IDs/stop/counts are checked; formal
candidate/state/Top6 are not compared event by event inside the timed request.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

from .common import BusinessBusy,atomic_json,check_lease,now,read_json,sha_file
from .local_single_pipeline import budget,check_worker_receipt,verify
from . import local_single_final_benchmark as final

ROOT=Path('/opt/moe/data/results/local_single_final_retest_v3')
OLD=Path('/opt/moe/data/results/local_single_final_benchmark_v1')
OLD_RUN=OLD/'run_config.json'
STAGES={'retest_smoke':'smoke','retest_benchmark':'benchmark'}


def gate_bank_manifest(bank):
    """Inventory actual persistent norm/router storages without reading values."""
    if set(bank.layers)!=set(range(1,27)):
        raise ValueError('Unexpected resident GateBank layer inventory')
    seen=set();per_device={};entries=[]
    for layer in sorted(bank.layers):
        for kind,module in zip(('norm','gate'),bank.layers[layer]):
            for category,items in (('parameter',module.named_parameters()),('buffer',module.named_buffers())):
                for name,tensor in items:
                    storage=tensor.untyped_storage();device=str(tensor.device)
                    key=(device,storage.data_ptr(),storage.nbytes())
                    if device!='cuda:0':raise ValueError('GateBank tensor is not on cuda:0')
                    if key not in seen:
                        seen.add(key);per_device[device]=per_device.get(device,0)+storage.nbytes()
                    entries.append({'layer':layer,'module':kind,'category':category,'name':name,
                        'shape':list(tensor.shape),'dtype':str(tensor.dtype),'device':device,
                        'logical_bytes':tensor.numel()*tensor.element_size()})
    if not entries or not seen:raise ValueError('Empty GateBank tensor inventory')
    return {'persistent_unique_storage_bytes_by_device':per_device,'unique_storage_count':len(seen),
        'tensor_count':len(entries),'tensors':entries,
        'scope':'Independent GateBank retained in all methods; excludes native model weights and temporary score/workspace tensors.',
        'prediction_scores_and_temporary_workspace_bytes':None,
        'prediction_scores_and_temporary_workspace_note':'Not measured separately; per-trial CUDA allocated/reserved and peak include other model and allocator activity.'}


def validate_prior(config):
    expected=config.get('inputs',{})
    paths=[OLD_RUN]+[OLD/'receipts'/(name+'.json') for name in ('final_smoke','final_accuracy','final_benchmark')]
    if any(not p.is_file() or p.is_symlink() or expected.get(str(p))!=sha_file(p) for p in paths):
        raise ValueError('Prior run or receipt hash differs')
    old=read_json(OLD_RUN);identity=old.get('identity')
    for name in final.REQUIRED_SOURCES:
        expected_sha=old.get('sources',{}).get(name)
        current=Path('/opt/moe/project')/name;snapshot=OLD/'source_snapshot'/name
        if not expected_sha or any(p.is_symlink() or not p.is_file() or sha_file(p)!=expected_sha for p in (current,snapshot)):
            raise ValueError('Original scientific source differs: '+name)
    for stage in ('final_smoke','final_accuracy','final_benchmark'):
        check_worker_receipt(OLD,stage,identity)
    smoke=read_json(OLD/'receipts/final_smoke.json')
    accuracy=read_json(OLD/'accuracy/summary.json')
    if (smoke.get('prediction_mismatches')!=0 or accuracy.get('requests')!=50
            or accuracy.get('events_including_first_decode')!=80000
            or accuracy.get('mismatch_events_including_first_decode')!=0
            or accuracy.get('exact_event_equivalence') is not True):
        raise ValueError('Prior smoke/80k equivalence is incomplete')
    return {'old_identity':identity,'old_receipts':{p.name:sha_file(p) for p in paths[1:]},
            'old_accuracy_events':80000,'old_accuracy_mismatches':0}


def run(job):
    if (job.get('stage') not in STAGES or job.get('gpu') is not True or not job.get('lease_path')
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve() or ROOT.is_symlink()):
        raise ValueError('Expected independent guarded GPU retest')
    config=read_json(job['run_config_path']);verify(config,ROOT)
    if config.get('identity')!=job.get('identity'):
        raise ValueError('Retest identity mismatch')
    if not (set(final.REQUIRED_SOURCES)|{'moe_am/local_single_final_retest_v3.py'}).issubset(config['sources']):
        raise ValueError('Frozen original source inventory missing')
    prior=validate_prior(config);check_lease(job['lease_path']);budget(64<<20)
    if job['stage']=='retest_benchmark':
        check_worker_receipt(ROOT,'retest_smoke',job['identity'])
        receipt=read_json(ROOT/'receipts/retest_smoke.json')
        if receipt.get('prediction_mismatches')!=0:raise ValueError('New real smoke mismatches')
    from . import local_single_benchmark as core
    cache=ROOT/'triton_cache'
    if cache.is_symlink():raise ValueError('Unsafe compiler cache')
    cache.mkdir(parents=True,exist_ok=True);os.environ['TRITON_CACHE_DIR']=str(cache)
    phase=STAGES[job['stage']]
    context=core._inputs(dict(job,stage=phase))
    gate_inventory=gate_bank_manifest(context[1])
    shadow=dict(job,stage='final_smoke' if phase=='smoke' else 'final_benchmark')
    events=[];trials=[]
    with final._bridge(core,shadow,cache,events,trials):
        receipt_writer=core._stage_receipt
        def strict_receipt(job_arg,outputs,**fields):
            if phase=='smoke' and (fields.get('native_checks_passed') is not True
                                   or fields.get('trials')!=6 or fields.get('prediction_mismatches')!=0):
                raise ValueError('New real smoke is incomplete or has prediction mismatches')
            note=ROOT/'stage_metadata'/(job_arg['stage']+'_retest_scope.json')
            check_lease(job_arg['lease_path']);budget(1<<20)
            atomic_json(note,{'prior':prior,'execution':'serial','consumer':'CPU-ready expert IDs',
                'formal_validation':'Generated IDs, stop reason and counts validated. Timed trials do not compare every predicted candidate/state/Top6; prior 80k offline and new real smoke are separate evidence.',
                'pure_residency':'Pure constructs no final GPU history; 50 source traces in CPU memory and an independent cuda:0 GateBank remain resident. The original method switch does not verify tensor storage release by weak reference.',
                'gate_bank':gate_inventory,
                'memory':'History manifest excludes compiler cache and workspace; per-trial allocated/reserved/peak are recorded, not inferred predictor-only increments. Allocator reserved memory may persist between methods; no empty_cache is used.',
                'completed_at':now()})
            return receipt_writer(job_arg,list(outputs)+[note],**fields)
        core._stage_receipt=strict_receipt
        try:return getattr(core,phase)(job,context)
        finally:core._stage_receipt=receipt_writer


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True,type=Path)
    job=read_json(parser.parse_args().job)
    try:result=run(job);print(json.dumps({'stage':job['stage'],'passed':result['passed']}),flush=True)
    except BusinessBusy:raise SystemExit(75)
    except Exception as error:
        atomic_json(ROOT/'last_worker_error.json',{'stage':job.get('stage'),'identity':job.get('identity'),
            'type':type(error).__name__,'message':str(error),'time':now()})
        raise


if __name__=='__main__':main()
