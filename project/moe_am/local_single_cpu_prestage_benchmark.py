"""Guarded five-request CPU prestaging comparison, with no audit in timing."""
from __future__ import annotations

import csv
import gc
import hashlib
import json
import statistics
import time
from pathlib import Path

from .common import atomic_json, check_lease, read_json, sha_file
from .five_core_prepare import REVISION
from .history_capture_v2 import validate_architecture
from .joint_adapters import decoder_spec
from .joint_collector import load_native
from .local_single_async_benchmark import compare_recorded_predictions
from .local_single_async_report import paired_bootstrap, summarize_events
from .local_single_async_v2 import ReusablePredictionStream
from .local_single_benchmark import _commit, _inputs, _receipt, _stage_receipt
from .local_single_cpu_benchmark import (LAYERS, REQUIRED_SOURCES, TIMING_IDS, _csv,
    _history_bytes, _resources, _trial, assemble_input, design)
from .local_single_cpu_core import CpuGateBank
from .local_single_cpu_prestage import PrestagedCpuHistory
from .local_single_pipeline import (budget, check_worker_receipt, validate_config, verify)

SMOKE = Path('/opt/moe/data/results/local_single_cpu_prestage_smoke_v1')
CORE = ('moe_am/local_single_cpu_prestage.py', 'moe_am/local_single_cpu_staged.py',
        'moe_am/local_single_cpu_core.py', 'moe_am/local_single_reference.py',
        'moe_am/local_cross_layer_index.py', 'moe_am/local_single_cpu_prestage_smoke.py')


def validate_smoke(config):
    """Verify the complete live smoke, source identity, and pinned receipts."""
    smoke_config = read_json(SMOKE/'run_config.json')
    verify(smoke_config, SMOKE)
    receipt = check_worker_receipt(SMOKE, 'cpu_prestage_smoke', smoke_config['identity'])
    summary = read_json(SMOKE/'cpu_prestage_smoke/summary.json')
    if (summary.get('passed') is not True or summary.get('trials') != 4
            or summary.get('prediction_events') != 400
            or summary.get('five_row_keys_and_live_events_match') is not True):
        raise ValueError('Required real-model prestage smoke did not pass')
    if any(config['sources'].get(name) != smoke_config['sources'].get(name) for name in CORE):
        raise ValueError('Benchmark and smoke source identities differ')
    for path in (receipt, SMOKE/'run_config.json', SMOKE/'cpu_prestage_smoke/summary.json'):
        if config.get('inputs', {}).get(str(path)) != sha_file(path):
            raise ValueError('Smoke evidence is not pinned in benchmark identity')
    return {'identity':smoke_config['identity'], 'receipt_sha256':sha_file(receipt),
            'summary_sha256':sha_file(SMOKE/'cpu_prestage_smoke/summary.json')}


def enforce_predictions(quality):
    if (quality['events'] < 1 or quality['mismatch_events_including_first'] != 0
            or quality['main_top6_mismatch_events'] != 0):
        raise ValueError('Full recorded prediction Top6 differs from the frozen reference')


def parse_events(path, rid, rnd, steps, calibrated):
    """Validate completed trial event coordinates before aggregation."""
    rows, seen = [], set()
    with path.open(newline='', encoding='utf-8') as f:
        for e in csv.DictReader(f):
            step, layer = int(e['decode_step']), int(e['target_layer'])
            if (e['method'] != 'cpu_async' or e['request_id'] != rid or int(e['round']) != rnd
                    or (step, layer) in seen or layer not in LAYERS or not 0 <= step < steps
                    or e['scope'] != ('cold_start' if step == 0 else 'main')
                    or e['entry_classification'] not in ('on_time','late','uncertain','unmeasured')
                    or (not calibrated and e['entry_classification'] != 'unmeasured')
                    or e['reference_top6_equal'] != 'True'):
                raise ValueError('Trial event identity, prediction or deadline differs')
            seen.add((step, layer))
            rows.append({'decode_step':step, 'target_layer':layer,
                'entry_classification':e['entry_classification'], 'reference_top6_equal':True,
                'native_recall_at_6':float(e['native_recall_at_6']),
                'native_exact_match':e['native_exact_match'] == 'True',
                'queue_wait_ms':float(e['queue_wait_ms']), 'worker_wall_ms':float(e['worker_wall_ms']),
                'trigger_to_ready_low_ms':float(e['trigger_to_ready_low_ms']) if e['trigger_to_ready_low_ms'] else None,
                'trigger_to_ready_high_ms':float(e['trigger_to_ready_high_ms']) if e['trigger_to_ready_high_ms'] else None})
    if seen != {(s,l) for s in range(steps) for l in LAYERS}:
        raise ValueError('Trial prediction coverage incomplete')
    return rows


def run(job):
    import torch
    stage = job['stage']
    if stage != 'cpu_prestage_benchmark' or job.get('gpu') is not True:
        raise ValueError('Expected guarded prestage benchmark GPU-model stage')
    root = Path(job['output_dir'])
    config = read_json(job['run_config_path'])
    required = set(REQUIRED_SOURCES) | set(CORE) | {
        'moe_am/local_single_cpu_prestage_benchmark.py',
        'tests/test_local_single_cpu_prestage_benchmark.py'}
    if (config.get('identity') != job.get('identity')
            or Path(config['config']['output_dir']).resolve() != root.resolve()
            or not required.issubset(config.get('sources',{}))):
        raise ValueError('Benchmark source identity is incomplete')
    verify(config, root)
    _, execution, _, _ = validate_config(config['config'])
    check_lease(job['lease_path']); budget(64 << 20, execution=execution)
    smoke = validate_smoke(config)
    records,gpu_gate,manifest,prompts,items,binding,precision,settings = _inputs(dict(job,stage='benchmark'))
    started=time.perf_counter_ns(); cpu_gate=CpuGateBank.from_checkpoint(job['model_path'])
    cpu_load_ms=(time.perf_counter_ns()-started)/1e6
    started=time.perf_counter_ns()
    history=PrestagedCpuHistory(records,cpu_gate,history_gate=gpu_gate,layers=LAYERS,lease_path=job['lease_path'])
    torch.cuda.synchronize(); history_build_ms=(time.perf_counter_ns()-started)/1e6
    started=time.perf_counter_ns()
    model,tokenizer,_,proof=load_native({'model_key':'deepseek','model_path':job['model_path'],
                                         'revision':REVISION,'lease_path':job['lease_path']})
    model_load_ms=(time.perf_counter_ns()-started)/1e6
    if proof != manifest['model_proof']: raise ValueError('Model proof differs')
    spec,modules=decoder_spec(model,'deepseek'); validate_architecture(model,spec,modules)
    gpu_gate=None; gc.collect(); torch.cuda.synchronize()
    prediction_stream=ReusablePredictionStream(torch,device='cuda:0')
    base=root/stage; base.mkdir(parents=True,exist_ok=True)
    by_id={str(r['id']):r for r in records}; entries=design(3)
    outputs=[]; trials=[]; warmed=set()
    for rid,method,rnd in entries:
        check_lease(job['lease_path']); budget(2<<20,execution=execution)
        token=hashlib.sha256(json.dumps([rid,method,rnd],separators=(',',':')).encode()).hexdigest()[:24]
        folder=base/'trials'/token
        identity=hashlib.sha256((job['identity']+':'+stage+':'+token).encode()).hexdigest()
        done=_receipt(folder/'complete.json',identity)
        if done is None:
            meta=read_json(items[rid]['metadata_path']); plain=assemble_input(prompts[rid],items[rid],meta)
            record=dict(by_id[rid],**plain); warmup=None
            if (rid,method) not in warmed:
                t=time.perf_counter_ns()
                warm,*_=_trial(model,tokenizer,spec,modules,history,record,prompts[rid]['prompt'],meta,
                    method=method,maximum=9,lease=job['lease_path'],round_index=-1,prediction_stream=prediction_stream)
                if warm['real_decode_forwards'] != 8: raise ValueError('Expected eight real warmup decode forwards')
                warmup={'wall_ms':(time.perf_counter_ns()-t)/1e6,'decode_forwards':warm['real_decode_forwards'],
                        'outside_request_wall':True}
                warmed.add((rid,method))
            trial,events,clock,captured,maintenance=_trial(model,tokenizer,spec,modules,history,record,
                prompts[rid]['prompt'],meta,method=method,maximum=65,lease=job['lease_path'],
                round_index=rnd,prediction_stream=prediction_stream,diagnostic=False)
            if captured: raise ValueError('Audit capture must not enter formal timing')
            trial['warmup_outside_formal_timing']=warmup
            if method=='cpu_async':
                quality=compare_recorded_predictions(rid,events,trial['real_decode_forwards'])
                enforce_predictions(quality); trial['reference_quality']=quality
            folder.mkdir(parents=True,exist_ok=True)
            atomic_json(folder/'request.json',trial); atomic_json(folder/'clock.json',clock)
            _csv(folder/'events.csv',events); _csv(folder/'maintenance.csv',maintenance)
            done=_commit(folder,identity,{'request_id':rid,'method':method,'round':rnd},
                         ['request.json','clock.json','events.csv','maintenance.csv'])
        trial=read_json(folder/'request.json'); trials.append(trial)
        if method=='cpu_async': enforce_predictions(trial['reference_quality'])
        outputs += [folder/'complete.json']+[folder/name for name in done['outputs']]
        prediction_stream.require_idle(); gc.collect()
    if len(trials)!=30: raise ValueError('Expected 30 complete paired request trials')
    means={m:{rid:statistics.mean(r['request_wall_ms'] for r in trials if r['request_id']==rid and r['method']==m)
              for rid in TIMING_IDS} for m in ('pure','cpu_async')}
    pairs=[(means['cpu_async'][rid],means['pure'][rid]) for rid in TIMING_IDS]
    grouped=[]
    for rid,method,rnd in entries:
        if method!='cpu_async': continue
        token=hashlib.sha256(json.dumps([rid,method,rnd],separators=(',',':')).encode()).hexdigest()[:24]
        trial=next(r for r in trials if (r['request_id'],r['method'],r['round'])==(rid,method,rnd))
        parsed=parse_events(base/'trials'/token/'events.csv',rid,rnd,trial['real_decode_forwards'],trial['clock_calibrated'])
        grouped.append({'request_id':rid,'round':rnd,'events':parsed})
    layer,request_layer,request_rows,overall=summarize_events(grouped)
    for name,rows in (('by_layer.csv',layer),('by_request_layer.csv',request_layer),('by_request.csv',request_rows)):
        _csv(base/name,rows); outputs.append(base/name)
    report={'passed':True,'trials':len(trials),'smoke':smoke,'requests':trials,
        'request_mean_ms':{m:statistics.mean(means[m].values()) for m in means},
        'paired_request_comparison':paired_bootstrap(pairs),'main_accuracy_and_gate_entry_deadline':overall,
        'setup':{'model_load_ms':model_load_ms,'cpu_gate_load_ms':cpu_load_ms,
                 'history_build_ms':history_build_ms,'history_cpu_key_bytes':_history_bytes(history),
                 'cpu_gate':cpu_gate.description(),'resources':_resources(torch),'precision':precision,
                 'precision_settings':settings,'gpu_allocated_bytes':torch.cuda.memory_allocated(0),
                 'gpu_reserved_bytes':torch.cuda.memory_reserved(0)},
        'note':'Both methods retain the same CPU history. Actor runs concurrently; complete request includes drain. Five-row projection is moved, not removed. Candidate/state equality is smoke-only; every timed Top6 is checked post-request.'}
    atomic_json(base/'summary.json',report); outputs.append(base/'summary.json')
    prediction_stream.require_idle()
    return _stage_receipt(job,outputs,trials=len(trials))


def main():
    import argparse
    from .common import BusinessBusy
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);args=parser.parse_args()
    try:run(read_json(args.job))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
