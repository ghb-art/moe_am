"""Read-only recovery of completed isolation trials; never amend old stages."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from .common import atomic_json,check_lease,read_json,sha_file
from .local_single_async_report import paired_bootstrap
from .local_single_cpu_isolation_benchmark import METHODS,design,layer_summary
from .local_single_cpu_prestage_benchmark import enforce_predictions
from .local_single_pipeline import budget,check_worker_receipt,validate_config,verify
from .local_single_cpu_benchmark import LAYERS,TIMING_IDS,_csv

SOURCE=Path('/opt/moe/data/results/local_single_cpu_isolation_v2')
FAILED_LOG=Path('/opt/moe/data/execution/local_single_cpu_isolation_v2/guard/attempts/local-single-cpu_isolation_benchmark_20261031T153119_cf1add79/worker.log')


def trial_identity(identity,rid,method,rnd):
    token=hashlib.sha256(json.dumps([rid,method,rnd],separators=(',',':')).encode()).hexdigest()[:24]
    return token,hashlib.sha256((identity+':cpu_isolation_benchmark:'+token).encode()).hexdigest()


def _finite(value, name, *, positive=False):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0 or (positive and value==0):
        raise ValueError('Invalid timing '+name)


def validate_trial(source, identity, rid, method, rnd, pinned):
    token,trial_sha=trial_identity(identity,rid,method,rnd)
    folder=source/'cpu_isolation_benchmark/trials'/token; marker_path=folder/'complete.json'
    if pinned.get(str(marker_path))!=sha_file(marker_path):raise ValueError('Trial receipt missing from frozen inputs')
    marker=read_json(marker_path)
    if (marker.get('passed') is not True or marker.get('identity')!=trial_sha or marker.get('request_id')!=rid
            or marker.get('method')!=method or marker.get('round')!=rnd):
        raise ValueError('Trial identity differs')
    if set(marker.get('outputs',{}))!={'request.json','clock.json','events.csv','maintenance.csv'}:
        raise ValueError('Trial output inventory differs')
    for name,sha in marker['outputs'].items():
        p=folder/name
        if p.is_symlink() or not p.is_file() or sha_file(p)!=sha:raise ValueError('Trial output SHA differs: '+name)
    trial=read_json(folder/'request.json')
    if (trial.get('request_id')!=rid or trial.get('method')!=method or trial.get('round')!=rnd
            or trial.get('token_ids_equal') is not True or trial.get('stop_reason_equal') is not True
            or type(trial.get('real_decode_forwards')) is not int or trial['real_decode_forwards']<1):
        raise ValueError('Trial forward identity or token check differs')
    for name in ('request_wall_ms','decode_wall_ms','decode_including_drain_ms','post_model_drain_wall_ms'):
        _finite(trial.get(name),name,positive=name=='request_wall_ms')
    if method=='cpu_async':
        quality=trial.get('reference_quality',{});enforce_predictions(quality)
        if quality['events']!=trial['real_decode_forwards']*len(LAYERS):raise ValueError('Top6 comparison coverage differs')
    elif method=='capture_transfer':
        queue=trial.get('queue') or {}
        if queue.get('prediction_performed') is not False or queue.get('retained_snapshot_bytes')!=0:
            raise ValueError('Transfer actor did not drain')
    elif method=='observer_only':
        queue=trial.get('queue') or {}
        if queue.get('prediction_performed') is not False or queue.get('gpu_to_cpu_transfer') is not False:
            raise ValueError('Observer-only actor performed extra work')
    events=[];seen=set()
    with (folder/'events.csv').open(newline='',encoding='utf-8') as f:
        for row in csv.DictReader(f):
            step,layer=int(row['decode_step']),int(row['target_layer'])
            key=(step,layer)
            if (row['request_id']!=rid or row['method']!=method or int(row['round'])!=rnd
                    or key in seen or layer not in LAYERS or not 0<=step<trial['real_decode_forwards']):
                raise ValueError('Event identity or coordinate differs')
            seen.add(key)
            _finite(float(row['native_gpu_trigger_to_gate_entry_ms']),'native_gate_window')
            if method=='capture_transfer':
                if row.get('transfer_ready_entry_classification') not in ('on_time','late','uncertain','unmeasured'):
                    raise ValueError('Invalid transfer readiness classification')
                _finite(float(row['queue_wait_ms']),'transfer_queue')
                _finite(float(row['transfer_worker_wall_ms']),'transfer_wall')
                if row.get('predicted_ids'):raise ValueError('Transfer-only event contains prediction IDs')
            elif method=='cpu_async':
                if row.get('entry_classification') not in ('on_time','late','uncertain','unmeasured'):
                    raise ValueError('Invalid prediction readiness classification')
                if row.get('reference_top6_equal')!='True':raise ValueError('Prediction differs from reference')
                ids=json.loads(row['predicted_ids'])
                if len(ids)!=6 or len(set(ids))!=6:raise ValueError('Invalid predicted Top6')
                recall=float(row['native_recall_at_6'])
                if not 0<=recall<=1:raise ValueError('Invalid Recall@6')
                _finite(float(row['queue_wait_ms']),'prediction_queue')
                _finite(float(row['worker_wall_ms']),'prediction_wall')
            elif method!='observer_only':raise ValueError('Pure control must not have per-layer events')
            events.append(row)
    expected=set() if method=='pure' else {(t,l) for t in range(trial['real_decode_forwards']) for l in LAYERS}
    if seen!=expected:raise ValueError('Trial event coverage differs')
    return trial,events


def run(job):
    if job.get('stage')!='isolation_posthoc' or job.get('gpu') is not False:
        raise ValueError('Finalizer must run as a guarded CPU-only stage')
    root=Path(job['output_dir']);config=read_json(job['run_config_path'])
    if config.get('identity')!=job.get('identity'):raise ValueError('Finalizer identity differs')
    verify(config,root);_,execution,_,_=validate_config(config['config'])
    check_lease(job['lease_path']);budget(16<<20,execution=execution)
    old=read_json(SOURCE/'run_config.json');verify(old,SOURCE)
    check_worker_receipt(SOURCE,'cpu_isolation_smoke',old['identity'])
    if (SOURCE/'receipts/cpu_isolation_benchmark.json').exists():
        raise ValueError('Original benchmark unexpectedly has a success receipt')
    if config['inputs'].get(str(SOURCE/'run_config.json'))!=sha_file(SOURCE/'run_config.json'):
        raise ValueError('Original identity not pinned')
    if config['inputs'].get(str(FAILED_LOG))!=sha_file(FAILED_LOG):raise ValueError('Failure log not pinned')
    text=FAILED_LOG.read_text(encoding='utf-8')
    if "NameError: name 'csv' is not defined" not in text:raise ValueError('Unexpected original failure')
    entries=design()
    if len(entries)!=80 or len(set(entries))!=80:raise ValueError('Expected complete 80-trial matrix')
    trials=[];event_trials=[]
    for rid,method,rnd in entries:
        check_lease(job['lease_path'])
        trial,events=validate_trial(SOURCE,old['identity'],rid,method,rnd,config['inputs'])
        trials.append(trial)
        if method!='pure':event_trials.append({'method':method,'request_id':rid,'events':events})
    for rid in TIMING_IDS:
        for method in METHODS:
            if not any(r.get('warmup_outside_formal_timing') for r in trials if r['request_id']==rid and r['method']==method):
                raise ValueError('Missing method/request warmup')
    means={m:{rid:statistics.mean(r['request_wall_ms'] for r in trials if r['request_id']==rid and r['method']==m)
              for rid in TIMING_IDS} for m in METHODS}
    pairs={m:paired_bootstrap([(means[m][rid],means['pure'][rid]) for rid in TIMING_IDS]) for m in METHODS if m!='pure'}
    base=root/'posthoc';base.mkdir(parents=True,exist_ok=True)
    _csv(base/'by_layer.csv',layer_summary(event_trials))
    _csv(base/'by_request.csv',[{'request_id':rid,**{m+'_mean_ms':means[m][rid] for m in METHODS}}
                                 for rid in TIMING_IDS])
    summary={'passed':True,'source_benchmark_stage_succeeded':False,'source_failure':'NameError: csv not imported',
        'source_identity':old['identity'],'verified_complete_trials':80,
        'prediction_events_checked':sum(r['reference_quality']['events'] for r in trials if r['method']=='cpu_async'),
        'top6_reference_mismatches':sum(r['reference_quality']['mismatch_events_including_first'] for r in trials if r['method']=='cpu_async'),
        'request_mean_ms':{m:statistics.mean(means[m].values()) for m in METHODS},
        'paired_vs_pure':pairs,'trials':trials,
        'warning':'Source log has invalid-value matmul warning; interpretation requires separate audit.',
        'note':'Independent posthoc output; source benchmark remains failed. Transfer-ready is not predicted-expert-ready.'}
    atomic_json(base/'summary.json',summary)
    from .local_single_benchmark import _stage_receipt
    return _stage_receipt(job,[base/'summary.json',base/'by_layer.csv',base/'by_request.csv'],verified_trials=80)


def main():
    import argparse
    from .common import BusinessBusy
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);args=parser.parse_args()
    try:run(read_json(args.job))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
