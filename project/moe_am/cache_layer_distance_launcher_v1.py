"""Explicit CPU-only guarded launcher, never started automatically on import.

Do not start while the paired GPU timing campaign is active. Input/identity
and fixed-image contracts are checked before and after the saved-trace replay.
"""
import csv
import fcntl
from pathlib import Path

from .cache_layer_distance_exploration_v1 import CAPACITY, POLICIES, frozen_split
from .cache_layer_distance_output_v1 import (OUTPUT, SOURCES, COMPARISONS, PAIR_METRICS)
from .cache_capacity_exploration_v1 import PRIOR_RECEIPT, ABLATION_RECEIPT, verify_prior
from .cache_replacement_launcher_v1 import FILES as BASE_FILES, input_manifest
from .common import atomic_json, now, read_json, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor

PROJECT=Path('/opt/moe/project')
BASE=OUTPUT.parent
EXECUTION=Path('/opt/moe/data/execution/cache_layer_distance_gsm8k_320_v1')
FILES=tuple(sorted(set(BASE_FILES)|set(SOURCES)|{
    'moe_am/cache_layer_distance_launcher_v1.py','moe_am/cache_capacity_exploration_v1.py',
    'tests/test_cache_replacement_noprefetch_ablation_v1.py',
    'tests/test_cache_layer_distance_exploration_v1.py','tests/test_cache_layer_distance_output_v1.py',
    'tests/test_cache_layer_distance_launcher_v1.py'}))
CONTRACTS=('tests.test_cache_trace_analysis','tests.test_cache_policy_simulator',
    'tests.test_cache_first_filter_simulator_v2','tests.test_cache_first_ranked_simulator_v3',
    'tests.test_cache_replacement_exploration_v1','tests.test_cache_replacement_noprefetch_ablation_v1',
    'tests.test_cache_layer_distance_exploration_v1','tests.test_cache_layer_distance_output_v1',
    'tests.test_cache_layer_distance_launcher_v1')
TEST_COUNT=49


def source_hashes():
    return {name:sha_file(PROJECT/name) for name in FILES}


def verify_inputs():
    manifest=input_manifest();prior,receipts=verify_prior()
    for path in (PRIOR_RECEIPT,ABLATION_RECEIPT):
        if path.is_symlink() or not path.is_file() or read_json(path).get('input_manifest')!=manifest:
            raise ValueError('Previous and current complete input manifests differ')
    split=frozen_split(list(manifest['requests']))
    if prior.get('request_split')!=split:
        raise ValueError('Frozen 25/25 seed17 split differs')
    return manifest,receipts


def verify_output(output,before,inputs,receipts):
    output=Path(output);summary_path=output/'summary.json'
    if summary_path.is_symlink() or not summary_path.is_file():raise ValueError('Unsafe summary')
    summary=read_json(summary_path);ids=set(inputs['requests']);split=frozen_split(list(ids))
    if (summary.get('passed') is not True or summary.get('requests')!=50 or
            summary.get('capacity_experts')!=CAPACITY or summary.get('policies')!=list(POLICIES) or
            summary.get('request_split')!=split or summary.get('prior_receipt_sha256')!=list(receipts) or
            summary.get('comparisons')!=[list(x) for x in COMPARISONS] or
            summary.get('pair_metrics')!=list(PAIR_METRICS)):
        raise ValueError('Output scope, split, capacity or frozen policies differ')
    if summary.get('source_sha256')!={name:before[name] for name in SOURCES}:
        raise ValueError('Scientific source SHA manifest differs')
    for key in ('collection_complete_sha256','prediction_complete_sha256','prediction_index_sha256',
                'requests_sha256','collection_identity','prediction_identity'):
        if summary.get('source',{}).get(key)!=inputs.get(key):raise ValueError('Input identity differs: '+key)
    hashes=summary.get('outputs_sha256',{})
    names={'request_metrics.csv','request_layer_metrics.csv','paired_comparisons.csv'}
    if set(hashes)!=names:raise ValueError('Incomplete output SHA manifest')
    tables={}
    for name in names:
        path=output/name
        if path.is_symlink() or not path.is_file() or sha_file(path)!=hashes[name]:
            raise ValueError('Output file SHA differs: '+name)
        with path.open(newline='',encoding='utf8') as stream:tables[name]=list(csv.DictReader(stream))
    rows=tables['request_metrics.csv'];layer_rows=tables['request_layer_metrics.csv'];pairs=tables['paired_comparisons.csv']
    if (len(rows)!=50*len(POLICIES) or {(r['request_id'],r['policy']) for r in rows}!=
            {(rid,p) for rid in ids for p in POLICIES} or
            any(r['split']!=split[r['request_id']] for r in rows)):
        raise ValueError('Request/policy coverage differs')
    if (len(layer_rows)!=50*len(POLICIES)*26 or
            {(r['request_id'],r['policy'],int(r['layer'])) for r in layer_rows}!=
            {(rid,p,l) for rid in ids for p in POLICIES for l in range(1,27)} or
            any(r['split']!=split[r['request_id']] for r in layer_rows)):
        raise ValueError('Request/policy/layer coverage differs')
    if (len(pairs)!=3*len(COMPARISONS)*len(PAIR_METRICS) or
            {(r['split'],r['policy'],r['baseline'],r['metric']) for r in pairs}!=
            {(s,p,b,m) for s in ('exploration','confirmation','all') for p,b in COMPARISONS for m in PAIR_METRICS}):
        raise ValueError('Paired comparison coverage differs')
    return {'summary_sha256':sha_file(summary_path),'outputs_sha256':hashes,
            'request_rows':len(rows),'layer_rows':len(layer_rows),'paired_rows':len(pairs)}


def main():
    if OUTPUT.exists() or OUTPUT.with_name(OUTPUT.name+'.partial').exists() or (EXECUTION/'complete.json').exists():
        raise FileExistsError('Prior output, partial output or receipt exists')
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        before=source_hashes();inputs,prior=verify_inputs()
        with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION) as monitor:
            configure(monitor,BASE,MODEL)
            tests=retry_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],
                                  gpu=False,label='layer-distance-cpu-contracts')
            log=tests/'worker.log';value=log.read_text()
            if f'Ran {TEST_COUNT} tests' not in value or '\nOK\n' not in value or 'skipped=' in value:
                raise RuntimeError('Pinned-image CPU contracts failed or skipped')
            if before!=source_hashes() or (inputs,prior)!=verify_inputs():
                raise RuntimeError('Input or source changed during contracts')
            attempt=retry_container(monitor,['python','-m','moe_am.cache_layer_distance_output_v1'],
                                    gpu=False,label='layer-distance-cpu-replay')
            if before!=source_hashes() or (inputs,prior)!=verify_inputs():
                raise RuntimeError('Input or source changed during replay')
            audit=verify_output(OUTPUT,before,inputs,prior)
            atomic_json(EXECUTION/'complete.json',{'passed':True,'at':now(),
                'source_sha256':before,'input_manifest':inputs,'prior_receipt_sha256':list(prior),
                'test_count':TEST_COUNT,'test_log_sha256':sha_file(log),'test_attempt':str(tests),
                'analysis_attempt':str(attempt),**audit,'expert_slots':CAPACITY,
                'not_a_verified_13GB_model_allocation':True,
                'scope':'saved traces, no prefill, instantaneous prediction and transfer; no inference or speed result'})


if __name__=='__main__':main()
