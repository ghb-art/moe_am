"""Guarded, fixed-image CPU launcher for frozen capacity trace exploration.

Import is inert. Run only when the platform guard admits the work. These are
zero-latency, no-prefill saved-trace counts, not inference or 13 GB evidence.
"""
from __future__ import annotations
import argparse
import csv
import fcntl
from pathlib import Path

from .common import atomic_json, now, read_json, sha_file
from .cache_replacement_launcher_v1 import FILES as BASE_FILES, input_manifest
from .cache_capacity_exploration_v1 import (CAPACITIES, VARIANTS, TIMING_IDS,
                                            PRIOR_RECEIPT, ABLATION_RECEIPT, verify_prior)
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor

BASE=Path('/opt/moe/data/results/cache_capacity_gsm8k_v1')
EXECUTION=Path('/opt/moe/data/execution/cache_capacity_gsm8k_v1')
PROJECT=Path('/opt/moe/project')
FILES=tuple(sorted(set(BASE_FILES)|{
    'moe_am/cache_capacity_exploration_v1.py','moe_am/cache_capacity_exploration_launcher_v1.py',
    'tests/test_cache_capacity_exploration_v1.py','tests/test_cache_capacity_exploration_launcher_v1.py',
    'moe_am/cache_replacement_noprefetch_ablation_v1.py',
    'tests/test_cache_replacement_noprefetch_ablation_v1.py'}))
CONTRACTS=('tests.test_cache_trace_analysis','tests.test_cache_policy_simulator',
    'tests.test_cache_first_filter_simulator_v2','tests.test_cache_first_ranked_simulator_v3',
    'tests.test_cache_replacement_exploration_v1','tests.test_cache_replacement_noprefetch_ablation_v1',
    'tests.test_cache_capacity_exploration_v1','tests.test_cache_capacity_exploration_launcher_v1')
TEST_COUNT=43


def source_hashes():
    return {name:sha_file(PROJECT/name) for name in FILES}


def paths(scope):
    if scope not in ('five','fifty'):raise ValueError('Expected fixed five or fifty request scope')
    return BASE/scope/'analysis',EXECUTION/scope


def verify_inputs():
    manifest=input_manifest(); prior,receipts=verify_prior()
    for path in (PRIOR_RECEIPT,ABLATION_RECEIPT):
        if path.is_symlink() or not path.is_file():raise ValueError('Prior receipt is missing or symbolic')
        if read_json(path).get('input_manifest')!=manifest:
            raise ValueError('Prior and current input manifest differ')
    if len(manifest['requests'])!=50 or not set(TIMING_IDS)<=set(manifest['requests']):
        raise ValueError('Fixed five/50 request identity differs')
    return manifest,receipts


def verify_output(output, scope, before, inputs, receipts):
    output=Path(output);summary=read_json(output/'summary.json')
    expected_count=5 if scope=='five' else 50
    if (summary.get('passed') is not True or summary.get('scope')!=scope
            or summary.get('requests')!=expected_count or summary.get('capacities')!=list(CAPACITIES)
            or summary.get('variants')!=list(VARIANTS)
            or summary.get('prior_receipt_sha256')!=list(receipts)):
        raise ValueError('Result scope, policies or prior identity differs')
    for name,digest in summary.get('source_sha256',{}).items():
        rel=str(Path(name).relative_to(PROJECT))
        if before.get(rel)!=digest:raise ValueError('Result source SHA differs: '+rel)
    for key in ('collection_complete_sha256','prediction_complete_sha256','prediction_index_sha256',
                'requests_sha256','collection_identity','prediction_identity'):
        if summary.get('source',{}).get(key)!=inputs.get(key):raise ValueError('Result input differs: '+key)
    outputs=summary.get('outputs_sha256',{})
    if set(outputs)!={'request_metrics.csv'}:raise ValueError('Result output manifest differs')
    data=output/'request_metrics.csv'
    if data.is_symlink() or sha_file(data)!=outputs['request_metrics.csv']:
        raise ValueError('Result CSV SHA differs')
    with data.open(newline='') as f:rows=list(csv.DictReader(f))
    keys={(x['request_id'],int(x['capacity']),x['variant']) for x in rows}
    ids=set(TIMING_IDS) if scope=='five' else set(inputs['requests'])
    if (len(rows)!=expected_count*len(CAPACITIES)*len(VARIANTS)
            or keys!={(rid,n,v) for rid in ids for n in CAPACITIES for v in VARIANTS}):
        raise ValueError('Result request/24-policy coverage differs')
    return {'summary_sha256':sha_file(output/'summary.json'),'outputs_sha256':outputs,
            'request_ids':sorted(ids),'request_rows':len(rows)}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scope',choices=('five','fifty'),required=True)
    args=p.parse_args();output,execution=paths(args.scope)
    if output.exists() or output.with_name(output.name+'.partial').exists():
        raise FileExistsError('Preserve existing and partial replay results')
    if (execution/'complete.json').exists():raise FileExistsError('Preserve existing completion receipt')
    execution.mkdir(parents=True,exist_ok=True)
    with (execution/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        before=source_hashes();inputs,prior=verify_inputs()
        with BudgetMonitor(directory=execution/'guard',execution=execution) as monitor:
            configure(monitor,BASE,MODEL)
            tests=retry_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],
                                  gpu=False,label='cache-capacity-cpu-contracts')
            log=tests/'worker.log';text=log.read_text()
            if f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
                raise RuntimeError('Fixed-image CPU contracts failed or skipped')
            if before!=source_hashes() or (inputs,prior)!=verify_inputs():
                raise RuntimeError('Source or input changed during CPU contracts')
            attempt=retry_container(monitor,['python','-m','moe_am.cache_capacity_exploration_v1',
                '--scope',args.scope,'--output',str(output)],gpu=False,label='cache-capacity-replay')
            if before!=source_hashes() or (inputs,prior)!=verify_inputs():
                raise RuntimeError('Source or input changed during replay')
            audit=verify_output(output,args.scope,before,inputs,prior)
            atomic_json(execution/'complete.json',{'passed':True,'completed_at':now(),'scope':args.scope,
                'source_sha256':before,'input_manifest':inputs,'prior_receipt_sha256':list(prior),
                'capacities':list(CAPACITIES),'variants':list(VARIANTS),'policy_count':24,
                'protected_60_percent':[n*3//5 for n in CAPACITIES],
                'test_count':TEST_COUNT,'test_log_sha256':sha_file(log),'test_attempt':str(tests),
                'analysis_attempt':str(attempt),**audit,
                'not_a_verified_13GB_model_allocation':True,'prefill':'not present',
                'scope_note':'CPU saved trace; prediction and transfers instantaneous; no real inference or speedup'})


if __name__=='__main__':main()
