"""Guarded fixed-image CPU contracts and frozen rank6 trace replay.

No GPU is requested. The launcher snapshots hashes/metadata before and after
both stages and verifies a complete, SHA-bound result before committing a
receipt. A CPU replay is a no-prefill counterfactual, never model timing.
"""
from __future__ import annotations
import csv
import fcntl
import hashlib
from pathlib import Path

from .common import atomic_json,now,read_json,sha_file
from .cache_replacement_launcher_v1 import FILES as BASE_FILES, input_manifest as native_manifest
from .cache_policy_simulator import split_ids
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .history_v2_budget import v2_budget
from .local_single_pipeline import BudgetMonitor
from .rank6_admission_replay import POLICIES, SOURCE, NATIVE_LAYERS

PROJECT=Path('/opt/moe/project')
BASE=Path('/opt/moe/data/results/rank6_admission_replay_v1')
OUTPUT=BASE/'analysis'
EXECUTION=Path('/opt/moe/data/execution/rank6_admission_replay_v1')
FILES=tuple(sorted(set(BASE_FILES)|{'moe_am/rank6_admission_replay.py',
    'moe_am/rank6_admission_launcher.py','tests/test_rank6_admission_replay.py',
    'tests/test_rank6_admission_launcher.py'}))
CONTRACTS=('tests.test_cache_trace_analysis','tests.test_cache_policy_simulator',
    'tests.test_cache_first_filter_simulator_v2','tests.test_cache_first_ranked_simulator_v3',
    'tests.test_cache_replacement_exploration_v1','tests.test_rank6_admission_replay',
    'tests.test_rank6_admission_launcher')
TEST_COUNT=46


def source_hashes():
    return {name:sha_file(PROJECT/name) for name in FILES}


def input_manifest():
    native=native_manifest();base=SOURCE/'evaluation';complete_path=base/'complete.json'
    if complete_path.is_symlink() or not complete_path.is_file():raise ValueError('Missing five-core receipt')
    complete=read_json(complete_path)
    if complete.get('passed') is not True:raise ValueError('Five-core evaluation incomplete')
    predictions={}
    for rid,item in native['requests'].items():
        stem=hashlib.sha256(rid.encode()).hexdigest()[:24]
        marker=base/'local_first'/'requests'/stem/'complete.json';events=marker.parent/'events.jsonl.gz'
        if any(p.is_symlink() or not p.is_file() for p in (marker,events)):
            raise ValueError('Missing or symbolic LocalFirst source')
        receipt=read_json(marker);marker_hash=sha_file(marker);event_hash=sha_file(events)
        if (complete.get('request_receipts',{}).get(str(marker.relative_to(base)))!=marker_hash
                or receipt.get('passed') is not True or receipt.get('request_id')!=rid
                or receipt.get('method')!='local_first' or receipt.get('events_sha256')!=event_hash
                or receipt.get('trace_sha256')!=item['trace_sha256_expected']):
            raise ValueError('LocalFirst source or trace identity changed: '+rid)
        predictions[rid]={'receipt_sha256':marker_hash,'events_sha256':event_hash}
    if len(predictions)!=50:raise ValueError('Expected 50 LocalFirst predictions')
    return {'native':native,'five_core_complete_sha256':sha_file(complete_path),
            'five_core_events':predictions}


def verify_output(output,before,inputs):
    output=Path(output);summary_path=output/'summary.json'
    if summary_path.is_symlink() or not summary_path.is_file():raise ValueError('Result summary missing')
    summary=read_json(summary_path)
    ids=set(inputs['native']['requests']);splits=split_ids(ids)
    if (summary.get('passed') is not True or summary.get('requests')!=50
            or summary.get('capacity')!=320 or tuple(summary.get('policies',()))!=POLICIES
            or summary.get('request_split_seed')!=17 or summary.get('request_split')!=splits
            or summary.get('five_core_complete_sha256')!=inputs['five_core_complete_sha256']
            or summary.get('five_core_events')!=inputs['five_core_events']):
        raise ValueError('Result identity, request split or prediction hashes differ')
    for key in ('collection_complete_sha256','prediction_complete_sha256','prediction_index_sha256',
                'requests_sha256','collection_identity','prediction_identity'):
        if summary.get('source',{}).get(key)!=inputs['native'][key]:raise ValueError('Native input differs: '+key)
    recorded=summary.get('source_code_sha256',{})
    expected=('rank6_admission_replay.py','cache_trace_analysis.py','cache_replacement_exploration_v1.py',
              'cache_first_ranked_simulator_v3.py','cache_first_filter_simulator_v2.py','cache_policy_simulator.py')
    if set(recorded)!={str(PROJECT/'moe_am'/x) for x in expected}:
        raise ValueError('Result source manifest differs')
    for name in expected:
        if recorded[str(PROJECT/'moe_am'/name)]!=before['moe_am/'+name]:raise ValueError('Result source SHA differs')
    outputs=summary.get('outputs_sha256',{})
    if set(outputs)!={'request_metrics.csv','request_layer_metrics.csv','paired_comparisons.csv'}:
        raise ValueError('Output manifest differs')
    for name,digest in outputs.items():
        path=output/name
        if path.is_symlink() or not path.is_file() or sha_file(path)!=digest:
            raise ValueError('Output SHA differs: '+name)
    def read(name):
        with (output/name).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
    rows=read('request_metrics.csv');layers=read('request_layer_metrics.csv');paired=read('paired_comparisons.csv')
    row_keys={(x['request_id'],x['policy']) for x in rows}
    layer_keys={(x['request_id'],x['policy'],int(x['layer'])) for x in layers}
    expected_rows={(rid,policy) for rid in ids for policy in POLICIES}
    expected_layers={(rid,policy,layer) for rid in ids for policy in POLICIES for layer in NATIVE_LAYERS}
    if len(rows)!=len(expected_rows) or row_keys!=expected_rows:
        raise ValueError('Request policy coverage differs')
    if len(layers)!=len(expected_layers) or layer_keys!=expected_layers:
        raise ValueError('Request layer coverage differs')
    if any(row['split']!=splits[row['request_id']] for row in rows+layers):
        raise ValueError('Request split column differs')
    expected_pairs={(split,cache+'_skip_rank6',cache+'_prefetch_1',metric)
        for split in ('exploration','confirmation','all') for cache in ('lru','segmented_192')
        for metric in ('demand_misses','prefetch_loads','total_loads','wrong_target_prefetch_loads',
                       'prefetch_evictions','trigger_evicted_current_demand','correct_prefetch_survived_to_demand')}
    actual_pairs={(r['split'],r['policy'],r['baseline'],r['metric']) for r in paired}
    if len(paired)!=len(expected_pairs) or actual_pairs!=expected_pairs:
        raise ValueError('Paired result coverage differs')
    return {'summary_sha256':sha_file(summary_path),'outputs_sha256':outputs,
            'request_rows':len(rows),'layer_rows':len(layers),'paired_rows':len(paired)}


def main():
    if OUTPUT.exists() or OUTPUT.with_name(OUTPUT.name+'.partial').exists():
        raise FileExistsError('Preserve existing and partial replay')
    if (EXECUTION/'complete.json').exists():raise FileExistsError('Preserve prior receipt')
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if OUTPUT.exists() or OUTPUT.with_name(OUTPUT.name+'.partial').exists() or (EXECUTION/'complete.json').exists():
            raise FileExistsError('Preserve prior or partial result after lock acquisition')
        before=source_hashes();inputs=input_manifest();v2_budget(16<<20,limit_bytes=24<<30)
        with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION) as monitor:
            configure(monitor,BASE,MODEL)
            tests=retry_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],
                                  gpu=False,label='rank6-admission-cpu-contracts')
            log=tests/'worker.log';text=log.read_text()
            if TEST_COUNT<1 or f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
                raise RuntimeError('Fixed-image contracts failed or skipped')
            if before!=source_hashes() or inputs!=input_manifest():
                raise RuntimeError('Source or input changed during CPU contracts')
            v2_budget(16<<20,limit_bytes=24<<30)
            attempt=retry_container(monitor,['python','-m','moe_am.rank6_admission_replay',
                '--output',str(OUTPUT)],gpu=False,label='rank6-admission-replay')
            if before!=source_hashes() or inputs!=input_manifest():
                raise RuntimeError('Source or input changed during CPU replay')
            v2_budget(0,limit_bytes=24<<30)
            audit=verify_output(OUTPUT,before,inputs)
            atomic_json(EXECUTION/'complete.json',{'passed':True,'completed_at':now(),
                'source_sha256':before,'input_manifest':inputs,'test_count':TEST_COUNT,
                'test_log_sha256':sha_file(log),'test_attempt':str(tests),'analysis_attempt':str(attempt),
                'scope_note':'CPU no-prefill saved-trace counterfactual; no GPU, latency, throughput or 13GB guarantee',
                'selection_note':'rank6 rule followed inspection of five requests; fixed halves are not blind',**audit})

if __name__=='__main__':main()
