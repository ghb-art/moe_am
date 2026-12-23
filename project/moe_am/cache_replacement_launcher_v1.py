"""Guarded CPU-only 320-slot causal cache-replacement exploration.

Runs fixed-image contracts and then a first-prediction-only saved-trace replay.
No GPU is requested. The simulation assumes instant prediction and transfer;
it is neither an actual 13GB memory measurement nor an inference speed test.
"""
from __future__ import annotations

import json
from pathlib import Path

from .cache_trace_analysis import checked_relative
from .common import atomic_json, now, read_json, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor


BASE=Path('/opt/moe/data/results/cache_replacement_gsm8k_320_v1')
OUTPUT=BASE/'analysis'
EXECUTION=Path('/opt/moe/data/execution/cache_replacement_gsm8k_320_v1')
SOURCE=Path('/opt/moe/data/results/deepseek_history_prediction_v2')
PROJECT=Path('/opt/moe/project')
FILES=('moe_am/cache_trace_analysis.py','moe_am/cache_policy_simulator.py',
       'moe_am/cache_first_filter_simulator_v2.py','moe_am/cache_first_ranked_simulator_v3.py',
       'moe_am/cache_replacement_exploration_v1.py','moe_am/cache_replacement_launcher_v1.py',
       'moe_am/history_v2_budget.py','moe_am/history_common.py','moe_am/common.py',
       'moe_am/five_core_prepare.py','moe_am/guard.py','moe_am/joint_guard.py',
       'moe_am/history_prediction.py','moe_am/local_single_pipeline.py',
       'tests/test_cache_trace_analysis.py','tests/test_cache_policy_simulator.py',
       'tests/test_cache_first_filter_simulator_v2.py','tests/test_cache_first_ranked_simulator_v3.py',
       'tests/test_cache_replacement_exploration_v1.py')
CONTRACTS=('tests.test_cache_trace_analysis','tests.test_cache_policy_simulator',
           'tests.test_cache_first_filter_simulator_v2','tests.test_cache_first_ranked_simulator_v3',
           'tests.test_cache_replacement_exploration_v1')
TEST_COUNT=30
EXPECTED_POLICIES=('demand_lru',)+tuple(f'{cache}_prefetch_{k}' for cache in
    ('lru','segmented_192','segmented_240','aged_frequency_8','aged_frequency_16') for k in (1,2,3))
SUMMARY_SOURCES=('cache_replacement_exploration_v1.py','cache_first_ranked_simulator_v3.py',
    'cache_first_filter_simulator_v2.py','cache_policy_simulator.py','cache_trace_analysis.py')


def source_hashes():
    return {name:sha_file(PROJECT/name) for name in FILES}


def input_manifest():
    """Freeze receipts/index/metadata hashes and stat-bind the large inputs.

    The restricted replay independently verifies the full gzip and trace SHA.
    The lightweight host manifest is checked before and after, and does not
    claim a second bulk rehash of the large input files.
    """
    evaluation=SOURCE/'evaluation/gsm8k';index=evaluation/'events_index.jsonl'
    collect_path=SOURCE/'collect/complete.json';evaluation_path=evaluation/'complete.json'
    requests=SOURCE/'requests.jsonl';collect=read_json(collect_path);done=read_json(evaluation_path)
    if (collect.get('passed') is not True or done.get('passed') is not True or
            collect.get('requests_sha256')!=sha_file(requests) or
            done.get('output_sha256',{}).get('events_index.jsonl')!=sha_file(index)):
        raise ValueError('Frozen source receipts or top-level input SHA differ')
    with index.open(encoding='utf-8') as f:events=[json.loads(line) for line in f]
    metadata={}
    for path in sorted((SOURCE/'trace_metadata').glob('gsm8k_*.json')):
        if path.is_symlink():raise ValueError('Trace metadata is a symlink')
        value=read_json(path);rid=value.get('id')
        if (not isinstance(rid,str) or rid in metadata or value.get('passed') is not True or
                value.get('dataset')!='gsm8k' or
                value.get('identity',{}).get('sha256')!=collect['identity']['sha256']):
            raise ValueError('Invalid native trace metadata identity')
        metadata[rid]=(path,value)
    if len(events)!=50 or len(metadata)!=50 or {x.get('request_id') for x in events}!=set(metadata):
        raise ValueError('Expected exactly 50 matched GSM8K inputs')
    inputs={}
    for row in events:
        rid=row['request_id'];event=checked_relative(evaluation,row['file']);receipt=event.parent/'complete.json'
        meta_path,meta=metadata[rid];trace=checked_relative(SOURCE,meta['trace_path'])
        if receipt.is_symlink():raise ValueError('Prediction request receipt is a symlink')
        entry=read_json(receipt)
        if (done.get('request_commit_sha256',{}).get(event.parent.name)!=sha_file(receipt) or
                entry.get('passed') is not True or entry.get('identity')!=done['identity'] or
                entry.get('request_id')!=rid or entry.get('events_sha256')!=row.get('sha256')):
            raise ValueError('Per-request prediction receipt differs: '+rid)
        if not event.is_file() or not trace.is_file():raise FileNotFoundError('Missing trace or event: '+rid)
        def stat(path):
            s=path.stat();return {'device':s.st_dev,'inode':s.st_ino,'bytes':s.st_size,'mtime_ns':s.st_mtime_ns}
        inputs[rid]={'event_path':str(event),'event_sha256_expected':row['sha256'],
            'event_stat':stat(event),'event_receipt_sha256':sha_file(receipt),
            'trace_path':str(trace),'trace_sha256_expected':meta['trace_sha256'],
            'trace_stat':stat(trace),'trace_metadata_sha256':sha_file(meta_path)}
    return {'collection_complete_sha256':sha_file(collect_path),
        'prediction_complete_sha256':sha_file(evaluation_path),
        'prediction_index_sha256':sha_file(index),'requests_sha256':sha_file(requests),
        'collection_identity':collect['identity']['sha256'],'prediction_identity':done['identity'],
        'requests':inputs,'note':'Full event and trace SHA is validated during restricted CPU replay; this pre/post manifest rechecks receipts, metadata and stat identity, not a second bulk rehash.'}


def main():
    if OUTPUT.exists() or OUTPUT.with_name(OUTPUT.name+'.partial').exists():
        raise FileExistsError('Preserve existing and partial replay results')
    if (EXECUTION/'complete.json').exists():
        raise FileExistsError('Preserve existing completion receipt')
    EXECUTION.mkdir(parents=True,exist_ok=True)
    before=source_hashes();inputs_before=input_manifest()
    with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION) as monitor:
        configure(monitor,BASE,MODEL)
        tests=retry_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],
                              gpu=False,label='cache-replacement-320-contracts')
        log=tests/'worker.log';value=log.read_text()
        if f'Ran {TEST_COUNT} tests' not in value or '\nOK\n' not in value or 'skipped=' in value:
            raise RuntimeError('Fixed-image contracts failed or skipped')
        if before!=source_hashes() or inputs_before!=input_manifest():
            raise RuntimeError('Source or input manifest changed during fixed-image contracts')
        attempt=retry_container(monitor,['python','-m','moe_am.cache_replacement_exploration_v1',
            '--output',str(OUTPUT)],gpu=False,label='cache-replacement-320')
        if before!=source_hashes() or inputs_before!=input_manifest():
            raise RuntimeError('Source or input manifest changed during CPU replay')
        summary_path=OUTPUT/'summary.json'
        if not summary_path.is_file() or summary_path.is_symlink():
            raise RuntimeError('Replay summary missing or unsafe')
        summary=read_json(summary_path)
        if (summary.get('passed') is not True or summary.get('requests')!=50 or
                summary.get('capacity_experts')!=320 or summary.get('expert_payload_bytes')!=5_536_481_280 or
                tuple(summary.get('policies',()))!=EXPECTED_POLICIES):
            raise RuntimeError('Replay summary identity, capacity or 15 policy attempts differ')
        for key in ('collection_complete_sha256','prediction_complete_sha256','prediction_index_sha256',
                    'requests_sha256','collection_identity','prediction_identity'):
            if summary.get('source',{}).get(key)!=inputs_before[key]:
                raise RuntimeError('Replay input manifest differs: '+key)
        recorded=summary.get('source_code_sha256',{})
        for name in SUMMARY_SOURCES:
            if recorded.get(name)!=before['moe_am/'+name]:
                raise RuntimeError('Replay summary source hash differs: '+name)
        outputs=summary.get('outputs_sha256',{})
        if set(outputs)!={'request_metrics.csv','request_layer_metrics.csv','paired_comparisons.csv'}:
            raise RuntimeError('Replay output manifest incomplete')
        for name,digest in outputs.items():
            path=OUTPUT/name
            if path.is_symlink() or not path.is_file() or sha_file(path)!=digest:
                raise RuntimeError('Replay output SHA mismatch: '+name)
        atomic_json(EXECUTION/'complete.json',{'passed':True,'at':now(),
            'source_sha256':before,'input_manifest':inputs_before,'test_count':TEST_COUNT,
            'test_log_sha256':sha_file(log),'summary_sha256':sha_file(summary_path),
            'outputs_sha256':outputs,'test_attempt':str(tests),'analysis_attempt':str(attempt),
            'scope':'first-prediction-only CPU trace replay with instantaneous availability, 15 fixed attempts and one demand-only baseline; no actual inference/speedup',
            'expert_slots':320,'expert_payload_bytes':5_536_481_280,
            'not_a_verified_13GB_model_allocation':True})


if __name__=='__main__':main()
