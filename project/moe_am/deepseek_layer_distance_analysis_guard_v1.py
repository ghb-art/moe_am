"""Explicit CPU-only fixed-image contracts and guarded v3 analysis launcher.

Nothing executes on import. `tests` runs the fixed-image contracts; `run`
requires their receipt plus the complete 45-trial formal stage. Neither
command launches a GPU container. Never overwrite prior analyses or receipts.
"""
import argparse
import fcntl
from pathlib import Path

from . import deepseek_layer_distance_analysis_v3 as analysis
from . import deepseek_layer_distance_load_analysis_v1 as loads
from .common import atomic_json,now,read_json,sha_file
from .deepseek_layer_distance_analysis_v3_tests import sources as old_sources
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor,budget,check_stage,check_worker_receipt,verify

ROOT=analysis.ROOT
STAGE=analysis.STAGE
EXECUTION=Path('/opt/moe/data/execution/deepseek_layer_distance_analysis_guard_v1')
TEST_RECEIPT=EXECUTION/'tests/complete.json'
PRIMARY=ROOT/STAGE/'independent_analysis.json'
PAIRED=loads.OUTPUT
TEST_COUNT=29
CONTRACTS=('tests.test_deepseek_layer_distance_analysis_v3',
    'tests.test_deepseek_13gb_lru_timing_analysis_v4',
    'tests.test_deepseek_layer_distance_load_analysis_v1',
    'tests.test_deepseek_layer_distance_analysis_guard_v1')


def sources():
    project,old=old_sources()
    names=tuple(sorted(set(old)|{'moe_am/deepseek_layer_distance_load_analysis_v1.py',
        'moe_am/deepseek_layer_distance_analysis_bundle_v1.py',
        'moe_am/deepseek_layer_distance_analysis_guard_v1.py',
        'tests/test_deepseek_layer_distance_load_analysis_v1.py',
        'tests/test_deepseek_layer_distance_analysis_guard_v1.py'}))
    return project,names


def hashes():
    project,names=sources();return {str(project/name):sha_file(project/name) for name in names}


def run_tests():
    if TEST_RECEIPT.exists():raise FileExistsError('Preserve existing analysis test receipt')
    TEST_RECEIPT.parent.mkdir(parents=True,exist_ok=True);before=hashes()
    with BudgetMonitor(directory=EXECUTION/'tests/guard',execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        attempt=run_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],gpu=False,
                              label='layer-distance-analysis-contracts')
        log=attempt/'worker.log';text=log.read_text()
        if f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
            raise RuntimeError('Fixed-image analysis contracts failed or skipped')
        if before!=hashes():raise RuntimeError('Frozen analysis source changed during tests')
        atomic_json(TEST_RECEIPT,{'passed':True,'gpu_requested':False,'completed_at':now(),
            'test_count':TEST_COUNT,'source_sha256':before,'attempt':str(attempt),'worker_log_sha256':sha_file(log)})


def verify_test_receipt():
    if TEST_RECEIPT.is_symlink() or not TEST_RECEIPT.is_file():raise ValueError('Missing analysis test receipt')
    result=read_json(TEST_RECEIPT)
    if (result.get('passed') is not True or result.get('gpu_requested') is not False
            or result.get('test_count')!=TEST_COUNT or result.get('source_sha256')!=hashes()):
        raise ValueError('Analysis test receipt/source inventory differs')
    attempt=Path(result['attempt']);log=attempt/'worker.log';terminal=read_json(attempt/'complete.json')
    if (log.is_symlink() or not log.is_file() or sha_file(log)!=result.get('worker_log_sha256')
            or terminal.get('passed') is not True or terminal.get('GPU') is not False):
        raise ValueError('Analysis test attempt/log is not verified CPU-only')
    return result


def validate_reports(primary,paired,record,summary_sha,source_sha,config_sha,primary_sha):
    if (primary.get('identity')!=record['identity'] or primary.get('formal_summary_sha256')!=summary_sha
            or primary.get('timing_config_sha256')!=config_sha
            or primary.get('frozen_timing_source_sha256')!=source_sha
            or primary.get('memory_coverage',{}).get('trial_count')!=45
            or set(primary.get('policies',{}))!=set(analysis.POLICIES)
            or any(primary['policies'][p].get('trials')!=15 for p in analysis.POLICIES)
            or len(primary.get('per_trial_memory_audits',[]))!=45):
        raise ValueError('Primary timing report identity or coverage differs')
    if (paired.get('identity')!=record['identity'] or paired.get('formal_summary_sha256')!=summary_sha
            or paired.get('run_config_sha256')!=config_sha or paired.get('primary_analysis_sha256')!=primary_sha
            or paired.get('requests')!=5 or paired.get('trials')!=45
            or len(paired.get('per_request',[]))!=15 or len(paired.get('contrasts',[]))!=15
            or set(paired.get('policy_mean_loads_per_request',{}))!=set(analysis.POLICIES)):
        raise ValueError('Paired load report identity or coverage differs')
    attempts=primary.get('request_attempt_ids',{});seen=set()
    for row in paired['per_request']:
        key=(row.get('request_id'),row.get('policy'))
        if key in seen or row.get('attempt_id')!=attempts.get(key[0]) or len(row.get('rounds',[]))!=3:
            raise ValueError('Paired load report request/attempt identity differs')
        seen.add(key)
    if len(attempts)!=5 or seen!={(rid,p) for rid in attempts for p in analysis.POLICIES}:
        raise ValueError('Paired load request coverage differs')
    keys={(x.get('left'),x.get('right'),x.get('metric')) for x in paired['contrasts']}
    if keys!={(a,b,m) for a,b in loads.CONTRASTS for m in loads.METRICS}:
        raise ValueError('Paired load contrast coverage differs')
    return True


def run_analysis():
    if PRIMARY.exists() or PAIRED.exists() or (EXECUTION/'complete.json').exists():
        raise FileExistsError('Preserve existing or partial analysis output')
    tests=verify_test_receipt();record=read_json(ROOT/'run_config.json');verify(record,ROOT)
    if not check_stage(ROOT,STAGE,record['identity']):raise ValueError('Formal 45-trial stage incomplete')
    receipt=check_worker_receipt(ROOT,STAGE,record['identity']);summary_path=ROOT/STAGE/'summary.json'
    summary=read_json(summary_path)
    if summary.get('scope_tag')!='formal_full_requests' or summary.get('trial_count')!=45:
        raise ValueError('Expected completed 45-trial formal stage')
    paths={'test_receipt':TEST_RECEIPT,'formal_worker_receipt':receipt,'formal_stage':ROOT/'stages'/(STAGE+'.json'),
           'formal_summary':summary_path,'run_config':ROOT/'run_config.json','launcher':Path(__file__).resolve()}
    fixed={name:sha_file(path) for name,path in paths.items()};source=ROOT/'source_snapshot/moe_am/deepseek_layer_distance_timing_v3.py'
    source_sha=sha_file(source);budget(16<<20,execution=EXECUTION);EXECUTION.mkdir(parents=True,exist_ok=True)
    with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        attempt=run_container(monitor,['python','-m','moe_am.deepseek_layer_distance_analysis_bundle_v1'],
                              gpu=False,label='layer-distance-paired-analysis')
        if read_json(attempt/'complete.json').get('passed') is not True:
            raise RuntimeError('Analysis worker did not complete')
        verify_test_receipt();verify(record,ROOT)
        if not check_stage(ROOT,STAGE,record['identity']) or fixed!={k:sha_file(p) for k,p in paths.items()}:
            raise ValueError('Frozen timing inputs or launcher changed')
        primary=read_json(PRIMARY);paired=read_json(PAIRED)
        validate_reports(primary,paired,record,fixed['formal_summary'],source_sha,fixed['run_config'],sha_file(PRIMARY))
        atomic_json(EXECUTION/'complete.json',{'passed':True,'completed_at':now(),'gpu_requested':False,
            'identity':record['identity'],'trial_count':45,'inputs_sha256':fixed,
            'analysis_sha256':sha_file(PRIMARY),'analysis_path':str(PRIMARY),
            'paired_load_sha256':sha_file(PAIRED),'paired_load_path':str(PAIRED),
            'source_sha256':tests['source_sha256'],'attempt':str(attempt),
            'attempt_receipt_sha256':sha_file(attempt/'complete.json'),'worker_log_sha256':sha_file(attempt/'worker.log')})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('tests','run'));args=p.parse_args()
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (run_tests if args.command=='tests' else run_analysis)()


if __name__=='__main__':main()
