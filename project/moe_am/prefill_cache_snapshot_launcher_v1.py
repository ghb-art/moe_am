"""Explicit guarded tests, prefill-only GPU capture and CPU replay launcher.

Inert on import. No automatic retry or overwrite. `capture` requires a fresh
fixed-image CPU contract receipt and the committed original v3 timing stage.
The user/operator decides when to launch the GPU command.
"""
import argparse
import fcntl
import hashlib
from pathlib import Path

from .common import atomic_json,now,read_json,sha_file
from .deepseek_layer_distance_timing_v3 import ROOT as TIMING_ROOT,STAGE as TIMING_STAGE
from .deepseek_layer_distance_timing_v3_tests import NAMES as BASE,PROJECT
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor,budget,check_stage,check_worker_receipt,verify
from .prefill_cache_snapshot_capture_v1 import ROOT,STAGE,POLICIES

EXECUTION=Path('/opt/moe/data/execution/prefill_cache_snapshot_v1')
TEST_RECEIPT=EXECUTION/'tests/complete.json'
FILES=tuple(sorted(set(BASE)|{'moe_am/prefill_cache_snapshot_v1.py',
    'moe_am/prefill_cache_snapshot_capture_v1.py','moe_am/prefill_cache_snapshot_replay_v1.py',
    'moe_am/prefill_cache_snapshot_launcher_v1.py','moe_am/cache_order_diagnostic_v1.py',
    'moe_am/cache_layer_distance_exploration_v1.py','moe_am/cache_capacity_exploration_v1.py',
    'moe_am/cache_replacement_launcher_v1.py','tests/test_prefill_cache_snapshot_v1.py',
    'tests/test_prefill_cache_snapshot_replay_v1.py','tests/test_prefill_cache_snapshot_launcher_v1.py',
    'tests/test_cache_order_diagnostic_v1.py'}))
CONTRACTS=('tests.test_prefill_cache_snapshot_v1','tests.test_cache_order_diagnostic_v1',
           'tests.test_prefill_cache_snapshot_replay_v1','tests.test_prefill_cache_snapshot_launcher_v1')
TEST_COUNT=14


def hashes():return {str(PROJECT/name):sha_file(PROJECT/name) for name in FILES}


def tests():
    if TEST_RECEIPT.exists():raise FileExistsError('Preserve prior fixed-image test receipt')
    TEST_RECEIPT.parent.mkdir(parents=True,exist_ok=True);before=hashes()
    with BudgetMonitor(directory=EXECUTION/'tests/guard',execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        attempt=run_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],gpu=False,label='prefill-snapshot-contracts')
        log=attempt/'worker.log';text=log.read_text()
        if f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
            raise RuntimeError('Prefill snapshot fixed-image contracts failed or skipped')
        if before!=hashes():raise RuntimeError('Snapshot source changed during tests')
        atomic_json(TEST_RECEIPT,{'passed':True,'gpu_requested':False,'completed_at':now(),
            'test_count':TEST_COUNT,'attempt':str(attempt),'worker_log_sha256':sha_file(log),'source_sha256':before})


def verify_tests():
    if TEST_RECEIPT.is_symlink() or not TEST_RECEIPT.is_file():raise ValueError('Missing fixed-image snapshot receipt')
    receipt=read_json(TEST_RECEIPT)
    if (receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or receipt.get('test_count')!=TEST_COUNT or receipt.get('source_sha256')!=hashes()):
        raise ValueError('Snapshot fixed-image contract/source differs')
    attempt=Path(receipt['attempt']);log=attempt/'worker.log';status=read_json(attempt/'complete.json')
    if (not log.is_file() or log.is_symlink() or sha_file(log)!=receipt.get('worker_log_sha256')
            or status.get('passed') is not True or status.get('GPU') is not False):
        raise ValueError('Snapshot CPU contract attempt differs')
    return receipt


def prior():
    path=TIMING_ROOT/'run_config.json';record=read_json(path);verify(record,TIMING_ROOT)
    if not check_stage(TIMING_ROOT,TIMING_STAGE,record['identity']):raise ValueError('Original formal timing is incomplete')
    receipt=check_worker_receipt(TIMING_ROOT,TIMING_STAGE,record['identity'])
    from .deepseek_layer_distance_timing_v3 import MANIFEST
    manifest=read_json(MANIFEST);ids=manifest.get('timing_request_ids')
    if not isinstance(ids,list) or len(ids)!=5 or len(set(ids))!=5:raise ValueError('Expected fixed five requests')
    return record,ids,sha_file(path),sha_file(receipt)


def capture():
    if ((ROOT/STAGE).exists() or (ROOT/'receipts'/(STAGE+'.json')).exists()
            or (EXECUTION/'capture_started.json').exists()):
        raise FileExistsError('Preserve existing or partial snapshot capture')
    test_receipt=verify_tests();record,ids,config_sha,receipt_sha=prior()
    before=hashes();fixed={'test_sha256':sha_file(TEST_RECEIPT),'timing_config_sha256':config_sha,
                           'timing_receipt_sha256':receipt_sha}
    budget(64<<20,execution=EXECUTION)
    with BudgetMonitor(directory=EXECUTION/'capture_guard',execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        job={'stage':STAGE,'gpu':True,'lease_path':str(monitor.path),'output_dir':str(ROOT),
             'execution_dir':str(EXECUTION),'model_path':str(MODEL)}
        # Use the same immutable revision constant, independent of optional config layout.
        from .local_single_pipeline import REVISION
        job.update(model_revision=REVISION,request_ids=ids,timing_config_sha256=config_sha,timing_receipt_sha256=receipt_sha)
        job_path=EXECUTION/'jobs/capture.json';atomic_json(job_path,job)
        atomic_json(EXECUTION/'capture_started.json',{'at':now(),'automatic_retry':False,'fixed':fixed})
        attempt=run_container(monitor,['python','-m','moe_am.prefill_cache_snapshot_capture_v1','--job',str(job_path)],
                              gpu=True,label='prefill-cache-snapshot-once')
        if hashes()!=before or sha_file(TEST_RECEIPT)!=fixed['test_sha256'] or prior()[2:]!=(config_sha,receipt_sha):
            raise RuntimeError('Snapshot sources or prior changed during capture')
        from .prefill_cache_snapshot_replay_v1 import load_capture
        summary,snapshots=load_capture()
        if (summary.get('source_timing_identity')!=record['identity'] or
                set(snapshots)!={(rid,p) for rid in ids for p in POLICIES}):
            raise ValueError('Captured snapshot coverage differs')
        path=ROOT/'receipts'/(STAGE+'.json')
        atomic_json(EXECUTION/'capture_complete.json',{'passed':True,'completed_at':now(),
            'source_sha256':before,'cpu_test_receipt_sha256':fixed['test_sha256'],'timing_config_sha256':config_sha,
            'timing_receipt_sha256':receipt_sha,'capture_receipt_sha256':sha_file(path),
            'summary_sha256':sha_file(ROOT/STAGE/'summary.json'),'requests':ids,'policies':list(POLICIES),
            'attempt':str(attempt),'attempt_receipt_sha256':sha_file(attempt/'complete.json'),
            'worker_log_sha256':sha_file(attempt/'worker.log'),'scope':'15 real prefill-only snapshots; no decode'})


def replay():
    from .prefill_cache_snapshot_replay_v1 import OUTPUT
    complete=EXECUTION/'capture_complete.json';receipt=ROOT/'receipts'/(STAGE+'.json')
    if (not complete.is_file() or complete.is_symlink() or OUTPUT.exists()
            or OUTPUT.with_name(OUTPUT.name+'.partial').exists() or (EXECUTION/'replay_complete.json').exists()):
        raise ValueError('Capture not committed or replay already exists')
    verify_tests();old=read_json(complete);record,ids,config_sha,receipt_sha=prior();before=hashes()
    if (old.get('passed') is not True or old.get('source_sha256')!=before or old.get('requests')!=ids
            or old.get('policies')!=list(POLICIES) or old.get('timing_config_sha256')!=config_sha
            or old.get('timing_receipt_sha256')!=receipt_sha or old.get('capture_receipt_sha256')!=sha_file(receipt)):
        raise ValueError('Capture receipt or frozen sources differ')
    budget(16<<20,execution=EXECUTION)
    with BudgetMonitor(directory=EXECUTION/'replay_guard',execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        attempt=run_container(monitor,['python','-m','moe_am.prefill_cache_snapshot_replay_v1'],
                              gpu=False,label='prefill-cache-snapshot-replay')
        if hashes()!=before or prior()[2:]!=(config_sha,receipt_sha) or sha_file(receipt)!=old['capture_receipt_sha256']:
            raise RuntimeError('Frozen inputs changed during CPU replay')
        report=read_json(OUTPUT/'summary.json');data=OUTPUT/'request_metrics.json'
        if (report.get('passed') is not True or report.get('requests')!=5 or report.get('policy_rows')!=15
                or report.get('ready_rows',-1)+report.get('unready_rows',-1)!=15
                or report.get('capture_receipt_sha256')!=sha_file(receipt)
                or report.get('outputs_sha256')!={'request_metrics.json':sha_file(data)}):
            raise ValueError('Prefill CPU replay output differs')
        atomic_json(EXECUTION/'replay_complete.json',{'passed':True,'completed_at':now(),'gpu_requested':False,
            'source_sha256':before,'capture_complete_sha256':sha_file(complete),'capture_receipt_sha256':sha_file(receipt),
            'summary_sha256':sha_file(OUTPUT/'summary.json'),'outputs_sha256':report['outputs_sha256'],
            'ready_rows':report['ready_rows'],'unready_rows':report['unready_rows'],
            'attempt':str(attempt),'attempt_receipt_sha256':sha_file(attempt/'complete.json'),
            'worker_log_sha256':sha_file(attempt/'worker.log'),'scope':'CPU ideal-ready metadata replay, no speed or exact-timing claim'})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('tests','capture','replay'));args=p.parse_args()
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        {'tests':tests,'capture':capture,'replay':replay}[args.command]()


if __name__=='__main__':main()
