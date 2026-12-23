"""One-shot guarded CPU launcher for the committed rank6 timing analysis."""
from pathlib import Path
import math

from .common import atomic_json, now, read_json, sha_file
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor, budget, check_stage, check_worker_receipt, verify
from .rank6_admission_analysis import ROOT, STAGE, POLICIES
from .rank6_admission_analysis_tests import EXECUTION as TEST_EXECUTION, TEST_COUNT, sources

EXECUTION=Path('/opt/moe/data/execution/rank6_admission_analysis_run_v1')
TEST_RECEIPT=TEST_EXECUTION/'tests/complete.json'
OUTPUT=ROOT/STAGE/'independent_analysis.json'
LAUNCHER=Path(__file__).resolve()


def verify_test_receipt():
    project,names=sources();receipt=read_json(TEST_RECEIPT)
    if (receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or receipt.get('test_count')!=TEST_COUNT):
        raise ValueError('Fixed-image rank6 analyzer tests have not passed')
    hashes=receipt.get('source_sha256')
    if not isinstance(hashes,dict) or set(hashes)!={str(project/name) for name in names}:
        raise ValueError('Rank6 analyzer CPU-tested source set differs')
    for path,digest in hashes.items():
        if sha_file(Path(path))!=digest:raise ValueError('Rank6 analyzer source changed: '+path)
    attempt=Path(receipt['attempt']);terminal=read_json(attempt/'complete.json')
    if (terminal.get('passed') is not True or terminal.get('GPU') is not False
            or sha_file(attempt/'worker.log')!=receipt.get('worker_log_sha256')):
        raise ValueError('Rank6 analyzer CPU attempt or log differs')
    return project,receipt


def validate_analysis(report,record,summary_sha,source_sha):
    from .rank6_admission_timing import schedule
    if (report.get('identity')!=record['identity']
            or report.get('timing_config_sha256')!=sha_file(ROOT/'run_config.json')
            or report.get('formal_summary_sha256')!=summary_sha
            or report.get('frozen_timing_source_sha256')!=source_sha):
        raise ValueError('Rank6 analysis is not bound to the frozen timing run')
    coverage=report.get('memory_coverage',{});audits=report.get('per_trial_memory_audits');policies=report.get('policies')
    if (coverage.get('trial_count')!=40 or not isinstance(audits,list) or len(audits)!=40
            or not isinstance(policies,dict) or set(policies)!=set(POLICIES)
            or any(policies[p].get('trials')!=20 for p in POLICIES)):
        raise ValueError('Rank6 analysis lacks exact 40-trial/two-policy coverage')
    setup=read_json(ROOT/STAGE/'setup.json');ids=[]
    for job in setup['schedule']:
        if job['request_id'] not in ids:ids.append(job['request_id'])
    jobs=schedule(ids,list(POLICIES),rounds=4,seed=17)
    if setup['schedule']!=jobs or [row.get('job') for row in audits]!=jobs:
        raise ValueError('Memory audits do not match all frozen requests and rounds')
    for row in audits:
        if not isinstance(row,dict):raise ValueError('Malformed per-trial memory audit')
        for field in ('device_sample_count','process_sample_count'):
            if type(row.get(field)) is not int or row[field]<1:raise ValueError('Missing memory samples')
        for field in ('max_device_sample_gap_ms','max_process_sample_gap_ms','interval_ms'):
            value=row.get(field)
            if type(value) not in (int,float) or not math.isfinite(value) or value<0:
                raise ValueError('Invalid memory sample timing')
    if (coverage.get('minimum_device_samples')!=min(x['device_sample_count'] for x in audits)
            or coverage.get('minimum_process_samples')!=min(x['process_sample_count'] for x in audits)
            or coverage.get('max_device_sample_gap_ms')!=max(x['max_device_sample_gap_ms'] for x in audits)
            or coverage.get('max_process_sample_gap_ms')!=max(x['max_process_sample_gap_ms'] for x in audits)):
        raise ValueError('Rank6 memory summary differs from per-trial audits')


def main():
    if OUTPUT.exists() or (EXECUTION/'complete.json').exists():
        raise FileExistsError('Existing analysis or receipt requires inspection; refusing overwrite')
    project,tests=verify_test_receipt();record=read_json(ROOT/'run_config.json');verify(record,ROOT)
    if not check_stage(ROOT,STAGE,record['identity']):raise ValueError('Rank6 formal timing stage is incomplete')
    worker_receipt=check_worker_receipt(ROOT,STAGE,record['identity']);summary_path=ROOT/STAGE/'summary.json'
    summary=read_json(summary_path)
    if summary.get('scope_tag')!='formal_full_requests' or summary.get('trial_count')!=40:
        raise ValueError('Expected 40 rank6 formal timing trials')
    fixed={'test_receipt':sha_file(TEST_RECEIPT),'formal_worker_receipt':sha_file(worker_receipt),
           'formal_stage':sha_file(ROOT/'stages'/(STAGE+'.json')),'formal_summary':sha_file(summary_path),
           'run_config':sha_file(ROOT/'run_config.json'),'launcher':sha_file(LAUNCHER)}
    frozen_source=sha_file(ROOT/'source_snapshot/moe_am/rank6_admission_timing.py')
    budget(16<<20,execution=EXECUTION);EXECUTION.mkdir(parents=True,exist_ok=True)
    with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        attempt=run_container(monitor,['python','-m','moe_am.rank6_admission_analysis','run'],
                              gpu=False,label='rank6-admission-analysis')
        if read_json(attempt/'complete.json').get('passed') is not True:
            raise RuntimeError('Rank6 analysis container did not complete')
        verify_test_receipt();verify(record,ROOT);check_stage(ROOT,STAGE,record['identity'])
        if (sha_file(TEST_RECEIPT)!=fixed['test_receipt'] or sha_file(worker_receipt)!=fixed['formal_worker_receipt']
                or sha_file(ROOT/'stages'/(STAGE+'.json'))!=fixed['formal_stage']
                or sha_file(summary_path)!=fixed['formal_summary'] or sha_file(ROOT/'run_config.json')!=fixed['run_config']
                or sha_file(LAUNCHER)!=fixed['launcher']):
            raise ValueError('Frozen rank6 inputs or launcher changed during analysis')
        report=read_json(OUTPUT);validate_analysis(report,record,fixed['formal_summary'],frozen_source)
        atomic_json(EXECUTION/'complete.json',{'passed':True,'completed_at':now(),'gpu_requested':False,
            'identity':record['identity'],'trial_count':40,'output_path':str(OUTPUT),'output_sha256':sha_file(OUTPUT),
            'inputs_sha256':fixed,'analyzer_sha256':tests['source_sha256'][str(project/'moe_am/rank6_admission_analysis.py')],
            'attempt':str(attempt),'attempt_receipt_sha256':sha_file(attempt/'complete.json'),
            'worker_log_sha256':sha_file(attempt/'worker.log')})


if __name__=='__main__':main()
