"""One-shot guarded CPU launcher for the completed paired-overlap independent analysis.

Does not run on import. The sole scientific output is the analyzer's new
independent_analysis.json; all previously committed timing files remain intact.
An interrupted run is deliberately not auto-retried or overwritten.
"""
from pathlib import Path
import math

from .common import atomic_json, now, read_json, sha_file
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor, budget, check_stage, check_worker_receipt, verify
from .deepseek_13gb_demand_overlap_timing import ROOT, STAGE, POLICIES, schedule
from .deepseek_13gb_demand_overlap_analysis_tests import EXECUTION as TEST_EXECUTION, NAMES, PROJECT

EXECUTION = Path('/opt/moe/data/execution/deepseek_13gb_demand_overlap_analysis_run_v1')
TEST_RECEIPT = TEST_EXECUTION / 'tests/complete.json'
OUTPUT = ROOT / STAGE / 'independent_analysis.json'
LAUNCHER = Path(__file__).resolve()


def verify_test_receipt(path=TEST_RECEIPT):
    receipt = read_json(path)
    if receipt.get('passed') is not True or receipt.get('gpu_requested') is not False or receipt.get('test_count') != 8:
        raise ValueError('Fixed-image CPU analyzer contracts have not passed')
    sources = receipt.get('source_sha256')
    expected_names = {str(PROJECT / name) for name in NAMES}
    if not isinstance(sources, dict) or set(sources) != expected_names:
        raise ValueError('CPU contract source set differs')
    for name, digest in sources.items():
        if sha_file(Path(name)) != digest:
            raise ValueError('CPU-tested source changed: ' + name)
    attempt = Path(receipt['attempt'])
    terminal = read_json(attempt / 'complete.json')
    if terminal.get('passed') is not True or terminal.get('GPU') is not False:
        raise ValueError('Analyzer CPU contract container receipt differs')
    if sha_file(attempt / 'worker.log') != receipt.get('worker_log_sha256'):
        raise ValueError('Analyzer CPU contract log SHA differs')
    return receipt


def validate_analysis(report, record, summary_sha, source_sha):
    if (report.get('identity') != record['identity']
            or report.get('timing_config_sha256') != sha_file(ROOT / 'run_config.json')
            or report.get('formal_summary_sha256') != summary_sha
            or report.get('frozen_timing_source_sha256') != source_sha):
        raise ValueError('Analysis is not bound to the frozen timing identity')
    coverage = report.get('memory_coverage', {})
    audits = report.get('per_trial_memory_audits')
    policies = report.get('policies')
    if (coverage.get('trial_count') != 40 or not isinstance(audits, list) or len(audits) != 40
            or not isinstance(policies, dict) or set(policies) != set(POLICIES)
            or any(policies[p].get('trials') != 20 for p in POLICIES)):
        raise ValueError('Analysis lacks exact 40-trial/two-policy coverage')
    setup=read_json(ROOT / STAGE / 'setup.json')
    ids=[]
    for job in setup['schedule']:
        if job['request_id'] not in ids: ids.append(job['request_id'])
    jobs=schedule(ids,list(POLICIES),rounds=4,seed=17)
    if jobs!=setup['schedule'] or [x.get('job') for x in audits]!=jobs:
        raise ValueError('Per-trial memory audits do not match the frozen request schedule')
    for row in audits:
        if not isinstance(row, dict):
            raise ValueError('Malformed per-trial memory audit')
        for field in ('device_sample_count', 'process_sample_count'):
            if type(row.get(field)) is not int or row[field] < 1:
                raise ValueError('A trial lacks memory samples')
        for field in ('max_device_sample_gap_ms', 'max_process_sample_gap_ms', 'interval_ms'):
            value = row.get(field)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError('A trial has invalid memory sample timing')
    if (coverage.get('minimum_device_samples') != min(x['device_sample_count'] for x in audits)
            or coverage.get('minimum_process_samples') != min(x['process_sample_count'] for x in audits)
            or coverage.get('max_device_sample_gap_ms') != max(x['max_device_sample_gap_ms'] for x in audits)
            or coverage.get('max_process_sample_gap_ms') != max(x['max_process_sample_gap_ms'] for x in audits)):
        raise ValueError('Memory coverage summary differs from trial audits')


def main():
    if OUTPUT.exists() or (EXECUTION / 'complete.json').exists():
        raise FileExistsError('Prior analysis or receipt exists; inspect it rather than overwrite')
    tests = verify_test_receipt()
    record = read_json(ROOT / 'run_config.json')
    verify(record, ROOT)
    if not check_stage(ROOT, STAGE, record['identity']):
        raise ValueError('The formal timing stage is incomplete')
    worker_receipt = check_worker_receipt(ROOT, STAGE, record['identity'])
    formal_summary = ROOT / STAGE / 'summary.json'
    summary = read_json(formal_summary)
    if summary.get('trial_count') != 40 or summary.get('scope_tag') != 'formal_full_requests':
        raise ValueError('Expected 40 formal trials')
    fixed = {'test_receipt': sha_file(TEST_RECEIPT), 'formal_worker_receipt': sha_file(worker_receipt),
             'formal_stage': sha_file(ROOT / 'stages' / (STAGE + '.json')),
             'formal_summary': sha_file(formal_summary), 'run_config': sha_file(ROOT / 'run_config.json'),
             'launcher': sha_file(LAUNCHER)}
    frozen_source = sha_file(ROOT / 'source_snapshot/moe_am/deepseek_13gb_demand_overlap_timing.py')
    budget(16 << 20, execution=EXECUTION)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with BudgetMonitor(directory=EXECUTION / 'guard', execution=EXECUTION) as monitor:
        configure(monitor, ROOT, MODEL)
        attempt = run_container(monitor, ['python', '-m', 'moe_am.deepseek_13gb_demand_overlap_analysis', 'run'],
                                gpu=False, label='paired-overlap-analysis')
        if read_json(attempt / 'complete.json').get('passed') is not True:
            raise RuntimeError('Analysis container did not complete')
        verify_test_receipt()
        verify(record, ROOT)
        check_stage(ROOT, STAGE, record['identity'])
        if (sha_file(TEST_RECEIPT) != fixed['test_receipt'] or sha_file(worker_receipt) != fixed['formal_worker_receipt']
                or sha_file(ROOT / 'stages' / (STAGE + '.json')) != fixed['formal_stage']
                or sha_file(formal_summary) != fixed['formal_summary']
                or sha_file(ROOT / 'run_config.json') != fixed['run_config'] or sha_file(LAUNCHER) != fixed['launcher']):
            raise ValueError('Frozen inputs or launcher changed during analysis')
        report = read_json(OUTPUT)
        validate_analysis(report, record, fixed['formal_summary'], frozen_source)
        atomic_json(EXECUTION / 'complete.json', {
            'passed': True, 'completed_at': now(), 'gpu_requested': False,
            'identity': record['identity'], 'trial_count': 40,
            'output_path': str(OUTPUT), 'output_sha256': sha_file(OUTPUT),
            'inputs_sha256': fixed, 'analyzer_sha256': tests['source_sha256'][str(PROJECT / 'moe_am/deepseek_13gb_demand_overlap_analysis.py')],
            'attempt': str(attempt), 'attempt_receipt_sha256': sha_file(attempt / 'complete.json'),
            'worker_log_sha256': sha_file(attempt / 'worker.log')})


if __name__ == '__main__':
    main()
