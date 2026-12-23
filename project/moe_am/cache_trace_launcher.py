"""Guarded CPU-only trace characterization; no model inference or GPU access."""
from pathlib import Path
from .common import atomic_json, now, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor

OUTPUT = Path('/opt/moe/data/results/cache_trace_gsm8k_lru_v1/analysis')
EXECUTION = Path('/opt/moe/data/execution/cache_trace_gsm8k_lru_v1')
ROOT = Path('/opt/moe/project')
FILES = ('moe_am/cache_trace_analysis.py', 'moe_am/cache_trace_launcher.py',
         'tests/test_cache_trace_analysis.py')


def main():
    if OUTPUT.exists():
        raise FileExistsError('Refusing to overwrite an existing trace analysis')
    EXECUTION.mkdir(parents=True, exist_ok=True)
    before = {name: sha_file(ROOT/name) for name in FILES}
    with BudgetMonitor(directory=EXECUTION/'guard', execution=EXECUTION) as monitor:
        configure(monitor, OUTPUT.parent, MODEL)
        tests = retry_container(monitor, ['python', '-m', 'unittest',
            'tests.test_cache_trace_analysis', '-v'], gpu=False, label='cache-trace-contracts')
        test_log = tests/'worker.log'
        result = test_log.read_text()
        if 'Ran 6 tests' not in result or '\nOK\n' not in result or 'skipped=' in result:
            raise RuntimeError('Cache trace contracts did not all pass')
        if before != {name: sha_file(ROOT/name) for name in FILES}:
            raise RuntimeError('Source changed during contracts')
        attempt = retry_container(monitor, ['python', '-m', 'moe_am.cache_trace_analysis',
            '--output', str(OUTPUT), '--expert-slots', '512'],
            gpu=False, label='cache-trace-gsm8k-lru')
        if before != {name: sha_file(ROOT/name) for name in FILES}:
            raise RuntimeError('Source changed during trace analysis')
        summary = OUTPUT/'summary.json'
        if not summary.is_file():
            raise RuntimeError('Trace analysis did not produce a summary')
        atomic_json(EXECUTION/'complete.json', {'passed': True, 'at': now(),
            'scope': 'CPU-only trace characterization; not a GPU inference benchmark',
            'slots': 512, 'slots_are_not_a_verified_13GB_allocation': True,
            'source_sha256': before, 'summary_sha256': sha_file(summary),
            'test_log_sha256': sha_file(test_log), 'test_attempt': str(tests),
            'analysis_attempt': str(attempt)})


if __name__ == '__main__':
    main()
