"""Guarded CPU-only cache-policy counterfactual on existing routing traces."""
from pathlib import Path
from .common import atomic_json, now, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor

BASE = Path('/opt/moe/data/results/cache_policy_gsm8k_512_v1')
OUTPUT = BASE/'analysis'
EXECUTION = Path('/opt/moe/data/execution/cache_policy_gsm8k_512_v1')
ROOT = Path('/opt/moe/project')
FILES = ('moe_am/cache_trace_analysis.py', 'moe_am/cache_policy_simulator.py',
         'moe_am/cache_policy_launcher.py', 'tests/test_cache_trace_analysis.py',
         'tests/test_cache_policy_simulator.py')


def main():
    if OUTPUT.exists() or OUTPUT.with_name(OUTPUT.name+'.partial').exists():
        raise FileExistsError('Refusing to overwrite existing or partial analysis')
    EXECUTION.mkdir(parents=True, exist_ok=True)
    before = {name: sha_file(ROOT/name) for name in FILES}
    with BudgetMonitor(directory=EXECUTION/'guard', execution=EXECUTION) as monitor:
        configure(monitor, BASE, MODEL)
        tests = retry_container(monitor, ['python', '-m', 'unittest',
            'tests.test_cache_trace_analysis', 'tests.test_cache_policy_simulator', '-v'],
            gpu=False, label='cache-policy-contracts')
        log = tests/'worker.log'
        content = log.read_text()
        if 'Ran 12 tests' not in content or '\nOK\n' not in content or 'skipped=' in content:
            raise RuntimeError('Fixed-image cache policy contracts incomplete')
        if before != {name: sha_file(ROOT/name) for name in FILES}:
            raise RuntimeError('Source changed during tests')
        attempt = retry_container(monitor, ['python', '-m', 'moe_am.cache_policy_simulator',
            '--output', str(OUTPUT)], gpu=False, label='cache-policy-gsm8k-512')
        if before != {name: sha_file(ROOT/name) for name in FILES}:
            raise RuntimeError('Source changed during replay')
        summary = OUTPUT/'summary.json'
        if not summary.is_file():
            raise RuntimeError('Replay summary missing')
        atomic_json(EXECUTION/'complete.json', {'passed': True, 'at': now(),
            'scope': 'CPU-only ideal-timing trace replay; no inference or speedup measurement',
            'slots': 512, 'slots_are_not_a_verified_13GB_allocation': True,
            'source_sha256': before, 'summary_sha256': sha_file(summary),
            'test_log_sha256': sha_file(log), 'test_attempt': str(tests),
            'analysis_attempt': str(attempt)})


if __name__ == '__main__':
    main()
