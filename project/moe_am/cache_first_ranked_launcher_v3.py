"""Guarded CPU-only limited first-prediction expert-cache replay."""
from pathlib import Path
from .common import atomic_json, now, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor

BASE=Path('/opt/moe/data/results/cache_first_ranked_gsm8k_512_v3')
OUTPUT=BASE/'analysis'
EXECUTION=Path('/opt/moe/data/execution/cache_first_ranked_gsm8k_512_v3')
PROJECT=Path('/opt/moe/project')
FILES=('moe_am/cache_trace_analysis.py','moe_am/cache_policy_simulator.py',
       'moe_am/cache_first_filter_simulator_v2.py','moe_am/cache_first_ranked_simulator_v3.py',
       'moe_am/cache_first_ranked_launcher_v3.py','tests/test_cache_trace_analysis.py',
       'tests/test_cache_policy_simulator.py','tests/test_cache_first_filter_simulator_v2.py',
       'tests/test_cache_first_ranked_simulator_v3.py')


def main():
    if OUTPUT.exists() or OUTPUT.with_name(OUTPUT.name+'.partial').exists():
        raise FileExistsError('Preserve existing and partial replay results')
    EXECUTION.mkdir(parents=True,exist_ok=True)
    before={name:sha_file(PROJECT/name) for name in FILES}
    with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION) as monitor:
        configure(monitor,BASE,MODEL)
        tests=retry_container(monitor,['python','-m','unittest',
            'tests.test_cache_trace_analysis','tests.test_cache_policy_simulator',
            'tests.test_cache_first_filter_simulator_v2','tests.test_cache_first_ranked_simulator_v3','-v'],
            gpu=False,label='cache-first-ranked-contracts')
        log=tests/'worker.log';value=log.read_text()
        if 'Ran 24 tests' not in value or '\nOK\n' not in value or 'skipped=' in value:
            raise RuntimeError('Fixed-image contracts failed or skipped')
        if before!={name:sha_file(PROJECT/name) for name in FILES}:
            raise RuntimeError('Source changed during contracts')
        attempt=retry_container(monitor,['python','-m','moe_am.cache_first_ranked_simulator_v3',
            '--output',str(OUTPUT)],gpu=False,label='cache-first-ranked-512')
        if before!={name:sha_file(PROJECT/name) for name in FILES}:
            raise RuntimeError('Source changed during replay')
        summary=OUTPUT/'summary.json'
        if not summary.is_file():raise RuntimeError('Replay summary missing')
        atomic_json(EXECUTION/'complete.json',{'passed':True,'at':now(),'source_sha256':before,
            'test_log_sha256':sha_file(log),'summary_sha256':sha_file(summary),
            'test_attempt':str(tests),'analysis_attempt':str(attempt),
            'scope':'first-prediction-only CPU trace replay with instantaneous assumed availability, not an inference speedup',
            'expert_slots':512,'not_a_verified_13GB_model_allocation':True})


if __name__=='__main__':main()
