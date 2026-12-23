"""Guarded CPU-only 320-slot first-prediction expert-cache trace replay.

The fixed-image contract suite runs first, then the existing v4 simulator.
No model GPU is requested. Runtime SHA checks make source changes fail closed;
the output is trace simulation, not proof of 13 GB residency or acceleration.
"""
from pathlib import Path

from .common import atomic_json, now, read_json, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor


BASE=Path('/opt/moe/data/results/cache_first_ranked_gsm8k_320_v4')
OUTPUT=BASE/'analysis'
EXECUTION=Path('/opt/moe/data/execution/cache_first_ranked_gsm8k_320_v4')
PROJECT=Path('/opt/moe/project')
FILES=('moe_am/cache_trace_analysis.py','moe_am/cache_policy_simulator.py',
       'moe_am/cache_first_filter_simulator_v2.py','moe_am/cache_first_ranked_simulator_v3.py',
       'moe_am/cache_first_ranked_simulator_v4.py','moe_am/cache_first_ranked_launcher_v4.py',
       'tests/test_cache_trace_analysis.py','tests/test_cache_policy_simulator.py',
       'tests/test_cache_first_filter_simulator_v2.py','tests/test_cache_first_ranked_simulator_v3.py',
       'tests/test_cache_first_ranked_simulator_v4.py')
CONTRACTS=('tests.test_cache_trace_analysis','tests.test_cache_policy_simulator',
           'tests.test_cache_first_filter_simulator_v2','tests.test_cache_first_ranked_simulator_v3',
           'tests.test_cache_first_ranked_simulator_v4')
TEST_COUNT=28


def source_hashes():
    return {name:sha_file(PROJECT/name) for name in FILES}


def main():
    if OUTPUT.exists() or OUTPUT.with_name(OUTPUT.name+'.partial').exists():
        raise FileExistsError('Preserve existing and partial replay results')
    if (EXECUTION/'complete.json').exists():
        raise FileExistsError('Preserve existing completion receipt')
    EXECUTION.mkdir(parents=True,exist_ok=True)
    before=source_hashes()
    with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION) as monitor:
        configure(monitor,BASE,MODEL)
        tests=retry_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],
                              gpu=False,label='cache-first-ranked-320-contracts')
        log=tests/'worker.log';value=log.read_text()
        if f'Ran {TEST_COUNT} tests' not in value or '\nOK\n' not in value or 'skipped=' in value:
            raise RuntimeError('Fixed-image contracts failed or skipped')
        if before!=source_hashes():
            raise RuntimeError('Source changed during fixed-image contracts')
        attempt=retry_container(monitor,['python','-m','moe_am.cache_first_ranked_simulator_v4',
            '--output',str(OUTPUT)],gpu=False,label='cache-first-ranked-320')
        if before!=source_hashes():
            raise RuntimeError('Source changed during CPU replay')
        summary_path=OUTPUT/'summary.json'
        if not summary_path.is_file() or summary_path.is_symlink():
            raise RuntimeError('Replay summary missing or unsafe')
        summary=read_json(summary_path)
        if (summary.get('passed') is not True or summary.get('requests')!=50 or
                summary.get('capacity_experts')!=320 or summary.get('expert_payload_bytes')!=5_536_481_280 or
                len(summary.get('policies',[]))!=8):
            raise RuntimeError('Replay summary identity, capacity or coverage differs')
        recorded=summary.get('source_code_sha256',{})
        for name,digest in before.items():
            if name.startswith('moe_am/') and name!='moe_am/cache_first_ranked_launcher_v4.py':
                if recorded.get(Path(name).name)!=digest:
                    raise RuntimeError('Replay summary source hash differs: '+name)
        outputs=summary.get('outputs_sha256',{})
        if set(outputs)!={'request_metrics.csv','request_layer_metrics.csv','paired_comparisons.csv'}:
            raise RuntimeError('Replay output manifest incomplete')
        for name,digest in outputs.items():
            path=OUTPUT/name
            if path.is_symlink() or not path.is_file() or sha_file(path)!=digest:
                raise RuntimeError('Replay output SHA mismatch: '+name)
        atomic_json(EXECUTION/'complete.json',{'passed':True,'at':now(),
            'source_sha256':before,'test_count':TEST_COUNT,'test_log_sha256':sha_file(log),
            'summary_sha256':sha_file(summary_path),'outputs_sha256':outputs,
            'test_attempt':str(tests),'analysis_attempt':str(attempt),
            'scope':'first-prediction-only CPU trace replay with instantaneous assumed availability; not actual GPU inference or speedup',
            'expert_slots':320,'expert_payload_bytes':5_536_481_280,
            'not_a_verified_13GB_model_allocation':True})


if __name__=='__main__':main()
