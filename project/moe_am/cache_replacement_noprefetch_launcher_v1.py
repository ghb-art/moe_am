"""Guarded CPU-only, no-prefetch ablation for frozen 320-slot policies.

The fixed-image contract suite runs first. The replay then independently checks
the prior 15-combination receipt and identical saved-trace identities. It does
not request a GPU or model execution, and makes no 13GB or speedup claim.
"""
from pathlib import Path

from .common import atomic_json, now, read_json, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .cache_replacement_launcher_v1 import input_manifest
from .cache_replacement_noprefetch_ablation_v1 import POLICIES, validate_prior


BASE=Path('/opt/moe/data/results/cache_replacement_noprefetch_320_v1')
OUTPUT=BASE/'analysis'
EXECUTION=Path('/opt/moe/data/execution/cache_replacement_noprefetch_320_v1')
PROJECT=Path('/opt/moe/project')
FILES=('moe_am/cache_trace_analysis.py','moe_am/cache_policy_simulator.py',
       'moe_am/cache_first_filter_simulator_v2.py','moe_am/cache_first_ranked_simulator_v3.py',
       'moe_am/cache_replacement_exploration_v1.py','moe_am/cache_replacement_launcher_v1.py',
       'moe_am/cache_replacement_noprefetch_ablation_v1.py','moe_am/cache_replacement_noprefetch_launcher_v1.py',
       'moe_am/history_v2_budget.py','moe_am/history_common.py','moe_am/common.py',
       'moe_am/five_core_prepare.py','moe_am/guard.py','moe_am/joint_guard.py',
       'moe_am/history_prediction.py','moe_am/local_single_pipeline.py',
       'tests/test_cache_trace_analysis.py','tests/test_cache_policy_simulator.py',
       'tests/test_cache_first_filter_simulator_v2.py','tests/test_cache_first_ranked_simulator_v3.py',
       'tests/test_cache_replacement_exploration_v1.py','tests/test_cache_replacement_noprefetch_ablation_v1.py')
CONTRACTS=('tests.test_cache_trace_analysis','tests.test_cache_policy_simulator',
           'tests.test_cache_first_filter_simulator_v2','tests.test_cache_first_ranked_simulator_v3',
           'tests.test_cache_replacement_exploration_v1','tests.test_cache_replacement_noprefetch_ablation_v1')
TEST_COUNT=35
SUMMARY_SOURCES=('cache_replacement_noprefetch_ablation_v1.py','cache_replacement_exploration_v1.py',
    'cache_first_ranked_simulator_v3.py','cache_first_filter_simulator_v2.py',
    'cache_policy_simulator.py','cache_trace_analysis.py')


def source_hashes():return {name:sha_file(PROJECT/name) for name in FILES}


def main():
    if OUTPUT.exists() or OUTPUT.with_name(OUTPUT.name+'.partial').exists():
        raise FileExistsError('Preserve existing and partial replay results')
    if (EXECUTION/'complete.json').exists():raise FileExistsError('Preserve existing completion receipt')
    EXECUTION.mkdir(parents=True,exist_ok=True)
    before=source_hashes();inputs_before=input_manifest();prior_before=validate_prior()[2]
    with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION) as monitor:
        configure(monitor,BASE,MODEL)
        tests=retry_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],
                              gpu=False,label='cache-replacement-noprefetch-contracts')
        log=tests/'worker.log';value=log.read_text()
        if f'Ran {TEST_COUNT} tests' not in value or '\nOK\n' not in value or 'skipped=' in value:
            raise RuntimeError('Fixed-image contracts failed or skipped')
        if before!=source_hashes() or inputs_before!=input_manifest() or prior_before!=validate_prior()[2]:
            raise RuntimeError('Source, trace identity or prior result changed during contracts')
        attempt=retry_container(monitor,['python','-m','moe_am.cache_replacement_noprefetch_ablation_v1',
            '--output',str(OUTPUT)],gpu=False,label='cache-replacement-noprefetch-320')
        if before!=source_hashes() or inputs_before!=input_manifest() or prior_before!=validate_prior()[2]:
            raise RuntimeError('Source, trace identity or prior result changed during replay')
        summary_path=OUTPUT/'summary.json'
        if not summary_path.is_file() or summary_path.is_symlink():raise RuntimeError('Replay summary missing or unsafe')
        summary=read_json(summary_path)
        if (summary.get('passed') is not True or summary.get('requests')!=50 or
                summary.get('capacity_experts')!=320 or summary.get('expert_payload_bytes')!=5_536_481_280 or
                tuple(summary.get('policies',()))!=POLICIES or summary.get('prior_replacement')!=prior_before):
            raise RuntimeError('Replay summary identity, capacity or five-policy ablation differs')
        for key in ('collection_complete_sha256','prediction_complete_sha256','prediction_index_sha256',
                    'requests_sha256','collection_identity','prediction_identity'):
            if summary.get('source',{}).get(key)!=inputs_before[key]:
                raise RuntimeError('Replay input manifest differs: '+key)
        recorded=summary.get('source_code_sha256',{})
        for name in SUMMARY_SOURCES:
            if recorded.get(name)!=before['moe_am/'+name]:raise RuntimeError('Replay source SHA differs: '+name)
        outputs=summary.get('outputs_sha256',{})
        if set(outputs)!={'request_metrics.csv','request_layer_metrics.csv','factorial_by_request.csv','factorial_comparisons.csv'}:
            raise RuntimeError('Replay output manifest incomplete')
        for name,digest in outputs.items():
            path=OUTPUT/name
            if path.is_symlink() or not path.is_file() or sha_file(path)!=digest:
                raise RuntimeError('Replay output SHA mismatch: '+name)
        atomic_json(EXECUTION/'complete.json',{'passed':True,'at':now(),
            'source_sha256':before,'input_manifest':inputs_before,'prior_replacement':prior_before,
            'test_count':TEST_COUNT,'test_log_sha256':sha_file(log),'summary_sha256':sha_file(summary_path),
            'outputs_sha256':outputs,'test_attempt':str(tests),'analysis_attempt':str(attempt),
            'scope':'post-hoc demand-only replacement ablation; historical first-prediction rows are used solely for factorial comparison; no GPU inference or speedup',
            'expert_slots':320,'expert_payload_bytes':5_536_481_280,
            'not_a_verified_13GB_model_allocation':True})


if __name__=='__main__':main()
