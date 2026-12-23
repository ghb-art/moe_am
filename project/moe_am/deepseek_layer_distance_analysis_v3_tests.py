"""Optional guarded fixed-image CPU test runner; inert until invoked."""
from pathlib import Path
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .deepseek_layer_distance_analysis_v3 import ROOT

EXECUTION=Path('/opt/moe/data/execution/deepseek_layer_distance_analysis_v3')
TEST_COUNT=21


def sources():
    from .deepseek_layer_distance_timing_v3_tests import NAMES as BASE,PROJECT
    names=tuple(sorted(set(BASE)|{'moe_am/deepseek_layer_distance_analysis_v3.py',
        'moe_am/deepseek_layer_distance_analysis_v3_tests.py','moe_am/deepseek_13gb_lru_timing_analysis_v4.py',
        'tests/test_deepseek_layer_distance_analysis_v3.py','tests/test_deepseek_13gb_lru_timing_analysis_v4.py'}))
    return PROJECT,names


def main():
    dest=EXECUTION/'tests'
    if (dest/'complete.json').exists():raise FileExistsError('Existing analysis CPU receipt')
    dest.mkdir(parents=True,exist_ok=True);project,names=sources()
    before={str(project/name):sha_file(project/name) for name in names}
    with BudgetMonitor(directory=dest/'guard',execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        attempt=run_container(monitor,['python','-m','unittest','tests.test_deepseek_layer_distance_analysis_v3',
            'tests.test_deepseek_13gb_lru_timing_analysis_v4','-v'],gpu=False,label='layer-distance-analysis-cpu')
        log=attempt/'worker.log';contents=log.read_text()
        if f'Ran {TEST_COUNT} tests' not in contents or '\nOK\n' not in contents or 'skipped=' in contents:
            raise RuntimeError('Pinned analysis CPU tests failed or skipped')
        if before!={str(project/name):sha_file(project/name) for name in names}:
            raise RuntimeError('Analysis or worker source changed during CPU tests')
        atomic_json(dest/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
            'attempt':str(attempt),'test_count':TEST_COUNT,'worker_log_sha256':sha_file(log),'source_sha256':before})

if __name__=='__main__':main()
