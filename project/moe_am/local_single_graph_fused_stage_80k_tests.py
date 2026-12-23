"""Pinned CPU contracts for serial Graph full-panel audit."""
from pathlib import Path
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .local_single_graph_serial_tests import NAMES as PRIOR_NAMES

ROOT=Path('/opt/moe/data/results/local_single_graph_fused_stage_80k_v1')
EXECUTION=Path('/opt/moe/data/execution/local_single_graph_fused_stage_80k_v1')
PROJECT=Path('/opt/moe/project')
NAMES=tuple(sorted(set(PRIOR_NAMES)|{'moe_am/local_single_graph_serial_80k.py','moe_am/local_single_graph_fused_stage_80k.py','moe_am/local_single_graph_fused_stage.py','moe_am/local_single_fused_stage.py',
    'moe_am/local_single_graph_fused_stage_80k_tests.py','tests/test_local_single_graph_serial_80k.py','tests/test_local_single_graph_fused_stage_80k.py'}))
TEST_COUNT=95


def main():
    if TEST_COUNT<=0:raise ValueError('Test inventory not finalized')
    dest=EXECUTION/'tests';ROOT.mkdir(parents=True,exist_ok=True);dest.mkdir(parents=True,exist_ok=True)
    before={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}
    with BudgetMonitor(directory=dest/'guard',execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        attempt=retry_container(monitor,['python','-m','unittest','tests.test_local_single_graph',
            'tests.test_local_single_graph_kernels','tests.test_local_single_graph_probe',
            'tests.test_local_single_graph_live','tests.test_local_single_graph_live_smoke',
            'tests.test_local_single_graph_benchmark','tests.test_local_single_graph_serial',
            'tests.test_local_single_graph_serial_smoke','tests.test_local_single_graph_serial_80k','tests.test_local_single_graph_fused_stage_80k','-v'],
            gpu=False,label='local-single-graph-fused-stage-80k-tests')
        log=attempt/'worker.log';content=log.read_text()
        if 'skipped=' in content or f'Ran {TEST_COUNT} tests' not in content or '\nOK\n' not in content:
            raise RuntimeError('Pinned serial Graph 80k CPU contracts skipped or incomplete')
        if before!={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}:
            raise RuntimeError('Serial Graph 80k tested source changed')
        atomic_json(dest/'complete.json',{'passed':True,'completed_at':now(),'gpu_requested':False,
            'attempt':str(attempt),'test_count':TEST_COUNT,'worker_log_sha256':sha_file(log),'source_sha256':before})

if __name__=='__main__':main()
