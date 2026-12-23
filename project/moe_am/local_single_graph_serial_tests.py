"""Fixed-image CPU contracts for the guarded serial Graph smoke."""
from pathlib import Path
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .local_single_graph_benchmark_tests import NAMES as PRIOR_NAMES

ROOT=Path('/opt/moe/data/results/local_single_graph_serial_smoke_v1')
EXECUTION=Path('/opt/moe/data/execution/local_single_graph_serial_smoke_v1')
PROJECT=Path('/opt/moe/project')
NAMES=tuple(sorted(set(PRIOR_NAMES)|{'moe_am/local_single_graph_serial.py',
    'moe_am/local_single_graph_serial_smoke.py','moe_am/local_single_graph_serial_tests.py',
    'tests/test_local_single_graph_serial.py','tests/test_local_single_graph_serial_smoke.py'}))


def main():
    dest=EXECUTION/'tests';ROOT.mkdir(parents=True,exist_ok=True);dest.mkdir(parents=True,exist_ok=True)
    before={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}
    with BudgetMonitor(directory=dest/'guard',execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        attempt=retry_container(monitor,['python','-m','unittest','tests.test_local_single_graph',
            'tests.test_local_single_graph_kernels','tests.test_local_single_graph_probe',
            'tests.test_local_single_graph_live','tests.test_local_single_graph_live_smoke',
            'tests.test_local_single_graph_benchmark','tests.test_local_single_graph_serial',
            'tests.test_local_single_graph_serial_smoke','-v'],gpu=False,label='local-single-graph-serial-tests')
        log=attempt/'worker.log';content=log.read_text()
        if 'skipped=' in content or 'Ran 69 tests' not in content or '\nOK\n' not in content:
            raise RuntimeError('Pinned serial Graph CPU contracts skipped or incomplete')
        if before!={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}:
            raise RuntimeError('Serial Graph tested source changed')
        atomic_json(dest/'complete.json',{'passed':True,'completed_at':now(),'gpu_requested':False,
            'attempt':str(attempt),'test_count':69,'worker_log_sha256':sha_file(log),'source_sha256':before})

if __name__=='__main__':main()
