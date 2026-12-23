"""Guarded fixed-image CPU-only investigation of a logged matmul warning."""
from pathlib import Path
from .common import atomic_json,now,read_json,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .joint_guard import Monitor
from .local_single_pipeline import budget


def main():
    root=Path('/opt/moe/data/results/local_single_invalid_row_mask_v1')
    execution=Path('/opt/moe/data/execution/local_single_invalid_row_mask_v1')
    old=Path('/opt/moe/data/results/local_single_cpu_isolation_v2')
    log=Path('/opt/moe/data/execution/local_single_cpu_isolation_v2/guard/attempts/')/\
        'local-single-cpu_isolation_benchmark_20261031T153119_cf1add79/worker.log'
    root.mkdir(parents=True,exist_ok=True);execution.mkdir(parents=True,exist_ok=True)
    budget(8<<20,execution=execution)
    config=read_json(old/'run_config.json')
    names=('moe_am/local_cross_layer_index.py','moe_am/local_single_reference.py',
           'moe_am/local_single_cpu_core.py','moe_am/history_evaluation.py')
    for name in names:
        if sha_file(Path('/opt/moe/project')/name)!=config.get('sources',{}).get(name):
            raise ValueError('Investigated source differs from frozen isolation identity: '+name)
    if 'local_cross_layer_index.py:211: RuntimeWarning: invalid value encountered in matmul' not in log.read_text():
        raise ValueError('Expected warning is absent from the frozen worker log')
    sources=[Path('/opt/moe/project')/name for name in names]+[
        Path('/opt/moe/project/tests/test_local_single_row0_invalid.py'),
        Path('/opt/moe/project/tests/test_local_single_invalid_row_mask.py'),Path(__file__).resolve()]
    before={str(path):sha_file(path) for path in sources}
    evidence={str(path):sha_file(path) for path in
              (log,old/'run_config.json',old/'receipts/cpu_isolation_smoke.json')}
    with Monitor(directory=execution/'guard') as monitor:
        configure(monitor,root,MODEL)
        attempt=retry_container(monitor,['python','-m','unittest','discover',
            '-s','/opt/moe/project/tests','-p','test_local_single_invalid_row_mask.py','-v'],
            gpu=False,label='local-single-invalid-row-mask-tests')
        worker_log=attempt/'worker.log'
        if 'skipped=' in worker_log.read_text():
            raise RuntimeError('Pinned row0 contracts unexpectedly skipped')
        if before!={str(path):sha_file(path) for path in sources}:
            raise RuntimeError('Investigated source changed during tests')
        if evidence!={path:sha_file(path) for path in evidence}:
            raise RuntimeError('Historical warning evidence changed during tests')
        budget(1<<20,execution=execution)
        atomic_json(root/'complete.json',{'passed':True,'completed_at':now(),
            'gpu_requested':False,'attempt':str(attempt),'worker_log_sha256':sha_file(worker_log),
            'source_sha256':before,'historical_evidence_sha256':evidence,
            'scope':'controlled synthetic CPU contracts; original warning operand and event remain unproven'})


if __name__=='__main__':main()
