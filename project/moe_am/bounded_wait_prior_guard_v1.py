"""Guarded CPU-only fixed binary64 prior build, no model or GPU execution."""
import fcntl
import math
from . import bounded_wait_prior_v1 as task
from .cache_layer_demand_loo_guard_v1 import SOURCES as BASE,PROJECT
from .common import atomic_json,now,read_json,sha_file
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor,budget
from .prefill_oracle_lower_bound_v2 import validate_guard_root

SOURCES=tuple(sorted(set(BASE)|{'moe_am/bounded_wait_prior_v1.py','moe_am/bounded_wait_prior_guard_v1.py',
    'tests/test_bounded_wait_prior_v1.py','tests/test_bounded_wait_prior_guard_v1.py'}))
CONTRACTS=('tests.test_bounded_wait_prior_v1','tests.test_bounded_wait_prior_guard_v1')
TEST_COUNT=5


def hashes():return {str(PROJECT/name):sha_file(PROJECT/name) for name in SOURCES}


def verify_output(identity,root=None):
    root=task.ROOT if root is None else root;summary=read_json(root/'summary.json');prior_path=root/'prior.json'
    if prior_path.is_symlink() or not prior_path.is_file():raise ValueError('Prior payload missing')
    if (summary.get('passed') is not True or summary.get('training_requests')!=45 or summary.get('excluded_requests')!=5
            or summary.get('inputs')!=identity or summary.get('outputs_sha256')!={'prior.json':sha_file(prior_path)}):
        raise ValueError('Prior summary identity differs')
    prior=read_json(prior_path);values=prior.get('prior0')
    if (prior.get('schema')!='bounded-wait-prior-v1' or prior.get('source')!=identity
            or prior.get('arithmetic')!='Python binary64, no FP32 conversion'
            or prior.get('spec_sha256')!=identity['spec_sha256'] or prior.get('manifest_sha256')!=identity['manifest_sha256']
            or len(prior.get('training_ids',[]))!=45 or set(prior['training_ids'])!=set(identity['training'])
            or set(prior.get('excluded_ids',[]))!={x['id'] for x in identity['excluded']}
            or not isinstance(values,list) or len(values)!=26
            or any(not isinstance(row,list) or len(row)!=64 or any(type(x) is not float or not math.isfinite(x) or not 0<x<1 for x in row) for row in values)):
        raise ValueError('Prior payload or group separation differs')
    return {'summary_sha256':sha_file(root/'summary.json'),'prior_sha256':sha_file(prior_path)}


def main():
    partial=task.ROOT.with_name(task.ROOT.name+'.partial')
    if task.ROOT.is_symlink() or task.ROOT.exists() or partial.is_symlink() or partial.exists() or (task.EXECUTION/'complete.json').exists():
        raise FileExistsError('Preserve existing or incomplete prior')
    task.EXECUTION.mkdir(parents=True,exist_ok=True)
    with (task.EXECUTION/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if task.ROOT.is_symlink() or task.ROOT.exists() or partial.is_symlink() or partial.exists():raise FileExistsError('Prior output appeared')
        before=hashes();identity=task.input_identity();budget(16<<20,execution=task.EXECUTION)
        with BudgetMonitor(directory=task.EXECUTION/'guard',execution=task.EXECUTION) as monitor:
            configure(monitor,task.ROOT,MODEL);validate_guard_root(task.ROOT)
            tests=run_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],gpu=False,label='bounded-prior-cpu-contracts')
            log=tests/'worker.log';text=log.read_text()
            if f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
                raise RuntimeError('Fixed-image prior contracts failed or skipped')
            if before!=hashes() or identity!=task.input_identity():raise RuntimeError('Prior source identity changed')
            validate_guard_root(task.ROOT)
            attempt=run_container(monitor,['python','-m','moe_am.bounded_wait_prior_v1','--lease-path',str(monitor.path)],
                                  gpu=False,label='bounded-prior-cpu-build')
            if before!=hashes() or identity!=task.input_identity():raise RuntimeError('Prior source identity changed')
            audit=verify_output(identity)
            atomic_json(task.EXECUTION/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
                'source_sha256':before,'input_identity':identity,'test_count':TEST_COUNT,
                'test_attempt':str(tests),'test_log_sha256':sha_file(log),'build_attempt':str(attempt),
                'build_attempt_sha256':sha_file(attempt/'complete.json'),'worker_log_sha256':sha_file(attempt/'worker.log'),
                'scope':'45 native training trajectories, binary64 prior, no held-out trajectory or GPU',**audit})

if __name__=='__main__':main()
