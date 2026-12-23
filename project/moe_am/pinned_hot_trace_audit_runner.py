"""Guarded, CPU-only launcher for the independent pinned-hot trace audit.

Importing this module does not start a container or inspect raw traces. The
only result directory is new and immutable; an interrupted/partial run needs
manual audit rather than deletion or silent replacement.
"""
import fcntl
import time
from pathlib import Path

from .common import atomic_json, now, read_json, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor, budget

PROJECT = Path('/opt/moe/project')
OUTPUT = Path('/opt/moe/data/results/pinned_hot_trace_audit_v1')
EXECUTION = Path('/opt/moe/data/execution/pinned_hot_trace_audit_v1')
SOURCES = ('moe_am/pinned_hot_trace_audit.py', 'moe_am/pinned_hot_trace_audit_runner.py',
           'tests/test_pinned_hot_trace_audit.py')
CONTRACTS = ('tests.test_pinned_hot_trace_audit',)
TEST_COUNT = 10  # Pure synthetic contracts; no GPU or raw trace replay.
OUTPUTS = frozenset(('summary.json','per_trial.csv','per_request.csv','summary.md'))


def source_hashes():
    out={}
    for name in SOURCES:
        path=PROJECT/name
        if path.is_symlink() or not path.is_file():raise ValueError('Missing or unsafe source: '+name)
        out[name]=sha_file(path)
    return out


def verify_output(output,source):
    output=Path(output)
    if output.is_symlink() or not output.is_dir():raise ValueError('Missing or unsafe result directory')
    path=output/'complete.json'
    if path.is_symlink() or not path.is_file():raise ValueError('Missing or unsafe worker completion receipt')
    receipt=read_json(path);outputs=receipt.get('outputs')
    if (receipt.get('passed') is not True or receipt.get('worker_sha256')!=source[SOURCES[0]]
            or not isinstance(outputs,dict) or set(outputs)!=OUTPUTS):
        raise ValueError('Worker result scope, source identity or output inventory differs')
    for name,digest in outputs.items():
        file=output/name
        if file.is_symlink() or not file.is_file() or sha_file(file)!=digest:
            raise ValueError('Worker output SHA differs: '+name)
    return {'worker_receipt_sha256':sha_file(path),'outputs_sha256':dict(outputs)}


def main():
    if type(TEST_COUNT) is not int or TEST_COUNT<1:
        raise RuntimeError('Synthetic contract count has not been frozen')
    if OUTPUT.is_symlink() or OUTPUT.exists() or OUTPUT.with_name(OUTPUT.name+'.partial').exists():
        raise FileExistsError('Preserve existing or partial audit output')
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (EXECUTION/'complete.json').exists():raise FileExistsError('Preserve existing audit receipt')
        before=source_hashes();budget(32<<20,execution=EXECUTION);start=time.perf_counter_ns()
        with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION) as monitor:
            configure(monitor,OUTPUT,MODEL)
            test_start=time.perf_counter_ns()
            tests=retry_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],
                                  gpu=False,label='pinned-hot-audit-cpu-contracts')
            test_ns=time.perf_counter_ns()-test_start;log=tests/'worker.log';text=log.read_text()
            if f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
                raise RuntimeError('Fixed-image CPU contracts failed or skipped')
            if before!=source_hashes():raise RuntimeError('Audit source changed during CPU contracts')
            worker_start=time.perf_counter_ns()
            attempt=retry_container(monitor,['python','-m','moe_am.pinned_hot_trace_audit',
                                            '--lease-path',str(monitor.path)],
                                    gpu=False,label='pinned-hot-audit-cpu-analysis')
            worker_ns=time.perf_counter_ns()-worker_start
            if before!=source_hashes():raise RuntimeError('Audit source changed during guarded analysis')
            audit=verify_output(OUTPUT,before);budget(1<<20,execution=EXECUTION)
            atomic_json(EXECUTION/'complete.json',{'passed':True,'completed_at':now(),
                'source_sha256':before,'test_count':TEST_COUNT,'test_attempt':str(tests),
                'test_log_sha256':sha_file(log),'worker_attempt':str(attempt),
                'test_wall_ns':test_ns,'worker_wall_ns':worker_ns,'launcher_wall_ns':time.perf_counter_ns()-start,
                'gpu_requested':False,'scope':'upper bounds from saved traces; not actual pinned-cache hits or speed',**audit})

if __name__=='__main__':main()
