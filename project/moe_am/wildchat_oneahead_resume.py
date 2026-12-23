"""Resume the fresh WildChat trial after a setup-JSON compatibility failure.

All frozen scientific sources and the successful original CPU audit stay
unchanged.  Only the collector worker receives a metadata-serialization scope.
"""
from contextlib import contextmanager
from pathlib import Path
import argparse
import shutil
import unittest

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from . import wildchat_oneahead_bench as trial

RECOVERY=trial.EX/'recovery'
FILES=('moe_am/wildchat_oneahead_resume.py','moe_am/wildchat_oneahead_metadata.py',
       'tests/test_wildchat_oneahead_resume.py','tests/test_wildchat_oneahead_metadata.py')
TESTS=('tests.test_wildchat_oneahead_resume','tests.test_wildchat_oneahead_metadata')
FAILED=trial.EX/'guard/attempts/wildchat-oneahead-collect_20261115T154405_01ab5429'


def binding():
    cfg=trial.config(); terminal=read_json(FAILED/'terminal.json'); release=read_json(FAILED/'release.json')
    trial.require(terminal['Status']=='exited' and terminal['Pid']==0 and terminal['ExitCode']==1
        and not terminal['OOMKilled'] and release['released'] and release['gpu_release']['verified']
        and not release['gpu_release']['remaining_owned_gpu'], 'Failed collector must actually be released')
    value=dict(parent_identity=cfg['identity'],failed_attempt=str(FAILED),
        failed_terminal_sha256=sha_file(FAILED/'terminal.json'),failed_release_sha256=sha_file(FAILED/'release.json'),
        original_audit_sha256=sha_file(trial.ROOT/'receipts/audit.json'),
        sources={str(trial.BASE/name):sha_file(trial.BASE/name) for name in FILES},
        change='Normalize integer keys in setup JSON only; no model, query, history, prediction or label changes')
    value['identity']=digest(value)
    target=RECOVERY/'binding.json'
    if target.exists(): trial.require(read_json(target)==value,'Recovery source/binding changed')
    else:
        trial.budget(1<<20);atomic_json(target,value)
        for name in FILES:
            dest=RECOVERY/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(trial.BASE/name,dest)
    return value


@contextmanager
def collector_entry(guard):
    original=guard.run_gpu_container
    def run(monitor,argv,**kwargs):
        arguments=list(argv)
        trial.require(arguments.count('moe_am.wildchat_oneahead_bench')==1
            and 'collect' in arguments and '--worker' in arguments,
            'Only this experiment collector worker can receive metadata compatibility')
        arguments[arguments.index('moe_am.wildchat_oneahead_bench')]='moe_am.wildchat_oneahead_resume'
        return original(monitor,arguments,**kwargs)
    guard.run_gpu_container=run
    try: yield
    finally: guard.run_gpu_container=original


def contracts_worker(lease):
    import torch
    torch.set_num_threads(1);check_lease(lease);cfg=binding()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    trial.require(result.wasSuccessful() and not result.skipped and not torch.cuda.is_initialized(),
                  'Metadata-only CPU contracts failed')
    atomic_json(RECOVERY/'contracts_output.json',dict(passed=True,identity=cfg['identity'],
        tests=result.testsRun,cuda_initialized=False,at=now()))


def contracts():
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .speculating_experts import usable
    cfg=binding();receipt=RECOVERY/'contracts.json'
    if receipt.exists():
        value=read_json(receipt);attempt=Path(value['attempt'])
        trial.require(value['passed'] and value['identity']==cfg['identity'] and usable(attempt,False)
            and value['output_sha256']==sha_file(RECOVERY/'contracts_output.json'), 'Metadata CPU receipt changed')
        return
    with trial.guarded() as guard:
        with cpu_monitor_type(guard.GammaBudgetMonitor)(output=trial.ROOT,execution=trial.EX,poll=1) as monitor:
            configure(monitor,trial.ROOT,trial.MODEL)
            attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1',
                'MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','python3','-m',
                'moe_am.wildchat_oneahead_resume','contracts','--worker','--lease-path',str(monitor.path)],
                label='wildchat-oneahead-metadata-contracts')
    output=read_json(RECOVERY/'contracts_output.json')
    trial.require(output['passed'] and output['identity']==cfg['identity'] and usable(attempt,False),
                  'Metadata contracts did not exit normally')
    atomic_json(receipt,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),
        output_sha256=sha_file(RECOVERY/'contracts_output.json'),
        terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json')))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('run','collect','contracts'))
    parser.add_argument('--worker',action='store_true');parser.add_argument('--lease-path');args=parser.parse_args()
    if args.worker:
        if args.command=='contracts': contracts_worker(args.lease_path)
        else:
            trial.require(args.command=='collect','Only the collector receives compatibility')
            binding()
            from .wildchat_oneahead_metadata import installed
            with installed(): trial.worker('collect',args.lease_path)
    elif args.command=='contracts': contracts()
    else:
        contracts()
        from . import gamma_async_guard as guard
        with collector_entry(guard):
            for phase in trial.PHASES: trial.launch(phase)
        atomic_json(trial.ROOT/'campaign_complete.json',dict(passed=True,identity=trial.config()['identity'],
            recovery_binding_sha256=sha_file(RECOVERY/'binding.json'),
            science_complete=True,automatic_resume=False,at=now()))
        atomic_json(trial.ROOT/'status.json',dict(stage='complete',at=now()))


if __name__=='__main__': main()
