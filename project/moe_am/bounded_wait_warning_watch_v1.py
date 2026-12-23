"""One-child warning monitor and tiny-CUDA precondition for bounded timing.

No scientific source, platform service, or GPU is modified by this wrapper.
The scanner polls new production worker logs; response time is not guaranteed.
"""
import argparse
import fcntl
import json
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

from . import selected_layer_warning_watch_v1 as selected_scanner
from . import v3_warning_watch as scanner_module
from .v3_warning_watch import WarningLogScanner, watch_process, _atomic_json
from .local_single_pipeline import validate_config
from .common import sha_file
from .bounded_wait_tiny_cuda_controller_v1 import validate_termination

EXECUTION=Path('/opt/moe/data/execution/bounded_wait_real_timing_v1')
ATTEMPTS=EXECUTION/'guard'/'attempts'
CONFIG=EXECUTION/'config.json'
RECEIPTS=EXECUTION/'warning_watcher_v1'
PREFIX='bounded-wait-timing-once_'
CONTROLLER='moe_am.bounded_wait_real_timing_controller_v1'
CONTROLLER_SOURCE=Path('/opt/moe/project/moe_am/bounded_wait_real_timing_controller_v1.py')
CONTROLLER_SHA='950627b2ce4fd6e10d4f73fb1998470f19d9626fe0ead5c5ba3665a0ef106bde'
CONFIG_SHA='247195cc9121884fc61a63d94ace06e91798d5488240b9313068ff9033ea6fc2'
WORKER='moe_am.bounded_wait_real_timing_v1'
OUTPUT='/opt/moe/data/results/bounded_wait_real_timing_v1'
STAGES=[{'name':'bounded_wait_real_smoke','gpu':True},{'name':'bounded_wait_real_timing','gpu':True}]
OPTIONS={'policies':['segmented_demand','segmented_local1','bounded_local1'],'rounds':3}
TINY_ROOT=Path('/opt/moe/data/results/bounded_wait_tiny_cuda_v1')
TINY_ATTEMPTS=Path('/opt/moe/data/execution/bounded_wait_tiny_cuda_v1/guard/attempts')
TINY_ID='0774868b13a4371460702031e9bafbdfa06b029e1f37f7e7722d86cbc7b104e0'
TINY_HASHES={'run_config.json':'50e4eab1f81393aadff2f37071271ad3e36cd66dcd21c73c1ca7b73a62080c47',
 'stages/bounded_wait_tiny_cuda.json':'28d1a807a0ae2e3b2100b995c20f3326b08e4dfd5348ef561127c96f3abb7d20',
 'receipts/bounded_wait_tiny_cuda.json':'d4e287cfc114a80841d6b10665056345c488db5918a72860854156ef81923304',
 'bounded_wait_tiny_cuda/summary.json':'e5ace2809abc06948484ca70d57ee41e0bd4056e010bee513274324e858fe7fa'}
TINY_SOURCES=('moe_am/expert_cache_bounded_wait_v1.py','moe_am/expert_cache_segmented192.py',
              'moe_am/expert_cache_runtime.py','moe_am/bounded_wait_tiny_cuda_controller_v1.py')
PROJECT=Path('/opt/moe/project')

class NewProductionScanner(selected_scanner.NewProductionScanner):
    def __init__(self,directory):
        WarningLogScanner.__init__(self,directory,prefix=PREFIX)
        self.excluded_attempts=frozenset()


def _regular(path):
    path=Path(path)
    if path.is_symlink() or not path.is_file():raise ValueError('Required file missing or symbolic: '+str(path))
    return path


def verify_config(path):
    path=_regular(path)
    if path.resolve()!=CONFIG.resolve() or sha_file(path)!=CONFIG_SHA:
        raise ValueError('Expected this experiment\'s frozen config')
    value=json.loads(path.read_text());validate_config(value)
    if (value.get('worker_module')!=WORKER or value.get('output_dir')!=OUTPUT
        or value.get('execution_dir')!=str(EXECUTION) or value.get('stages')!=STAGES
        or value.get('worker_options')!=OPTIONS or sha_file(_regular(CONTROLLER_SOURCE))!=CONTROLLER_SHA):
        raise ValueError('Unexpected bounded timing controller configuration or source')
    return value


def verify_tiny():
    for name,expected in TINY_HASHES.items():
        if sha_file(_regular(TINY_ROOT/name))!=expected:raise ValueError('Tiny receipt changed: '+name)
    config=json.loads((TINY_ROOT/'run_config.json').read_text())
    stage=json.loads((TINY_ROOT/'stages/bounded_wait_tiny_cuda.json').read_text())
    receipt=json.loads((TINY_ROOT/'receipts/bounded_wait_tiny_cuda.json').read_text())
    summary=json.loads((TINY_ROOT/'bounded_wait_tiny_cuda/summary.json').read_text())
    if (config.get('identity')!=TINY_ID or stage.get('identity')!=TINY_ID or receipt.get('identity')!=TINY_ID
        or summary.get('identity')!=TINY_ID or stage.get('passed') is not True or receipt.get('passed') is not True
        or summary.get('passed') is not True or stage.get('stage')!='bounded_wait_tiny_cuda'
        or receipt.get('stage')!='bounded_wait_tiny_cuda'
        or stage.get('worker_receipt_sha256')!=TINY_HASHES['receipts/bounded_wait_tiny_cuda.json']
        or receipt.get('outputs',{}).get('bounded_wait_tiny_cuda/summary.json')!=TINY_HASHES['bounded_wait_tiny_cuda/summary.json']):
        raise ValueError('Tiny stage and worker receipts inconsistent')
    attempt=Path(stage.get('attempt',''))
    if (attempt.is_symlink() or not attempt.is_dir() or attempt.parent.resolve()!=TINY_ATTEMPTS.resolve()
            or not attempt.name.startswith('tiny-bounded-cuda-once_')):raise ValueError('Unexpected tiny attempt')
    termination=validate_termination(attempt)
    if termination!=stage.get('termination_evidence') or termination['attempt_sha256']!=stage.get('attempt_sha256'):
        raise ValueError('Tiny termination receipt differs')
    for source in TINY_SOURCES:
        if sha_file(_regular(PROJECT/source))!=config.get('sources',{}).get(source):
            raise ValueError('Tiny tested cache source differs: '+source)
    return {'identity':TINY_ID,'files':dict(TINY_HASHES),'attempt':str(attempt),'termination':termination,
            'cache_source_sha256':{source:config['sources'][source] for source in TINY_SOURCES}}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=('run',))
    parser.add_argument('--config',type=Path,default=CONFIG);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(argv);verify_config(args.config);tiny=verify_tiny()
    identities={str(p):sha_file(_regular(p)) for p in (Path(__file__),Path(scanner_module.__file__),
                                                        Path(selected_scanner.__file__),CONTROLLER_SOURCE,args.config)}
    RECEIPTS.mkdir(parents=True,exist_ok=True);requested={'signal':None}
    def on_signal(signum,_frame):
        if requested['signal'] is None:requested['signal']=int(signum)
    old={sig:signal.signal(sig,on_signal) for sig in (signal.SIGTERM,signal.SIGINT)}
    receipt_path=RECEIPTS/(time.strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex+'.json')
    try:
        with (RECEIPTS/'watcher.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            scanner=NewProductionScanner(ATTEMPTS);scanner.initialize()
            if requested['signal'] is not None:raise RuntimeError('Wrapper interrupted before controller start')
            # Recheck immediately before launch, including while waiting for the lock.
            verify_config(args.config)
            if verify_tiny()!=tiny or any(sha_file(_regular(p))!=v for p,v in identities.items()):
                raise RuntimeError('Frozen watcher prerequisites changed before launch')
            command=[sys.executable,'-m',CONTROLLER,'run','--config',str(args.config)]
            if args.resume:command.append('--resume')
            child=subprocess.Popen(command)
            try:receipt=watch_process(child,scanner,receipt_path,signal_state=requested)
            finally:
                if child.poll() is None:
                    child.send_signal(signal.SIGTERM)
                    while child.poll() is None:time.sleep(.5)
            try:
                verify_config(args.config)
                if verify_tiny()!=tiny or any(sha_file(_regular(p))!=v for p,v in identities.items()):
                    raise ValueError('Frozen watcher prerequisites changed during run')
            except Exception as error:
                receipt['passed']=False;receipt['failure']='post_run_identity_check_failed: '+repr(error)
            receipt.update({'source_sha256':identities,'tiny_cuda_precondition':tiny,
                'ignored_prior_attempts':sorted(scanner.excluded_attempts),'worker_log_attempt_prefix':PREFIX,
                'controller_module':CONTROLLER,'resume_requested':bool(args.resume)})
            _atomic_json(receipt_path,receipt)
            print(json.dumps({'receipt':str(receipt_path),'passed':receipt['passed']},ensure_ascii=False),flush=True)
            return 0 if receipt['passed'] else 1
    finally:
        for sig,handler in old.items():signal.signal(sig,handler)

if __name__=='__main__':raise SystemExit(main())
