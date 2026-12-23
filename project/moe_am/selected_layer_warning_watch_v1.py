"""Monitor only this experiment's guarded controller worker logs for warnings.

This wrapper signals only its own controller child. It waits for that process
to exit so the existing controller/guard can release its own container. Polling
and Docker log delivery do not provide a hard warning-response bound.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from . import v3_warning_watch as scanner_module
from .v3_warning_watch import WarningLogScanner,watch_process,_atomic_json
from .local_single_pipeline import validate_config
from .common import sha_file

EXECUTION=Path('/opt/moe/data/execution/selected_layer_real_timing_v1')
ATTEMPTS=EXECUTION/'guard'/'attempts'
CONFIG=EXECUTION/'config.json'
RECEIPTS=EXECUTION/'warning_watcher_v1'
PREFIX='selected-layer-timing-once_'
CONTROLLER='moe_am.selected_layer_real_timing_controller_v1'
WORKER='moe_am.selected_layer_real_timing_v1'
OUTPUT='/opt/moe/data/results/selected_layer_real_timing_v1'
STAGES=[{'name':'selected_layer_smoke','gpu':True},{'name':'selected_layer_timing','gpu':True}]
OPTIONS={'policies':['none','selected12','all25'],'rounds':3}


class NewProductionScanner(WarningLogScanner):
    """Ignore all pre-existing attempt directories, including late log opens."""
    def __init__(self,directory):
        super().__init__(directory,prefix=PREFIX);self.excluded_attempts=frozenset()

    def initialize(self):
        if self.started:raise RuntimeError('Scanner cannot be reinitialized')
        try:
            if self.directory.is_symlink():raise RuntimeError('Attempt directory is symbolic')
            with os.scandir(self.directory) as entries:
                old=[x for x in entries if x.name.startswith(self.prefix)]
            if any(x.is_symlink() or not x.is_dir(follow_symlinks=False) for x in old):
                raise RuntimeError('Prior attempt path is not a regular directory')
            self.excluded_attempts=frozenset(x.name for x in old)
        except FileNotFoundError:pass
        super().initialize()

    def _discover(self):
        return {name:value for name,value in super()._discover().items()
                if Path(name).parent.name not in self.excluded_attempts}


def verify_config(path):
    path=Path(path)
    if path.is_symlink() or not path.is_file() or path.resolve()!=CONFIG.resolve():
        raise ValueError('Expected this experiment\'s dedicated frozen config path')
    config=json.loads(path.read_text());validate_config(config)
    if (config.get('worker_module')!=WORKER or config.get('output_dir')!=OUTPUT
            or config.get('execution_dir')!=str(EXECUTION) or config.get('stages')!=STAGES
            or config.get('worker_options')!=OPTIONS):
        raise ValueError('Selected-layer controller configuration differs')
    return config


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=('run',))
    parser.add_argument('--config',type=Path,default=CONFIG);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(argv);verify_config(args.config);config_sha=sha_file(args.config)
    watcher_sha=sha_file(__file__);scanner_sha=sha_file(scanner_module.__file__);RECEIPTS.mkdir(parents=True,exist_ok=True)
    requested={'signal':None}
    def on_signal(signum,_frame):
        if requested['signal'] is None:requested['signal']=int(signum)
    old={sig:signal.signal(sig,on_signal) for sig in (signal.SIGTERM,signal.SIGINT)}
    receipt_path=RECEIPTS/(time.strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex+'.json')
    try:
        with (RECEIPTS/'watcher.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            scanner=NewProductionScanner(ATTEMPTS);scanner.initialize()
            if requested['signal'] is not None:raise RuntimeError('Wrapper interrupted before controller start')
            command=[sys.executable,'-m',CONTROLLER,'run','--config',str(args.config)]
            if args.resume:command.append('--resume')
            child=subprocess.Popen(command)
            try:
                receipt=watch_process(child,scanner,receipt_path,signal_state=requested)
            finally:
                if child.poll() is None:
                    child.send_signal(signal.SIGTERM)
                    while child.poll() is None:time.sleep(.5)
            if sha_file(args.config)!=config_sha or sha_file(__file__)!=watcher_sha or sha_file(scanner_module.__file__)!=scanner_sha:
                receipt['passed']=False;receipt['failure']='watcher or config changed during guarded run'
            receipt.update({'watcher_sha256':watcher_sha,'config_path':str(args.config),'config_sha256':config_sha,
                'scanner_sha256':scanner_sha,'ignored_prior_attempts':sorted(scanner.excluded_attempts),
                'worker_log_attempt_prefix':PREFIX,'controller_module':CONTROLLER,'resume_requested':bool(args.resume)})
            _atomic_json(receipt_path,receipt)
            print(json.dumps({'receipt':str(receipt_path),'passed':receipt['passed']},ensure_ascii=False),flush=True)
            return 0 if receipt['passed'] else 1
    finally:
        for sig,handler in old.items():signal.signal(sig,handler)


if __name__=='__main__':raise SystemExit(main())
