"""One-shot guarded tiny CUDA cache smoke; no automatic restart."""
import argparse
import fcntl
import json
from pathlib import Path
import signal
from .common import atomic_json,now,read_json,sha_file
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import (MODEL,REVISION,BudgetMonitor,_write_status,budget,check_stage,
                                    check_worker_receipt,freeze,status,validate_config,verify)

ROOT=Path('/opt/moe/data/results/bounded_wait_tiny_cuda_v1')
EXECUTION=Path('/opt/moe/data/execution/bounded_wait_tiny_cuda_v1')
STAGE='bounded_wait_tiny_cuda';MODULE='moe_am.bounded_wait_tiny_cuda_v1'


def validate_termination(attempt):
    """Bind container exit; guard checks disappearance of known CUDA PIDs."""
    attempt=Path(attempt);terminal=attempt/'terminal.json';completed=attempt/'complete.json'
    if any(p.is_symlink() or not p.is_file() for p in (terminal,completed)):
        raise ValueError('Missing experiment-container termination evidence')
    state,receipt=read_json(terminal),read_json(completed)
    if (receipt.get('passed') is not True or receipt.get('GPU') is not True or receipt.get('exit_code')!=0
            or receipt.get('business_revoked') is not False or state.get('Running') is not False
            or state.get('Pid')!=0 or state.get('ExitCode')!=0 or state.get('OOMKilled') is not False):
        raise ValueError('Experiment container did not exit cleanly')
    return {'terminal_sha256':sha_file(terminal),'attempt_sha256':sha_file(completed),
        'scope':'container exited; guard stop_owned checked its known CUDA PIDs; not a global GPU reset'}


def run(config,*,runner=run_container):
    output,execution,module,stages=validate_config(config)
    if (output!=ROOT or execution!=EXECUTION or module!=MODULE or
            stages!=[{'name':STAGE,'gpu':True}] or config.get('worker_options')!={}):
        raise ValueError('Expected dedicated tiny bounded-cache stage')
    budget(32<<20,execution=execution);output.mkdir(parents=True,exist_ok=True);execution.mkdir(parents=True,exist_ok=True)
    with (output/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            record=freeze(config)
            if check_stage(output,STAGE,record['identity']):return
            marker=output/'one_shot_started.json'
            if marker.exists() or (output/(STAGE+'_fatal.json')).exists():
                raise RuntimeError('Previous attempt or monitor fault exists; audit before any new run')
            with BudgetMonitor(directory=execution/'guard',execution=execution) as monitor:
                configure(monitor,output,Path('/opt/moe/project/models'));verify(record,output);budget(16<<20,execution=execution)
                _write_status(output,STAGE,monitor)
                job={'stage':STAGE,'gpu':True,'output_dir':str(output),'model_path':str(MODEL),'model_revision':REVISION,
                    'identity':record['identity'],'lease_path':str(monitor.path),'run_config_path':str(output/'run_config.json')}
                job_path=execution/'jobs'/(STAGE+'.json');atomic_json(job_path,job)
                atomic_json(marker,{'identity':record['identity'],'started_at':now(),'automatic_retry':False})
                attempt=runner(monitor,['python','-m',module,'--job',str(job_path)],gpu=True,label='tiny-bounded-cuda-once')
                exit_evidence=validate_termination(attempt);verify(record,output);budget(execution=execution)
                receipt=check_worker_receipt(output,STAGE,record['identity'])
                atomic_json(output/'stages'/(STAGE+'.json'),{'stage':STAGE,'identity':record['identity'],
                    'passed':True,'worker_receipt_sha256':sha_file(receipt),'attempt':str(attempt),
                    'attempt_sha256':sha_file(attempt/'complete.json'),'termination_evidence':exit_evidence,'completed_at':now()})
            _write_status(output,'complete',identity=record['identity'])
        except BaseException as error:
            _write_status(output,'stopped_error',error_type=type(error).__name__,error=str(error));raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('run','status'))
    p.add_argument('--config',type=Path);args=p.parse_args()
    if args.command=='status':print(json.dumps(status(ROOT),ensure_ascii=False,indent=2));return
    if args.config is None:p.error('run requires --config')
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    run(read_json(args.config))

if __name__=='__main__':main()
