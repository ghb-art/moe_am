"""Explicitly resumable guarded real bounded-wait comparison."""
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

ROOT=Path('/opt/moe/data/results/bounded_wait_real_timing_v1')
EXECUTION=Path('/opt/moe/data/execution/bounded_wait_real_timing_v1')
SMOKE_STAGE='bounded_wait_real_smoke';STAGE='bounded_wait_real_timing'
MODULE='moe_am.bounded_wait_real_timing_v1'
POLICIES=['segmented_demand','segmented_local1','bounded_local1']


def check_manual_attempt(attempts,stage,*,resume,fatal_exists):
    if fatal_exists:raise RuntimeError('GPU monitor fault exists; audit before new run')
    if any(x.get('stage')==stage for x in attempts) and not resume:
        raise RuntimeError('Prior stage attempt stopped; audit and explicitly resume')


def run(config,*,resume=False,runner=run_container):
    output,execution,module,stages=validate_config(config)
    if (output!=ROOT or execution!=EXECUTION or module!=MODULE
            or stages!=[{'name':SMOKE_STAGE,'gpu':True},{'name':STAGE,'gpu':True}]
            or config.get('worker_options')!={'policies':POLICIES,'rounds':3}):
        raise ValueError('Unexpected bounded-wait timing configuration')
    budget(64<<20,execution=execution);output.mkdir(parents=True,exist_ok=True);execution.mkdir(parents=True,exist_ok=True)
    with (output/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            record=freeze(config);marker=output/'manual_attempts.json'
            attempts=read_json(marker) if marker.exists() else {'identity':record['identity'],'attempts':[]}
            if attempts.get('identity')!=record['identity']:raise ValueError('Timing attempt identity differs')
            with BudgetMonitor(directory=execution/'guard',execution=execution) as monitor:
                configure(monitor,output,MODEL);verify(record,output);budget(32<<20,execution=execution)
                for spec in stages:
                    stage=spec['name']
                    if check_stage(output,stage,record['identity']):continue
                    check_manual_attempt(attempts['attempts'],stage,resume=resume,
                                         fatal_exists=(output/(stage+'_fatal.json')).exists())
                    _write_status(output,stage,monitor)
                    job=dict(config['worker_options'],stage=stage,gpu=True,output_dir=str(output),
                        model_path=str(MODEL),model_revision=REVISION,identity=record['identity'],
                        lease_path=str(monitor.path),run_config_path=str(output/'run_config.json'))
                    job_path=execution/'jobs'/(stage+'.json');atomic_json(job_path,job)
                    attempts['attempts'].append({'stage':stage,'started_at':now(),'explicit_resume':bool(resume)})
                    atomic_json(marker,attempts)
                    attempt=runner(monitor,['python','-m',module,'--job',str(job_path)],gpu=True,label='bounded-wait-timing-once')
                    verify(record,output);budget(execution=execution)
                    receipt=check_worker_receipt(output,stage,record['identity'])
                    atomic_json(output/'stages'/(stage+'.json'),{'stage':stage,'identity':record['identity'],
                        'passed':True,'worker_receipt_sha256':sha_file(receipt),'attempt':str(attempt),
                        'attempt_sha256':sha_file(attempt/'complete.json'),'completed_at':now()})
            _write_status(output,'complete',identity=record['identity'])
        except BaseException as error:
            _write_status(output,'stopped_error',error_type=type(error).__name__,error=str(error));raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('run','status'))
    p.add_argument('--config',type=Path);p.add_argument('--resume',action='store_true');args=p.parse_args()
    if args.command=='status':print(json.dumps(status(ROOT),ensure_ascii=False,indent=2));return
    if args.config is None:p.error('run requires --config')
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    run(read_json(args.config),resume=args.resume)

if __name__=='__main__':main()
