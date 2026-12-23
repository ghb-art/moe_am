"""Guarded resumable real-decode ahead-distance timing campaign."""
import argparse
import json
from pathlib import Path
import shutil
from .common import BusinessBusy,atomic_json,digest,now,read_json,sha_file

PROJECT=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/deepseek_ahead_timing_v1')
EXECUTION=Path('/opt/moe/data/execution/deepseek_ahead_timing_v1')
REPLAY=Path('/opt/moe/data/results/deepseek_ahead_overlap_v1')
REV='604d5664dddd88a0433dbae533b7fe9472482de0'
SOURCES=('moe_am/ahead_timing_pipeline.py','moe_am/ahead_overlap_live.py',
    'moe_am/ahead_timing_report.py','moe_am/ahead_overlap_queue.py',
    'moe_am/ahead_overlap_replay.py','moe_am/ahead_overlap_core.py',
    'moe_am/history_live_clock.py','moe_am/local_single_fused.py',
    'tests/test_ahead_overlap_queue.py','tests/test_ahead_overlap_core.py',
    'tests/test_ahead_overlap_ledger_stdlib.py')


def set_status(phase,**kwargs):
    payload={'phase':phase,'updated_at':now(),**kwargs};atomic_json(ROOT/'status.json',payload)
    print(json.dumps(payload,ensure_ascii=False),flush=True)


def freeze():
    from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
    assert_host_io_cap()
    old=read_json(REPLAY/'report/complete.json')
    if not old.get('passed') or old.get('live_model_timing')!='not measured by replay':
        raise ValueError('Validated replay report required')
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    hashes={name:sha_file(PROJECT/name) for name in SOURCES}
    config={'revision':REV,'replay_identity':old['identity'],'replay_sha256':sha_file(REPLAY/'report/complete.json'),
        'methods':['pure','d1','d2','d3'],'targets':list(range(4,27)),
        'request_count':5,'rounds':3,'warmup_decode':8,'seed':17,
        'consumer':'CPU','execution':'one bounded GPU prediction stream and FIFO worker',
        'expert_deadline':'native experts module entry on model stream',
        'actual_expert_transfer':False,'sources':hashes,'run_limit_bytes':512<<20}
    config['identity']=digest(config);path=ROOT/'run_config.json'
    if path.exists() and read_json(path)!=config:raise ValueError('Frozen configuration differs')
    for name,sha in hashes.items():
        dest=ROOT/'source_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists() and sha_file(dest)!=sha:raise ValueError('Frozen source snapshot differs')
        if not dest.exists():shutil.copy2(PROJECT/name,dest)
    atomic_json(path,config);return config


def verify(config):
    if sha_file(REPLAY/'report/complete.json')!=config['replay_sha256']:
        raise ValueError('Frozen source report changed')
    for name,sha in config['sources'].items():
        if sha_file(PROJECT/name)!=sha:raise ValueError('Source changed: '+name)


def run():
    from . import dali_accuracy
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    from .gamma_fullgpu_exit_guard_v3 import installed
    config=freeze();verify(config)
    old=dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT
    dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=ROOT,EXECUTION,512<<20
    try:
        with dali_accuracy.guard_namespace() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL)
            for stage in ('contracts','smoke','timing','report'):
                done=ROOT/stage/'complete.json'
                if done.exists():
                    saved=read_json(done)
                    if not saved.get('passed') or saved.get('identity')!=config['identity']:
                        raise ValueError('Existing stage receipt differs')
                    continue
                while True:
                    verify(config);guard.run_budget(output=ROOT,execution=EXECUTION,additional=32<<20)
                    set_status('waiting_'+stage,identity=config['identity'],lease_path=str(monitor.path))
                    try:
                        if stage in ('contracts','report'):
                            job={'identity':config['identity'],'output_dir':str(ROOT),'lease_path':str(monitor.path)}
                            jobpath=EXECUTION/'jobs'/f'{stage}.json';jobpath.parent.mkdir(parents=True,exist_ok=True);atomic_json(jobpath,job)
                            argv=(['python3','-m','unittest','tests.test_ahead_overlap_core',
                                'tests.test_ahead_overlap_queue','tests.test_ahead_overlap_ledger_stdlib','-v']
                                if stage=='contracts' else ['python3','-m','moe_am.ahead_timing_report','--job',str(jobpath)])
                            attempt=run_cpu_container(monitor,argv,label='ahead-timing-'+stage)
                            if not read_json(attempt/'release.json').get('released'):raise RuntimeError('CPU release unverified')
                            if stage=='contracts':atomic_json(done,{'passed':True,'identity':config['identity'],
                                'log_sha256':sha_file(attempt/'worker.log'),'completed_at':now()})
                        else:
                            monitor.wait(gpu=True)
                            job={'identity':config['identity'],'replay_identity':config['replay_identity'],
                                'stage':stage,'output_dir':str(ROOT),'execution_dir':str(EXECUTION),
                                'model_path':str(MODEL),'model_revision':REV,'revision':REV,'lease_path':str(monitor.path)}
                            jobpath=EXECUTION/'jobs'/f'{stage}.json';jobpath.parent.mkdir(parents=True,exist_ok=True);atomic_json(jobpath,job)
                            set_status(stage+'_running',identity=config['identity'],lease_path=str(monitor.path))
                            with installed(guard,EXECUTION/(stage+'_gpu_release.json'),
                                           lambda:guard.guard.running_allowed(monitor.state)):
                                attempt=guard.run_gpu_container(monitor,
                                    ['python3','-m','moe_am.ahead_overlap_live','--job',str(jobpath)],
                                    label='ahead-timing-'+stage)
                            release=read_json(attempt/'release.json')
                            if not release.get('released') or not release.get('gpu_release',{}).get('verified'):
                                raise RuntimeError('Experiment GPU release unverified')
                        saved=read_json(done)
                        if not saved.get('passed') or saved.get('identity')!=config['identity']:
                            raise ValueError('Stage did not commit a valid receipt')
                        break
                    except BusinessBusy:monitor.rearm()
            set_status('complete',identity=config['identity'],note='Actual expert transfer not measured')
    except BaseException as exc:
        set_status('stopped_error',identity=config['identity'],error=repr(exc));raise
    finally:dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=old


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','status'));args=p.parse_args()
    if args.command=='run':run()
    else:
        path=ROOT/'status.json';v=read_json(path) if path.exists() else {'phase':'not_started'}
        v['smoke_trials_complete']=len(list((ROOT/'smoke/trials').glob('*/complete.json')))
        v['timing_trials_complete']=len(list((ROOT/'timing/trials').glob('*/complete.json')))
        print(json.dumps(v,ensure_ascii=False))


if __name__=='__main__':main()
