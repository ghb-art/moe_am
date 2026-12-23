"""Guarded controller for the ahead-distance offline accuracy experiment.

The live-model overlap stage requires a separate causal asynchronous adapter
and is deliberately not reported as measured by this controller.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil

from .common import BusinessBusy, atomic_json, digest, now, read_json, sha_file

ROOT=Path('/opt/moe/data/results/deepseek_ahead_overlap_v1')
EXECUTION=Path('/opt/moe/data/execution/deepseek_ahead_overlap_v1')
PROJECT=Path('/opt/moe/project')
REV='604d5664dddd88a0433dbae533b7fe9472482de0'
SOURCES=('moe_am/ahead_overlap_core.py','moe_am/ahead_overlap_replay.py',
         'moe_am/ahead_overlap_report.py','moe_am/ahead_overlap_pipeline.py',
         'tests/test_ahead_overlap_core.py','tests/test_ahead_overlap_ledger_stdlib.py',
         'moe_am/local_single_fused.py','moe_am/local_single_final_adapter.py',
         'moe_am/local_single_device.py','moe_am/history_evaluation.py',
         'moe_am/five_core_evaluation.py','moe_am/history_capture_v2.py')
PRIOR=Path('/opt/moe/data/results/deepseek_mechanism_comparison_v1')


def status(phase, **kwargs):
    value={'phase':phase,'updated_at':now(),**kwargs}
    atomic_json(ROOT/'status.json',value)
    print(json.dumps(value,ensure_ascii=False),flush=True)


def freeze():
    from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
    assert_host_io_cap()
    old=read_json(PRIOR/'m1_reproduce/complete.json')
    manifest=read_json(PRIOR/'audit/trace_manifest.json')
    if (not old.get('passed') or old.get('events')!=80000 or not manifest.get('passed')
            or manifest.get('revision')!=REV or manifest['counts']['gsm8k']!=50):
        raise ValueError('Prior validated baseline or data audit missing')
    ROOT.mkdir(parents=True,exist_ok=True); EXECUTION.mkdir(parents=True,exist_ok=True)
    hashes={name:sha_file(PROJECT/name) for name in SOURCES}
    config={'revision':REV,'dataset':'gsm8k','request_count':50,'decode_steps':64,
        'targets':list(range(4,27)),'distances':[1,2,3],'main_excludes_first_decode':True,
        'router':'gamma-only native Gate','method':'joint M1 matching, one causal historical span',
        'result_limit_bytes':512<<20,'total_results_limit_bytes':24<<30,
        'disk_free_reserve_bytes':20<<30,'sources':hashes,
        'previous_manifest_sha256':sha_file(PRIOR/'audit/trace_manifest.json'),
        'previous_m1_receipt_sha256':sha_file(PRIOR/'m1_reproduce/complete.json')}
    config['identity']=digest(config)
    path=ROOT/'run_config.json'
    if path.exists() and read_json(path)!=config:
        raise ValueError('Frozen experiment identity changed; do not resume')
    for name,sha in hashes.items():
        target=ROOT/'source_snapshot'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and sha_file(target)!=sha:raise ValueError('Snapshot differs')
        if not target.exists():shutil.copy2(PROJECT/name,target)
    atomic_json(path,config)
    return config


def verify(config):
    for name,wanted in config['sources'].items():
        if sha_file(PROJECT/name)!=wanted:raise ValueError('Frozen source changed: '+name)
    if (sha_file(PRIOR/'audit/trace_manifest.json')!=config['previous_manifest_sha256'] or
        sha_file(PRIOR/'m1_reproduce/complete.json')!=config['previous_m1_receipt_sha256']):
        raise ValueError('Previous audited receipts changed')


def run():
    from . import dali_accuracy
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    from .gamma_fullgpu_exit_guard_v3 import installed
    config=freeze(); verify(config)
    old=dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT
    dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=ROOT,EXECUTION,512<<20
    try:
        with dali_accuracy.guard_namespace() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL)
            for stage in ('contracts','smoke','accuracy','report'):
                done=ROOT/stage/'complete.json'
                if done.exists():
                    r=read_json(done)
                    if not r.get('passed') or r.get('identity')!=config['identity']:
                        raise ValueError('Stage receipt does not match frozen config')
                    continue
                while True:
                    verify(config)
                    guard.run_budget(output=ROOT,execution=EXECUTION,additional=32<<20)
                    status('waiting_'+stage,identity=config['identity'],lease_path=str(monitor.path),
                           note='site GPU has priority; no platform services are modified')
                    try:
                        if stage in ('contracts','report'):
                            argv=(['python3','-m','unittest','tests.test_ahead_overlap_core',
                                   'tests.test_ahead_overlap_ledger_stdlib','-v'] if stage=='contracts'
                                  else ['python3','-m','moe_am.ahead_overlap_report'])
                            attempt=run_cpu_container(monitor,argv,label='ahead-'+stage)
                            if not read_json(attempt/'release.json').get('released'):
                                raise RuntimeError('CPU release unverified')
                            if stage=='contracts':
                                atomic_json(done,{'passed':True,'identity':config['identity'],
                                    'log_sha256':sha_file(attempt/'worker.log'),'completed_at':now()})
                        else:
                            monitor.wait(gpu=True)
                            job={'identity':config['identity'],'stage':stage,'model_path':str(MODEL),
                                 'model_revision':REV,'revision':REV,'lease_path':str(monitor.path),
                                 'output_dir':str(ROOT),'execution_dir':str(EXECUTION)}
                            jobpath=EXECUTION/'jobs'/f'{stage}.json'
                            jobpath.parent.mkdir(parents=True,exist_ok=True);atomic_json(jobpath,job)
                            status(stage+'_running',identity=config['identity'],lease_path=str(monitor.path))
                            with installed(guard,EXECUTION/(stage+'_gpu_release.json'),
                                           lambda:guard.guard.running_allowed(monitor.state)):
                                attempt=guard.run_gpu_container(monitor,
                                    ['python3','-m','moe_am.ahead_overlap_replay','--job',str(jobpath)],
                                    label='ahead-'+stage)
                            release=read_json(attempt/'release.json')
                            if not release.get('released') or not release.get('gpu_release',{}).get('verified'):
                                raise RuntimeError('Experiment GPU release is unverified')
                        result=read_json(done)
                        if not result.get('passed') or result.get('identity')!=config['identity']:
                            raise ValueError('Worker did not produce a valid stage receipt')
                        break
                    except BusinessBusy:
                        monitor.rearm()
            status('replay_complete_live_unmeasured',identity=config['identity'],
                   note='Offline accuracy is complete; actual model overlap has not been measured')
    except BaseException as exc:
        status('stopped_error',identity=config['identity'],error=repr(exc))
        raise
    finally:
        dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=old


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('run','status'))
    args=parser.parse_args()
    if args.command=='run':run()
    else:
        path=ROOT/'status.json'
        print(json.dumps(read_json(path) if path.exists() else {'phase':'not_started'},ensure_ascii=False))


if __name__=='__main__':main()
