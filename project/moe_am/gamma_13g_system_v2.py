"""Guarded controller for the 13e9-byte *sampled target* five-arm experiment.

The user has accepted allocator limiting plus finite-rate GPU sampling rather
than a hard instantaneous guarantee. The platform GPU-priority guard, one GPU
experiment process, 60-second idle window and resource caps remain mandatory.
This module changes no existing experiment code, results or platform services.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
from pathlib import Path
import shutil
import unittest

from .common import BusinessBusy, atomic_json, digest, now, read_json, sha_file
from .c4_guarded_docker_v1 import run_cpu_container
from .history_prediction import configure
from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
from .local_single_pipeline import MODEL

ROOT = Path('/opt/moe/data/results/deepseek_gamma_13g_system_v2')
EXECUTION = Path('/opt/moe/data/execution/deepseek_gamma_13g_system_v2')
PROJECT = Path('/opt/moe/project')
SCHEMA = 'deepseek-gamma-13g-sampled-v2'
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
PRIOR_GAMMA = Path('/opt/moe/data/results/deepseek_gamma_async_system_v1')
PRIOR_LRU = Path('/opt/moe/data/results/deepseek_13gb_native_smoke_v5')
PRIOR_V1 = Path('/opt/moe/data/results/deepseek_gamma_13g_system_v1')
PRIOR_V1_EXECUTION = Path('/opt/moe/data/execution/deepseek_gamma_13g_system_v1')
STRICT_AUDIT = Path('/opt/moe/data/results/deepseek_gamma_async_13gb_v1/admission_audit.json')
TEST_MODULES = ('tests.test_gamma_13g_system_v2','tests.test_gamma_13g_experiment_v2','tests.test_gamma_13g_micro_v2',
                'tests.test_gamma_13g_report_v2','tests.test_gamma_13g_dispatch_v2','tests.test_gamma_profile_supplement')
NEW_SOURCES = ('moe_am/gamma_13g_system_v2.py','moe_am/gamma_13g_guard_v2.py','moe_am/gamma_13g_experiment_v2.py',
               'moe_am/gamma_13g_dispatch_v2.py','moe_am/gamma_13g_trial_v2.py','tests/test_gamma_13g_dispatch_v2.py',
               'moe_am/gamma_13g_micro_v2.py','moe_am/gamma_13g_report_v2.py','moe_am/gamma_profile_supplement.py',
               'tests/test_gamma_profile_supplement.py','tests/test_gamma_13g_system_v2.py',
               'tests/test_gamma_13g_experiment_v2.py','tests/test_gamma_13g_micro_v2.py','tests/test_gamma_13g_report_v2.py',
               'moe_am/deepseek_segmented_cache_adapter.py','moe_am/expert_cache_segmented192.py',
               'moe_am/deepseek_13gb_lru_timing_v4.py')
_bound = False


@contextlib.contextmanager
def bound_guard_namespace():
    """Specialize only this controller process; old source and other PIDs unchanged.

    The reused guard has a closed whitelist of output directory names. Its
    module globals are rebound during this context only; all monitors/worker
    threads must be closed before exit. Source snapshots record this wrapper.
    """
    global _bound
    from . import gamma_async_guard as guard
    if _bound: raise RuntimeError('Nested or concurrent guard specialization is forbidden')
    original = guard.OUTPUT, guard.EXECUTION
    if (original[0].name != 'deepseek_gamma_async_system_v1'
            or original[1].name != 'deepseek_gamma_async_system_v1'):
        raise RuntimeError('Original guard namespace has changed')
    _bound = True
    guard.OUTPUT, guard.EXECUTION = ROOT, EXECUTION
    try: yield guard
    finally:
        guard.OUTPUT, guard.EXECUTION = original
        _bound = False


def validate_memory_policy(value):
    if (not isinstance(value,dict) or value.get('sampled_target_bytes') != 13_000_000_000
            or value.get('allocator_limit_bytes') != 11_000_000_000
            or value.get('external_context_reserve_bytes') != 2_000_000_000
            or value.get('hard_process_limit') is not False
            or type(value.get('sample_count')) is not int or value['sample_count'] < 1):
        raise ValueError('Missing or incorrect sampled GPU memory policy evidence')
    for k in ('max_sampled_device_used_bytes','max_sampled_compute_process_sum_bytes'):
        if type(value.get(k)) is not int or not 0 <= value[k] <= 13_000_000_000:
            raise ValueError('Invalid or excessive sampled GPU memory: '+k)
    return True


def verify_stage(stage, identity, *, root=ROOT):
    if stage not in ('smoke','request','micro','profile','report'): raise ValueError('Unknown worker stage')
    root=Path(root); marker=root/stage/'complete.json'
    if not marker.exists(): return None
    if marker.is_symlink() or not marker.is_file(): raise ValueError('Unsafe stage receipt')
    value=read_json(marker);outputs=value.get('outputs')
    if (value.get('passed') is not True or value.get('identity')!=identity or value.get('stage')!=stage
            or not isinstance(outputs,dict) or not outputs):
        raise ValueError('Stage receipt identity or outputs differ')
    if stage!='report':validate_memory_policy(value.get('memory_policy'))
    for rel,wanted in outputs.items():
        if not isinstance(rel,str) or Path(rel).is_absolute(): raise ValueError('Unsafe output path')
        p=root/rel
        if (p.is_symlink() or not p.resolve().is_relative_to(root.resolve()) or not p.is_file()
                or sha_file(p)!=wanted):
            raise ValueError('Stage output missing, unsafe or changed: '+rel)
    return value


def _sources():
    # Sources from the last completed full-GPU gamma workflow and the prior
    # native 13G cache smoke must exactly match their accepted frozen versions.
    previous = [read_json(PRIOR_GAMMA/'receipts'/'contracts.json')['sources'],
                read_json(PRIOR_GAMMA/'receipts'/'extra_live.json')['sources'],
                read_json(PRIOR_GAMMA/'receipts'/'extra_full_devices.json')['sources'],
                read_json(PRIOR_LRU/'run_config.json')['sources'],
                read_json(PRIOR_V1/'receipts'/'contracts.json')['sources']]
    required={}
    for group in previous:
        for name,wanted in group.items():
            if name in required and required[name]!=wanted:
                raise ValueError('Prior scientific source identities conflict: '+name)
            required[name]=wanted
    for name in NEW_SOURCES:
        p=PROJECT/name
        if p.is_symlink() or not p.is_file(): raise ValueError('Required new source missing: '+name)
        required[name]=sha_file(p)
    for name,wanted in required.items():
        p=PROJECT/name
        if p.is_symlink() or not p.is_file() or sha_file(p)!=wanted:
            raise ValueError('Frozen or reused source differs: '+name)
    return dict(sorted(required.items()))


def validate_prior_release(outcome,release):
    if (not isinstance(outcome,dict) or not isinstance(release,dict)
            or outcome.get('passed') is not False or outcome.get('exit_code')!=1
            or release.get('released') is not True or release.get('gpu_release',{}).get('verified') is not True
            or release.get('gpu_release',{}).get('remaining_owned_gpu')!=[]):
        raise ValueError('Prior failed experiment GPU/container release is not verified')
    return True


def _prior():
    strict=read_json(STRICT_AUDIT)
    gamma=read_json(PRIOR_GAMMA/'receipts'/'report.json')
    native=read_json(PRIOR_LRU/'receipts'/'native_13gb_smoke.json')
    v1_contract=read_json(PRIOR_V1/'receipts'/'contracts.json')
    failure=PRIOR_V1_EXECUTION/'guard'/'attempts'/'gamma-13g-smoke_20261101T191027_bf574a80'
    outcome=read_json(failure/'complete.json');release=read_json(failure/'release.json')
    if (strict.get('decision',{}).get('admitted') is not False or gamma.get('passed') is not True
            or native.get('passed') is not True or v1_contract.get('passed') is not True):
        raise ValueError('Required existing strict audit / prior receipts differ')
    validate_prior_release(outcome,release)
    return {'strict_13g_audit_sha256':sha_file(STRICT_AUDIT),
            'full_gpu_report_receipt_sha256':sha_file(PRIOR_GAMMA/'receipts'/'report.json'),
            'old_lru_smoke_receipt_sha256':sha_file(PRIOR_LRU/'receipts'/'native_13gb_smoke.json'),
            'v1_contract_sha256':sha_file(PRIOR_V1/'receipts'/'contracts.json'),
            'v1_failed_attempt_sha256':sha_file(failure/'complete.json'),
            'v1_gpu_release_sha256':sha_file(failure/'release.json'),
            'v1_worker_log_sha256':sha_file(failure/'worker.log')}


def _snapshot(sources):
    for name,wanted in sources.items():
        dst=ROOT/'source_snapshot'/name;dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists():
            if dst.is_symlink() or sha_file(dst)!=wanted: raise ValueError('Snapshot differs: '+name)
        else:
            shutil.copy2(PROJECT/name,dst)
            if sha_file(dst)!=wanted: raise ValueError('Snapshot copy differs: '+name)


def _status(phase,**extra):
    value={'schema':SCHEMA,'phase':phase,'updated_at':now(),**extra}
    atomic_json(ROOT/'status.json',value);print(json.dumps(value,ensure_ascii=False),flush=True)


def _verify_contract():
    marker=ROOT/'receipts'/'contracts.json'; data=read_json(marker)
    if (data.get('passed') is not True or data.get('skipped')!=0 or data.get('sources')!=_sources()
            or data.get('prior')!=_prior()):
        raise ValueError('Contract source or prior identity changed')
    for name,wanted in data['sources'].items():
        p=ROOT/'source_snapshot'/name
        if p.is_symlink() or not p.is_file() or sha_file(p)!=wanted: raise ValueError('Source snapshot differs: '+name)
    for key in ('test_log','attempt_complete','release'):
        path=Path(data[key]);expected=data[key+'_sha256']
        if not path.is_file() or path.is_symlink() or sha_file(path)!=expected: raise ValueError('Contract evidence changed: '+key)
    return data


def prepare():
    from .gamma_async_system import _contract_log
    assert_host_io_cap()
    if ROOT.is_symlink() or EXECUTION.is_symlink(): raise ValueError('Unsafe experiment directory')
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        marker=ROOT/'receipts'/'contracts.json'
        if marker.exists(): return _verify_contract()
        sources=_sources();prior=_prior();_snapshot(sources)
        suite=unittest.defaultTestLoader.loadTestsFromNames(TEST_MODULES); count=suite.countTestCases()
        if count < 1: raise ValueError('Contract suite empty')
        plan={'total_gpu_sampled_target_bytes':13_000_000_000,'allocator_limit_bytes':11_000_000_000,
              'external_context_reserve_bytes':2_000_000_000,'expert_slots':256,
              'predictor_reserve_bytes':1_400_000_000,'hard_process_limit':False,
              'sampled_target_accepted_by_user':True,
              'limitation':'Finite-frequency samples cannot rule out an unsampled instantaneous excess.'}
        micro={'events':[{'request_id':'gsm8k:test:642','decode_step':54},
                         {'request_id':'gsm8k:test:642','decode_step':48},
                         {'request_id':'gsm8k:test:426','decode_step':54}],
               'target_layers':[23,2,14,26],
               'methods':['full_eager','gamma_eager','full_graph','gamma_graph'],
               'seed':17,'warmups_per_case':25,'measurements_per_case':1000}
        profile={'request_id':'gsm8k:test:642','max_new_tokens':9,'arms':['Pure','A-S','B-S','B-A','B-C'],
                 'scope':'independent cold-LRU run, profiling only; no reuse of prior 32G overlap'}
        identity=digest({'schema':SCHEMA,'sources':sources,'prior':prior,'model':str(MODEL),
                         'revision':REVISION,'tests':TEST_MODULES,'test_count':count,'memory_plan':plan,
                         'micro_protocol':micro,'profile_protocol':profile})
        with bound_guard_namespace() as guard:
            guard.run_budget(output=ROOT,execution=EXECUTION,additional=128<<20)
            with guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
                configure(monitor,ROOT,MODEL)
                while True:
                    _status('waiting_contracts',identity=identity,lease_path=str(monitor.path))
                    monitor.wait(gpu=False)
                    try:
                        _status('contracts_running',identity=identity,lease_path=str(monitor.path))
                        attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','python3','-m','unittest',
                                                          '-v',*TEST_MODULES],label='gamma-13g-contracts')
                        break
                    except BusinessBusy:monitor.rearm()
                if sources!=_sources() or prior!=_prior(): raise ValueError('Sources changed during contracts')
                log=attempt/'worker.log';result=_contract_log(log.read_text(),count)
                result.update(identity=identity,sources=sources,prior=prior,modules=list(TEST_MODULES),
                    test_log=str(log),test_log_sha256=sha_file(log),
                    attempt_complete=str(attempt/'complete.json'),attempt_complete_sha256=sha_file(attempt/'complete.json'),
                    release=str(attempt/'release.json'),release_sha256=sha_file(attempt/'release.json'),completed_at=now())
                guard.run_budget(output=ROOT,execution=EXECUTION,additional=1<<20)
                config={'schema':SCHEMA,'identity':identity,'model_path':str(MODEL),'model_revision':REVISION,
                        'memory_plan':plan,'dtype':'bfloat16','batch_size':1,'decoding':'greedy',
                        'target_layers':list(range(2,27)),'seed':17,'max_new_tokens':65,
                        'timing_request_ids':['gsm8k:test:642','gsm8k:test:504','gsm8k:test:4',
                                              'gsm8k:test:426','gsm8k:test:363'],
                        'arms':['Pure','A-S','B-S','B-A','B-C'],'rounds':3,
                        'cache':'identical demand-only LRU, cold at each request; no prediction prefetch',
                        'micro_scope':'fixed saved prediction states: 3 layer-23 long-tail events and each event\'s same-token layers 2/14/26 controls; FullRMS/gamma x eager/Graph; no claim of full-model/LRU contention',
                        'micro_events':micro['events'],'micro_target_layers':micro['target_layers'],
                        'micro_methods':micro['methods'],'micro_seed':micro['seed'],
                        'micro_warmups_per_case':micro['warmups_per_case'],
                        'micro_measurements_per_case':micro['measurements_per_case'],
                        'profile_protocol':profile,
                        'business_policy':'existing site GPU priority, fresh visibility and 60 seconds idle',
                        'new_run_budget_bytes':3<<30,'shared_results_budget_bytes':24<<30,
                        'disk_reserve_bytes':20<<30,'prior':prior}
                atomic_json(ROOT/'system_config.json',config)
                result['config_sha256']=sha_file(ROOT/'system_config.json')
                atomic_json(marker,result);_status('contracts_complete',identity=identity)
                return result


def run_phase(stage):
    assert_host_io_cap()
    if stage not in ('smoke','request','micro','profile','report'): raise ValueError('Unknown 13G stage')
    contract=_verify_contract();identity=contract['identity'];config=read_json(ROOT/'system_config.json')
    if (sha_file(ROOT/'system_config.json')!=contract.get('config_sha256')
            or config.get('identity')!=identity): raise ValueError('Frozen configuration changed')
    if stage=='request' and verify_stage('smoke',identity) is None: raise ValueError('Successful smoke required')
    if stage=='micro' and verify_stage('request',identity) is None: raise ValueError('Successful five-arm request stage required')
    if stage=='profile' and verify_stage('micro',identity) is None: raise ValueError('Successful microbenchmark required')
    if stage=='report' and verify_stage('profile',identity) is None: raise ValueError('Completed profile required')
    result=verify_stage(stage,identity)
    if result is not None:return result
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with bound_guard_namespace() as guard:
            with guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
                configure(monitor,ROOT,MODEL)
                while True:
                    _verify_contract();guard.run_budget(output=ROOT,execution=EXECUTION,additional=128<<20)
                    _status('waiting_'+stage,identity=identity,lease_path=str(monitor.path))
                    gpu=stage!='report';monitor.wait(gpu=gpu)
                    job={'stage':stage,'gpu':gpu,'identity':identity,'model_path':str(MODEL),
                         'model_revision':REVISION,'lease_path':str(monitor.path),
                         'output_dir':str(ROOT),'execution_dir':str(EXECUTION),
                         'run_config_path':str(ROOT/'system_config.json')}
                    job_path=EXECUTION/'jobs'/(stage+'.json');atomic_json(job_path,job)
                    try:
                        _status(stage+'_running',identity=identity,lease_path=str(monitor.path))
                        argv=['python','-m',('moe_am.gamma_13g_experiment_v2' if gpu else 'moe_am.gamma_13g_report_v2'),
                              '--job',str(job_path)]
                        attempt=(guard.run_gpu_container(monitor,argv,label='gamma-13g-'+stage) if gpu
                                 else run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=',*argv],label='gamma-13g-report'))
                        break
                    except BusinessBusy:monitor.rearm()
                _verify_contract();result=verify_stage(stage,identity)
                if result is None:raise ValueError('Worker did not commit required stage receipt')
                guard.run_budget(output=ROOT,execution=EXECUTION,additional=1<<20)
                atomic_json(ROOT/'receipts'/(stage+'.json'),{'passed':True,'stage':stage,'identity':identity,
                    'stage_sha256':sha_file(ROOT/stage/'complete.json'),'attempt':str(attempt),
                    'attempt_sha256':sha_file(attempt/'complete.json'),'release_sha256':sha_file(attempt/'release.json'),
                    'memory_policy':result.get('memory_policy'),'completed_at':now()})
                _status(stage+'_complete',identity=identity)
                return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare','smoke','request','micro','profile','report','run','status'))
    cmd=parser.parse_args().command
    if cmd=='status':value=read_json(ROOT/'status.json') if (ROOT/'status.json').is_file() else {'phase':'not_started'}
    elif cmd=='prepare':value=prepare()
    elif cmd in ('smoke','request','micro','profile','report'):value=run_phase(cmd)
    else:
        prepare();run_phase('smoke');run_phase('request');run_phase('micro');run_phase('profile');value=run_phase('report')
        _status('complete',identity=value['identity'])
    print(json.dumps(value,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
