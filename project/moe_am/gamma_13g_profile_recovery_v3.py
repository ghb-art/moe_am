"""Independent CPU audit of a completed profile with an unsuccessful outer guard.

Never changes the old guard or worker receipts and never starts a GPU worker.
"""
from __future__ import annotations
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import shutil
from .common import atomic_json, now, read_json, sha_file
from . import gamma_13g_system_v3 as base
from . import gamma_13g_followup_v3 as follow
from .gamma_13g_recovery_v2 import validate_guard_evidence
ROOT=base.ROOT
EXECUTION=base.EXECUTION
ATTEMPT=EXECUTION/'guard/attempts/gamma-13g-v3-profile_20261101T200904_c335f52f'
AUDIT=ROOT/'recovery/profile_audit.json'
ARMS=('Pure','A-S','B-S','B-A','B-C')
SOURCES=('moe_am/gamma_13g_profile_recovery_v3.py','tests/test_gamma_13g_profile_recovery_v3.py',
         'moe_am/gamma_13g_report_recovered_v3.py','tests/test_gamma_13g_report_recovered_v3.py',
         'moe_am/gamma_13g_profile_recovery_control_v3.py','tests/test_gamma_13g_profile_recovery_control_v3.py')

def sources():
    out={}
    for name in SOURCES:
        p=base.PROJECT/name
        if p.is_symlink() or not p.is_file():raise ValueError('Missing recovery source '+name)
        out[name]=sha_file(p)
    return out

def validate_trials(trials,events):
    if not isinstance(trials,list) or len(trials)!=5 or {t.get('method') for t in trials}!=set(ARMS):raise ValueError('Expected five distinct arms')
    ids=None;native=None;total=0
    for t in trials:
        method=t['method'];e=events.get(method)
        memory=t.get('sampled_memory',{});cache=t.get('cache',{});stats=cache.get('stats',{})
        if (t.get('passed') is not True or t.get('request_id')!='gsm8k:test:642' or t.get('decode_forwards')!=8
            or t.get('stop_reason')!='max_new_tokens' or not isinstance(t.get('generated_token_ids'),list)
            or len(t['generated_token_ids'])!=9 or t.get('prediction_failed')!=0 or t.get('prediction_pending')!=0
            or t.get('prediction_submitted')!=(0 if method=='Pure' else 200)
            or t.get('prediction_completed')!=(0 if method=='Pure' else 200)
            or cache.get('policy')!='demand_only_lru' or cache.get('slots')!=256 or cache.get('cold_at_prefill') is not True
            or stats.get('prefetch_started')!=0 or memory.get('device_samples',0)<1 or memory.get('process_samples',0)<1
            or memory.get('max_device_used_bytes',13_000_000_001)>13_000_000_000
            or memory.get('max_compute_process_sum_bytes',13_000_000_001)>13_000_000_000):raise ValueError('Invalid trial '+method)
        if ids is None:ids=t['generated_token_ids'];native=t.get('native_expert_sha256')
        if t['generated_token_ids']!=ids or not native or t.get('native_expert_sha256')!=native:raise ValueError('Model output or route changed')
        if not isinstance(e,list) or len(e)!=(0 if method=='Pure' else 200):raise ValueError('Prediction event count differs')
        seen=set()
        for row in e:
            key=(row.get('decode_step'),row.get('target_layer'));pred=row.get('predicted_ids')
            if (row.get('method')!=method or row.get('request_id')!=t['request_id'] or key in seen
                or type(key[0]) is not int or not 0<=key[0]<8 or type(key[1]) is not int or not 2<=key[1]<=26
                or not isinstance(pred,list) or len(pred)!=6 or any(type(x) is not int or not 0<=x<64 for x in pred)
                or len(set(pred))!=6):raise ValueError('Invalid event '+method)
            seen.add(key)
        total+=len(e)
    return {'trials':5,'predictions':total,'outputs':26,'per_method_predictions':{m:len(events[m]) for m in ARMS},
            'decode_forwards_each':8,'identical_generated_ids':ids,'identical_native_expert_sha256':native}

def _host_evidence(identity):
    from .gamma_async_guard import BoundContainer,remaining_owned_gpu
    attempt=read_json(ATTEMPT/'complete.json');terminal=read_json(ATTEMPT/'terminal.json');release=read_json(ATTEMPT/'release.json')
    jobpath=EXECUTION/'jobs/profile.json';job=read_json(jobpath);lease=Path(job['lease_path']);marker=ROOT/'profile/complete.json'
    if (job.get('stage')!='profile' or job.get('gpu') is not True or job.get('identity')!=identity
        or Path(job.get('run_config_path','')).resolve()!=(ROOT/'system_config.json').resolve()
        or Path(job.get('output_dir','')).resolve()!=ROOT.resolve() or Path(job.get('execution_dir','')).resolve()!=EXECUTION.resolve()
        or lease.is_symlink() or not lease.resolve().is_relative_to((EXECUTION/'guard/leases').resolve())):raise ValueError('Profile job identity differs')
    lease_data=read_json(lease);validate_guard_evidence(attempt,terminal,release,lease_data,marker.stat().st_mtime)
    if (EXECUTION/'gpu_inflight_or_unknown.json').exists():raise ValueError('Unresolved GPU ownership')
    owner=BoundContainer(attempt['container'],release['attempt_tag']);owner.container_id=release['container_id'];current=owner.inspect(owner.name)
    if current is None or current[0].get('Running') is not False or current[0].get('ExitCode')!=0 or current[0].get('OOMKilled') is not False:raise ValueError('Stopped container not verified')
    known={}
    for row in release.get('known_container_processes',[]):known.setdefault(row['pid'],set()).add(row['start_time'])
    if remaining_owned_gpu(owner.container_id,known):raise ValueError('Owned GPU process remains')
    journal=subprocess.run(['journalctl','-u','moe-gamma-13g-followup-v3.service','-n','60','--no-pager'],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=10).stdout
    if 'Container root PID is not in its cgroup' not in journal:raise ValueError('Guard error text unavailable')
    paths=[ATTEMPT/'complete.json',ATTEMPT/'terminal.json',ATTEMPT/'release.json',ATTEMPT/'worker.log',jobpath,lease]
    return {'outer_guard_passed':False,'outer_guard_error':'Container root PID is not in its cgroup',
            'worker_exit_code':0,'worker_oom_killed':False,'gpu_release_verified':True,'remaining_owned_gpu':[],
            'journal_sha256':hashlib.sha256(journal.encode()).hexdigest(),
            'worker_commit_mtime':marker.stat().st_mtime,'final_lease_observed_at':lease_data['observed_at'],
            'commit_to_lease_seconds':lease_data['observed_at']-marker.stat().st_mtime,
            'files':{str(p):sha_file(p) for p in paths}}

def audit():
    from .gamma_13g_guard_v3 import run_budget
    base.assert_host_io_cap();run_budget(additional=8<<20)
    if AUDIT.exists():return verify_audit()
    source_hashes=sources()
    contract=follow.verify_contract();identity=contract['identity'];stage=base.verify_stage('profile',identity)
    if stage is None or len(stage['outputs'])!=26:raise ValueError('Expected 26 SHA-bound profile outputs')
    if base.controller_receipt('profile',identity) is not None:raise ValueError('Profile already has successful controller receipt')
    host=_host_evidence(identity);p=(ROOT/stage['attempt']).resolve()
    if not p.is_relative_to((ROOT/'profile/attempts').resolve()):raise ValueError('Unsafe attempt directory')
    trials=read_json(p/'trials.json');events={};seen=set()
    for marker in (p/'trials').glob('*/complete.json'):
        m=read_json(marker);trial=marker.parent/'trial.json';events_path=marker.parent/'events.jsonl.gz'
        for path in (marker,trial,events_path):
            rel=str(path.relative_to(ROOT))
            if rel not in stage['outputs'] or stage['outputs'][rel]!=sha_file(path):raise ValueError('Trial not SHA-bound')
        t=read_json(trial);method=t.get('method')
        if (method in seen or m.get('passed') is not True or m.get('identity')!=identity or m.get('method')!=method
            or m.get('trial_sha256')!=sha_file(trial) or m.get('events_sha256')!=sha_file(events_path)
            or t not in trials):raise ValueError('Trial receipt differs')
        seen.add(method)
        with gzip.open(events_path,'rt') as f:events[method]=[json.loads(line) for line in f if line.strip()]
    checked=validate_trials(trials,events)
    mem=read_json(p/'memory_guard.json');policy=stage['memory_policy']
    if (mem.get('samples')!=policy['sample_count'] or mem.get('max_sampled_device_used_bytes')!=policy['max_sampled_device_used_bytes']
        or mem.get('max_sampled_compute_process_sum_bytes')!=policy['max_sampled_compute_process_sum_bytes']
        or not mem.get('business_guard_events') or any(e.get('state',{}).get('idle') is not True
        or e.get('state',{}).get('gpu_service_blockers')!=[] for e in mem['business_guard_events'])):raise ValueError('Memory/guard audit differs')
    if _host_evidence(identity)!=host:raise ValueError('Guard evidence changed during audit')
    for name,wanted in source_hashes.items():
        target=ROOT/'recovery_source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if target.is_symlink() or sha_file(target)!=wanted:raise ValueError('Recovery snapshot differs')
        else:shutil.copy2(base.PROJECT/name,target)
        if sha_file(target)!=wanted:raise ValueError('Recovery snapshot copy differs')
    if source_hashes!=sources():raise ValueError('Recovery sources changed during audit')
    data={'sources':source_hashes,'passed':True,'stage':'profile_independent_audit','identity':identity,'worker_complete_sha256':sha_file(ROOT/'profile/complete.json'),
          'followup_contract_sha256':sha_file(ROOT/'receipts/profile_contracts.json'),'guard':host,'checked':checked,
          'sampled_memory':policy,'completed_at':now(),
          'limitations':['The outer profile guard remains failed; this is an independent audit, not a successful guard receipt.',
            'Root PID/cgroup exit race is consistent with the evidence but not proven.',
            'Final saved lease is later than profile commit; it does not independently reconstruct the lease at commit.',
            'Finite-rate GPU sampling does not provide a hard instantaneous cap.']}
    atomic_json(AUDIT,data);return data

def verify_audit():
    value=read_json(AUDIT);contract=follow.verify_contract();identity=contract['identity'];guard=value.get('guard',{});checked=value.get('checked',{})
    if (value.get('sources')!=sources() or value.get('passed') is not True or value.get('stage')!='profile_independent_audit' or value.get('identity')!=identity
        or value.get('worker_complete_sha256')!=sha_file(ROOT/'profile/complete.json')
        or value.get('followup_contract_sha256')!=sha_file(ROOT/'receipts/profile_contracts.json')
        or guard.get('outer_guard_passed') is not False or guard.get('worker_exit_code')!=0 or guard.get('gpu_release_verified') is not True
        or checked.get('outputs')!=26 or checked.get('trials')!=5 or checked.get('predictions')!=800):raise ValueError('Profile independent audit changed')
    for name,wanted in value['sources'].items():
        p=ROOT/'recovery_source_snapshot'/name
        if p.is_symlink() or not p.is_file() or sha_file(p)!=wanted:raise ValueError('Recovery source snapshot changed')
    if len(guard.get('files',{}))!=6:raise ValueError('Incomplete guard evidence')
    for path,wanted in guard.get('files',{}).items():
        if sha_file(path)!=wanted:raise ValueError('Profile guard evidence changed')
    if base.verify_stage('profile',identity) is None:raise ValueError('Profile stage missing')
    return value
