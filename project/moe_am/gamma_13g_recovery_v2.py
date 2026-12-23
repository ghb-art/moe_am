"""Evidence-bound continuation after the v2 request guard's exit-time error.

This separate controller never changes the frozen v2 source, its failed guard
attempt, worker receipt, or the platform. A failed guard is retained as failed.
Only after independent request and release verification does it invoke the
original guarded micro, profile and report stages. Any later guard failure
halts; an existing worker completion without its own controller success receipt
is never silently promoted.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from .common import atomic_json, now, read_json, sha_file
from .gamma_13g_system_v2 import ROOT, EXECUTION, PROJECT, _verify_contract, run_phase, verify_stage
from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap

RECOVERY=ROOT/'recovery'
GUARD_ATTEMPT=EXECUTION/'guard'/'attempts'/'gamma-13g-request_20261101T192450_ccc6640b'
PREVIOUS=Path('/opt/moe/data/results/deepseek_gamma_async_system_v1')
UNIT='moe-gamma-13g-system-v2.service'
TEST='tests.test_gamma_13g_recovery_v2'
SOURCE_FILES=('moe_am/gamma_13g_recovery_v2.py','tests/test_gamma_13g_recovery_v2.py')
FINAL_NOTE=('# 13G 恢复链路说明\n\n'
      '75 轮 worker 完成后外层 guard 因根 PID/cgroup 校验异常判失败；该失败记录保留，未改写为通过。'
      '独立审计核对 worker 输出、逐事件参考、lease、容器状态、GPU 释放与采样证据后，'
      '才使用原平台优先守护器分别继续 micro、profile 和 report。退出竞态只是与证据一致的假设，并非已证明根因。'
      '最后保存的 lease 观测晚于 worker 提交，不能独立还原提交时的 lease；冻结的 worker 源码在提交前调用 check_lease。'
      '13 GB 是 allocator 限额与有限频率采样目标，不保证采样间瞬时峰值。\n')


def validate_guard_evidence(attempt,terminal,release,lease,committed_time):
    if (not all(isinstance(x,dict) for x in (attempt,terminal,release,lease))
            or attempt.get('passed') is not False or attempt.get('failure')!='RuntimeError'
            or attempt.get('business_revoked') is not False or attempt.get('exit_code')!=0
            or terminal.get('Running') is not False or terminal.get('Status')!='exited'
            or terminal.get('ExitCode')!=0 or terminal.get('OOMKilled') is not False or terminal.get('Pid')!=0
            or release.get('released') is not True
            or release.get('container_id')!=attempt.get('container_id')
            or release.get('name')!=attempt.get('container')
            or release.get('gpu_release',{}).get('verified') is not True
            or release.get('gpu_release',{}).get('remaining_owned_gpu')!=[]
            or lease.get('idle') is not True or lease.get('error') is not None
            or lease.get('gpu_service_blockers')!=[] or lease.get('foreign_gpu_pids')!=[]
            or not isinstance(lease.get('observed_at'),(float,int))
            or not isinstance(lease.get('expires_at'),(float,int))
            or not isinstance(committed_time,(float,int))
            or committed_time>lease['expires_at']):
        raise ValueError('Guard failure, exit, release, or final lease evidence is insufficient')
    return True


def validate_trial_samples(trial,evidence,*,owned_gpu_pids=None):
    if not isinstance(evidence,dict) or not isinstance(trial,dict):raise ValueError('Missing memory evidence')
    start,end=evidence.get('start_ns'),evidence.get('end_ns')
    ds,ps=evidence.get('device_samples'),evidence.get('process_samples');sample=trial.get('sampled_memory') or {}
    if (type(start) is not int or type(end) is not int or not 0<=start<=end
            or not isinstance(ds,list) or not ds or not isinstance(ps,list) or not ps
            or len(ds)!=sample.get('device_samples') or len(ps)!=sample.get('process_samples')):
        raise ValueError('Missing or inconsistent per-request sample window')
    device=[];process=[]
    for row in ds:
        if (type(row.get('sample_monotonic_ns')) is not int or not start<=row['sample_monotonic_ns']<=end
                or type(row.get('used_bytes')) is not int or row['used_bytes']<0
                or row['used_bytes']+(1<<20)>13_000_000_000):raise ValueError('Invalid device sample')
        device.append(row['used_bytes'])
    for row in ps:
        values=row.get('processes')
        if (type(row.get('sample_monotonic_ns')) is not int or not start<=row['sample_monotonic_ns']<=end
                or not isinstance(values,list) or any(type(v.get('pid')) is not int or v['pid']<1
                    or type(v.get('used_bytes')) is not int or v['used_bytes']<0 for v in values)):
            raise ValueError('Invalid process sample')
        if owned_gpu_pids is not None and (not values or any(v['pid'] not in owned_gpu_pids for v in values)):
            raise ValueError('GPU sample contains an unknown or missing owned process')
        used=sum(v['used_bytes'] for v in values)
        if used>13_000_000_000:raise ValueError('Sampled process total exceeded target')
        process.append(used)
    if (max(device)!=sample.get('max_device_used_bytes')
            or max(process)!=sample.get('max_compute_process_sum_bytes')):
        raise ValueError('Per-request memory maxima differ from saved samples')
    return True


def compare_event(event,reference):
    left=event.get('predicted_ids');right=reference.get('predicted_experts') if isinstance(reference,dict) else None
    if (not isinstance(left,list) or not isinstance(right,list) or len(left)!=6 or len(right)!=6
            or len(set(left))!=6 or len(set(right))!=6
            or any(type(x) is not int or not 0<=x<64 for x in left+right)
            or set(left)!=set(right)
            or event.get('candidate')!=reference.get('candidate')
            or event.get('fallback_reason')!=reference.get('fallback_reason')):
        raise ValueError('Saved per-event result differs from same-device reference')
    return True


def _sources():
    result={}
    for name in SOURCE_FILES:
        path=PROJECT/name
        if path.is_symlink() or not path.is_file():raise ValueError('Recovery source missing: '+name)
        result[name]=sha_file(path)
    return result


def _snapshot(sources):
    import shutil
    for rel,wanted in sources.items():
        dst=RECOVERY/'source_snapshot'/rel;dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists():
            if dst.is_symlink() or sha_file(dst)!=wanted:raise ValueError('Recovery snapshot differs')
        else:
            shutil.copy2(PROJECT/rel,dst)
            if sha_file(dst)!=wanted:raise ValueError('Recovery snapshot copy differs')


def prepare():
    from .gamma_async_system import _contract_log
    from .gamma_13g_guard_v2 import run_budget
    assert_host_io_cap();_verify_contract();run_budget(additional=8<<20)
    if RECOVERY.is_symlink():raise ValueError('Unsafe recovery directory')
    RECOVERY.mkdir(parents=True,exist_ok=True);path=RECOVERY/'contracts.json'
    sources=_sources()
    if path.exists():
        record=read_json(path)
        if (record.get('passed') is not True or record.get('sources')!=sources
                or sha_file(RECOVERY/'cpu_tests.log')!=record.get('test_log_sha256')):
            raise ValueError('Existing recovery contract differs')
        _snapshot(sources);return record
    _snapshot(sources)
    count=unittest.defaultTestLoader.loadTestsFromName(TEST).countTestCases()
    if count<1:raise ValueError('Recovery contract suite is empty')
    result=subprocess.run([sys.executable,'-m','unittest','-v',TEST],stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,text=True,timeout=60,check=False)
    outcome=_contract_log(result.stdout,count)
    if result.returncode or _sources()!=sources:raise ValueError('Recovery contracts failed or source changed')
    log=RECOVERY/'cpu_tests.log'
    with log.open('x',encoding='utf-8') as f:f.write(result.stdout);f.flush();os.fsync(f.fileno())
    outcome.update(sources=sources,tests=[TEST],test_log_sha256=sha_file(log),
                   prior_contract_sha256=sha_file(ROOT/'receipts'/'contracts.json'),completed_at=now())
    atomic_json(path,outcome);return outcome


def _host_release_evidence():
    from .gamma_async_guard import BoundContainer, remaining_owned_gpu
    attempt=read_json(GUARD_ATTEMPT/'complete.json');terminal=read_json(GUARD_ATTEMPT/'terminal.json')
    release=read_json(GUARD_ATTEMPT/'release.json');job=read_json(EXECUTION/'jobs'/'request.json')
    lease_path=Path(job['lease_path'])
    if (lease_path.is_symlink() or not lease_path.resolve().is_relative_to((EXECUTION/'guard'/'leases').resolve())
            or job.get('stage')!='request' or job.get('gpu') is not True
            or Path(job.get('run_config_path','')).resolve()!=(ROOT/'system_config.json').resolve()
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve()
            or Path(job.get('execution_dir','')).resolve()!=EXECUTION.resolve()):
        raise ValueError('Request lease or job is not bound to the failed attempt')
    lease=read_json(lease_path);marker=ROOT/'request'/'complete.json'
    validate_guard_evidence(attempt,terminal,release,lease,marker.stat().st_mtime)
    if job.get('identity')!=read_json(marker).get('identity'):raise ValueError('Job/worker identity differs')
    if (EXECUTION/'gpu_inflight_or_unknown.json').exists():raise RuntimeError('Unresolved GPU ownership barrier')
    owner=BoundContainer(attempt['container'],release['attempt_tag']);owner.container_id=release['container_id']
    current=owner.inspect(owner.name)
    if current is None:raise RuntimeError('Failed attempt container identity is no longer inspectable')
    state=current[0]
    if (state.get('Running') is not False or state.get('ExitCode')!=0 or state.get('OOMKilled') is not False):
        raise RuntimeError('Current bound container state is not a normal stopped worker')
    known={}
    for row in release.get('known_container_processes',[]):known.setdefault(row['pid'],set()).add(row['start_time'])
    if remaining_owned_gpu(owner.container_id,known):raise RuntimeError('Prior GPU owner is still present')
    command=['journalctl','-u',UNIT,'-n','50','--no-pager']
    journal=subprocess.run(command,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=10).stdout
    if 'Container root PID is not in its cgroup' not in journal:
        raise ValueError('Expected guard failure text not found in preserved journal')
    paths={'attempt':GUARD_ATTEMPT/'complete.json','terminal':GUARD_ATTEMPT/'terminal.json',
           'release':GUARD_ATTEMPT/'release.json','job':EXECUTION/'jobs'/'request.json',
           'lease':lease_path,'worker_log':GUARD_ATTEMPT/'worker.log'}
    return {'files':{str(p):sha_file(p) for p in paths.values()},
            'container_id':release['container_id'],'worker_exit_code':0,'worker_oom_killed':False,
            'outer_guard_attempt_passed':False,'outer_guard_error':'Container root PID is not in its cgroup',
            'journal_sha256':__import__('hashlib').sha256(journal.encode()).hexdigest(),
            'gpu_release_verified':True,'current_owned_gpu_processes':[],
            'lease_idle':True,'lease_expires_at':lease['expires_at'],
            'final_lease_observed_at':lease['observed_at'],
            'worker_stage_commit_mtime':marker.stat().st_mtime,
            'final_lease_observed_minus_commit_seconds':lease['observed_at']-marker.stat().st_mtime,
            'lease_scope':'Final saved lease was observed separately, not necessarily at worker commit. The frozen worker code also invokes check_lease before committing; exact commit-time lease snapshot was not retained.',
            'diagnosis':'Consistent with an exit/cgroup enumeration race, but exact interleaving is not proven.'}


def _verify_reference_results(base,trials,outputs,owned_gpu_pids):
    from .gamma_async_experiment import _full_reference
    from .local_single_benchmark import _reference
    from .gamma_async_report import _trial_index, summarize_delivery
    expected=_trial_index(trials);ids=sorted({t['request_id'] for t in trials})
    refs={rid:{'old':_reference(rid)[0],**_full_reference(PREVIOUS,rid)} for rid in ids}
    events=[];found=set();peaks=[]
    previous_done=read_json(PREVIOUS/'request'/'complete.json')
    old_trial_paths=[p for p in previous_done['outputs'] if p.endswith('/trials.json')]
    if len(old_trial_paths)!=1:raise ValueError('Previous full-GPU trial reference missing')
    oldpath=PREVIOUS/old_trial_paths[0]
    if sha_file(oldpath)!=previous_done['outputs'][old_trial_paths[0]]:raise ValueError('Prior trial data changed')
    oldtrials=read_json(oldpath);oldby={}
    for t in oldtrials:oldby.setdefault(t['request_id'],t)
    for receipt_path in base.glob('trials/*/complete.json'):
        entry=read_json(receipt_path);parent=receipt_path.parent
        trialpath=parent/'trial.json';eventpath=parent/'events.jsonl.gz';samplepath=parent/'memory_samples.json'
        for path in (receipt_path,trialpath,eventpath,samplepath):
            rel=str(path.relative_to(ROOT))
            if rel not in outputs or path.is_symlink() or sha_file(path)!=outputs[rel]:
                raise ValueError('Trial evidence is not bound to worker output SHA: '+rel)
        if (entry.get('passed') is not True or sha_file(trialpath)!=entry.get('trial_sha256')
                or sha_file(eventpath)!=entry.get('events_sha256')):raise ValueError('Trial receipt changed')
        t=read_json(trialpath);key=(t['request_id'],t['round'],t['method'])
        if key in found or key not in expected or t!=expected[key]:raise ValueError('Trial identity/data mismatch')
        found.add(key);old=oldby[t['request_id']]
        if any(t[k]!=old[k] for k in ('generated_token_ids','stop_reason','native_expert_sha256','decode_forwards')):
            raise ValueError('Native output differs from prior same-input run')
        validate_trial_samples(t,read_json(samplepath),owned_gpu_pids=owned_gpu_pids)
        peaks.append(t['sampled_memory']['max_device_used_bytes'])
        with gzip.open(eventpath,'rt',encoding='utf-8') as stream:
            for line in stream:
                e=json.loads(line);m=e['method'];coord=(e['decode_step'],e['target_layer'])
                if m not in ('A-S','B-S','B-A','B-C') or (e['request_id'],e['round'],m)!=key:
                    raise ValueError('Unexpected event identity')
                source='old' if m=='A-S' else ('cpu' if m=='B-C' else 'gpu')
                compare_event(e,refs[e['request_id']][source][coord]);events.append(e)
    if found!=set(expected) or len(events)!=96_000:raise ValueError('Trial/event coverage differs')
    delivery=summarize_delivery(events,trials);counts=Counter(e['method'] for e in events)
    return {'trials':len(found),'events':len(events),'per_method_events':dict(counts),
            'per_trial_memory_max_bytes':max(peaks),'delivery_validated':len(delivery['events']),
            'prior_request_trials_sha256':sha_file(oldpath)}


def audit_request():
    from .gamma_13g_guard_v2 import run_budget
    from .gamma_13g_report_v2 import verify_memory_trials, verify_dispatch_audits
    assert_host_io_cap();contract=_verify_contract();identity=contract['identity'];prepare()
    if (sha_file(ROOT/'system_config.json')!=contract.get('config_sha256')
            or read_json(ROOT/'system_config.json').get('identity')!=identity):
        raise ValueError('Frozen v2 runtime configuration differs')
    evidence_path=RECOVERY/'request_audit.json'
    if evidence_path.exists():return verify_audit()
    run_budget(additional=8<<20);host=_host_release_evidence()
    completed=verify_stage('request',identity)
    if completed is None:raise ValueError('Request worker did not complete')
    base=(ROOT/completed['attempt']).resolve()
    if not base.is_relative_to((ROOT/'request'/'attempts').resolve()):raise ValueError('Unsafe request attempt')
    trials=read_json(base/'trials.json');verify_memory_trials(trials);verify_dispatch_audits(trials)
    release=read_json(GUARD_ATTEMPT/'release.json')
    owned={row['pid'] for row in release.get('observed_owned_gpu_processes',[])}
    if not owned or any(type(pid) is not int or pid<1 for pid in owned):
        raise ValueError('No verified prior owned GPU process')
    checked=_verify_reference_results(base,trials,completed['outputs'],owned)
    summary=read_json(base/'memory_guard.json')
    if (summary.get('samples')!=completed['memory_policy']['sample_count']
            or summary.get('max_sampled_device_used_bytes')!=completed['memory_policy']['max_sampled_device_used_bytes']
            or summary.get('max_sampled_compute_process_sum_bytes')!=completed['memory_policy']['max_sampled_compute_process_sum_bytes']
            or not summary.get('business_guard_events')
            or any(e.get('state',{}).get('idle') is not True or e.get('state',{}).get('gpu_service_blockers')!=[]
                   for e in summary['business_guard_events'])):
        raise ValueError('Worker memory/guard summary differs from completed stage')
    # Recheck after potentially long audit; the platform may legitimately own
    # the GPU, but no GPU context from the failed container may remain.
    end=_host_release_evidence()
    if end['files']!=host['files']:raise ValueError('Failed-attempt evidence changed during audit')
    data={'passed':True,'stage':'request_independent_audit','identity':identity,'source_sha256':_sources(),
          'recovery_contract_sha256':sha_file(RECOVERY/'contracts.json'),
          'v2_contract_sha256':sha_file(ROOT/'receipts'/'contracts.json'),
          'worker_complete_sha256':sha_file(ROOT/'request'/'complete.json'),
          'verified_output_sha_count':len(completed['outputs']),'worker_sampled_memory':completed['memory_policy'],
          'checked':checked,'host_guard':host,'completed_at':now(),
          'limitations':['Original outer guard remains failed; this audit is separate and does not create a successful guard receipt.',
                         'Exit/cgroup race is a supported hypothesis, not a proven exact interleaving.',
                         'The final saved lease was observed after worker commit and does not independently reconstruct the commit-time lease; frozen worker source includes a check_lease immediately before commit.',
                         'NVML sampling is an operational target, not a hard instantaneous bound.']}
    atomic_json(evidence_path,data)
    print(json.dumps({'stage':'request_independent_audit','passed':True,'identity':identity,
                      'path':str(evidence_path),'outputs':len(completed['outputs']),'checked':checked},ensure_ascii=False),flush=True)
    return data


def verify_audit():
    data=read_json(RECOVERY/'request_audit.json');contract=_verify_contract()
    checked=data.get('checked',{});host=data.get('host_guard',{})
    if (data.get('passed') is not True or data.get('stage')!='request_independent_audit'
            or data.get('identity')!=contract['identity'] or data.get('source_sha256')!=_sources()
            or data.get('recovery_contract_sha256')!=sha_file(RECOVERY/'contracts.json')
            or data.get('v2_contract_sha256')!=sha_file(ROOT/'receipts'/'contracts.json')
            or data.get('worker_complete_sha256')!=sha_file(ROOT/'request'/'complete.json')
            or checked.get('trials')!=75 or checked.get('events')!=96_000
            or checked.get('delivery_validated')!=96_000
            or checked.get('per_method_events')!={m:24_000 for m in ('A-S','B-S','B-A','B-C')}
            or host.get('outer_guard_attempt_passed') is not False
            or host.get('worker_exit_code')!=0 or host.get('worker_oom_killed') is not False
            or host.get('gpu_release_verified') is not True or host.get('current_owned_gpu_processes')!=[]):
        raise ValueError('Independent recovery audit identity changed')
    for path,wanted in data.get('host_guard',{}).get('files',{}).items():
        if sha_file(path)!=wanted:raise ValueError('Failed guard/release evidence changed')
    if verify_stage('request',contract['identity']) is None:raise ValueError('Audited request stage missing')
    return data


def _controller_stage_receipt(stage,identity):
    path=ROOT/'receipts'/(stage+'.json')
    if not path.exists():return None
    result=read_json(path);marker=ROOT/stage/'complete.json'
    if (result.get('passed') is not True or result.get('stage')!=stage or result.get('identity')!=identity
            or result.get('stage_sha256')!=sha_file(marker)):
        raise ValueError('Controller receipt differs for '+stage)
    attempt=Path(result.get('attempt',''))
    if (not attempt.is_dir() or attempt.is_symlink()
            or not attempt.resolve().is_relative_to((EXECUTION/'guard'/'attempts').resolve())):
        raise ValueError('Unsafe or missing guarded attempt for '+stage)
    complete_path=attempt/'complete.json';release_path=attempt/'release.json'
    if (complete_path.is_symlink() or release_path.is_symlink() or not complete_path.is_file()
            or not release_path.is_file() or sha_file(complete_path)!=result.get('attempt_sha256')
            or sha_file(release_path)!=result.get('release_sha256')):
        raise ValueError('Guard attempt/release evidence changed for '+stage)
    completed,release=read_json(complete_path),read_json(release_path)
    gpu=stage!='report'
    if (completed.get('passed') is not True or completed.get('GPU') is not gpu
            or completed.get('exit_code')!=0 or completed.get('business_revoked') is not False
            or release.get('released') is not True
            or gpu and (release.get('gpu_release',{}).get('verified') is not True
                        or release.get('gpu_release',{}).get('remaining_owned_gpu')!=[])):
        raise ValueError('Guard/controller success or release is insufficient for '+stage)
    return result


def guard_stage(stage,identity):
    if stage not in ('micro','profile','report'):raise ValueError('Unknown continuation stage')
    existing=verify_stage(stage,identity)
    if existing is not None and _controller_stage_receipt(stage,identity) is None:
        raise RuntimeError('Worker stage exists without a successful controller receipt; independent new audit required: '+stage)
    result=run_phase(stage)
    if _controller_stage_receipt(stage,identity) is None:
        raise RuntimeError('Stage returned without a successful guard/controller receipt: '+stage)
    return result


def resume():
    from .gamma_13g_guard_v2 import run_budget
    assert_host_io_cap();prepare();audit=verify_audit();identity=audit['identity'];_host_release_evidence()
    for stage in ('micro','profile','report'):
        # Do not turn a later guard failure into success. An exception exits
        # immediately; re-entry sees the unaccepted worker stage and stops.
        print(json.dumps({'phase':'recovery_'+stage,'identity':identity},ensure_ascii=False),flush=True)
        guard_stage(stage,identity)
    run_budget(additional=1<<20)
    note=RECOVERY/'final_limitations.md';marker=RECOVERY/'continuation_complete.json'
    if note.is_symlink() or marker.is_symlink():raise ValueError('Unsafe recovery completion path')
    if note.exists():
        if note.read_text(encoding='utf-8')!=FINAL_NOTE:raise ValueError('Prior recovery note differs')
    else:
        with note.open('x',encoding='utf-8') as f:
            f.write(FINAL_NOTE);f.flush();os.fsync(f.fileno())
    if marker.exists():
        old=read_json(marker)
        if (old.get('passed') is not True or old.get('identity')!=identity
                or old.get('request_audit_sha256')!=sha_file(RECOVERY/'request_audit.json')
                or old.get('limitations_note_sha256')!=sha_file(note)
                or old.get('later_stage_receipts')!={s:sha_file(ROOT/'receipts'/(s+'.json')) for s in ('micro','profile','report')}):
            raise ValueError('Prior recovery completion differs')
        return old
    result={'passed':True,'identity':identity,'request_audit_sha256':sha_file(RECOVERY/'request_audit.json'),
            'later_stage_receipts':{s:sha_file(ROOT/'receipts'/(s+'.json')) for s in ('micro','profile','report')},
            'limitations_note_sha256':sha_file(note),'completed_at':now(),
            'scope':'Later stages accepted; original request guard attempt remains failed.'}
    atomic_json(marker,result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=('prepare','audit','resume','run'))
    cmd=parser.parse_args().command
    if cmd=='prepare':result=prepare()
    elif cmd=='audit':result=audit_request()
    elif cmd=='resume':result=resume()
    else:prepare();audit_request();result=resume()
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
