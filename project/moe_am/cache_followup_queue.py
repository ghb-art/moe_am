"""Chain the WildChat expert-weight-cache comparison behind the sealed history grid."""
from __future__ import annotations

import argparse
import csv
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import random
import subprocess
import time
from unittest.mock import patch
import uuid

from .common import BusinessBusy, atomic_json, digest, now, read_json, sha_file
from . import history_bank_grid40 as grid
from . import paper_wildchat_supervisor as limits
from .speculating_experts import usable


ROOT = grid.ROOT.with_name('deepseek_wildchat_cache_followup_v1')
EXECUTION = grid.EXECUTION.with_name(ROOT.name)
UPSTREAM_UNIT = 'moe-history-bank-grid40-weighted-v2.service'
UNIT = 'moe-wildchat-cache-followup-v1.service'
POLICIES = ('lru', 'recent16', 'decay8', 'slru')
ARMS = ('demand', 'local')
PROJECT = Path(__file__).resolve().parent.parent


def budget(extra=0):
    return limits.budget(extra, root=ROOT, execution=EXECUTION)


def checked_outputs(folder, outputs):
    if not isinstance(outputs, dict) or not outputs:
        raise ValueError(f'Empty result manifest in {folder}')
    for name, expected in outputs.items():
        path = Path(name)
        if path.is_absolute() or '..' in path.parts or sha_file(folder/path) != expected:
            raise ValueError(f'Changed or invalid result: {folder}/{name}')


def upstream_configuration(base):
    """Called after the upstream service exits. A failed scientific check is not a fallback."""
    receipt = read_json(base/'complete.json')
    choice = read_json(base/'choice.json')
    weight = read_json(base/'weight_choice.json')
    checked_outputs(base, {'choice.json':receipt['choice_sha256'], 'summary.md':receipt['summary_sha256'],
                           'weight_choice.json':receipt['weight_choice_sha256']})
    if (choice['weight_lock_sha256'] != receipt['weight_choice_sha256']
            or choice['config_sha256'] != sha_file(base/'config.json')
            or choice['attention_percent'] != weight['attention_percent'] or choice['policy'] != 'lru'
            or weight['attention_percent'] != 40 or weight['moe_percent'] != 60):
        raise ValueError('The sealed history choice does not match the 40:60 LRU design')
    owners = receipt['predecessors']
    required = {'contracts','select','sources','export','development','17','23','screen'}
    has_choice = choice['coarse'] is not None
    if has_choice != bool(receipt['final1600']):
        raise ValueError('Incomplete 1600-question confirmation')
    if has_choice:
        required |= {'full1600','report'}
    if not required.issubset(owners):
        raise ValueError('Incomplete upstream owners')
    for stage, expected in owners.items():
        owner = base/(stage+'_owner.json')
        if stage not in grid.STAGES or expected != sha_file(owner):
            raise ValueError('Upstream owner receipt changed')
        provenance = read_json(owner)
        artifact = base/grid.proof(stage).relative_to(grid.ROOT)
        if sha_file(artifact) != provenance['sha256'] or not usable(Path(provenance['attempt']), stage in grid.GPU):
            raise ValueError(f'Upstream artifact or resource release unverified at {stage}')
    coarse,fine=1000,64
    reason='No screened arm met the predeclared two-order limits'
    if has_choice:
        report = read_json(base/'full1600/report.json')
        if (report['choice_sha256'] != receipt['choice_sha256']
                or report['weight_lock_sha256'] != receipt['weight_choice_sha256']
                or report['worker_sha256'] != sha_file(base/'full1600/worker_complete.json')):
            raise ValueError('Confirmation report identity changed')
        checked_outputs(base, report['files'])
        passed=report['acceptance']['both_points_within_limits']
        if type(passed) is not bool:
            raise ValueError('Missing original point-estimate acceptance')
        if passed:
            coarse,fine=choice['coarse'],choice['fine']
            reason='Capacity passed the two-order screen and original 1600 point-estimate limits'
        else:
            reason='Screened capacity exceeded original 1600 point-estimate precision budget'
    return dict(coarse=coarse,fine=fine,attention_percent=weight['attention_percent'],
                bank_root=str(base),history_choice_reason=reason,
                binding=dict(upstream_sha256=sha_file(base/'complete.json'),
                             weight_sha256=receipt['weight_choice_sha256'],choice_sha256=receipt['choice_sha256']))


def service_state(unit):
    process = subprocess.run(['systemctl','show',unit,'-p','ActiveState','-p','MainPID','-p','Result','-p','LoadState'],
                             capture_output=True,text=True,timeout=8)
    data = dict(line.split('=',1) for line in process.stdout.splitlines() if '=' in line)
    if (process.returncode not in (0,4) or not {'ActiveState','LoadState'}.issubset(data)
            or data['ActiveState'] not in ('active','activating','deactivating','inactive','failed','reloading','maintenance')):
        raise RuntimeError('Cannot determine upstream systemd state: '+repr(data))
    return data


def publish(phase, **values):
    atomic_json(ROOT/'status.json',dict(phase=phase,updated=now(),**values))


def wait_upstream():
    last=None
    while True:
        unit=service_state(UPSTREAM_UNIT)
        state=read_json(grid.ROOT/'status.json')
        key=(unit['ActiveState'],state.get('phase'))
        if key != last:
            publish('waiting_for_upstream',upstream=str(grid.ROOT),unit=unit,upstream_phase=state.get('phase'))
            last=key
        if ((grid.ROOT/'complete.json').exists() and state.get('phase')=='complete'
                and unit['ActiveState']=='inactive' and unit.get('Result','success')=='success'
                and unit.get('MainPID','0')=='0'):
            # Synchronize with the writer even if an operator ran it beyond its original unit.
            with (grid.EXECUTION/'controller.lock').open('rb') as upstream_lock:
                try:
                    fcntl.flock(upstream_lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    return upstream_configuration(grid.ROOT)
        time.sleep(30)


def arm_order(policies):
    matched=[(p,a) for p in policies for a in ARMS]
    random.Random(17).shuffle(matched)
    return matched


def schedule(policies):
    if list(policies[:2]) != ['lru','recent16'] or len(policies) not in (2,3) or len(set(policies)) != len(policies) or set(policies)-set(POLICIES):
        raise ValueError('Screen must select the two reference policies and at most one prespecified candidate')
    for p,a in arm_order(POLICIES):
        yield 'smoke',p,a,0
    ring=arm_order(policies)
    for round_no in range(3):
        shift=round_no*(len(ring)//2+1)%len(ring)
        for p,a in ring[shift:]+ring[:shift]:
            yield 'timing',p,a,round_no
    for p,a in ring:
        yield 'diagnose',p,a,0


def verify_smokes(base):
    expected = predicted = None
    identities = {}
    for policy in POLICIES:
        for arm in ARMS:
            folder=base/'runs'/'smoke'/policy/arm/'r0'
            result=read_json(folder/'complete.json')
            with (folder/'requests.csv').open(newline='') as stream:
                rows=list(csv.DictReader(stream))
            if (result['rows']!=2 or len(rows)!=2 or
                    any(int(row['decode_steps'])!=8 for row in rows) or
                    len({row['id'] for row in rows})!=2):
                raise ValueError('The two fixed smoke requests did not supply eight native steps each')
            fixed=[(r['id'],r['decode_steps'],r['generated_sha256'],r['stop_reason'],r['native_expert_sha256']) for r in rows]
            if expected is None:
                expected=fixed
            elif fixed!=expected:
                raise ValueError('Generated IDs, stop reason or native routes changed between smoke arms')
            x=[r['prediction_sha256'] for r in rows]
            if arm=='local':
                if not all(x):
                    raise ValueError('Missing local smoke prediction fingerprints')
                if predicted is None:
                    predicted=x
                elif predicted!=x:
                    raise ValueError('Expert weight-cache strategy changed a local smoke forecast')
            elif any(x):
                raise ValueError('Demand smoke generated a prediction')
            identities[f'{policy}_{arm}']=sha_file(folder/'complete.json')
    atomic_json(base/'smoke_verified.json',dict(passed=True,groups=identities,
                request_ids=[r[0] for r in expected],cases=len(identities)))


def stage_attempt(label, proof, command, *, gpu=False, job=None):
    """Use the existing fixed-image owner, limits and platform-priority observer."""
    from coarse1000_sampled_v1 import runtime
    from . import gamma_async_guard
    from .c4_guarded_docker_v1 import run_cpu_container
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .history_prediction import configure
    from .paper1600_run_control import MODEL_PATH
    from .rolling_exit import installed as drain

    owner=ROOT/'owners'/(label+'.json')
    label_tag='ecf-'+label.replace('_','-')
    attempts=EXECUTION/'guard/attempts'
    def accept(path):
        done=read_json(path/'complete.json')
        if done['passed'] is not True or not usable(path,gpu):
            raise RuntimeError(f'{label}: guard did not confirm success and release')
        result=read_json(proof)
        if result.get('passed') is not True:
            raise RuntimeError(f'{label}: scientific worker returned without an accepted receipt')
        if job:
            for k in ('stage','policy','arm','round','binding'):
                if result.get(k)!=job[k]:
                    raise ValueError(f'{label}: wrong {k} in worker receipt')
        if result.get('files'):
            checked_outputs(proof.parent,result['files'])
        accepted=dict(attempt=str(path),gpu=gpu,proof=str(proof),sha256=sha_file(proof),
                      terminal_sha256=sha_file(path/'terminal.json'),release_sha256=sha_file(path/'release.json'))
        if owner.exists():
            if read_json(owner)!=accepted:
                raise ValueError(f'{label}: saved owner changed')
        else:
            atomic_json(owner,accepted)
        return result
    if owner.is_file():
        return accept(Path(read_json(owner)['attempt']))
    previous=sorted(attempts.glob(label_tag+'_*'))
    if proof.is_file():
        if not previous:
            raise RuntimeError(f'{label}: unowned worker receipt')
        return accept(previous[-1])
    while True:
        before=set(attempts.glob(label_tag+'_*'))
        nonce=uuid.uuid4().hex
        identity=digest(job or dict(label=label,argv=command))
        hint=EXECUTION/'jobs'/('done_'+nonce+'.json')
        try:
            with ExitStack() as stack:
                stack.enter_context(patch.multiple(runtime,ROOT=ROOT,EXECUTION=EXECUTION,budget=budget))
                guard=stack.enter_context(runtime.guarded())
                cls=runtime.monitor_type(guard)
                if not gpu:
                    cls=cpu_monitor_type(cls)
                monitor=stack.enter_context(cls(output=ROOT,execution=EXECUTION,poll=1))
                configure(monitor,ROOT,MODEL_PATH)
                argv=command
                if gpu:
                    job_path=EXECUTION/'jobs'/(label+'_'+nonce+'.json')
                    atomic_json(job_path,dict(job, lease_path=str(monitor.path),completion_hint=str(hint),
                                              attempt_nonce=nonce,identity=identity,hint_stage=label))
                    argv=['python3','-B','-m','moe_am.cache_followup_live','worker','--job',str(job_path)]
                    stack.enter_context(drain(gamma_async_guard,EXECUTION/'jobs'/('exit_'+nonce+'.json'),
                          lambda:guard.guard.running_allowed(monitor.state),hint_path=hint,nonce=nonce,
                          identity=identity,stage=label))
                else:
                    argv=['env','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1','CUDA_VISIBLE_DEVICES=',*argv]
                stagefn=guard.run_gpu_container if gpu else run_cpu_container
                attempt=stagefn(monitor,argv,label=label_tag)
            return accept(attempt)
        except BusinessBusy:
            latest=set(attempts.glob(label_tag+'_*')) - before
            if len(latest)!=1:
                raise
            path=latest.pop()
            release,terminal=read_json(path/'release.json'),read_json(path/'terminal.json')
            if (not read_json(path/'complete.json')['business_revoked'] or not release['released'] or
                    terminal['Running'] or terminal['Pid']!=0 or terminal['OOMKilled'] or
                    (gpu and not release['gpu_release']['verified'])):
                raise
            if proof.exists():
                raise RuntimeError(f'{label}: scientific result saved but platform revoked before clean exit; inspect {path}')
            publish('platform_preempted',stage=label,attempt=str(path))
            # Each attempt re-enters a fresh continuous idle window. No foreign jobs are signalled.


def source_manifest():
    package=PROJECT/'moe_am'
    sources={Path(__file__),*(p for p in package.glob('cache_followup*.py')),
             *(p for p in (PROJECT/'cache_policy_study').glob('followup*') if p.suffix in ('.py','.cpp')),
             PROJECT/'cache_policy_study/trace.py', PROJECT/'cache_policy_study/policies.py',
             PROJECT/'cache_policy_study/cache_replay.cpp'}
    for name in ('paper80_v2','paper80_single_inflight','paper80_optimization'):
        sources.update((PROJECT/name).glob('*.py'))
    return {str(p.relative_to(PROJECT)):sha_file(p) for p in sorted(sources)}


def run():
    from .paper1600_run_control import require_controller_limits
    require_controller_limits()
    ROOT.mkdir(parents=True,exist_ok=True)
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            config=wait_upstream()
            config['sources']=source_manifest()
            config['binding']['source_sha256']=digest(config['sources'])
            cfg=ROOT/'config.json'
            if cfg.is_file() and read_json(cfg)!=config:
                raise RuntimeError('Frozen configuration differs on resume')
            atomic_json(cfg,config)
            budget(8<<20)
            publish('screen')
            selected=stage_attempt('screen',ROOT/'screen/complete.json',['python3','-B','-m',
                    'cache_policy_study.followup_screen','--root',str(ROOT)])['selected_policies']
            jobs=list(schedule(selected))
            atomic_json(ROOT/'schedule.json',dict(selected_policies=selected,
                        runs=[dict(stage=s,policy=p,arm=a,round=r) for s,p,a,r in jobs]))
            smoke_verified=False
            for s,p,a,r in jobs:
                if not smoke_verified and s!='smoke':
                    verify_smokes(ROOT)
                    smoke_verified=True
                label=f'{s}_{p}_{a}_r{r}'
                publish(s,policy=p,arm=a,round=r,label=label)
                folder=ROOT/'runs'/s/p/a/f'r{r}'
                job=dict(stage=s,policy=p,arm=a,round=r,output=str(folder),
                         **{k:config[k] for k in ('coarse','fine','attention_percent','bank_root','binding')})
                stage_attempt(label,folder/'complete.json',None,gpu=True,job=job)
            publish('report')
            stage_attempt('report',ROOT/'report/complete.json',['python3','-B','-m','moe_am.cache_followup_report',
                                                               '--root',str(ROOT)])
            atomic_json(ROOT/'complete.json',dict(passed=True,report_sha256=sha_file(ROOT/'report/complete.json'),
                        schedule_sha256=sha_file(ROOT/'schedule.json'),config_sha256=sha_file(cfg)))
            publish('complete')
        except BaseException as exc:
            publish('interrupted',error=repr(exc))
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('run','status'))
    if parser.parse_args().mode=='run':
        run()
    else:
        for p in (ROOT/'status.json',grid.ROOT/'status.json',grid.EXECUTION/'17_progress.json',ROOT/'schedule.json'):
            if p.exists():
                data=read_json(p)
                print(str(p),json.dumps({k:v for k,v in data.items() if k!='runs'},ensure_ascii=False))


if __name__=='__main__':
    main()
