"""Resume one guarded WildChat D1 or D2 job at a time. Never splice interrupted runs."""
import argparse
import fcntl
import json
import subprocess
import sys
import time

from . import wc_run as r
from .common import atomic_json, now, read_json

UNIT = 'moe-wildchat-queue-v2'
ENTRY = 'moe_am.wc_queue'
STATE = r.ROOT/'queue.json'
PLAN = [('deepseek','mixtral')] + [(f,t) for f in r.FAMILIES for t in ('maps','calibrate')] + [
    (f,t) for t in ('mixtral','fate','finemoe','promoe','dali') for f in r.FAMILIES if (f,t)!=('deepseek','mixtral')]
REQUIRES = dict(promoe='calibrate',finemoe='maps')
# The first three groups have no offline dependencies. Each model then builds
# and immediately verifies its own assets before use. Keep D2 order unchanged.
D1_PLAN = [('deepseek', t) for t in ('dali','mixtral','fate')] + [
    (f,t) for t in ('maps','finemoe','calibrate','promoe') for f in r.FAMILIES
] + [('qwen', t) for t in ('dali','mixtral','fate')]


def state_path(tier):
    if tier == 'd1':
        return r.ROOT/'queue-d1.json'
    if tier != 'd2':
        raise ValueError('Supported WildChat queues are d1 and d2')
    return STATE


def current(tier='d2'):
    files = {'queue':state_path(tier), 'live':r.ROOT/'live.json'}
    return {key:read_json(p) for key,p in files.items() if p.exists()}


def run(tier='d2'):
    state = state_path(tier)
    plan = D1_PLAN if tier == 'd1' else PLAN
    size = r.wc_data.SIZES[tier]
    groups = len(r.FAMILIES)*len(r.METHODS)
    r.OLD.require_controller_limits()
    r.EXECUTION.mkdir(parents=True,exist_ok=True)
    with (r.EXECUTION/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ok = []
        failures = {}
        def publish(phase,stage=None):
            atomic_json(state,dict(phase=phase,tier=tier,stage=stage,at=now(),schema=r.SCHEMA,manifest=r.wc_data.MANIFEST,
                    accepted=ok,failures=failures,total_groups=groups,total_requests=size*groups,
                    measured_requests=size*sum('/' in k and k.split('/')[1] in r.METHODS for k in ok),
                    plan=['/'.join(pair) for pair in plan]))
        publish('waiting_for_controller')
        # The manually launched first method may still be running. Never overlap its lock.
        with (r.EXECUTION/'controller.lock').open('a') as barrier:
            fcntl.flock(barrier,fcntl.LOCK_EX)
        for family,task in plan:
            key=f'{family}/{task}'
            if task in REQUIRES and family+'/'+REQUIRES[task] not in ok:
                failures[key]='missing verified '+REQUIRES[task]
                publish('dependency_unavailable',key)
                continue
            publish('running',key)
            cmd=[sys.executable,'-B','-m',r.ENTRY,'run','--family',family,'--task',task,'--tier',tier]
            rc=subprocess.run(cmd).returncode
            if rc:
                failures[key]=dict(exit=rc,detail=current(tier).get('live',{}))
                publish('stage_failed',key)
                continue
            ok.append(key)
            publish('verified',key)
            if task in r.METHODS:
                rc=subprocess.run([sys.executable,'-B','-m','moe_am.wc_report','--tier',tier,'--partial']).returncode
                if rc:
                    print('Partial report unavailable, verifying all results at completion',flush=True)
            time.sleep(1)
        publish('reporting')
        if failures:
            publish('attention')
            raise RuntimeError('Review failed stages: '+', '.join(failures))
        try:
            from . import wc_report
            report=wc_report.build(tier=tier)
            if not report['complete'] or report['accepted']!=groups:
                raise ValueError(f'Incomplete {tier} report')
        except Exception:
            publish('report_failed')
            raise
        publish('complete')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',nargs='?',default='status',choices=('status','run','launch'))
    p.add_argument('--tier',choices=('d1','d2'),default='d2')
    args=p.parse_args()
    if args.action=='status':
        print(json.dumps(current(args.tier),ensure_ascii=False,indent=2))
    elif args.action=='run':
        run(args.tier)
    else:
        cmd=r.OLD.deep.rebind(r.OLD.deep.launch,UNIT=UNIT,ENTRY=ENTRY)()
        cmd.insert(1,'--collect')
        cmd.extend(['--tier',args.tier])
        subprocess.run(cmd,check=True)


if __name__=='__main__':
    main()
