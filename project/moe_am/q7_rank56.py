"""Q7 follow-up. Original ranks 5 and 6 with a one-way rejection rule.

Reuse the released Q7 comparators and binary, measure one new continuous stream.
No change to Q7, the formal B engine, or the platform GPU guard.
"""
from argparse import ArgumentParser
import fcntl
import json
from pathlib import Path
import shlex
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive
from . import q7_admission as base, q7_launch as old, q7_policy as policy
from .common import atomic_json, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind

ENTRY='moe_am.q7_rank56'
UNIT='moe-retrace-q7-rank56-20261221-v1'
ROOT=old.ROOT.with_name('deepseek_retrace_q7_rank56_v1')
EXECUTION=old.EXECUTION.with_name(ROOT.name)
SOURCE=Path(__file__).resolve()
FOLDER=ROOT/'eval/D'
sb=old.sb
progress=rebind(old.progress,ROOT=ROOT)
budget=rebind(old.budget,ROOT=ROOT,EXECUTION=EXECUTION)
accepted=rebind(old.accepted,ROOT=ROOT)
stage=rebind(old._stage,ROOT=ROOT,EXECUTION=EXECUTION,ENTRY=ENTRY,budget=budget,progress=progress)
launch=rebind(old.launch,_launch=rebind(old._launch,ENTRY=ENTRY,UNIT=UNIT))
check=base.check


class LastTwo(policy.Admission):
    # Native mode 1 has no prior time sample, 2 records R without applying the
    # threshold, and -1 applies the full rule. Ranks come from the unfiltered six.
    receive=_derive(policy.Admission.receive, (
        ('COPY_NS, THRESHOLD_NS, mode',
         'COPY_NS, THRESHOLD_NS, mode if rank >= 5 or mode == 1 else 2'),
    ))
    finish=_derive(policy.Admission.finish, (
        ("if self.policy['enabled']:", "if r >= 4 and self.policy['enabled']:"),
        ("not self.policy['enabled'] or event.window is None",
         "r < 4 or not self.policy['enabled'] or event.window is None"),
    ))


# The dispatcher sorts by descending score and, within a layer, expert ID.
# This agrees with the original Top-6 order even when probabilities tie.
# A snapshot of pending candidates may still include #6 after removing it.
# Do not call q7_submit for that stale entry. Keep the observation and the
# original six protected IDs, including #6, for eviction and calibration.
def cascade(row, pending, layer):
    if row.missing & 32:
        if (row.started | row.rejected) & 32:
            raise ValueError('Sixth decision preceded rejection of the fifth')
        pending.pop((layer, row.experts[5]), None)


install_deep = _derive(policy.install_deep, (
    ('rank, rule = row.rules[expert]', """rank, rule = row.rules[expert]
            if rank == 6 and row.rejected & 16:
                return True"""),
    ('row.decision(rank, outcome, remaining)', """row.decision(rank, outcome, remaining)
                if rank == 5 and outcome == 3:
                    cascade(row, self._pending, layer)"""),
), Admission=LastTwo, cascade=cascade)


class Requests(base.Requests):
    progress=rebind(base.Requests.progress,progress=progress)
    __init__=_derive(base.Requests.__init__, (
        ("elif self.method=='B':", "elif self.method=='D':"),
        ("reference_rows(ROOT/'eval/A')", "reference_rows(ORIGINAL/'eval/A')"),
    ), ROOT=ROOT,ORIGINAL=old.ROOT)
    save=_derive(base.Requests.save, (("if self.method=='B':","if self.method=='D':"),), ROOT=ROOT)


smoke=_derive(base.smoke,(("if run.method=='B':","if run.method=='D':"),))
engine=rebind(base.deep_engine,smoke=smoke,ctl=SimpleNamespace(budget=budget))


def execute(action,path):
    check(path and path.resolve().parent==EXECUTION/'jobs','Unexpected job path')
    job=read_json(path)
    cfg=read_json(FOLDER/'config.json')
    check(job['stage']=='prefill-eval-D' and job['arm']=='D' and job['phase']=='eval' and
          job['binding']==digest(cfg) and cfg==configuration(),'Unbound rank 5–6 worker')
    with patch.multiple(sb.prior.queue,ENTRY=ENTRY,ROOT=ROOT,EXECUTION=EXECUTION,budget=budget):
        if action=='worker':
            rebind(sb.prior.worker,Requests=Requests)(path)
        else:
            with patch.object(policy,'install_deep',install_deep):
                rebind(sb.prior.live.engine,Requests=Requests,deep_engine=engine)(path)


def configuration():
    cfg=read_json(old.ROOT/'eval/B/config.json')
    control=read_json(old.ROOT/'eval/A/config.json')
    control['q7_arm']='B'
    control['rank6_score']['enabled']=True
    priors=[p['p0'] for p in read_json(old.ROOT/'prior.json')['ranks']]
    check(cfg==control and cfg['rank6_score']==policy.config(True,priors),'Old contrast changed')
    check(cfg['caps']==[6]*26 and cfg['rank6_layers']==list(range(1,27))
          and cfg['q7_ranks']==list(range(1,7)) and not cfg['rank6_fallback_top5']
          and cfg['requests']==80 and cfg['prefill_arm']=='B' and cfg['gpu_sample_bytes']==13_000_000_000
          and cfg['expert_slots']==428 and cfg['scale']==1 and cfg['top_k']==6
          and cfg['coarse_records']==384 and cfg['fine_records']==64 and not cfg['timing_probes'],
          'Incompatible sealed Q7 configuration')
    cfg.update(q7_arm='D',q7_admission_ranks=[5,6],q7_reject_sixth_if_fifth_rejected=True)
    cfg['queue_sources'][SOURCE.name]=sha_file(SOURCE)
    return cfg


def copy_once(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        shutil.copyfile(source,target)
    check(sha_file(source)==sha_file(target),'Changed source '+str(source))


def audit():
    frozen=read_json(old.ROOT/'complete.json')
    check(frozen['passed'] and frozen['requests']==240,'Unsealed Q7')
    sb.prior.queue.checked_outputs(old.ROOT,frozen['files'])
    cfg=configuration()
    sb.prior.queue.checked_outputs(SOURCE.parent,cfg['queue_sources'])
    c_root = old.ROOT.with_name('deepseek_retrace_q7_rank6_v1')
    c_seal = read_json(c_root/'complete.json')
    check(c_seal['passed'] and c_seal['new_requests']==80, 'Missing rank six reference')
    sb.prior.queue.checked_outputs(c_root,c_seal['files'])
    check(read_json(c_root/'comparators.json')['seal']==sha_file(old.ROOT/'complete.json'), 'Rank six reference drift')
    for arm in ('A','B'):
        ref=old.accepted('eval',arm)
        check(ref and len(ref[0])==80 and len(ref[2]['segments'])==1,'Invalid control '+arm)
    native=read_json(old.ROOT/'native.json')
    binary=Path(native['binary'])
    check(str(binary)==cfg['cache_extension'] and sha_file(binary)==native['binary_sha256']
          and sha_file(binary.parent/'build.json')==native['build_sha256'],'Changed extension')
    sb.prior.queue.checked_outputs(binary.parent,read_json(binary.parent/'build.json')['files'])
    for path in ('inputs/evaluation80.jsonl','inputs/isolation.json','prior.json','native.json'):
        check(cfg['reference_files'].get(str(old.ROOT/path),frozen['files'][path])==sha_file(old.ROOT/path),path)
    check([x['id'] for x in base.inputs(Path(cfg['input_path']))]==cfg['request_ids'],'Order mismatch')
    return cfg


def prepare():
    cfg=audit()
    for path in ('inputs/evaluation80.jsonl','inputs/isolation.json','prior.json','native.json'):
        copy_once(old.ROOT/path,ROOT/path)
    for p in (old.ROOT/'code').rglob('*'):
        if p.is_file():
            copy_once(p,ROOT/p.relative_to(old.ROOT))
    copy_once(SOURCE,ROOT/'code'/SOURCE.name)
    base.freeze(FOLDER/'config.json',cfg)
    base.freeze(ROOT/'comparators.json',dict(original=str(old.ROOT),seal=sha_file(old.ROOT/'complete.json'),
        rank6_seal=sha_file(old.ROOT.with_name('deepseek_retrace_q7_rank6_v1')/'complete.json'),
        arms={arm:sha_file(old.ROOT/'eval'/arm/'measurement.json') for arm in ('A','B')},
        decisions='Original ranks 1-4 bypass. Threshold 5 and 6. Direct rejection of 5 blocks missing 6, with no sixth threshold call.'))
    return cfg


def run():
    limits=sb.prior.queue.require_controller_limits()
    ROOT.mkdir(exist_ok=True,parents=True)
    EXECUTION.mkdir(exist_ok=True,parents=True)
    with (EXECUTION/'controller.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(not (EXECUTION/'gpu_inflight_or_unknown.json').exists(),'GPU release pending')
        if (ROOT/'complete.json').exists():
            sb.prior.queue.checked_outputs(ROOT,read_json(ROOT/'complete.json')['files'])
            return
        try:
            usage=budget(22<<20)
            progress('checking_controls')
            cfg=prepare()
            if not (ROOT/'controller.json').exists():
                atomic_json(ROOT/'controller.json',dict(unit=UNIT,at=now(),command=launch(),
                    limits=limits,initial_storage=usage,platform_priority=True,idle_seconds=60))
            (ROOT/'REPRODUCE.txt').write_text(shlex.join(launch())+'\n')
            if not accepted('eval','D'):
                stage('eval','D',cfg)
            result=accepted('eval','D')
            check(result and len(result[2]['segments'])==1 and len(result[0])==80 and
                  all(r['q7']['completed_requests']==i+1 for i,r in enumerate(result[0])),
                  'Unreleased or incomplete stream')
            progress('verifying',completed=80)
            from .q7_r56_report import report
            report()
        except Exception as error:
            progress('failed',reason=repr(error))
            raise


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['launch','run','audit','worker','engine','report','status'])
    parser.add_argument('--job',type=Path)
    args=parser.parse_args()
    if args.action=='launch':
        subprocess.run(launch(),check=True)
    elif args.action=='run':
        run()
    elif args.action=='audit':
        print(digest(audit()),budget(22<<20))
    elif args.action=='status':
        print(json.dumps(dict(state=sb.prior.service_state(UNIT),root=str(ROOT),
            progress=read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else None),indent=2))
    elif args.action=='report':
        from .q7_r56_report import report
        report()
    else:
        execute(args.action,args.job)


if __name__=='__main__':
    main()
