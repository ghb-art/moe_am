"""Paired H=1..10 ablation. Reuse the Q7-C scheduler, never its evaluation requests."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
from unittest.mock import patch
from uuid import uuid4

from paper80_v2.resident import _derive
from . import retrace_fresh160 as base, q7_rank6 as r6, q7_policy as policy
from .common import atomic_json, digest, read_json, sha_file
from .deepseek_grouped_13g import rebind

ENTRY = 'moe_am.retrace_r6_fresh160'
UNIT = 'moe-retrace-r6-fresh160-20261221-v1'
ROOT = base.ROOT.with_name('deepseek_retrace_r6_fresh160_v1')
EXECUTION = base.EXECUTION.with_name(ROOT.name)
REFERENCE = ROOT/'r1'/f'h{base.FIRST[0]}'
STREAM, AUDIT, REVIEW = [ROOT/'inputs'/x.name for x in (base.STREAM,base.AUDIT,base.REVIEW)]
sb, check, N = base.sb, base.check, base.N
CONTEXT = dict(ROOT=ROOT,EXECUTION=EXECUTION,REFERENCE=REFERENCE,ENTRY=ENTRY,UNIT=UNIT,
               STREAM=STREAM,AUDIT=AUDIT,REVIEW=REVIEW)
budget = rebind(base.budget, **CONTEXT)
progress = rebind(sb.prior.progress, ROOT=ROOT)
accepted = rebind(sb.prior.accepted, ROOT=ROOT)
launch = rebind(base.launch,_launch=rebind(sb.prior.launch,ENTRY=ENTRY,UNIT=UNIT))
guarded_stage = rebind(base.guarded_stage, **CONTEXT,budget=budget,progress=progress)
cpu_attempt = rebind(sb.prior.queue.stage_attempt,ROOT=ROOT,EXECUTION=EXECUTION,budget=budget,publish=progress)
CONTEXT.update(budget=budget,progress=progress,guarded_stage=guarded_stage,launch=launch,accepted=accepted,
               stream=rebind(base.stream,STREAM=STREAM),sha_file_schedule=rebind(base.sha_file_schedule,ROOT=ROOT))

def cpu(label,proof,command):
    from .common import BusinessBusy
    while True:
        progress('preparing_cpu_probe')
        try:
            return cpu_attempt(label,proof,command)
        except FileNotFoundError as e:
            # A CPU lease revoked during docker create has no worker or terminal.
            path=Path(e.filename).parent
            if (not isinstance(e.__context__,BusinessBusy) or path.parent!=EXECUTION/'guard/attempts'
                    or not path.name.startswith('ecf-'+label+'_') or Path(e.filename).name!='terminal.json'
                    or proof.exists() or (path/'kernel_approved.json').exists()):
                raise
            release=read_json(path/'release.json')
            check(release['released'] and release['creation']['reason']=='created_container_stopped'
                  and not release['errors'] and not read_json(path/'launch.json')['gpu'],'CPU creation not released')
            progress('cpu_create_revoked',attempt=str(path))

def prepare():
    for x in (base.STREAM,base.AUDIT,base.REVIEW):
        r6.copy_once(x,ROOT/'inputs'/x.name)
    for name in ('prior.json','native.json'):
        r6.copy_once(r6.ROOT/name,ROOT/name)

def build():
    """Add event tracing to a private copy of the exact Q7 native source. CPU only."""
    from . import retrace_span_probe as probe
    from .finemoe_residual_copies import install
    src = read_json(ROOT/'native.json')
    source = Path(src['binary']).parent
    check(src['passed'] and sha_file(source/'build.json')==src['build_sha256'],'Q7 source mismatch')
    sb.prior.queue.checked_outputs(source,read_json(source/'build.json')['files'])
    binary = probe.build(source,EXECUTION/'native'/uuid4().hex)
    native = install(binary)
    for name in ('prepare_trace','begin_trace','mark_trace','read_trace','q7_submit','q7_missing',
                 'acquire_prompt','mark_gate','timing_counts','copies','begin_prompt_waits','end_prompt_waits'):
        check(hasattr(native,name),'Missing '+name)
    atomic_json(ROOT/'probe.json',dict(passed=True, binary=str(binary),binary_sha256=sha_file(binary),
        source=sha_file(Path(probe.__file__)),build_sha256=sha_file(binary.parent/'build.json'),
        parent_build_sha256=src['build_sha256']))

def plan():
    # Use the same, independently drawn stream and the original paired design.
    s = rebind(base.plan,**CONTEXT)()
    control = r6.audit()
    seal = read_json(r6.ROOT/'complete.json')
    check(seal['passed'] and seal['new_requests']==80,'Q7 rank six has not finished')
    sb.prior.queue.checked_outputs(r6.ROOT,seal['files'])
    prior=read_json(ROOT/'prior.json')
    for name in ('prior.json','native.json'):
        check(sha_file(ROOT/name)==sha_file(r6.ROOT/name),'Unverified '+name)
    check(control['q7_admission_ranks']==[6] and control['timing_nodes']==5 and
          control['rank6_score']==policy.config(True,[p['p0'] for p in prior['ranks']]),'Policy mismatch')
    check(s['input_sha256']=='7fde5daa8f046b698ab21596cba00d419864ef0b9354d74d2560894978872670',
          'Independent input set changed')
    for name in ('validation80','evaluation80'):
        check(not set(s['ids']).intersection(x['id'] for x in r6.base.inputs(base.Q7/f'inputs/{name}.jsonl')),
              'Calibration/evaluation overlap')
    s['sources'].update(control['queue_sources'])
    s['sources'][Path(__file__).name]=sha_file(__file__)
    sb.prior.queue.checked_outputs(base.SOURCE,s['sources'])
    native=read_json(ROOT/'native.json')
    diag=read_json(ROOT/'probe.json')
    binary=Path(diag['binary'])
    check(diag['passed'] and diag['parent_build_sha256']==native['build_sha256'] and
          diag['source']==s['sources']['retrace_span_probe.py'] and sha_file(binary)==diag['binary_sha256']
          and sha_file(binary.parent/'build.json')==diag['build_sha256'],'Bad probe build')
    sb.prior.queue.checked_outputs(binary.parent,read_json(binary.parent/'build.json')['files'])
    keys=('rank6_layers','rank6_fallback_top5','rank6_score','q7_admission_ranks','q7_ranks',
          'q7_history','q7_gate_cutoff','q7_observation','timing_nodes')
    s.update(diagnostic=diag,native=native,native_sha256=native['binary_sha256'],
             admission={k:control[k] for k in keys},prior_sha256=sha_file(ROOT/'prior.json'),
             admission_reference_sha256=sha_file(r6.ROOT/'complete.json'),
             invariants='Q7-C: threshold only original rank 6 in layers 1..26. Same priors, Top-6, BF16, B, 428 slots.',
             rank6_columns=list(policy.FIELDS),
             selection='Primary: lowest mean request TPOT across both timed passes. Report reversals, paired gaps and uncertainty. Probes excluded.')
    return s

def configuration(phase,h,s):
    cfg=rebind(base.configuration,**CONTEXT)(phase,h,s)
    cfg.update(s['admission'])
    cfg['cache_extension']=s['diagnostic' if phase=='probe' else 'native']['binary']
    cfg['reference_files'].update({str(ROOT/'prior.json'):s['prior_sha256'],
                                   s['native']['binary']:s['native_sha256']})
    # base.configuration binds the old prefill binary to the override hash in timed mode.
    old=read_json(sb.BASE)
    cfg['reference_files'][old['cache_extension']]=sha_file(old['cache_extension'])
    check(cfg['rank6_layers']==list(range(1,27)) and not cfg['rank6_fallback_top5']
          and cfg['q7_admission_ranks']==[6] and cfg['caps']==[6]*26,'Wrong admission scope')
    return cfg

def admission_stats(stats, i):
    data=stats['q7']
    by_rank=data['by_layer_rank']
    rows=by_rank[5::6]
    check(data['completed_requests']==i+1 and len(by_rank)==26*6 and
          [(x['layer'],x['rank']) for x in by_rank]==[(l,r) for l in range(1,27) for r in range(1,7)]
          and all(x['rank']==6 or x['rejected']==0 for x in by_rank)
          and all(x['valid']==x['started']+x['rejected']+x['undecided'] for x in by_rank)
          and sum(x['started'] for x in by_rank)==stats['decode_prefetch_copies'],'Wrong rank receipt')
    return dict(rank6_by_layer=[[x[k] for k in policy.FIELDS] for x in rows],
                wrong_copies=sum(x['invalid'] for x in by_rank),learned_requests=data['completed_requests'],
                rejected_other_ranks=sum(x['rejected'] for x in by_rank if x['rank']!=6))

class Requests(base.Requests):
    __init__=rebind(base.Requests.__init__,**CONTEXT)
    progress=rebind(base.Requests.progress,progress=progress)
    save=_derive(base.Requests.save,(
        ('_row(rec)','_row(rec)\n    rec.update(admission_stats(stats,i))'),
        ("totals['unknown_dependencies']==0","totals['unknown_dependencies']==0 and totals['wrong_prefetch']==rec['wrong_copies']"),
    ),admission_stats=admission_stats,**CONTEXT)

smoke=_derive(base.smoke,(
    ('sum(model.layer_count.values())','sum(model.layer_count)'),
    ('sum(model.expert_count.values())','sum(model.expert_count),learned=model.requests,\n                  layer_hits=sum(model.layer_hits),expert_hits=sum(model.expert_hits)'),
    ('model=scheduler.model',"model=scheduler.model\n        check(type(model) is SixthOnly,'Wrong live admission model')"),
),SixthOnly=r6.SixthOnly,**CONTEXT)

def native_api(native,probability):
    check(probability and hasattr(native,'q7_submit') and hasattr(native,'q7_missing'),'Missing Q7 API')
    return native

def run_engine(run,lifetime):
    from . import finemoe_residual_copies as cache, retrace_unified_prefetch as transfer
    lifetime.enter_context(sb.span.installed(run.cfg))
    lifetime.enter_context(patch.object(sb.prior.runtime,'rolling_prompt',sb.full.repaired.rolling_prompt))
    lifetime.enter_context(patch.object(policy,'Admission',r6.SixthOnly))
    lifetime.enter_context(patch.object(transfer,'install_deep',policy.install_deep))
    runner=sb.full.repaired.previous.deep_adapter(lifetime)
    original=cache.install
    def install(path):
        native=original(path)
        sb.prior.runtime.install_engine(lifetime,native,'B')
        run.extension=native
        return native
    lifetime.enter_context(patch.object(cache,'install',install))
    function=rebind(runner,expert_forward=sb.prior.runtime.expert_forward,prefetch_api=native_api,smoke=smoke)
    if run.phase=='probe':
        from .retrace_span_probe import instrument
        function=instrument(function)
    function(run,lifetime,budget)

deep_engine=_derive(base.deep_engine,(('rebind(sb.deep_engine,smoke=smoke,budget=budget)(run,lifetime)',
                                      'run_engine(run,lifetime)'),),run_engine=run_engine)
execute=rebind(base.execute,Requests=Requests,deep_engine=deep_engine,**CONTEXT)
validated=rebind(base.validated,**CONTEXT)
stage=rebind(base.stage,validated=validated,**CONTEXT)
publish=rebind(base.publish,**CONTEXT)
preflight=rebind(base.preflight,configuration=configuration,**CONTEXT)
sweep=_derive(base.controller,(
    ('s=plan()',"""prepare()
        budget(96<<20)
        cpu('r6-build',ROOT/'probe.json',['python3','-B','-m',ENTRY,'build'])
        s=plan()"""),
    ('paths.extend([STREAM,AUDIT,REVIEW])',"paths.extend([STREAM,AUDIT,REVIEW,ROOT/'prior.json',ROOT/'native.json',ROOT/'probe.json'])"),
),**CONTEXT,prepare=prepare,cpu=cpu,plan=plan,preflight=preflight,configuration=configuration,stage=stage,
    publish=publish,validated=validated)

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('build','launch','run','worker','engine','audit','status'))
    parser.add_argument('--job',type=Path)
    args=parser.parse_args()
    if args.action=='launch':
        subprocess.run(launch(),check=True)
    elif args.action=='run':
        try:
            sweep()
        except Exception as exc:
            if not isinstance(exc,BlockingIOError):
                progress('failed',reason=repr(exc))
            raise
    elif args.action=='build':
        build()
    elif args.action=='audit':
        s=plan()
        print(s['categories'],s['input_sha256'],s['rounds'],s['admission'],preflight(s))
    elif args.action=='status':
        print(sb.prior.service_state(UNIT))
        for name in ('status.json','runs.json'):
            if (ROOT/name).exists():
                print({k:v for k,v in read_json(ROOT/name).items() if k!='runs'})
    else:
        check(args.job and args.job.resolve().parent==EXECUTION/'jobs','Unexpected worker')
        execute(args.action,args.job)

if __name__=='__main__':
    main()
