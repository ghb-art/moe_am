"""Rerun H=2..6 with an 80+80 WildChat stream and the sealed model-specific banks."""
from argparse import ArgumentParser
from collections import Counter
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import random
import shlex
from shutil import copyfile
from statistics import fmean
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

from . import retrace_width_bench as base
from .common import atomic_json, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .retrace_width160_report import report

ENTRY = 'moe_am.retrace_width160'
UNIT = 'moe-retrace-width160-20261217-v1'
ROOT = base.ROOT.with_name('deepseek_qwen36_retrace_width160_v1')
EXECUTION = base.EXECUTION.with_name(ROOT.name)
INPUT = ROOT/'inputs.jsonl'
N, SEED = 160, 17
WIDTHS = {f: list(range(2,7)) for f in ('qwen','deepseek')}
ARMS = [(f, f'h{h}') for f in WIDTHS for h in WIDTHS[f]]
prior = base.prior
progress = rebind(prior.progress, ROOT=ROOT)
accepted = rebind(prior.accepted, ROOT=ROOT)
launch = rebind(prior.launch, ENTRY=ENTRY, UNIT=UNIT)
budget = rebind(base.budget, ROOT=ROOT, EXECUTION=EXECUTION)
guarded_stage = rebind(base.guarded_stage, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget,
                       progress=progress, ENTRY=ENTRY)
stage = rebind(base.stage, ROOT=ROOT, accepted=accepted, progress=progress, guarded_stage=guarded_stage)
deep_engine = rebind(base.deep_engine, budget=budget)


def sample():
    full, stream = prior.queue.cohort()
    previous = base.data.requests()
    positions = {r['id']:i for i,r in enumerate(full)}
    if any(full[positions[r['id']]] != r for r in previous):
        raise ValueError('Original 80 differ from frozen WildChat rows')
    # Selection reads only prompt-side identities. Neither generated lengths nor
    # historical timing/quality measurements enter the draw.
    used = {r['document_group'] for r in previous}
    rng = random.Random(SEED)
    extra = []
    for category in dict.fromkeys(r['category'] for r in previous):
        pool = [i for i,r in enumerate(full) if r['category']==category and r['document_group'] not in used]
        extra.extend(full[i] for i in sorted(rng.sample(pool,10)))
    rows = previous + extra
    if (len(rows)!=N or sorted(Counter(r['category'] for r in rows).values())!=[20]*8 or
        any(len({r[k] for r in rows}) != N for k in ('id','document_group','normalized_text_sha256','input_ids_sha256'))):
        raise ValueError('Expected two balanced, disjoint blocks of 80')
    if any(r['truncated'] for r in rows):
        raise ValueError('Truncated prompt')
    base.unified.history.inputs(rows)  # also rejects shared turns and text near-duplicates
    return rows, stream, positions


def old_history():
    seal = read_json(base.ROOT/'complete.json')
    prior.queue.checked_outputs(base.ROOT,seal['files'])
    cfg = read_json(base.HISTORY/'config.json')
    receipt = base.HISTORY/'measurement.json'
    proof = read_json(receipt)
    owner = read_json(base.ROOT/'owners/prefill-qwen-history.json')
    if (not seal['passed'] or not proof['passed'] or proof['binding']!=digest(cfg)
            or sha_file(receipt)!=owner['sha256'] or not prior.usable(Path(owner['attempt']),True)
            or proof['requests']!=259):
        raise ValueError('Original Qwen representative bank has no intact completion record')
    prior.queue.checked_outputs(base.HISTORY,proof['files'])
    rows=prior.queue.completed_rows(base.HISTORY,base.qwen.history_rows(),proof['binding'])
    if len(rows)!=259 or tuple((x['id'],s) for x in rows for s in x['positions'])!=base.qwen.coordinates():
        raise ValueError('Wrong Qwen representative coordinates')
    return owner['sha256']


def plan():
    rows, stream, positions = sample()
    raw = ''.join(json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n' for r in rows).encode()
    old = base.plan()
    if old != read_json(base.ROOT/'schedule.json'):
        raise ValueError('Original model or frozen width sweep identity changed')
    sources = dict(old['sources'])
    for name in ('retrace_width160.py','retrace_width160_report.py'):
        sources[name]=sha_file(base.SOURCE/name)
    refs={}
    for family in WIDTHS:
        refs[family]={}
        for row in rows:
            i = positions[row['id']]
            path = base.original(family,i)
            ref = read_json(path)
            if (ref['id']!=row['id'] or ref['source_input_sha256']!=row['input_ids_sha256']
                    or not ref['native_sha256'] or len(ref['generated_ids'])!=ref['decode_steps']+1):
                raise ValueError(f'Invalid native reference {family}/{i}')
            refs[family][row['id']]=[i,sha_file(path)]
    saved = dict(old, widths=WIDTHS,order=[list(x) for x in ARMS],sources=sources,
                 input_sha256=hashlib.sha256(raw).hexdigest(),ids=[r['id'] for r in rows],
                 reference=refs, history_receipt_sha256=old_history(), original_80_sha256=base.data.DATA_SHA,
                 upstream_sha256=sha_file(base.ROOT/'schedule.json'),stream=stream,seed=SEED,
                 draw='Original 80 followed by 10 of 190 remaining per category in original stream order, no reset',
                 selection_indices=[positions[r['id']] for r in rows])
    return saved, raw


def configure(family, arm, schedule):
    adapter = SimpleNamespace(DATASET=INPUT, DATA_SHA=schedule['input_sha256'])
    cfg = rebind(base.configuration, data=adapter, WIDTHS=WIDTHS)(family,arm,schedule)
    cfg['reference_files'][str(base.HISTORY/'measurement.json')] = schedule['history_receipt_sha256']
    # Every tuning parameter must match the corresponding first-sweep arm.
    ref=read_json(base.ROOT/family/arm/'config.json')
    varying={'input_path','input_sha256','evaluation_source','evaluation_sha256','request_ids','ids',
             'order_sha256','queue_sources','width_binding','reference_files','requests'}
    if any(cfg.get(k)!=ref.get(k) for k in (set(cfg)|set(ref))-varying):
        raise ValueError(f'Unexpected setting change in {family}/{arm}')
    return cfg


class Requests(base.Requests):
    def __init__(self,job):
        def rows():
            return [json.loads(s) for s in INPUT.read_text(encoding='utf-8').splitlines()]
        data = SimpleNamespace(DATASET=INPUT,requests=rows)
        rebind(base.Requests.__init__,data=data,ROOT=ROOT,EXECUTION=EXECUTION)(self,job)
        if self.building or len(self.rows)!=N or self.arm not in {a for f,a in ARMS if f==self.family}:
            raise ValueError('Unexpected stage in 160-prompt sweep')

    def verify_smoke(self,observed):
        if self.arm!='h2':
            reference=accepted(self.family,'h2')[1]
            if any(a[k]!=b[k] for a,b in zip(reference,observed,strict=True)
                   for k in prior.SMOKE_FIELDS if k!='forecast_sha256'):
                raise ValueError('Changing H changed the native smoke result')

    progress = rebind(base.Requests.progress,progress=progress)
    save = rebind(base.Requests.save, ROOT=ROOT)


def execute(action,path):
    job=read_json(path)
    def notify(family,method,phase,**details):
        progress(phase,family=family,arm=job['arm'],**details)
    with patch.multiple(prior.queue,ENTRY=ENTRY,ROOT=ROOT,EXECUTION=EXECUTION,
                        COUNT=N,progress=notify,budget=budget):
        if action=='worker':
            rebind(prior.worker,Requests=Requests)(path)
        else:
            rebind(prior.live.engine,Requests=Requests,deep_engine=deep_engine,qwen_engine=base.qwen_engine)(path)


def compare_blocks(results):
    """Keep the historical 80-question prefix visible, without mixing earlier timing runs."""
    target=ROOT/'blocks.csv'
    columns=['model','width','block','requests','decode_requests','decode_steps','decode_ms_per_token',
             'request_ms','recall','changed_predictions_vs_first80']
    with target.with_suffix('.tmp').open('w',encoding='utf-8',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(columns)
        for (family,h), rows in results.items():
            old=base.accepted(family,f'h{h}')[0]
            if any(a['id']!=b['id'] for a,b in zip(old,rows[:80],strict=True)):
                raise ValueError('First 80 are not paired')
            changed=sum(a['forecast_sha256']!=b['forecast_sha256'] for a,b in zip(old,rows[:80],strict=True))
            for label,part in [('original',rows[:80]),('added',rows[80:])]:
                dec=[x for x in part if x['decode_steps']]
                quality=[x['recall'] for x in part if x['decode_steps']>1]
                writer.writerow([family,h,label,len(part),len(dec),sum(x['decode_steps'] for x in dec),
                                 fmean(x['decode_ms']/x['decode_steps'] for x in dec) if dec else None,
                                 fmean(x['request_ms'] for x in part),fmean(quality) if quality else None,
                                 changed if label=='original' else None])
    target.with_suffix('.tmp').replace(target)


def run():
    prior.queue.require_controller_limits()
    for d in (ROOT,EXECUTION): d.mkdir(exist_ok=True,parents=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (ROOT/'complete.json').exists():
            prior.queue.checked_outputs(ROOT,read_json(ROOT/'complete.json')['files'])
            return
        if (EXECUTION/'gpu_inflight_or_unknown.json').exists():
            raise RuntimeError('Previous GPU release remains unconfirmed')
        budget(96<<20)
        progress('checking_inputs')
        schedule,raw=plan()
        base.hp.freeze(ROOT/'schedule.json',schedule)
        if not INPUT.exists():
            tmp=INPUT.with_suffix('.tmp')
            tmp.write_bytes(raw)
            tmp.replace(INPUT)
        prior.queue.checked_outputs(ROOT,{INPUT.name:schedule['input_sha256']})
        frozen=EXECUTION/'source'
        frozen.mkdir(exist_ok=True)
        for name in schedule['sources']:
            if not (frozen/name).exists(): copyfile(base.SOURCE/name,frozen/name)
        prior.queue.checked_outputs(frozen,schedule['sources'])
        (ROOT/'REPRODUCE.txt').write_text(shlex.join(launch())+'\n',encoding='utf-8')
        results={}
        if not (ROOT/'summary.json').exists(): report(ROOT,results,WIDTHS)
        for family,arm in ARMS:
            cfg=configure(family,arm,schedule)
            base.hp.freeze(ROOT/family/arm/'config.json',cfg)
            budget(16<<20)
            print('Starting',family,arm,flush=True)
            rows=stage(family,arm,cfg)
            h=int(arm[1:])
            if h!=2:
                fields=list(base.unified.alpha.NATIVE_FIELDS)
                if family=='deepseek': fields.append('prompt_routes_sha256')
                if any(a[k]!=b[k] for a,b in zip(results[family,2],rows,strict=True) for k in fields):
                    raise ValueError('Changing H changed native generation or expert routing')
            results[family,h]=rows
            summary=report(ROOT,results,WIDTHS)
            compare_blocks(results)
            print('Accepted',family,arm,summary['models'][family]['arms'][str(h)]['decode_ms_per_token'],flush=True)
        if not summary['complete']: raise RuntimeError('Incomplete sweep')
        names=['inputs.jsonl','schedule.json','summary.json','summary.csv','report.md','blocks.csv','REPRODUCE.txt']
        names.extend(f'{f}/{a}/{n}.json' for f,a in ARMS for n in ('config','measurement'))
        atomic_json(ROOT/'complete.json',dict(passed=True,at=now(),requests=N*len(results),storage=budget(),
                    files={name:sha_file(ROOT/name) for name in names}))
        progress('complete',report=str(ROOT/'report.md'))


def status():
    current=read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else {}
    done=[f'{f}/{a}' for f,a in ARMS if (ROOT/'owners'/f'prefill-{f}-{a}.json').is_file()]
    active=0
    if current.get('attempt') and current['phase']=='measuring':
        active=len(list((Path(current['attempt'])/'requests').glob('*.json')))
    print(json.dumps(dict(unit=prior.service_state(UNIT),root=str(ROOT),current=current,accepted=done,
                          accepted_requests=N*len(done),current_requests=active,planned_requests=N*len(ARMS)),
                     ensure_ascii=False,indent=2))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('audit','launch','run','worker','engine','status'))
    parser.add_argument('--job',type=Path)
    args=parser.parse_args()
    if args.action=='audit':
        schedule,_=plan()
        print('Input',schedule['input_sha256'],len(schedule['ids']))
        for f,a in ARMS:
            cfg=configure(f,a,schedule)
            guarded_stage(cfg)
            print(f,a,len(cfg['groups']),cfg['requests'],cfg['gpu_sample_bytes'])
        print('schedule',digest(schedule),budget(96<<20))
    elif args.action=='launch': subprocess.run(launch(),check=True)
    elif args.action=='status': status()
    elif args.action=='run':
        try:
            run()
        except Exception as e:
            if not isinstance(e,BlockingIOError) and ROOT.exists():
                progress('failed',reason=repr(e))
            raise
    else: execute(args.action,args.job)


if __name__=='__main__':
    main()
