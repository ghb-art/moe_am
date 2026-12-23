"""DeepSeek fixed-width study on one new, frozen, independent 8 x 20 WildChat stream."""
from argparse import ArgumentParser
from collections import Counter
import fcntl
import gc
import json
from math import isfinite
import os
from pathlib import Path
from random import Random
import shlex
import shutil
from statistics import fmean
import subprocess
from unittest.mock import patch

from . import retrace_span_bench as sb, retrace_width_bench as width
from .common import atomic_json, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .retrace_hyperparams import freeze
from .retrace_width_report import _row

ENTRY = 'moe_am.retrace_fresh160'
UNIT = 'moe-retrace-fresh160-20261220-v1'
ROOT = sb.ROOT.with_name('deepseek_retrace_fresh160_v1')
EXECUTION = sb.EXECUTION.with_name(ROOT.name)
SOURCE = Path(__file__).resolve().parent
STREAM = ROOT/'inputs/stream.jsonl'
AUDIT = STREAM.with_name('audit.json')
REVIEW = STREAM.with_name('input_review.json')
Q7 = ROOT.with_name('deepseek_retrace_q7_admission_v1')
N = 160
RESERVE = 41 << 29
FIRST = Random(17).sample(range(1,11),10)
PHASES = {'r1':FIRST, 'r2':FIRST[::-1], 'probe':Random(211).sample(range(1,11),10)}
REFERENCE = ROOT / 'r1' / f'h{FIRST[0]}'
PAIRED = (*sb.NATIVE, 'model_input_sha256','prompt_routes_sha256')
TIMED = ('prefill_ms','ttft_ms','decode_ms','tpot_ms','request_ms','drain_ms',
         'decode_demand_copies','decode_prefetch_copies','decode_total_copies',
         'predictor_core_ms','predictor_ready_ms','on_time_forecasts','prefill_demand_copies')
progress = rebind(sb.prior.progress, ROOT=ROOT)
accepted = rebind(sb.prior.accepted, ROOT=ROOT)
_launch = rebind(sb.prior.launch, ENTRY=ENTRY, UNIT=UNIT)
_disk = rebind(sb.prior.storage.budget,FREE_RESERVE=RESERVE)

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def budget(additional=0):
    return _disk(additional,root=ROOT,execution=EXECUTION)

def launch():
    cmd = _launch()
    return [cmd[0],'--collect',*cmd[1:]]

def stream():
    with STREAM.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def prerequisite():
    seal = read_json(Q7/'complete.json')
    check(seal['passed'] and read_json(Q7/'status.json')['phase']=='complete','Q7 has not finished')
    sb.prior.queue.checked_outputs(Q7,seal['files'])
    for phase,arm in [('calibration','off'),('eval','A'),('eval','B')]:
        data = rebind(sb.prior.accepted, ROOT=Q7)(phase,arm)
        check(data and len(data[0])==80,'Q7 stage not completed or GPU release missing')
    return sha_file(Q7/'complete.json')

def plan():
    q7 = prerequisite()
    rows, audit = stream(),read_json(AUDIT)
    ids = [r['id'] for r in rows]
    check(audit['passed'] and audit['independent'] and audit['input_sha256']==sha_file(STREAM)
          and ids==audit['request_ids'] and audit['review_sha256']==sha_file(REVIEW)
          and not any(audit['vs_prior_including_rejections']['collisions'].values()),'Input audit differs')
    check(len(rows)==N and sorted(Counter(r['category'] for r in rows).values())==[20]*8
          and [r['category'] for r in rows]==audit['cohort_order']*20, 'Require 8 x 20 in round-robin order')
    for key in ('id','document_group','input_ids_sha256','normalized_text_sha256'):
        check(len({r[key] for r in rows})==N,'Repeated '+key)
    cfg = read_json(sb.BASE)
    check((cfg['expert_slots'],cfg['gpu_sample_bytes'],cfg['top_k'],cfg['coarse_records'],cfg['fine_records'],
           cfg['prefill_arm'],cfg['scale'],cfg['max_new_tokens'],cfg['token_local_weights'],
           cfg['method'],cfg['history_enabled'],cfg['probability_eviction'],cfg['last_layer']) ==
          (428,13_000_000_000,6,384,64,'B',1.,65,False,'probability',True,True,26),'Wrong reference')
    src = dict(cfg['queue_sources'])
    sb.prior.queue.checked_outputs(SOURCE,src)
    sb.prior.queue.checked_outputs(Path('/'), {k.lstrip('/'):v for k,v in cfg['reference_files'].items()})
    names = (*sb.FILES, Path(__file__).name, 'retrace_fresh160_inputs.py','retrace_fresh160_report.py','history_data.py','retrace_width_bench.py',
             'retrace_width_deep.py','retrace_width_report.py','retrace_prefill_ablation.py',
             'retrace_prefill_runtime.py','deepseek_token_cache_runtime.py','deepseek_wildchat_ablation_runtime.py',
             'wildchat1600_runtime.py','wildchat1600_queue.py','retrace_unified_prefetch.py','retrace_unified_history.py')
    src.update({n:sha_file(SOURCE/n) for n in names})
    diag=read_json(sb.ROOT/'native.json')
    check(diag['passed'] and sha_file(diag['binary'])==diag['binary_sha256'] and
          diag['source']==src['retrace_span_probe.py'],'Diagnostic binary not verified')
    return dict(q7_complete_sha256=q7, ids=ids, input_sha256=sha_file(STREAM),audit_sha256=sha_file(AUDIT),
                categories=audit['categories'],sources=src,base_sha256=sha_file(sb.BASE),
                native_sha256=sha_file(cfg['cache_extension']),diagnostic=diag,
                batch_size=1, rounds=PHASES, reference=str(REFERENCE), disk_reserve=RESERVE,
                group_rule='H consecutive targets from layer 1, only the last can be shorter, source = first-1',
                invariants='same 160 prompts in order, BF16 greedy, B, per-layer cap 6, fixed physical rank6 rule',
                reset='independent GPU process, same 2 smoke requests, clear and zero slots, new history, new admission',
                timings='counterbalanced paired passes, warm reuse only within pass, separate trace pass',
                primary='mean of request decode wall ms per actual step, skipping requests with zero decode steps')

def configuration(phase,h,s):
    check(h in PHASES[phase] and PHASES==s['rounds'],'Unscheduled arm')
    cfg = sb.span.configure(dict(read_json(sb.BASE),caps=[6]*26),[*range(h,26,h),26])
    cfg.update(requests=N,request_ids=s['ids'],order_sha256=sb.prior.queue.order_sha256(s['ids']),
        input_path=str(STREAM),input_sha256=s['input_sha256'],queue_sources=s['sources'],disk_reserve_bytes=RESERVE,
        width=h, width_phase=phase, width_binding=digest(s),decode_reference=str(REFERENCE),
        timing_probes=phase=='probe')
    if phase=='probe':
        cfg['cache_extension']=s['diagnostic']['binary']
    cfg['reference_files'].update({str(sb.BASE):s['base_sha256'], str(STREAM):s['input_sha256'],
        str(AUDIT):s['audit_sha256'],cfg['cache_extension']:s['diagnostic']['binary_sha256']
        if phase=='probe' else s['native_sha256']})
    return cfg

def compare(x,y,fields,label):
    diff=[k for k in fields if x[k]!=y[k]]
    check(not diff,f'{label} differs for {x["id"]}: {diff}')

def reference(folder):
    r=read_json(folder/'measurement.json')
    check(r['passed'] and r['requests']==N,'Missing reference requests')
    attempt=Path(r['attempt'])
    return [read_json(attempt/'requests'/f'{i:04d}.json') for i in range(N)],read_json(attempt/'smoke.json')

class Requests(sb.prior.Requests):
    progress = rebind(sb.prior.Requests.progress,progress=progress)
    def __init__(self,job):
        self.job, self.family,self.method=job,'deepseek',job['arm']
        self.phase=job['phase']
        self.folder=ROOT/self.phase/self.method
        self.cfg=cfg=read_json(self.folder/'config.json')
        self.attempt=self.folder/'attempts'/job['attempt_nonce']
        self.rows=stream()
        self.index,self.pending=0,self.rows
        check(job['binding']==digest(cfg) and cfg['input_sha256']==sha_file(STREAM) and
              cfg['width_binding']==sha_file_schedule() and cfg['request_ids']==[r['id'] for r in self.rows]
              and (self.phase,self.method)==(cfg['width_phase'],f"h{cfg['width']}"),'Stale request binding')
        self.ref=None if self.folder==REFERENCE else reference(REFERENCE)
        self.repeat=None if self.phase=='r1' else reference(ROOT/'r1'/self.method)

    def save(self,item,stats):
        self.guard()
        i=self.index
        row=self.rows[i]
        n=item['decode_steps']
        copies=stats['decode_demand_copies']+stats['decode_prefetch_copies']
        check(item['id']==row['id'] and item['input_ids_sha256']==row['input_ids_sha256']
              and 0<=n<=64 and len(item['generated_ids'])==n+1, 'Prompt or generation length mismatch')
        check(len(stats['ranked_ids'])==stats['forecast_events']==n*26 and
              stats['delivery']['anchor_queries']==n*len(self.cfg['groups']) and
              not stats['prefill_prefetch_copies'] and stats['decode_copy_bytes']==copies*(self.cfg['expert_slot_bytes']//428),
              'Inconsistent grouping, forecast or transfer count')
        rec=dict(index=i,id=row['id'],category=row['category'],binding=self.job['binding'],attempt=self.attempt.name,
            source_input_sha256=row['input_ids_sha256'], model_input_sha256=item['input_ids_sha256'],
            native_sha256=digest(stats['native_ids']), forecast_sha256=digest(stats['ranked_ids']),
            generated_ids=item['generated_ids'], stop_reason=item['stop_reason'], decode_steps=n,
            anchor_queries=stats['delivery']['anchor_queries'],decode_total_copies=copies,
            request_ms=item['request_ms']+item['drain_ms'],drain_ms=item['drain_ms'], prefill_ms=item['prefill_ms'],
            ttft_ms=item['ttft_ms'],decode_ms=item['decode_ms'] if n else None,tpot_ms=item['tpot_ms'] if n else None,
            **width.deep.metrics(self,item,stats),**{k:stats[k] for k in ('prefill_demand_copies','decode_demand_copies',
            'decode_prefetch_copies','decode_copy_bytes','recall','exact','forecast_events','on_time_forecasts',
            'prompt_routes_sha256','coarse_matches','fine_matches','history_misses','probability_evictions')})
        _row(rec)
        if self.ref:
            compare(rec,self.ref[0][i],PAIRED,'Native output')
        if self.repeat:
            compare(rec,self.repeat[0][i],(*PAIRED,'forecast_sha256','recall','exact'),'Repeat')
        if self.phase=='probe':
            from .retrace_span_probe import collect
            totals=collect(item,stats)['totals']
            check(totals['wrong_prefetch']+totals['useful_prefetch']==rec['decode_prefetch_copies']
                  and totals['unknown_dependencies']==0,'Bad diagnostic accounting')
            rec.update(weight_wait_ms=totals['weight_wait_us']/1000,wrong_prefetch_copies=totals['wrong_prefetch'],
                       probe_totals=totals)
        check(shutil.disk_usage(ROOT).free>RESERVE+(2<<20),'Preserve 20.5 GiB')
        atomic_json(self.attempt/'requests'/f'{i:04d}.json',rec)
        self.index+=1
        if self.index==1 or self.index%5==0:
            self.progress('measuring')
            print(f'{self.phase}/{self.method} {self.index}/{N}',flush=True)

def sha_file_schedule():
    return digest(read_json(ROOT/'schedule.json'))

def smoke(run,engine,measure):
    native=run.extension
    audit=sb.prior.runtime.baseline.audit_prefill(measure)
    checked=[]
    for i in (0,N//2):
        run.guard()
        row=run.rows[i]
        native.begin_prompt_waits(engine.cache._native,engine.iteration+1)
        item=audit(engine,row,9)
        waits,edges=native.end_prompt_waits(engine.cache._native)
        stats=engine.summarize(item['decode_steps'])
        check(item['input_ids_sha256']==row['input_ids_sha256'] and item['id']==row['id'],'Wrong smoke prompt')
        checked.append(dict(id=item['id'],generated_ids=item['generated_ids'],stop_reason=item['stop_reason'],
            prefill_gate_sha256=item['prefill_gate_sha256'],prefill_moe_sha256=item['prefill_moe_sha256'],
            native_sha256=digest(stats['native_ids']),prompt_routes_sha256=stats['prompt_routes_sha256'],
            forecast_sha256=digest(stats['ranked_ids']),weight_wait_ms=waits,wait_edges=edges))
    for ref,fields in [(run.ref,sb.prior.SMOKE_FIELDS[:-1]),(run.repeat,sb.prior.SMOKE_FIELDS)]:
        if ref:
            for x,y in zip(checked,ref[1],strict=True):
                compare(x,y,fields,'Smoke')
    atomic_json(run.attempt/'smoke.json',checked)
    engine.predictor.drain()
    engine.cache.synchronize()
    engine.cache.clear()
    scheduler=engine.predictor
    scheduler.model=type(scheduler.model)(run.cfg['rank6_score'],{})
    scheduler.events.clear()
    scheduler.forecast_scores.clear()
    # The inherited runner replaces scorer.state between smoke and consuming pending.
    def start_empty():
        import torch
        with torch.inference_mode():
            engine.cache.storage.zero_()
        engine.cache.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        state=engine.residual_predictor.state
        model=scheduler.model
        zero=dict(fine_size=state.size,active=int(state._active.sum()),history_sequence=state.sequence,
                  history_uses=sum(state.counters.values()),resident=sum(engine.cache.contains(k) for k in engine.cache._indices),
                  pending=len(scheduler._pending),queue=len(scheduler._queue),time_samples=len(model.native_ready),
                  layer_obs=sum(model.layer_count.values()),expert_obs=sum(model.expert_count.values()))
        check(not any(zero.values()) and state.n==384 and state.capacity==64 and len(engine.cache._indices)==1664,
              f'Nonempty starting state: {zero}')
        atomic_json(run.attempt/'reset.json',dict(at=now(),pid=os.getpid(),cleared=zero,tokenizer=run.tokenizer,verified_inputs=len(run.rows),
                    expert_keys=len(engine.cache._indices),slots=engine.cache.capacity,
                    offline=state.n,online=state.capacity,synchronized=True,storage_zeroed=True,
                    allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved()))
        yield from run.rows
    run.pending=start_empty()

def deep_engine(run,lifetime):
    from .history_data import _tokenizer
    tok,info=_tokenizer(run.cfg['model_directory'])
    for row in run.rows:
        check(list(tok.encode(row['prompt'],add_special_tokens=True,truncation=False))==row['input_ids'],
              'Token sequence differs from the pinned model tokenizer')
    del tok
    run.tokenizer=info
    lifetime.enter_context(width.deep.measure(run))
    rebind(sb.deep_engine,smoke=smoke,budget=budget)(run,lifetime)

def execute(action,path):
    with patch.multiple(sb.prior.queue,ENTRY=ENTRY,ROOT=ROOT,EXECUTION=EXECUTION,COUNT=N,budget=budget):
        if action=='worker':
            rebind(sb.prior.worker,Requests=Requests)(path)
        else:
            rebind(sb.prior.live.engine,Requests=Requests,deep_engine=deep_engine)(path)


guarded_stage=rebind(width.guarded_stage,ENTRY=ENTRY,ROOT=ROOT,EXECUTION=EXECUTION,
                     budget=budget,progress=progress)
def stage(phase,h,cfg):
    arm=f'h{h}'
    folder=ROOT/phase/arm
    label=f'prefill-{phase}-{arm}'
    job=dict(stage=label,arm=arm,phase=phase,family='deepseek',method=cfg['method'],policy='timing',
             round=list(PHASES).index(phase),binding=digest(cfg))
    progress('waiting_for_gpu',cohort=phase,arm=arm,total=N)
    guarded_stage(cfg)(label,folder/'measurement.json',None,gpu=True,job=job)
    return validated(phase,h,cfg)

def validated(phase,h,cfg):
    arm=f'h{h}'
    folder=ROOT/phase/arm
    rows,smokes,proof=accepted(phase,arm)
    att=Path(proof['attempt'])
    owner=read_json(ROOT/'owners'/f'prefill-{phase}-{arm}.json')
    guard=Path(owner['attempt'])
    release=read_json(guard/'release.json')
    check(sha_file(guard/'release.json')==owner['release_sha256'] and release['released']
          and release['gpu_release']['verified'] and not release['gpu_release']['remaining_owned_gpu'],
          'Missing GPU process release')
    reset=read_json(att/'reset.json')
    check(not any(reset['cleared'].values()) and reset['slots']==428 and reset['storage_zeroed']
          and reset['online']==64 and reset['offline']==384 and reset['expert_keys']==26*64,
          'Incomplete reset')
    check(proof['segments']==[att.name] and len(rows)==N and proof['binding']==digest(cfg)
          and proof['peak_sample_bytes']<=13_000_000_000 and len(smokes)==2,'Incomplete round')
    for i,r in enumerate(rows):
        check(r['index']==i and r['anchor_queries']==len(cfg['groups'])*r['decode_steps'],'Wrong group count')
        if phase=='probe':
            check(isfinite(r['weight_wait_ms']) and r['weight_wait_ms']>=0 and
                  0<=r['wrong_prefetch_copies']<=r['decode_prefetch_copies'],'Invalid probe totals')
    for i,row in zip((0,80),smokes):
        check(row['generated_ids']==rows[i]['generated_ids'][:9] and row['id']==rows[i]['id'],
              'Warm-up prefix does not match formal generation')
    meta=dict(phase=phase,h=h,attempt=att.name,requests=N,decode_steps=sum(r['decode_steps'] for r in rows),
        reset=reset,proof=owner['sha256'],peak_bytes=proof['peak_sample_bytes'],guard_path=str(guard),
        gpu_released=release['gpu_release']['verified'],release_sha256=owner['release_sha256'],
        decode_ms_per_token=fmean(r['decode_ms']/r['decode_steps'] for r in rows if r['decode_steps']))
    return rows,meta

def publish(records,log):
    from .retrace_fresh160_report import report
    data={}
    for h in range(1,11):
        if ('r1',h) not in records:
            continue
        formal=[records[p,h] for p in ('r1','r2') if (p,h) in records]
        data[h]=[]
        for i,ref in enumerate(formal[0]):
            row=dict(ref)
            for k in TIMED:
                if row[k] is not None:
                    row[k]=fmean(a[i][k] for a in formal)
            if ('probe',h) in records:
                probe=records['probe',h][i]
                row.update({k:probe[k] for k in ('weight_wait_ms','wrong_prefetch_copies')})
            data[h].append(row)
    atomic_json(ROOT/'runs.json',dict(rounds=PHASES,completed=len(log),planned=sum(map(len,PHASES.values())),
                                     runs=log,complete=len(log)==30))
    return report(ROOT,data)

def preflight(s):
    for phase,widths in PHASES.items():
        first=None
        for h in widths:
            cfg=configuration(phase,h,s)
            common={k:v for k,v in cfg.items() if k not in ('groups','width')}
            if first is None:
                first=common
            check(common==first,'Non-width parameter changed')
            check([g['targets'] for g in cfg['groups']]==[list(range(i,min(i+h,27))) for i in range(1,27,h)]
                  and cfg['caps']==[6]*26 and all(g['source']==g['targets'][0]-1 for g in cfg['groups']),
                  'Unequal grouping or moving width cap')
            guarded_stage(cfg)
    return budget(88<<20)

def controller():
    sb.prior.queue.require_controller_limits()
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (ROOT/'complete.json').is_file():
            sb.prior.queue.checked_outputs(ROOT,read_json(ROOT/'complete.json')['files'])
            return
        check(not (EXECUTION/'gpu_inflight_or_unknown.json').exists(),'Unverified previous GPU owner')
        s=plan()
        preflight(s)
        freeze(ROOT/'schedule.json',s)
        saved=EXECUTION/'source'
        saved.mkdir(exist_ok=True)
        for name in s['sources']:
            if not (saved/name).exists():
                shutil.copyfile(SOURCE/name,saved/name)
        sb.prior.queue.checked_outputs(saved,s['sources'])
        (ROOT/'REPRODUCE.txt').write_text(shlex.join(launch())+'\n')
        records,log={},[]
        paths=[ROOT/x for x in ['schedule.json','REPRODUCE.txt','runs.json','summary.csv','summary.json','blocks.csv','report.md']]
        paths.extend([STREAM,AUDIT,REVIEW])
        for phase,widths in PHASES.items():
            for h in widths:
                cfg=configuration(phase,h,s)
                folder=ROOT/phase/f'h{h}'
                budget(10<<20)
                freeze(folder/'config.json',cfg)
                print('Starting',phase,h,flush=True)
                rows,entry=stage(phase,h,cfg)
                for old,new in zip(records.get(('r1',FIRST[0]),rows),rows,strict=True):
                    compare(new,old,PAIRED,'Paired native outputs')
                if phase!='r1':
                    for old,new in zip(records['r1',h],rows,strict=True):
                        compare(new,old,(*PAIRED,'forecast_sha256','recall','exact'),'Same H different pass')
                records[phase,h]=rows
                log.append(entry)
                paths.extend([folder/'config.json',folder/'measurement.json',
                              folder/'attempts'/entry['attempt']/'reset.json',ROOT/'owners'/f'prefill-{phase}-h{h}.json'])
                progress('reporting',cohort=phase,arm=f'h{h}',accepted_runs=len(log))
                summary=publish(records,log)
                print('Accepted',phase,h,entry['decode_ms_per_token'],flush=True)
        check(len(log)==len({x['attempt'] for x in log})==30 and summary['complete'],'Incomplete sweep')
        for phase,widths in PHASES.items():
            for h in widths:
                validated(phase,h,configuration(phase,h,s))
        check(not (EXECUTION/'gpu_inflight_or_unknown.json').exists(),'Final GPU release outstanding')
        atomic_json(ROOT/'complete.json',dict(passed=True,at=now(),requests=N*len(log),fresh_processes=len(log),
             paired=True,storage=budget(),files={str(f.relative_to(ROOT)):sha_file(f) for f in paths}))
        progress('complete',report=str(ROOT/'report.md'),accepted_runs=len(log))

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('launch','run','worker','engine','audit','status'))
    parser.add_argument('--job',type=Path)
    args=parser.parse_args()
    if args.action=='launch':
        subprocess.run(launch(),check=True)
    elif args.action=='run':
        try:
            controller()
        except Exception as exc:
            if not isinstance(exc,BlockingIOError):
                progress('failed',reason=repr(exc))
            raise
    elif args.action=='audit':
        s=plan()
        print(s['categories'],s['input_sha256'],s['rounds'],preflight(s))
    elif args.action=='status':
        print(sb.prior.service_state(UNIT))
        for f in ('status.json','runs.json'):
            if (ROOT/f).exists():
                d=read_json(ROOT/f)
                print({k:v for k,v in d.items() if k!='runs'})
    else:
        check(args.job and args.job.resolve().parent==EXECUTION/'jobs','Unexpected worker')
        execute(args.action,args.job)

if __name__=='__main__':
    main()
