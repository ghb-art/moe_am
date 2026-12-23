"""Three isolated streams for calibration and the two-arm all-rank admission test."""
import json
from math import isfinite
from pathlib import Path
import shutil
from time import perf_counter_ns
from unittest.mock import patch
from uuid import uuid4
import zlib

from . import q7_launch as ctl, retrace_span_bench as sb
from .common import atomic_json, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .coarse_sources import input_ids_sha

ROOT, EXECUTION = ctl.ROOT, ctl.EXECUTION
BASE = sb.full.ROOT/'full/B/config.json'
SOURCE = Path(__file__).resolve().parent
PRIOR = ROOT/'prior.json'
freeze = sb.hp.freeze
FILES = ('q7_launch.py','q7_admission.py','q7_native.py','q7_policy.py',
         'retrace_span_layout.py','retrace_span_bench.py','retrace_prefill_inference_repair.py',
         'retrace_unified_recovery.py','retrace_hyperparams.py','retrace_prefill_wildchat1600.py',
         'finemoe_prefill_overlap_native.py','retrace_prefill_ablation.py',
         'retrace_unified_prefetch.py','retrace_unified_history.py','token_endpoint_timing.py',
         'deepseek_token_cache_runtime.py','deepseek_wildchat_ablation_runtime.py',
         'finemoe_rank6_runtime.py','finemoe_probability_runtime.py','finemoe_timing_nodes_runtime.py',
         'finemoe_residual_runtime.py','finemoe_residual_80.py','native_author_workload.py',
         'deepseek_oneahead_groups_80.py','deepseek_shifted_groups.py','residual_group_sweep_core.py')


def check(value, error):
    if not value:
        raise ValueError(error)


def inputs(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    check(len(rows) == len({r['id'] for r in rows}) == 80, 'Expected 80 unique inputs')
    check(all(0 < len(r['input_ids']) <= 512 and not r['truncated'] and
              input_ids_sha(r['input_ids']) == r['input_ids_sha256'] for r in rows), 'Input hash or bound')
    return rows


def build():
    from . import q7_native
    from .finemoe_residual_copies import install
    from .finemoe_prefill_overlap_native import compile_cache
    ref = read_json(sb.prior.ROOT/'native.json')
    source = Path(read_json(BASE)['cache_extension']).parent
    check(ref['passed'] and str(source)==str(Path(ref['binary']).parent)
          and sha_file(source/'build.json')==ref['build_sha256'], 'Original cache fingerprint')
    sb.prior.queue.checked_outputs(source, read_json(source/'build.json')['files'])
    (EXECUTION/'native').mkdir(exist_ok=True)
    dest = EXECUTION/'native'/uuid4().hex
    binary = rebind(compile_cache, instrument=q7_native.instrument)(source, dest)
    ext = install(binary)
    for name in ('q7_missing','q7_submit','prefetch_probability','acquire_prompt','begin_prompt_waits',
                 'end_prompt_waits','mark_gate','timing_counts','copies'):
        check(hasattr(ext,name), 'Missing '+name)
    cfg = dict(read_json(BASE),caps=[6]*26)
    with sb.span.installed(cfg):
        sb.full.repaired.previous.check_projection()
    atomic_json(ROOT/'native.json',dict(passed=True,binary=str(binary),binary_sha256=sha_file(binary),
                build_sha256=sha_file(dest/'build.json'),parent_build_sha256=ref['build_sha256'],
                source=sha_file(SOURCE/'q7_native.py')))


def configure(phase, arm, native, prior):
    from . import q7_policy
    base = read_json(BASE)
    path = ROOT/'inputs'/('validation80.jsonl' if phase=='calibration' else 'evaluation80.jsonl')
    rows = inputs(path)
    ids = [r['id'] for r in rows]
    isolation = read_json(ROOT/'inputs/isolation.json')
    check(isolation['passed'] and isolation['independent'] and
          isolation['streams'][path.stem]['request_ids']==ids, 'Unverified input stream')
    if phase=='calibration':
        check(ids == [r['id'] for r in sb.hp.stream()[0]],'Development order changed')
    check((base['gpu_sample_bytes'],base['expert_slots'],base['top_k'],base['coarse_records'],
           base['fine_records'],base['scale'],base['prefill_arm'],base['token_local_weights'],
           base['probability_eviction'],base['timing_nodes'],base['max_new_tokens'],base['history_enabled'],
           base['predict_enabled'],base['rolling_demand'],base['prefill_samples'])==
          (13_000_000_000,428,6,384,64,1.,'B',False,True,5,65,True,True,3,0), 'Formal B settings')
    check([g['source'] for g in base['groups']]==[0,3,6,9,12,15,18,22], 'Group sources')
    check(base['model_revision']=='604d5664dddd88a0433dbae533b7fe9472482de0','Revision')
    sb.prior.queue.checked_outputs(SOURCE,base['queue_sources'])
    base['queue_sources'].update({n:sha_file(SOURCE/n) for n in FILES})
    base['reference_files'].update({native['binary']:native['binary_sha256'],str(BASE):sha_file(BASE),
                                  str(path):sha_file(path), str(ROOT/'inputs/isolation.json'):sha_file(ROOT/'inputs/isolation.json')})
    if prior:
        base['reference_files'][str(PRIOR)] = sha_file(PRIOR)
    base.update(caps=[6]*26, rank6_score=q7_policy.config(arm=='B',prior),rank6_fallback_top5=[],
                rank6_layers=list(range(1,27)), q7_phase=phase,q7_arm=arm,
                q7_ranks=list(range(1,7)), q7_observation='first valid owner ingest, no slot (ready or inflight)',
                q7_gate_cutoff='real Gate entry',q7_timing='start of request handling to final CPU TokenClock observation',
                q7_history='update after request; reset windows per request; only completed requests for probabilities',
                q7_warmup='rows 0 and 40, up to 9 new tokens, clear cache, reset LRU and ranking counts',
                requests=len(ids),request_ids=ids,input_path=str(path),input_sha256=sha_file(path),
                order_sha256=sb.prior.queue.order_sha256(ids),cache_extension=native['binary'],
                decode_reference=str(sb.REFERENCE) if phase=='calibration' else str(ROOT/'eval/A'),
                timing_probes=False)
    return base


class Requests(sb.prior.Requests):
    progress = rebind(sb.prior.Requests.progress,progress=ctl.progress)

    def __init__(self,job):
        self.job,self.family,self.method = job,'deepseek',job['arm']
        self.phase = job['phase']
        self.folder = ROOT/self.phase/self.method
        self.cfg = cfg = read_json(self.folder/'config.json')
        path = Path(cfg['input_path'])
        self.rows = inputs(path)
        self.index,self.pending = 0,self.rows
        self.attempt = self.folder/'attempts'/job['attempt_nonce']
        check(cfg['request_ids']==[r['id'] for r in self.rows] and
              (self.phase,self.method)==(cfg['q7_phase'],cfg['q7_arm']) and
              job['binding']==digest(cfg) and sha_file(path)==cfg['input_sha256'], 'Stale job')
        self.ref = None
        if self.phase=='calibration':
            self.ref = [read_json(sb.REFERENCE/'requests'/f'{i:04d}.json') for i in range(80)]
        elif self.method=='B':
            self.ref = reference_rows(ROOT/'eval/A')

    def save(self,item,stats):
        self.guard()
        i = self.index
        row = self.rows[i]
        steps = item['decode_steps']
        copies = stats['decode_demand_copies'] + stats['decode_prefetch_copies']
        counts = stats['q7']['by_layer_rank']
        check(len(counts)==156 and sum(r['started'] for r in counts)==stats['decode_prefetch_copies'],
              'Physical copy count does not equal successful admission submissions')
        check(not stats['prefill_prefetch_copies'] and stats['decode_copy_bytes']==copies*(self.cfg['expert_slot_bytes']//428),
              'Inconsistent transfer accounting')
        check(item['id']==row['id'] and item['input_ids_sha256']==row['input_ids_sha256'] and
              0 <= steps <= 64 and len(item['generated_ids'])==steps+1 and
              len(stats['ranked_ids'])==stats['forecast_events']==steps*26,'Mismatched stream, generation or forecasts')
        check(sum(r['predicted'] for r in counts)==sum(map(len,stats['ranked_ids'])),'Candidate count mismatch')
        data = stats['q7_bytes']
        path = self.attempt/'events'/f'{i:04d}.z'
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(zlib.compress(data,1))
        times = {k:item[k] for k in ('prefill_ms','ttft_ms','decode_ms','tpot_ms','request_ms','drain_ms',
                                     'token_span_ns','ttft_ns','input_to_last_ms')}
        check(all(t is None or (isfinite(t) and t>=0) for t in times.values()),'Invalid timing')
        record = dict(index=i,binding=self.job['binding'],attempt=self.attempt.name,
            id=row['id'],category=row['category'],source_input_sha256=row['input_ids_sha256'],
            generated_ids=item['generated_ids'],decode_steps=steps,stop_reason=item['stop_reason'],
            native_sha256=digest(stats['native_ids']),forecast_sha256=digest(stats['ranked_ids']),
            generate_to_last_ms=(item['ttft_ns']+item['token_span_ns'])/1e6,**times,
            receipt_sha256=sha_file(path),**{k:stats[k] for k in ('decode_prefetch_copies','decode_demand_copies',
            'decode_copy_bytes','prompt_routes_sha256','forecast_events','on_time_forecasts','prefill_demand_copies',
            'probability_evictions','coarse_matches','fine_matches','timing_counts','q7')})
        if self.ref:
            expected = self.ref[i]
            keys = list(sb.NATIVE)
            if self.method=='B':
                keys += ['forecast_sha256','prompt_routes_sha256']
            check(all(record[k]==expected[k] for k in keys),f'Generation or expert route mismatch at {i}')
        check(shutil.disk_usage(ROOT).free >= sb.prior.storage.FREE_RESERVE+(1<<20),'Storage reserve')
        atomic_json(self.attempt/'requests'/f'{i:04d}.json',record)
        self.index += 1
        if self.index==1 or self.index%5==0:
            self.progress('measuring')
            print(f'{self.phase}/{self.method}: {self.index}/80', flush=True)


def reference_rows(folder):
    receipt = read_json(folder/'measurement.json')
    check(receipt['passed'] and receipt['requests']==80, 'Incomplete reference arm')
    return [read_json(Path(receipt['attempt'])/'requests'/f'{i:04d}.json') for i in range(80)]


def smoke(run,engine,measure):
    native = run.extension
    audit = sb.prior.runtime.baseline.audit_prefill(measure)
    checked=[]
    for index in (0,40):
        run.guard()
        row=run.rows[index]
        native.begin_prompt_waits(engine.cache._native,engine.iteration+1)
        item=audit(engine,row,9)
        waits,edges=native.end_prompt_waits(engine.cache._native)
        stats=engine.summarize(item['decode_steps'])
        check(item['input_ids_sha256']==row['input_ids_sha256'] and
              (not run.ref or item['generated_ids']==run.ref[index]['generated_ids'][:9]),'Smoke prefix mismatch')
        checked.append(dict(id=item['id'], generated_ids=item['generated_ids'], stop_reason=item['stop_reason'],
               prefill_gate_sha256=item['prefill_gate_sha256'], prefill_moe_sha256=item['prefill_moe_sha256'],
               native_sha256=digest(stats['native_ids']), prompt_routes_sha256=stats['prompt_routes_sha256'],
               forecast_sha256=digest(stats['ranked_ids']), weight_wait_ms=waits,wait_edges=edges))
    if run.method=='B':
        ref=read_json(Path(read_json(ROOT/'eval/A/measurement.json')['attempt'])/'smoke.json')
        check(all(a[k]==b[k] for a,b in zip(checked,ref,strict=True) for k in sb.prior.SMOKE_FIELDS),'Smoke pair differs')
    atomic_json(run.attempt/'smoke.json',checked)
    engine.cache.clear()
    scheduler=engine.predictor
    scheduler.model=type(scheduler.model)(run.cfg['rank6_score'],{})
    # run_engine reinstantiates shifted.predictor_for(...).state immediately upon return.


def deep_engine(run,lifetime):
    from . import finemoe_residual_copies as cache, q7_policy, retrace_unified_prefetch as transfer
    from . import token_endpoint_timing as endpoints
    lifetime.enter_context(sb.span.installed(run.cfg))
    lifetime.enter_context(patch.object(sb.prior.runtime,'rolling_prompt',sb.full.repaired.rolling_prompt))
    lifetime.enter_context(patch.object(transfer,'install_deep',q7_policy.install_deep))
    runner=sb.full.repaired.previous.deep_adapter(lifetime)
    original=cache.install

    class Endpoint(endpoints.TokenClock):
        def metrics(self,generated,done):
            values=super().metrics(generated,done)
            values['input_to_last_ms']=(self.last[0]-run.began_ns)/1e6
            return values

    lifetime.enter_context(patch.object(endpoints,'TokenClock',Endpoint))
    def install(path):
        native=original(path)
        sb.prior.runtime.install_engine(lifetime,native,'B')
        run.extension=native
        return native

    def prefetch_api(native,probability):
        check(probability and hasattr(native,'q7_submit'),'Bad cache API')
        return native

    def wrap_measure(f):
        def timed(*args,**kwargs):
            run.began_ns=perf_counter_ns()
            return f(*args,**kwargs)
        return timed

    from . import finemoe_residual_80 as fine
    lifetime.enter_context(patch.object(fine,'measure',wrap_measure(fine.measure)))
    lifetime.enter_context(patch.object(cache,'install',install))
    rebind(runner,expert_forward=sb.prior.runtime.expert_forward,prefetch_api=prefetch_api,smoke=smoke)(run,lifetime,ctl.budget)


def execute(action,path):
    with patch.multiple(sb.prior.queue,ENTRY=ctl.ENTRY,ROOT=ROOT,EXECUTION=EXECUTION):
        if action=='worker':
            rebind(sb.prior.worker,Requests=Requests)(path)
        else:
            rebind(sb.prior.live.engine,Requests=Requests,deep_engine=deep_engine)(path)



def calibrate(records):
    check(len(records)==80,'Require the complete calibration flow')
    result=[]
    for rank in range(1,7):
        counts=[r for rec in records for r in rec['q7']['by_layer_rank'] if r['rank']==rank]
        n=sum(r['valid'] for r in counts)
        h=sum(r['hits'] for r in counts)
        check(len(counts)==80*26 and 0<=h<=n and n>0 and not any(r['rejected'] for r in counts),
              'Calibration has missing observations or an active admission filter')
        result.append(dict(rank=rank,N=n,H=h,p0=h/n))
    check(all(item['q7']['completed_requests']==i+1 for i,item in enumerate(records)), 'Cold reset failed')
    freeze(PRIOR, dict(ranks=result,calibration_sha256=sha_file(ROOT/'calibration/off/measurement.json'),
                     input_sha256=sha_file(ROOT/'inputs/validation80.jsonl'),definition='H / N at live owner ingest, all missing, even unsubmitted'))
    return [r['p0'] for r in result]


def run():
    saved=ROOT/'code'
    saved.mkdir(exist_ok=True)
    for n in (*FILES,'q7_inputs.py'):
        path=SOURCE/n
        target=saved/n
        if not target.exists():
            shutil.copyfile(path,target)
        check(sha_file(target)==sha_file(path),'Source changed: '+n)
    ctl.progress('building_cpu')
    native=ctl.cpu('q7-build',ROOT/'native.json',['python3','-B','-m',ctl.ENTRY,'build'])
    binary=Path(native['binary'])
    check(native['source']==sha_file(SOURCE/'q7_native.py') and native['binary_sha256']==sha_file(binary)
          and native['build_sha256']==sha_file(binary.parent/'build.json'), 'Private cache module altered')
    sb.prior.queue.checked_outputs(binary.parent,read_json(binary.parent/'build.json')['files'])
    for name in ('cache.cpp','cache.h','bindings.cpp','cuda_runtime.h','LICENSE','build.json'):
        (saved/'native').mkdir(exist_ok=True)
        shutil.copyfile(binary.parent/name,saved/'native'/name)
    prior=None
    for phase,arm in ctl.PHASES:
        cfg=configure(phase,arm,native,prior)
        if arm=='B':
            control=read_json(ROOT/'eval/A/config.json')
            control['rank6_score']['enabled']=True
            control['q7_arm']='B'
            check(control==cfg,'The evaluation contrast must change only admission')
        freeze(ROOT/phase/arm/'config.json',cfg)
        records,_,proof=ctl.run_arm(phase,arm,cfg)
        check(len(proof['segments'])==1 and all(item['q7']['completed_requests']==i+1 for i,item in enumerate(records)),
              'Incomplete stream state or reset')
        if phase=='calibration':
            prior=calibrate(records)
            print('Six rank priors frozen:',prior,flush=True)
    ctl.progress('verifying')
    report()


def report():
    from .q7_report import report as render
    render()

