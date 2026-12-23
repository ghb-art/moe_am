"""Paired WildChat full-window diagnostics with cross-token GPU residency."""
from pathlib import Path
from . import retrace_cached_windows as baseline
from time import perf_counter_ns
from unittest.mock import patch
from threading import current_thread
import base64, json, zlib
from . import retrace_group_parameters as original
from .common import read_json, sha_file
from .deepseek_grouped_13g import rebind

ENTRY = 'moe_am.retrace_idle_diagnostic'
UNIT = 'moe-retrace-cached-idle-20261218-v1'
ROOT = original.ROOT.with_name('deepseek_wildchat_cached_idle_v1')
EXECUTION = original.EXECUTION.with_name(ROOT.name)
ARMS = ('probe/h3', 'probe/h5')
launch = rebind(original.launch, ENTRY=ENTRY, UNIT=UNIT)
budget = rebind(original.budget, ROOT=ROOT, EXECUTION=EXECUTION)
progress = rebind(original.progress, ROOT=ROOT)
accepted = rebind(original.accepted, ROOT=ROOT)
stage = rebind(original.stage, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, budget=budget, progress=progress)
wait_for_space = rebind(original.wait_for_space, ROOT=ROOT, budget=budget)
run_arm = rebind(original.run_arm, stage=stage, EXECUTION=EXECUTION, wait_for_space=wait_for_space)

def plan():
    cold = baseline.plan()
    if cold != read_json(baseline.ROOT/'schedule.json'):
        raise ValueError('Input, code or source experiment changed')
    cold['sources'][Path(__file__).name] = sha_file(Path(__file__))
    cold.update(probe='passive scheduler and native submission, CPU us since first ID')
    return cold

def configuration(name, schedule):
    new = original.configuration(name, schedule)
    new['token_local_weights'] = False
    old = read_json(baseline.ROOT/name/'config.json')
    if {k for k in new.keys() | old.keys() if new.get(k)!=old.get(k)} != {
            'queue_sources','span_binding'}:
        raise ValueError('Only probe identity should change')
    return new

class IdleTimeline(original.Timeline):
    """Observe existing calls. No new CUDA calls, cache accesses or dependency edges."""
    def measure(self, measure, row, maximum):
        actor = self.engine.predictor
        native = actor.native
        advance, process, submit = actor.advance, actor._process, native.prefetch_probability
        contains, wait, offer = actor.cache.contains, actor._cv.wait, actor.offer
        rev = {i:k for k,i in actor.cache._indices.items()}
        limits, ingests, offers, probes, checks, sleeps = [], [], [], [], {}, []
        def set_layer(epoch, layer):
            start = perf_counter_ns()
            result = advance(epoch, layer)
            if 0 <= layer < 26:
                limits.append((epoch,layer,start,perf_counter_ns()))
            return result

        def send(epoch, layer, experts, scores):
            start = perf_counter_ns()
            result = offer(epoch, layer, experts, scores)
            offers.append((epoch,layer,start,perf_counter_ns(),int(bool(result))))
            return result

        def consume(row):
            start = perf_counter_ns()
            result = process(row)
            ingests.append((row[0],row[1],start,perf_counter_ns()))
            return result

        def test(key):
            result = contains(key)
            if current_thread() is actor._thread:
                checks.setdefault((actor._iteration, *key), (perf_counter_ns(),int(result)))
            return result

        def attempt(cache, idx, scores, mask, rule, epoch):
            start = perf_counter_ns()
            result = submit(cache,idx,scores,mask,rule,epoch)
            probes.append((epoch,*rev[idx],start,perf_counter_ns(),result))
            return result

        def park(timeout=None):
            if timeout != 0.0005 or current_thread() is not actor._thread:
                return wait(timeout)
            start = perf_counter_ns()
            result = wait(timeout)
            sleeps.append((start,perf_counter_ns(),int(bool(result))))
            return result

        with (patch.object(actor,'advance',set_layer),patch.object(actor,'offer',send),
              patch.object(actor,'_process',consume),patch.object(native,'prefetch_probability',attempt),
              patch.object(actor.cache,'contains',test),patch.object(actor._cv,'wait',park)):
            result = super().measure(measure, row, maximum)
        first = actor.first_decode
        offset = self.ids_ns[0,1]
        def us(x):
            return round((x-offset)/1000,2)
        result['_idle'] = dict(
            advance=[[i-first,l+1,us(a),us(b)] for i,l,a,b in limits if i>=first],
            offer=[[i-first,l+1,us(a),us(b),k] for i,l,a,b,k in offers],
            ingest=[[i-first,l+1,us(a),us(b)] for i,l,a,b in ingests],
            check=[[i-first,l+1,e,us(a),r] for (i,l,e),(a,r) in checks.items() if i>=first],
            attempt=[[i-first,l+1,e,us(a),us(b),r] for i,l,e,a,b,r in probes],
            retry_wait=[[us(a),us(b),r] for a,b,r in sleeps])
        return result

def summarize(item, stats, cfg):
    extra = item.pop('_idle')
    forecasts = item['_span'][2]
    extra['order'] = list(forecasts)
    extra['predictions'] = stats['ranked_ids']
    extra['routes'] = stats['native_ids']
    if len(extra['offer']) != 26*item['decode_steps'] or len(extra['advance'])!=len(extra['offer']):
        raise ValueError('Missing prediction or cutoff')
    summary = baseline.summarize(item,stats,cfg)
    if sum(x[-1]==2 for x in extra['attempt'])!=stats['decode_prefetch_copies']:
        raise ValueError('Submitted copies inconsistent with native counters')
    raw=json.dumps(extra,separators=(',',':'),allow_nan=False).encode()
    summary['idle_zlib']=base64.b64encode(zlib.compress(raw,2)).decode()
    return summary

class Requests(original.Requests):
    __init__ = rebind(original.Requests.__init__, ROOT=ROOT)
    progress = rebind(original.Requests.progress, progress=progress)
    verify_smoke = rebind(original.Requests.verify_smoke, ARMS=ARMS, accepted=accepted)
    save = rebind(original.Requests.save, ROOT=ROOT, summarize=summarize)

deep_engine = rebind(original.deep_engine, budget=budget, Timeline=IdleTimeline)
execute = rebind(original.execute, ENTRY=ENTRY, ROOT=ROOT, EXECUTION=EXECUTION,
                 Requests=Requests, deep_engine=deep_engine)
run = rebind(original.run, ROOT=ROOT, EXECUTION=EXECUTION, ARMS=ARMS, accepted=accepted,
             plan=plan, configuration=configuration, wait_for_space=wait_for_space,
             run_arm=run_arm, budget=budget, progress=progress)
status = rebind(original.status, ROOT=ROOT)
main = rebind(original.main, ENTRY=ENTRY, launch=launch, execute=execute, run=run, ROOT=ROOT,
              progress=progress, status=status)
if __name__=='__main__':
    main()
