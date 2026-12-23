"""WildChat decode diagnostics. Reuse the sealed 428-slot trace build and native references."""
import base64
from collections import Counter
import fcntl
import json
from pathlib import Path
from shutil import copyfile
import subprocess
from time import perf_counter_ns
from unittest.mock import patch
import zlib

from paper80_v2.resident import _derive
from . import retrace_span_bench as sb, retrace_span_probe as probe, retrace_width_deep as deep
from .common import atomic_json, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind

ENTRY = 'moe_am.retrace_group_parameters'
UNIT = 'moe-group-parameters-20261218-v1'
ROOT = sb.ROOT.with_name('deepseek_wildchat_group_parameters_v1')
EXECUTION = sb.EXECUTION.with_name(ROOT.name)
ARMS = ('probe/h1shadow','probe/h3','probe/h5')
N = 8
launch = rebind(sb.launch, ENTRY=ENTRY, UNIT=UNIT)
budget = rebind(sb.budget, ROOT=ROOT, EXECUTION=EXECUTION)
progress = rebind(sb.progress, ROOT=ROOT)
accepted = rebind(sb.accepted, ROOT=ROOT)
stage = rebind(sb.stage, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, budget=budget, progress=progress)
wait_for_space = rebind(sb.wait_for_space, ROOT=ROOT, budget=budget)
run_arm = rebind(sb.run_arm, stage=stage, EXECUTION=EXECUTION, wait_for_space=wait_for_space)

def plan():
    old = sb.plan()
    native = read_json(sb.ROOT/'native.json')
    binary = Path(native['binary'])
    sealed = read_json(sb.ROOT/'complete.json')
    if (not sealed['passed'] or sha_file(sb.ROOT/'native.json') != sealed['files']['native.json']
            or sha_file(binary) != native['binary_sha256'] or not native['passed']
            or sha_file(binary.parent/'build.json') != native['build_sha256']):
        raise ValueError('Changed span trace binary')
    sources = old['sources']
    for name in ('retrace_width_deep.py','retrace_prefill_runtime.py','deepseek_token_cache_runtime.py',
                 'retrace_prefill_ablation.py','shifted_phase_runtime.py',Path(__file__).name):
        sources[name] = sha_file(sb.SOURCE/name)
    rows = sb.hp.stream()[0][:N]
    if len(set(r['category'] for r in rows)) != 8:
        raise ValueError('Expected eight categories')
    return dict(ids=old['ids'][:N], sources=sources, input_sha256=old['input_sha256'],
                baseline_sha256=old['baseline_sha256'], reference_shas=old['reference_shas'][:N],
                native=native, arms=list(ARMS), purpose='diagnostics only, one WildChat development example per category',
                weights='token-local', shadow='prediction without submission', unit='us',
                events=['gpu_id_mark','native_cpu_from_step0','gpu_gate_enter','gpu_layer_enter','gpu_layer_exit',
                        'signed_lead_to_native_cpu','signed_lead_to_gate_cpu','packet_age_at_prediction',
                        'core_segment','enqueue_to_compute','rank_hits_mask','weight_wait_gpu','packet_to_native_cpu'],
                copies=['step','layer','expert','is_prefetch','start_gpu','end_gpu','used'])
    
def configuration(name, schedule):
    h = int(name.split('/h')[1].replace('shadow',''))
    cfg = sb.span.configure(dict(read_json(sb.BASE),caps=[6]*26),[*range(h,26,h),26])
    native = schedule['native']
    cfg.update(width=h, requests=N, request_ids=schedule['ids'], input_path=str(sb.hp.VALIDATION),
               input_sha256=schedule['input_sha256'], order_sha256=sb.prior.queue.order_sha256(schedule['ids']),
               decode_reference=str(sb.REFERENCE), queue_sources=schedule['sources'], span_arm=name,
               span_binding=digest(schedule), cache_extension=native['binary'], token_local_weights=True,
               suppress_offers=name.endswith('shadow'), timing_probes=True)
    cfg['reference_files'].update({str(sb.BASE):schedule['baseline_sha256'],
                                    native['binary']:native['binary_sha256']})
    return cfg

def capture(parent, consume, tails):
    class Request(parent.request_type):
        def _publish(self, target, order, extra, scores):
            ready = perf_counter_ns()
            key = self.request.step, target
            if key in self.measured:
                raise ValueError('Multiple forecasts for one layer')
            self.measured[key] = (self.packet_ns, self.cpu_start_ns, ready - self.segment_ns)
            super()._publish(target, order, extra, scores)
            self.segment_ns = perf_counter_ns()

    class Capture(parent):
        request_type = Request
        _consume = consume
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.request.measured = {}

        def finish(self, steps=None):
            result = super().finish(steps)
            if steps is not None:
                result['measured'] = self.request.measured
            return result
    return Capture

def clock(original, edits, **bindings):
    return _derive(original, (*edits, ('                self.queue_ns += perf_counter_ns() - started',
        '''                cpu_start = perf_counter_ns()
                self.queue_ns += cpu_start - started
                if target is not None:
                    self.request.packet_ns = started
                    self.request.segment_ns = self.request.cpu_start_ns = cpu_start''')), **bindings)

class Timeline(probe._Trace):
    def mark(self, layer, stage, *_):
        if stage == 6 and self.step is not None:
            self.ids_ns[self.step,layer] = perf_counter_ns()
        super().mark(layer,stage)

    def measure(self, measure, row, maximum):
        self.ids_ns = {}
        result = super().measure(measure,row,maximum)
        result['_stamps'] = self.ids_ns, self.gate_ns
        return result

def summarize(item, stats, cfg):
    trace, leads, forecasts = item['_span']
    native, gate = item.pop('_stamps')
    timing = stats['delivery'].pop('measured')
    steps = item['decode_steps']
    if (not (native.keys()==gate.keys()==leads.keys()==timing.keys())
            or len(native)!=steps*26 or stats['delivery']['anchor_queries'] != steps*len(cfg['groups'])):
        raise ValueError('Wrong prediction count')
    if cfg['suppress_offers'] and stats['decode_prefetch_copies']:
        raise ValueError('Shadow arm submitted prefetches')
    routes = stats['native_ids']
    seen = set()
    copies, records = [], []
    used = 0
    for t,l,e,p,b,f in trace['copies']:
        key = (int(t),int(l),int(e))
        if key in seen:
            raise ValueError('Repeated physical transfer in one epoch')
        seen.add(key)
        hit = key[2] in routes[key[0]][key[1]-1]
        used += hit
        copies.append([*key,int(p),round(b,2),round(f,2),int(hit)])
    if used != steps*26*6:
        raise ValueError('Missing Token-local transfers')
    waits = Counter()
    for t,l,e,index,b,f in trace['waits']:
        if index<0 or trace['copies'][int(index)][:3]!=[t,l,e]:
            raise ValueError('Wait does not refer to a current Token copy')
        positions = trace['layers'][int(t)][int(l)]
        waits[int(t),int(l)] += max(0.,min(f,trace['copies'][int(index)][5],positions[7][0])-max(b,positions[6][0]))
    for t,packet in enumerate(trace['layers']):
        for l in range(1,27):
            key = t,l
            stamps = packet[l]
            inp,compute,core = timing[key]
            ready = gate[key] - round(leads[key]*1000)
            if not inp<=compute<=ready or core<0:
                raise ValueError('CPU predictor clock inversion')
            mask = sum(1<<i for i,e in enumerate(forecasts[key]) if e in routes[t][l-1])
            row = [stamps[4][0], (native[key]-native[0,1])/1e3, stamps[2][0], stamps[0][0], stamps[-1][0],
                   (native[key]-ready)/1e3, leads[key], (ready-inp)/1e3, core/1e3, (compute-inp)/1e3,
                   mask, waits[key], (native[key]-inp)/1e3]
            records.append([round(x,2) for x in row])
    summary = probe.collect(item,stats)
    if abs(summary['totals']['weight_wait_us']-sum(waits.values()))>1e-4:
        raise ValueError('Wait accounting mismatch')
    raw = json.dumps([records,copies],separators=(',',':'),allow_nan=False).encode()
    summary['timeline_zlib'] = base64.b64encode(zlib.compress(raw,2)).decode()
    return summary

class Requests(sb.Requests):
    __init__ = rebind(sb.Requests.__init__, ROOT=ROOT)
    progress = rebind(sb.Requests.progress, progress=progress)
    verify_smoke = rebind(sb.Requests.verify_smoke, ARMS=ARMS, accepted=accepted)
    save = _derive(sb.Requests.save, (("        from .retrace_span_probe import collect\n        record['span'] = collect(item, stats)",
                                       "        record['span'] = summarize(item,stats,self.cfg)"),),
                   ROOT=ROOT, summarize=summarize)

def smoke(run,engine,measure):
    sb.smoke_prefix(run,engine,measure)
    if run.cfg['suppress_offers']:
        engine.predictor.offer = lambda *args: False

def deep_engine(run,lifetime):
    observe = rebind(deep.measure.__wrapped__, _clocked_consumer=clock, _capture=capture)
    from contextlib import contextmanager
    lifetime.enter_context(contextmanager(observe)(run))
    lifetime.enter_context(patch.object(probe, '_Trace',Timeline))
    rebind(sb.deep_engine, budget=budget,smoke=smoke)(run,lifetime)

execute = rebind(sb.execute, ENTRY=ENTRY, ROOT=ROOT, EXECUTION=EXECUTION, Requests=Requests, deep_engine=deep_engine)

def run():
    sb.prior.queue.require_controller_limits()
    ROOT.mkdir(parents=True,exist_ok=True)
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        wait_for_space()
        schedule=plan()
        sb.hp.freeze(ROOT/'schedule.json',schedule)
        saved=EXECUTION/'source'
        saved.mkdir(exist_ok=True)
        for name in schedule['sources']:
            if not (saved/name).exists():
                copyfile(sb.SOURCE/name,saved/name)
        sb.prior.queue.checked_outputs(saved,schedule['sources'])
        for name in ARMS:
            phase,arm=name.split('/')
            cfg=configuration(name,schedule)
            sb.hp.freeze(ROOT/name/'config.json',cfg)
            if not accepted(phase,arm):
                run_arm(phase,arm,cfg)
            if not accepted(phase,arm):
                raise ValueError('No accepted measurements')
        rebind(sb.collect, accepted=accepted,ROOT=ROOT)(ARMS)
        files = ['schedule.json']+[f'{a}/{f}.json' for a in ARMS for f in ('config','measurement')]
        atomic_json(ROOT/'complete.json',dict(passed=True,at=now(),storage=budget(),
                    files={k:sha_file(ROOT/k) for k in files}))
        progress('complete', requests=N*len(ARMS))

def status():
    for name in ('status.json','complete.json'):
        if (ROOT/name).exists():
            print((ROOT/name).read_text())

main = rebind(sb.main, ENTRY=ENTRY, launch=launch, execute=execute, run=run, ROOT=ROOT,
              progress=progress, status=status)
if __name__=='__main__':
    main()
