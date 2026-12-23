"""Matched timing probe for grouped forecast width, queue ordering and admission."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from statistics import fmean, median
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2.resident import _derive
from . import deepseek_shifted_handoff as handoff
from . import residual_tail_rank6_probe as waits
from . import single_layer_gain_majority_trial as former
from . import single_layer_gain_trial as base
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, now, read_json, sha_file
from .gap80_probe import _offset
from .grouped_budget_compare import verify_native
from .shifted_rank6_cost import rebind


ENTRY = 'moe_am.single_layer_gain_attribution'
UNIT = 'moe-single-layer-gain-attribution-13g-8-v1'
BASE = Path('/opt/moe/project/data/single_layer_gain_attribution_8_v1')
ROOT, EXECUTION = BASE/'results', BASE/'execution'
ARM, FORMAT = base.ARM, base.FORMAT
DIRECTORY = ROOT/FORMAT/ARM
STAGE = 'layer-gain-attribution'
METHODS = ('rank6', 'wide_old', 'near_oldwidth', 'gain50')
budget = rebind(base.budget, BASE=BASE)


def configuration():
    cfg = former.configuration()
    seal = former.ROOT/'complete.json'
    checked_outputs(former.ROOT, read_json(seal)['files'])
    sources = dict(cfg['sources'])
    for name in (Path(__file__).name, 'single_layer_gain_bridges.py', 'residual_tail_rank6_probe.py'):
        sources[name] = sha_file(Path(__file__).with_name(name))
    return dict(cfg, sources=sources, orders=[list(METHODS)], timing_runs=8*len(METHODS),
                frozen_references={**cfg['frozen_references'], str(seal): sha_file(seal)})


@contextmanager
def capture(compute):
    from .local_prefetch_13g_pinned import DirectPinnedTransfer
    from .shared_during_copy import DeferDemandWaits, SharedDuringCopies

    original_delivery = handoff.prior.measure_delivery
    original_decode = SharedDuringCopies._decode
    original_defer = DeferDemandWaits.defer_demand_waits
    clock, raw = Counter(), {}
    copies = []
    layer_state = [None]

    def decode(owner, original, experts, layer, hidden, ids, weights, view, cpu_ids, **kwargs):
        if owner.calls <= 1 or layer not in owner.pending:
            return original_decode(owner, original, experts, layer, hidden, ids, weights, view, cpu_ids, **kwargs)
        begin = perf_counter_ns()
        layer_state[0] = layer
        try:
            return original_decode(owner, original, experts, layer, hidden, ids, weights, view, cpu_ids, **kwargs)
        finally:
            clock[layer, 'dispatch_ns'] += perf_counter_ns() - begin
            clock[layer, 'batches'] += 1
            layer_state[0] = None

    @contextmanager
    def defer(cache):
        layer = layer_state[0]
        begin = perf_counter_ns()
        with original_defer(cache):
            yield
        if layer is not None:
            clock[layer, 'acquire_ns'] += perf_counter_ns() - begin
            clock[layer, 'acquire_calls'] += 1

    def delivery(*args, **kwargs):
        result = original_delivery(*args, **kwargs)
        if raw:
            raise RuntimeError('Duplicate raw request')
        raw['result'] = result
        return result

    with waits.capture(compute, ()) as probe:
        original_close = DirectPinnedTransfer.close

        def close(transport):
            original_close(transport)
            copies.extend((r, t.start, t.end) for r, t in transport.records if r['phase'] == 'decode')

        with (patch.object(handoff.prior, 'measure_delivery', delivery),
              patch.object(SharedDuringCopies, '_decode', decode),
              patch.object(DeferDemandWaits, 'defer_demand_waits', defer),
              patch.object(DirectPinnedTransfer, 'close', close)):
            yield lambda: resolve(raw['result'], probe, clock, copies)


def resolve(result, probe, clock, copies):
    steps = result['decode_steps']
    layers = probe.resolve(result)['layers']
    by_forecast = {}
    actual = result['native_actual_ids']
    for event in result['gate_events']:
        step, layer = event['step'], event['target']
        truth = set(actual[step][layer - 1])
        ids = event['prefetch_ids']
        for expert in event.get('started_generations', ()):
            by_forecast[step, layer, expert] = (expert in truth, ids.index(expert)+1)

    totals, durations = Counter(), []
    wrong, all_prefetch = [], []
    for record, start_event, end_event in copies:
        layer, kind = record['layer'], record['kind']
        row = layers[layer-1]
        start, end = _offset(probe.origin, start_event), _offset(probe.origin, end_event)
        ns = round(record['gpu_stream_ms'] * 1e6)
        if ns < 0:
            raise ValueError('Negative copy duration')
        durations.append(ns)
        row[kind+'_stream_ns'] = row.get(kind+'_stream_ns', 0) + ns
        totals[kind+'_stream_ns'] += ns
        totals[kind+'_starts'] += 1
        if kind == 'prefetch':
            identity = record['step'], layer, record['expert']
            mapped = by_forecast.pop(identity, None)
            if mapped is None:
                totals['unmapped_prefetch'] += 1
                continue
            hit, rank = mapped
            all_prefetch.append((start, end, rank))
            totals['prefetch_native_hits'] += int(hit)
            if not hit:
                wrong.append((start, end, rank))
                totals['unused_prefetch_stream_ns'] += ns
    totals['unmapped_origins'] = len(by_forecast)
    totals['copy_median_ns'] = median(durations)
    spans = {'demand': [], 'prefetch': []}
    for _, token, begin, after in probe.dependencies:
        span = waits.exposed_span(*(_offset(probe.origin, ev) for ev in (begin, token.end, after)))
        if span is not None:
            spans[token.record['kind']].append(span)
    for kind in spans:
        for which, events in [('wrong',wrong), ('all',all_prefetch)]:
            totals[f'{kind}_wait_overlapping_{which}_prefetch_ns'] = waits.copy_overlap(spans[kind],events)['overlap_ns']
    for row in layers:
        layer = row['layer']
        if clock[layer, 'batches'] != steps or clock[layer, 'acquire_calls'] != steps:
            raise ValueError(f'Missing CPU batch for layer {layer}')
        for name in ('dispatch_ns','acquire_ns'):
            row[name] = clock[layer, name]
            totals[name] += row[name]
        for kind in ('demand','prefetch'):
            for suffix in ('wait_ns','dependencies'):
                totals[kind+'_'+suffix] += row[kind+'_'+suffix]
    return dict(layers=layers, totals=totals)


def compare(rows):
    reference = rows['rank6']
    for method in METHODS[1:]:
        for a, b in zip(reference, rows[method], strict=True):
            verify_native(a, b)
            for k in ('forecast_order_sha256','retained_history_sha256','layers','input_d2h_bytes'):
                if a[k] != b[k]:
                    raise ValueError(f'{method} changed {k}')


def experiment(ctx, components, buffers, cfg, chosen, by_id, metadata, refroot, fresh, files, folder, guard, sampler):
    from . import paper1600_system_worker, single_layer_gain_majority, single_layer_gain_bridges

    pool, _ = buffers
    base.original.cost.runtime.capture_base(pool)
    pool.history_completion = [ctx.torch.cuda.Event(blocking=True) for _ in range(64)]
    for event in pool.history_completion:
        event.record(ctx.model_stream)
    ctx.model_stream.synchronize()
    binding = digest(cfg)
    counts = Counter()
    for phase, rows in [('smoke', [by_id[rid] for rid in cfg['cases'][FORMAT]['smoke_ids']]), ('diagnostic',chosen)]:
        runs = {}
        smoke = phase == 'smoke'
        for method in METHODS:
            if not smoke:
                saved = former.load_pass(folder,phase,method,rows,binding,files)
                if saved is not None:
                    runs[method] = saved
                    counts[phase] += len(saved)
                    continue
            predictor, _ = fresh()
            model = base.original.cost.score.RankSix(cfg['rank6_score'], {}) if method in ('rank6','wide_old') else None
            runs[method] = []
            for index,row in enumerate(rows):
                guard()
                sampler()
                rid = row['id']
                record, *_ = paper1600_system_worker._reference_for(row, metadata[rid], refroot, 'demand', ctx.torch)
                arguments = dict(buffers=buffers, predictor=predictor, smoke=smoke)
                with capture(components[5]) as collect:
                    if method=='rank6':
                        item=base.original.cost.collect(method, ctx, components, record, metadata[rid],
                                                         model=model,diagnose=False,**arguments)
                    elif method=='gain50':
                        item=single_layer_gain_majority.measure_case(ctx,components,record,metadata[rid],**arguments)
                    else:
                        item=single_layer_gain_bridges.measure_case(method,ctx,components,record,metadata[rid],
                                                                     model=model,**arguments)
                item['attribution'] = collect()
                if item['method'] != method:
                    raise ValueError('Bridge method identity changed')
                target=folder/phase/method/f'{index:03d}.json'
                atomic_json(target,item)
                files[str(target.relative_to(folder))]=sha_file(target)
                runs[method].append(item)
                counts[phase]+=1
                atomic_json(ROOT/'progress.json',dict(phase=phase,method=method,request=index+1,counts=dict(counts),at=now()))
            if not smoke:
                former.save_pass(folder,phase,method,rows,binding,files,'guarded-diagnostic',sampler)
            print(phase,method,len(rows),flush=True)
        compare(runs)
    return dict(counts=dict(counts))


def report(cfg):
    proof=read_json(DIRECTORY/'measurement.json')
    checked_outputs(DIRECTORY,proof['files'])
    if proof['binding']!=digest(cfg) or not proof['passed']:
        raise RuntimeError('Diagnostic identity changed')
    by_method={m:[read_json(DIRECTORY/'diagnostic'/m/f'{i:03d}.json') for i in range(8)] for m in METHODS}
    compare(by_method)
    report_rows={}
    for method, rows in by_method.items():
        def metrics(row):
            n=row['decode_steps']
            totals=row['attribution']['totals']
            ms={k.removesuffix('_ns')+'_ms_per_token':v/(1e6*n) for k,v in totals.items() if k.endswith('_ns') and k!='copy_median_ns'}
            ms['weight_wait_ms_per_token']=ms['demand_wait_ms_per_token']+ms['prefetch_wait_ms_per_token']
            ms['decode_ms_per_token']=row['decode_ms_per_token']
            ms['h2d_ms_per_copy']=(totals['demand_stream_ns']+totals['prefetch_stream_ns'])/(1e6*(totals['demand_starts']+totals['prefetch_starts']))
            ms['demand_copy_per_token']=totals['demand_starts']/n
            ms['prefetch_copy_per_token']=totals['prefetch_starts']/n
            ms['prefetch_hit_per_token']=totals.get('prefetch_native_hits',0)/n
            ms['unmapped']=totals.get('unmapped_prefetch',0)+totals.get('unmapped_origins',0)
            return ms
        requests=[dict(id=row['id'],category=row['category'],**metrics(row)) for row in rows]
        report_rows[method]={'requests':requests,'means':{k:fmean(r[k] for r in requests) for k in requests[0] if k not in ('id','category')}}
    folder=ROOT/'report'
    folder.mkdir(exist_ok=True)
    out=folder/'metrics.json'
    atomic_json(out,dict(methods=METHODS,requests=8,decode_steps=64,arms=report_rows))
    return {str(p.relative_to(ROOT)):sha_file(p) for p in (out,DIRECTORY/'config.json',DIRECTORY/'measurement.json')}


publish=rebind(base.publish,ROOT=ROOT)
launch=rebind(base.launch,ENTRY=ENTRY,UNIT=UNIT)
run_stage=_derive(stage_attempt,(("'moe_am.cache_followup_live'",repr(ENTRY)),),
                  ROOT=ROOT,EXECUTION=EXECUTION,budget=budget,publish=partial(publish,ARM))
run=rebind(base.run,ROOT=ROOT,DIRECTORY=DIRECTORY,EXECUTION=EXECUTION,STAGE=STAGE,
           configuration=configuration,budget=budget,launch=launch,run_stage=run_stage,publish=publish,report=report)


def worker(job):
    rebind(base.original.worker_factory(),ROOT=ROOT,DIRECTORY=DIRECTORY,EXECUTION=EXECUTION,
           budget=budget,experiment=experiment)(job)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('run','worker','report','audit','launch'))
    parser.add_argument('--job',type=Path)
    args=parser.parse_args()
    if args.action=='worker':
        worker(args.job)
    elif args.action=='audit':
        print(digest(configuration()), budget(64<<20))
    elif args.action=='run':
        run()
    elif args.action=='launch':
        import subprocess
        subprocess.run(launch(),check=True)
    else:
        report(read_json(DIRECTORY/'config.json'))
