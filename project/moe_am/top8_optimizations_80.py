"""Full 80-request comparison of two independent Top8 improvements."""

from argparse import ArgumentParser
from contextlib import nullcontext
from functools import partial
from inspect import getsource
from pathlib import Path
from shutil import disk_usage
from statistics import fmean
import shlex
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import single_layer_gain_80 as accepted
from . import single_layer_gain_policy as gain
from . import single_layer_gain_schedule_factors as factors
from . import top8_graph_dispatch as graph_dispatch
from . import top8_tail_window as tail_window
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, now, read_json, sha_file
from .grouped_budget_compare import verify_native
from .native_baselines_report import csv_table
from .residual_anchor_report import paired
from .shared_during_copy import SharedDuringCopies
from .shifted_rank6_cost import rebind
from .top8_dispatch_waits import WeightWaits


ENTRY = 'moe_am.top8_optimizations_80'
UNIT = 'moe-top8-optimizations-13g-80-v2'
BASE = Path('/opt/moe/project/data/top8_optimizations_80_v2')
ROOT, EXECUTION = BASE/'results', BASE/'execution'
FORMAT, ARM = accepted.FORMAT, accepted.ARM
DIRECTORY = ROOT/FORMAT/ARM
STAGE = 'top8-tail-and-graph-80'
METHODS = ('baseline', 'tail_window', 'graph_dispatch', 'combined')
LABELS = {'baseline': '当前 Top8', 'tail_window': '第 7、8 名提交时机',
          'graph_dispatch': '六专家原生批量派发＋CUDA Graph', 'combined': '两项合并'}
GRAPH = frozenset(('graph_dispatch', 'combined'))
WINDOW = frozenset(('tail_window', 'combined'))
PASSES = (('timing', METHODS), ('waits', METHODS[::-1]))
BLOCK_SIZE = 20


root_budget = rebind(accepted.root_budget, BASE=BASE)


def budget(additional=0):
    if disk_usage('/opt/moe/data').free < (41 << 29):
        raise RuntimeError('The existing 20.5 GiB /data reserve is unavailable')
    return root_budget(additional)


def configuration():
    seal_path = accepted.ROOT/'complete.json'
    seal = read_json(seal_path)
    if not seal['passed'] or seal['requests'] != 80:
        raise ValueError('The existing Top8 80-request comparison is incomplete')
    checked_outputs(accepted.ROOT, seal['files'])
    cfg = read_json(accepted.DIRECTORY/'config.json')
    checked_outputs(Path(__file__).parent, cfg['sources'])
    names = (Path(__file__).name, 'top8_tail_window.py', 'top8_graph_dispatch.py',
             'top8_graph_dispatch.cpp', 'top8_dispatch_waits.py', 'cpu_pooled_fences.py',
             'shared_during_copy.py', 'cpu_stream_cache.py', 'paper1600_checkpoint.py')
    sources = {**cfg['sources'], **{n: sha_file(Path(__file__).with_name(n)) for n in names}}
    return dict(cfg, sources=sources, timing_runs=80*len(METHODS), wait_runs=80*len(METHODS),
                frozen_references={**cfg['frozen_references'], str(seal_path): sha_file(seal_path)},
                orders=[list(METHODS)], method_labels=LABELS, checkpoint_block_size=BLOCK_SIZE,
                tail_rule=dict(ranks=[7,8], window='nearest unannounced real Gate and target',
                               estimation='three past token gaps, else the closest layer published deadline',
                               queued_copy_ns=gain.COPY_NS, require_complete_copy=True),
                graph_math='native FP32 Gate coefficients and original ordered BF16 accumulation')


measure = _derive(gain.measure_case, ((
    '    return item',
    "    item['dependency_events'] = result['shared_copy']['post_shared_dependency_events']\n"
    '    return item',
),))
timed_measure = _derive(gain.measure_case, (
    ('            model.native_ready[(len(reader.rows) - 1) // 26, layer] = perf_counter_ns()',
     '            now = perf_counter_ns()\n'
     '            step = (len(reader.rows) - 1) // 26\n'
     '            model.native_ready[step, layer] = now\n'
     '            model.at_native_ids(step, layer, now)'),
    ('    return item',
     "    item['dependency_events'] = result['shared_copy']['post_shared_dependency_events']\n"
     '    return item'),
), LayerGain=tail_window.TailWindow, submit_reserved=tail_window.submit_reserved)
baseline_measure = rebind(measure, LayerGain=factors.NoExtraDrain, submit_reserved=factors.no_extra_submit)


eager_decode = _derive(SharedDuringCopies._decode, ((
    'keys=tuple((layer,e) for e in sorted(cpu_ids));', 'keys=view.order;',
),))
graph_decode = _derive(SharedDuringCopies._decode, (
    ('keys=tuple((layer,e) for e in sorted(cpu_ids));', 'keys=view.order;'),
    ('result=original(experts,layer,hidden,ids,weights,prepared,cpu_ids,**kwargs)',
     'result=run_graph(experts,layer,hidden,ids,weights,prepared,cpu_ids,**kwargs)'),
))


def collect(method, ctx, components, record, metadata, *, buffers, predictor, smoke, graph, probe):
    use_graph = method in GRAPH
    callback = rebind(graph_decode, run_graph=graph.forward) if use_graph else eager_decode
    if use_graph:
        graph.reset_request(probe=probe, audit=smoke)
    if probe is not None:
        probe.begin()
    scope = probe.eager() if probe is not None and not use_graph else nullcontext()
    run_case = timed_measure if method in WINDOW else baseline_measure
    with patch.object(SharedDuringCopies, '_decode', callback), scope:
        item = run_case(ctx, components, record, metadata, buffers=buffers, predictor=predictor, smoke=smoke)
    stats = item['scheduling']
    if (stats.get('demand_completion_waits') or
            (item['decode_prefetch_copies'] and stats.get('physical_guard_seen') != 1)):
        raise ValueError('The actual submit branch or foreground guard differs')
    if use_graph:
        expected = item['decode_steps'] * 26
        if graph.batches != expected or graph.bitwise_checks != (expected if smoke else 0):
            raise ValueError('Incomplete native six-expert dispatch or bitwise smoke coverage')
        item['native_graph_batches'] = graph.batches
        item['native_graph_bitwise_checks'] = graph.bitwise_checks
    if probe is not None:
        item['weight_waits'] = probe.resolve(item['dependency_events'])
    item['method'] = method
    return item


def _boundary(position, total):
    return (type(position) is int and 0 < position <= total and
            (position % BLOCK_SIZE == 0 or position == total))


def _save_checkpoint(folder, engine, history, end, total, identity):
    return accepted.handoff.checkpoint.save(folder, engine, history, end=end, total=total,
                                            identity=identity, budget=budget)


def suite(ctx, components, buffers, cfg, chosen, by_id, metadata, refroot, fresh, folder, job, guard):
    from . import paper1600_system_worker
    from .shifted_handoff_checkpoint import ordinary_restore

    case = cfg['cases'][FORMAT]
    pool, _ = buffers
    accepted.harness.base.original.cost.runtime.capture_base(pool)
    pool.history_completion = [ctx.torch.cuda.Event(blocking=True) for _ in range(64)]
    for event in pool.history_completion:
        event.record(ctx.model_stream)
    ctx.model_stream.synchronize()
    checkpoint = accepted.handoff.checkpoint
    stream = accepted.handoff.stream
    engine, sampler = ctx.expert_slot_engine, components[0]
    refill = ordinary_restore({int(k): v for k, v in case['layer_slots'].items()})
    binary = graph_dispatch.build(folder/'native')
    files = {f'native/{name}': sha_file(folder/'native'/name) for name in ('build.json', binary.name)}
    graph = graph_dispatch.GraphDispatch(ctx, binary, guard)

    def run_one(row, predictor, method, probe, *, smoke=False):
        rid = row['id']
        record, *_ = paper1600_system_worker._reference_for(row, metadata[rid], refroot, 'demand', ctx.torch)
        return collect(method, ctx, components, record, metadata[rid], buffers=buffers, predictor=predictor,
                       smoke=smoke, graph=graph, probe=probe)

    body = {}
    try:
        with (patch.object(stream, 'BLOCK_SIZE', BLOCK_SIZE),
              patch.object(checkpoint, '_save_fine', rebind(checkpoint._save_fine, _boundary=_boundary)),
              patch.object(checkpoint, '_restore_fine', rebind(checkpoint._restore_fine, _boundary=_boundary))):
            smoke_rows = {}
            for method in METHODS:
                predictor, _ = fresh()
                smoke_rows[method] = []
                for index, rid in enumerate(case['smoke_ids']):
                    guard()
                    row = run_one(by_id[rid], predictor, method, None, smoke=True)
                    path = folder/f'smoke/{method}/{index:04d}.json'
                    atomic_json(path, row)
                    files[str(path.relative_to(folder))] = sha_file(path)
                    smoke_rows[method].append(row)
                print('smoke', method, len(smoke_rows[method]), flush=True)
            for method in METHODS[1:]:
                for control, row in zip(smoke_rows['baseline'], smoke_rows[method], strict=True):
                    verify_native(control, row)

            for phase, methods in PASSES:
                probe = WeightWaits(ctx.torch, ctx.model_stream, guard) if phase == 'waits' else None
                for method in methods:
                    predictor, history = fresh()
                    directory = folder/phase/method
                    binding = dict(configuration=job['binding'], phase=phase, method=method)
                    identity = stream._identity('local', chosen, binding)

                    def run_request(row, _index):
                        item = run_one(row, predictor, method, probe)
                        history.completed_requests[row['id']] = item['decode_steps']
                        return item

                    def write(block, index, _row, item):
                        name = f'{index:04d}.json'
                        atomic_json(block/name, item)
                        return [name]

                    def progress(value):
                        atomic_json(ROOT/'progress.json', dict(value, phase=phase, method=method, at=now()))
                        if value['completed'] % BLOCK_SIZE == 0:
                            print(phase, method, value['completed'], '/ 80', flush=True)

                    info = stream.run(directory, chosen, arm='local', binding=binding, run_one=run_request,
                        write_result=write, save_checkpoint=lambda dest, end: _save_checkpoint(
                            dest, engine, history, end, len(chosen), identity),
                        restore_checkpoint=lambda dest, end: checkpoint.restore(dest, engine, history, end=end,
                            identity=identity, refill=refill, observe=guard),
                        guard=lambda: (guard(), sampler()), budget=budget, progress=progress)
                    body[f'{phase}/{method}'] = info
                    for start in range(0, len(chosen), BLOCK_SIZE):
                        path = stream._block_path(directory, start, len(chosen))/'commit.json'
                        files[str(path.relative_to(folder))] = sha_file(path)
                    progress(dict(completed=len(chosen), sealed=len(chosen), estimated_remaining_seconds=0))
    finally:
        graph.close()
    return body, files


source = getsource(accepted.handoff.worker)
start = source.index('            def measure(row, predictor, *, smoke=False):')
end = source.index('            peak = sampler.max_device_used_bytes', start)
worker = _derive(accepted.handoff.worker, (
    ("read_json(ROOT/'config.json')", "read_json(DIRECTORY/'config.json')"),
    ('    input_loader = original_inputs if is_24g else main_inputs', '    input_loader = original_inputs'),
    ("    checked_outputs(Path(__file__).parent, cfg['sources'])",
     "    checked_outputs(Path(__file__).parent, cfg['sources'])\n"
     "    checked_outputs(Path('/'), {k.lstrip('/'): v for k, v in cfg['frozen_references'].items()})"),
    (source[start:end],
     '            body, evidence = suite(ctx, components, buffers, cfg, chosen, by_id, metadata, refroot,\n'
     '                                   fresh, folder, job, guard)\n'
     '            files.update(evidence)\n'),
), ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION, budget=budget, suite=suite)


def load_pass(phase, method, ids):
    rows = []
    for start in range(0, len(ids), BLOCK_SIZE):
        end = min(start + BLOCK_SIZE, len(ids))
        folder = DIRECTORY/phase/method/f'block-{start:04d}-{end:04d}'
        receipt = read_json(folder/'commit.json')
        if receipt['request_ids'] != ids[start:end] or len(receipt['files']) != end - start:
            raise ValueError('The committed request block is incomplete or out of order')
        checked_outputs(folder, receipt['files'])
        for index in range(start, end):
            row = read_json(folder/f'{index:04d}.json')
            if row['id'] != ids[index] or row['method'] != method or ('weight_waits' in row) != (phase == 'waits'):
                raise ValueError('A saved request has the wrong method, position or timing scope')
            rows.append(row)
    return rows


def weight_ms(row):
    w = row['weight_waits']
    return (w['demand_ns'] + w['prefetch_ns']) / (1e6 * row['decode_steps'])


def report(cfg):
    proof = read_json(DIRECTORY/'measurement.json')
    checked_outputs(DIRECTORY, proof['files'])
    if (not proof['passed'] or proof['binding'] != digest(cfg) or proof['requests'] != 80
            or proof['peak_sample_bytes'] > cfg['cases'][FORMAT]['gpu_sample_bytes']):
        raise ValueError('Invalid guarded measurement receipt')
    case = cfg['cases'][FORMAT]
    prior, _ = rebind(accepted.handoff.compiled_rows, ROOT=accepted.ROOT)(FORMAT, case, ARM)
    benchmark = {phase: {m: load_pass(phase, m, case['ids']) for m in METHODS} for phase, _ in PASSES}
    averages, results = {}, []
    for method in METHODS:
        formal, diagnostic = (benchmark[phase][method] for phase, _ in PASSES)
        tail_skips = 0
        for x, y, ref in zip(formal, diagnostic, prior, strict=True):
            verify_native(x, ref)
            verify_native(y, ref)
            for k in ('forecast_order_sha256', 'retained_history_sha256', 'layers', 'input_d2h_bytes'):
                if any(row[k] != ref[k] for row in (x,y)):
                    raise ValueError(f'{method} changed the original predictor or history')
            tail_skips += sum(x['scheduling'].get(k, 0) for k in (
                'foreground_window', 'queue_backlog', 'foreground_unknown'))
            results.append(dict(id=x['id'], category=x['category'], method=method, decode_steps=x['decode_steps'],
                decode_ms_per_token=x['decode_ms_per_token'], weight_wait_ms_per_token=weight_ms(y),
                demand_copies=x['decode_demand_copies'], prefetch_copies=x['decode_prefetch_copies']))
        if method in WINDOW and not tail_skips:
            raise ValueError('The conditional tail admission did not execute')
        averages[method] = dict(accepted.summarize(formal),
            weight_wait_ms_per_token=fmean(weight_ms(row) for row in diagnostic),
            demand_wait_ms_per_token=fmean(row['weight_waits']['demand_ns']/(1e6*row['decode_steps']) for row in diagnostic),
            prefetch_wait_ms_per_token=fmean(row['weight_waits']['prefetch_ns']/(1e6*row['decode_steps']) for row in diagnostic),
            tail_skips=tail_skips)
    delta = {}
    for method in METHODS[1:]:
        delta[method] = {key: paired([(x['category'], measure_value(y) - measure_value(x))
                       for x,y in zip(benchmark[phase]['baseline'], benchmark[phase][method], strict=True)])
               for key, phase, measure_value in (('decode','timing', lambda r:r['decode_ms_per_token']),
                                                  ('wait','waits', weight_ms))}
    folder = ROOT/'report'
    folder.mkdir(exist_ok=True)
    metrics, summary, csv = folder/'metrics.json', folder/'summary.md', folder/'by_request.csv'
    atomic_json(metrics, dict(means=averages, differences=delta, native_verified=80,
                              peak_sample_bytes=proof['peak_sample_bytes']))
    csv_table(csv, results)
    lines = ['# Top8 提交时机与六专家原生派发', '',
             '同序 80 题，256 个分层槽。无探针计时与全 80 题 GPU 权重等待各测一轮。',
             '每组均核对生成 token、停止原因、真实路由、预测顺序和细库状态。', '',
             '| 方案 | Decode ms/token | GPU 等权重 ms/token | 按需复制/token | 预取复制/token |',
             '|---|---:|---:|---:|---:|']
    for m in METHODS:
        r = averages[m]
        lines.append(f"| {LABELS[m]} | {r['decode_ms_per_token']:.3f} | {r['weight_wait_ms_per_token']:.3f} | "
                     f"{r['demand_per_token']:.2f} | {r['prefetch_per_token']:.2f} |")
    lines.extend(['', '| 方案减当前 Top8 | Decode 差值与 95% 请求配对区间 | GPU 等权重差值与 95% 请求配对区间 |',
                  '|---|---:|---:|'])
    for method, pair in delta.items():
        cells = [f"{r['difference']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}]" for r in pair.values()]
        lines.append(f"| {LABELS[method]} | {' | '.join(cells)} |")
    summary.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in (metrics, summary, csv, DIRECTORY/'measurement.json')}


publish = rebind(accepted.publish, ROOT=ROOT)
launch = rebind(accepted.launch, ENTRY=ENTRY, UNIT=UNIT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=partial(publish, ARM))
run = rebind(accepted.run, ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION, STAGE=STAGE,
             configuration=configuration, budget=budget, launch=launch, run_stage=run_stage,
             publish=publish, report=report)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'launch', 'run', 'worker'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        print(shlex.join(launch()))
    elif args.action == 'audit':
        cfg = configuration()
        print(digest(cfg), cfg['timing_runs'], cfg['wait_runs'], budget(64 << 20))
    elif args.action == 'worker':
        worker(args.job)
    else:
        run()
