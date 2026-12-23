"""Measure two local changes to the accepted Top8 plus CUDA Graph runtime."""

from argparse import ArgumentParser
from collections import Counter
from functools import partial
from pathlib import Path
from shutil import disk_usage
from statistics import fmean
import shlex

from paper80_v2.resident import _derive

from . import top8_optimizations_80 as prior
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, read_json, sha_file
from .grouped_budget_compare import verify_native
from .native_baselines_report import csv_table
from .residual_anchor_report import paired
from .shifted_rank6_cost import rebind
from .single_layer_gain_policy import measure_case
from .top8_dispatch_waits import WeightWaits
from .top8_graph_dispatch import GraphDispatch
from .top8_release_and_queue import RefinedTailWindow, batched_forward
from .top8_tail_window import TailWindow, submit_reserved


ENTRY = 'moe_am.top8_release_queue_80'
UNIT = 'moe-top8-release-queue-80-v1'
BASE = Path('/opt/moe/project/data/top8_release_queue_80_v1')
ROOT, EXECUTION = BASE/'results', BASE/'execution'
FORMAT, ARM = prior.FORMAT, prior.ARM
DIRECTORY = ROOT/FORMAT/ARM
STAGE = 'top8-release-and-queue-80'
METHODS = ('baseline', 'batch_release', 'refined_queue', 'joint')
LABELS = dict(baseline='此前合并版', batch_release='批量释放', refined_queue='队首余量', joint='两项联合')
RELEASE = frozenset(('batch_release', 'joint'))
QUEUE = frozenset(('refined_queue', 'joint'))
PASSES = (('timing', METHODS), ('waits', METHODS[::-1]))
WAIT_REQUESTS = 8
root_budget = rebind(prior.root_budget, BASE=BASE)


def budget(additional=0):
    if disk_usage('/opt/moe/data').free < (41 << 29):
        raise RuntimeError('The existing 20.5 GiB /data reserve is unavailable')
    return root_budget(additional)


def configuration():
    seal_path = prior.ROOT/'complete.json'
    seal = read_json(seal_path)
    if not seal['passed'] or seal['requests'] != 80:
        raise ValueError('Expected the completed 80-request Top8 plus CUDA Graph reference')
    checked_outputs(prior.ROOT, seal['files'])
    cfg_path = prior.DIRECTORY/'config.json'
    cfg = read_json(cfg_path)
    if read_json(prior.DIRECTORY/'measurement.json')['binding'] != digest(cfg):
        raise ValueError('The reference configuration changed')
    module = Path(__file__).parent
    checked_outputs(module, cfg['sources'])
    files = {p.name: sha_file(p) for p in (Path(__file__), module/'top8_release_and_queue.py')}
    return dict(cfg, sources={**cfg['sources'], **files}, timing_runs=80*len(METHODS),
                wait_runs=WAIT_REQUESTS*len(METHODS), wait_ids=cfg['cases'][FORMAT]['ids'][:WAIT_REQUESTS],
                frozen_references={**cfg['frozen_references'], str(seal_path): sha_file(seal_path),
                                   str(cfg_path): sha_file(cfg_path)}, orders=[list(m) for _, m in PASSES],
                method_labels=LABELS, base_execution='prior combined arm',
                queue_adjustment='completed FIFO frontier and confirmed active head age; rank 7/8 only',
                lease_release='one metadata lock; same ordered per-slot CUDA events')


def demand_cause(event, gate_ns, expert):
    if event is None or not event['prefetch_ids']:
        return 'unavailable/no_candidates'
    ids = event['prefetch_ids']
    if expert not in ids:
        return 'outside_top8/not_ranked'
    rank = 'top6' if ids.index(expert) < 6 else 'ranks7_8'
    action = event['actions'].get(expert, 'not_recorded')
    if event['deadline_passed'] or event['cpu_ready_ns'] > gate_ns:
        action = 'late_forecast'
    return f'{rank}/{action}'


class AttributedWaits(WeightWaits):
    """After generation, tag actual demand copies by their forecast outcome."""

    def capture(self, result, gate_times):
        forecasts = {(row['step'], row['target']): row for row in result['gate_events']}
        self.demand_causes = {}
        self.demand_copies = Counter()
        for row in result['transfers']:
            if row['kind'] != 'demand' or row['phase'] != 'decode':
                continue
            key = row['step'], row['layer'], row['expert']
            gate = key[:2]
            if key in self.demand_causes:
                raise ValueError('Duplicate physical copy for one true Gate expert')
            cause = demand_cause(forecasts.get(gate), gate_times[gate], key[2])
            self.demand_causes[key] = cause
            self.demand_copies[cause] += 1

    resolve = _derive(WeightWaits.resolve, (
        ('    last_end = 0', '    attributed = Counter()\n    last_end = 0'),
        ('        durations[kind] += end - max(last_end, begin)',
         '        duration = end - max(last_end, begin)\n'
         '        durations[kind] += duration\n'
         "        if kind == 'demand':\n"
         '            row = token.record\n'
         "            key = row['step'], row['layer'], row['expert']\n"
         '            attributed[self.demand_causes[key]] += duration'),
        ("    return dict(demand_ns=durations['demand'], prefetch_ns=durations['prefetch'],",
         "    return dict(demand_ns=durations['demand'], prefetch_ns=durations['prefetch'],\n"
         '                demand_copies_by_cause=dict(self.demand_copies), demand_ns_by_cause=dict(attributed),'),
    ))


measure_with_attribution = _derive(measure_case, (
    ('            model.native_ready[(len(reader.rows) - 1) // 26, layer] = perf_counter_ns()',
     '            now = perf_counter_ns()\n'
     '            step = (len(reader.rows) - 1) // 26\n'
     '            model.native_ready[step, layer] = now\n'
     '            model.at_native_ids(step, layer, now)'),
    ('    return item',
     "    item['dependency_events'] = result['shared_copy']['post_shared_dependency_events']\n"
     '    capture(result, model.native_ready)\n'
     '    return item'),
), submit_reserved=submit_reserved)


def collect(method, ctx, components, record, metadata, *, buffers, predictor, smoke, graph, probe):
    release = method in RELEASE
    graph.forward = (batched_forward if release else GraphDispatch.forward).__get__(graph)
    graph.released_batches = 0
    policy = RefinedTailWindow if method in QUEUE else TailWindow
    if probe is None:
        measure = rebind(prior.timed_measure, LayerGain=policy)
    else:
        measure = rebind(measure_with_attribution, LayerGain=policy, capture=probe.capture)
    measured = rebind(prior.collect, GRAPH=METHODS, WINDOW=METHODS, timed_measure=measure)
    item = measured(method, ctx, components, record, metadata, buffers=buffers, predictor=predictor,
                    smoke=smoke, graph=graph, probe=probe)
    if graph.released_batches != (graph.batches if release else 0):
        raise ValueError('Incorrect real lease release coverage')
    item['batched_lease_releases'] = graph.released_batches
    if probe is not None:
        waits = item['weight_waits']
        if (sum(waits['demand_ns_by_cause'].values()) != waits['demand_ns']
                or sum(waits['demand_copies_by_cause'].values()) != item['decode_demand_copies']):
            raise ValueError('The attribution does not reconcile with physical copy and wait totals')
    return item


suite = _derive(prior.suite, (
    ('            for phase, methods in PASSES:', '            all_requests = chosen\n'
     '            for phase, methods in PASSES:\n'
     "                chosen = all_requests if phase == 'timing' else all_requests[:WAIT_REQUESTS]"),
    ("print(phase, method, value['completed'], '/ 80', flush=True)",
     "print(phase, method, value['completed'], '/', len(chosen), flush=True)"),
), ROOT=ROOT, METHODS=METHODS, PASSES=PASSES, WAIT_REQUESTS=WAIT_REQUESTS, collect=collect,
    WeightWaits=AttributedWaits, budget=budget,
    _save_checkpoint=rebind(prior._save_checkpoint, budget=budget))

worker = rebind(prior.worker, ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION, budget=budget, suite=suite)
load_pass = rebind(prior.load_pass, DIRECTORY=DIRECTORY)


def report(cfg):
    proof = read_json(DIRECTORY/'measurement.json')
    checked_outputs(DIRECTORY, proof['files'])
    case = cfg['cases'][FORMAT]
    if (not proof['passed'] or proof['binding'] != digest(cfg) or proof['requests'] != 80
            or proof['peak_sample_bytes'] > case['gpu_sample_bytes']):
        raise ValueError('Invalid guarded measurement receipt')
    frozen = prior.load_pass('timing', 'combined', case['ids'])
    positive = {row['id']: row for row in frozen}
    rows = {m: load_pass('timing', m, case['ids']) for m in METHODS}
    diagnosis = {m: load_pass('waits', m, cfg['wait_ids']) for m in METHODS}
    average, attribution, deltas, by_request = {}, {}, {}, []
    for m in METHODS:
        for row in rows[m] + diagnosis[m]:
            ref = positive[row['id']]
            verify_native(row, ref)
            if any(row[k] != ref[k] for k in ('forecast_order_sha256', 'retained_history_sha256',
                                              'layers', 'input_d2h_bytes')):
                raise ValueError(f'{m} changed the prediction sequence or fine history')
        stats = Counter()
        for row in rows[m]:
            stats.update({k: v for k, v in row['scheduling'].items() if isinstance(v, int)})
            by_request.append({k: row[k] for k in ('id', 'category', 'method', 'decode_steps',
                'decode_ms_per_token', 'decode_demand_copies', 'decode_prefetch_copies', 'batched_lease_releases')})
        average[m] = dict(prior.accepted.summarize(rows[m]),
                          wait_ms_per_token=fmean(prior.weight_ms(row) for row in diagnosis[m]),
                          queue_stats={k: stats[k] for k in ('queue_checks', 'queue_aged_checks',
                              'queue_aged_ns', 'queue_age_admissions', 'queue_backlog')})
        copies, waits = Counter(), Counter()
        for row in diagnosis[m]:
            copies.update(row['weight_waits']['demand_copies_by_cause'])
            waits.update(row['weight_waits']['demand_ns_by_cause'])
        attribution[m] = dict(copies=copies, wait_ns=waits,
                              steps=sum(row['decode_steps'] for row in diagnosis[m]))
        if m != 'baseline':
            deltas[m] = paired([(x['category'], y['decode_ms_per_token'] - x['decode_ms_per_token'])
                                for x, y in zip(rows['baseline'], rows[m], strict=True)])
    joint_against_single = {m: paired([(x['category'], y['decode_ms_per_token'] - x['decode_ms_per_token'])
        for x, y in zip(rows[m], rows['joint'], strict=True)]) for m in METHODS[1:-1]}
    splits = {m: [fmean(y['decode_ms_per_token'] - x['decode_ms_per_token'] for x, y in zip(
        rows['baseline'][start:start+20], rows[m][start:start+20], strict=True))
        for start in range(0, 80, 20)] for m in METHODS[1:]}
    folder = ROOT/'report'
    folder.mkdir(exist_ok=True)
    metrics, summary, csv = folder/'metrics.json', folder/'summary.md', folder/'by_request.csv'
    atomic_json(metrics, dict(means=average, deltas=deltas, joint_against_single=joint_against_single,
        by_request_block_deltas=splits, wait_requests=cfg['wait_ids'], wait_attribution=attribution,
        native_verified=80, peak_sample_bytes=proof['peak_sample_bytes']))
    csv_table(csv, by_request)
    text = ['# Top8 批量释放与复制队首时间估计', '',
            '四组复用同序 80 题和 256 个分层槽，逐题核对生成、真实路由、预测顺序、细库。'
            '解码速度关闭探针，权重等待使用同序前 8 题独立测量。每组只做一次正式计时。', '',
            '| 方案 | Decode ms/token | GPU 等权重 ms/token（8 题） | 按需复制/token | 预取复制/token |',
            '|---|---:|---:|---:|---:|']
    for m, r in average.items():
        text.append(f"| {LABELS[m]} | {r['decode_ms_per_token']:.3f} | {r['wait_ms_per_token']:.3f} | "
                    f"{r['demand_per_token']:.2f} | {r['prefetch_per_token']:.2f} |")
    text.extend(['', '| 方案减基线 | Decode 差值 | 95% 请求配对区间 |', '|---|---:|---:|'])
    for m, d in deltas.items():
        text.append(f"| {LABELS[m]} | {d['difference']:+.3f} | [{d['low']:+.3f}, {d['high']:+.3f}] |")
    text.extend(['', '候选分类使用真实 CPU Gate 时间、候选顺序和调度结束状态。'
                 '归因表只计模型流等待对应的真实按需复制；同一等待只累加一次。', '',
                 '| 方案 | 队首检查 | 有已知运行时间 | 折扣改变准入判断 |', '|---|---:|---:|---:|'])
    for m in METHODS[2:]:
        q = average[m]['queue_stats']
        text.append(f"| {LABELS[m]} | {q['queue_checks']:,} | {q['queue_aged_checks']:,} | {q['queue_age_admissions']:,} |")
    summary.write_text('\n'.join(text)+'\n', encoding='utf-8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in (metrics, summary, csv, DIRECTORY/'measurement.json')}


publish = rebind(prior.publish, ROOT=ROOT)
launch = rebind(prior.launch, ENTRY=ENTRY, UNIT=UNIT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=partial(publish, ARM))
run = rebind(prior.run, ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION, STAGE=STAGE,
    configuration=configuration, budget=budget, launch=launch, run_stage=run_stage, publish=publish, report=report)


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
