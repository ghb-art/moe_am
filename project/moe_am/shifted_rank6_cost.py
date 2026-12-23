"""Separate current native-engine prediction work from expert-weight stalls."""

from argparse import ArgumentParser
from collections import Counter
from functools import partial
from inspect import getsource
from pathlib import Path
import shlex
from statistics import fmean

from paper80_v2.resident import _derive

from . import deepseek_shifted_handoff as handoff
from . import finemoe_rank6_80 as sealed
from . import finemoe_residual_80 as controller
from . import shifted_rank6_cost_runtime as cost
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, now, read_json, sha_file
from .grouped_budget_compare import verify_native
from .native_baselines_report import csv_table
from .residual_anchor_report import paired


ENTRY = 'moe_am.shifted_rank6_cost'
UNIT = 'moe-shifted-rank6-cost-13g-v2'
ROOT = sealed.short.ROOT.with_name('deepseek_shifted_rank6_cost_13g_v2')
EXECUTION = sealed.short.EXECUTION.with_name(ROOT.name)
ARM, FORMAT = handoff.DEFAULT_PREFETCH, sealed.long.FORMAT
STAGE = 'shifted-rank6-exposed-cost'
DIRECTORY = ROOT / FORMAT / ARM
METHODS = cost.METHODS
ORDERS = (METHODS, METHODS[::-1])
LABEL = dict(cache='并发缓存，按需加载', inputs='再加输入交接', coarse='再加残差评分，固定粗库',
             history='再加在线细库', rank6='完整 0.20 ms 动态预取')
EDGES = dict(delivery=(cost.CACHE, cost.INPUTS), scoring=(cost.INPUTS, cost.COARSE),
             history=(cost.COARSE, cost.HISTORY), prediction_total=(cost.CACHE, cost.HISTORY),
             prefetch=(cost.HISTORY, cost.FULL), end_to_end=(cost.CACHE, cost.FULL))
EDGE_LABEL = dict(delivery='输入交接', scoring='残差评分', history='启用细库查找和维护',
                  prediction_total='交接＋评分＋细库', prefetch='开启专家预取', end_to_end='全方案')
rebind = handoff.prior.frozen.rebind
budget = partial(handoff.stream_budget, root=ROOT, execution=EXECUTION)
publish = rebind(controller.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration():
    cfg = sealed.scored_config(sealed.short.ROOT)
    full = cfg['cases'][FORMAT]
    recent = sealed.scored_config(sealed.long.ROOT)
    if (cfg['rank6_score'] != recent['rank6_score'] or cfg['rank6_score']['threshold_ns'] != 200_000
            or cfg['predictor'] != recent['predictor']
            or any(full[k] != recent['cases'][FORMAT][k] for k in ('expert_slots', 'layer_slots',
                    'gpu_sample_bytes', 'allocator_bytes'))):
        raise ValueError('Expected the current 256-slot, 0.20 ms policy and exact history layout')
    cohort = sealed.base.baseline.load_cohort(sealed.base.baseline.workload_config())
    if [row['id'] for row in cohort] != full['ids']:
        raise ValueError('The archived 80-request order changed')
    chosen = {}
    for row in cohort:
        chosen.setdefault(row['category'], row['id'])
    ids = list(chosen.values())
    if len(ids) != 8:
        raise ValueError('Expected one request from each category')
    case = dict(full, ids=ids, smoke_ids=ids[:2])
    frozen = {str(path): sha_file(path) for root in (sealed.short.ROOT, sealed.long.ROOT)
              for path in (root/'config.json', root/'complete.json')}
    used_sources = (Path(__file__), Path(cost.__file__), Path(cost.waits.__file__),
                    Path(cost.runtime.__file__), Path(cost.score.__file__),
                    Path(__file__).with_name('residual_fine_cost_runtime.py'))
    sources = {**cfg['sources'], **{path.name: sha_file(path) for path in used_sources}}
    checked_outputs(Path(__file__).parent, sources)
    return dict(cfg, cases={FORMAT: case}, sources=sources, frozen_references=frozen,
                requests=len(ids), timing_runs=len(ids)*len(METHODS)*len(ORDERS),
                orders=[list(order) for order in ORDERS], wait_methods=list(cost.WAIT_METHODS))


def check_run(items):
    rows = items[cost.CACHE] if cost.CACHE in items else items[cost.HISTORY]
    for method, run in items.items():
        for baseline, item in zip(rows, run, strict=True):
            verify_native(baseline, item)
            if method != cost.FULL and item['demand_copy_sha256'] != baseline['demand_copy_sha256']:
                raise ValueError('The no-prefetch controls changed physical demand order')
    for left, right in zip(items[cost.HISTORY], items[cost.FULL], strict=True):
        for field in ('forecast_order_sha256', 'retained_history_sha256', 'layers'):
            if left[field] != right[field]:
                raise ValueError(f'Enabling speculative copies changed {field}')


def experiment(ctx, components, buffers, cfg, chosen, by_id, metadata, refroot, fresh, files, folder, guard, sampler):
    from . import paper1600_system_worker

    pool, _ = buffers
    cost.runtime.capture_base(pool)
    pool.history_completion = [ctx.torch.cuda.Event(blocking=True) for _ in range(64)]
    for event in pool.history_completion:
        event.record(ctx.model_stream)
    ctx.model_stream.synchronize()
    counts = Counter()

    def pass_once(phase, order, rows, *, smoke=False, diagnose=False):
        samples = {}
        for method in order:
            predictor, _ = fresh()
            model = cost.score.RankSix(cfg['rank6_score'], {}) if method == cost.FULL else None
            samples[method] = []
            for index, row in enumerate(rows):
                guard()
                sampler()
                rid = row['id']
                record, *_ = paper1600_system_worker._reference_for(row, metadata[rid], refroot, 'demand', ctx.torch)
                item = cost.collect(method, ctx, components, record, metadata[rid], buffers=buffers,
                                    predictor=predictor, model=model, smoke=smoke,
                                    diagnose=diagnose and method in cost.WAIT_METHODS)
                target = folder/phase/method/f'{index:03d}.json'
                atomic_json(target, item)
                files[str(target.relative_to(folder))] = sha_file(target)
                samples[method].append(item)
                counts[phase] += 1
                atomic_json(ROOT/'progress.json', dict(phase=phase, method=method, request=index+1,
                     requests_in_pass=len(rows), runs=dict(counts), at=now()))
            print(phase, method, len(rows), flush=True)
        check_run(samples)

    pass_once('smoke', METHODS, [by_id[rid] for rid in cfg['cases'][FORMAT]['smoke_ids']], smoke=True, diagnose=True)
    for number, order in enumerate(cfg['orders']):
        pass_once(f'timing/{number}', order, chosen)
    pass_once('waits', cost.WAIT_METHODS, chosen, diagnose=True)
    return dict(counts=dict(counts))


def worker_factory():
    source = getsource(handoff.worker)
    start = source.index('            def measure(row, predictor, *, smoke=False):')
    finish = source.index('            peak = sampler.max_device_used_bytes', start)
    return _derive(handoff.worker, (
        ("read_json(ROOT/'config.json')", "read_json(DIRECTORY/'config.json')"),
        ('    input_loader = original_inputs if is_24g else main_inputs', '    input_loader = original_inputs'),
        ('    slot_counts = {int(k): v for k, v in case[\'layer_slots\'].items()}\n'
         '    refill = checkpoint.ordinary_restore(slot_counts)\n', ''),
        (source[start:finish], '            with patch.object(SharedDuringCopies, "_decode", common_decode):\n'
         '                body = experiment(ctx, components, buffers, cfg, chosen, by_id, metadata, refroot,\n'
         '                                  fresh, files, folder, guard, sampler)\n'),
        ("    checked_outputs(Path(__file__).parent, cfg['sources'])",
         "    checked_outputs(Path(__file__).parent, cfg['sources'])\n"
         "    checked_outputs(Path('/'), {k.lstrip('/'): v for k, v in cfg['frozen_references'].items()})"),
    ), ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION, budget=budget, experiment=experiment)


def worker(job):
    worker_factory()(job)


def weight_ms(row, kind):
    return sum(layer[kind + '_wait_ns'] for layer in row['weight_waits']) / (1e6 * row['decode_steps'])


def report(cfg):
    proof = read_json(DIRECTORY/'measurement.json')
    checked_outputs(DIRECTORY, proof['files'])
    if proof['binding'] != digest(cfg) or proof['requests'] != cfg['requests']:
        raise ValueError('The report received the wrong measurement')
    ids = cfg['cases'][FORMAT]['ids']

    def load(phase, methods, selected):
        runs = {method: [read_json(DIRECTORY/phase/method/f'{i:03d}.json') for i in range(len(selected))]
                for method in methods}
        if any([row['id'] for row in rows] != selected for rows in runs.values()):
            raise ValueError('The report lost request pairing or run order')
        check_run(runs)
        return runs

    load('smoke', METHODS, cfg['cases'][FORMAT]['smoke_ids'])
    timing = [load(f'timing/{i}', METHODS, ids) for i in range(len(ORDERS))]
    diagnostic = load('waits', cost.WAIT_METHODS, ids)
    folder = ROOT/'report'
    folder.mkdir(exist_ok=True)
    averages = {method: [fmean(run[method][i]['decode_ms_per_token'] for run in timing)
                          for i in range(len(ids))] for method in METHODS}
    categories = [r['category'] for r in timing[0][cost.CACHE]]
    comparisons = {name: paired([(cat, right - left) for cat, left, right in zip(
                    categories, averages[a], averages[b], strict=True)], stratified=False)
                   for name, (a, b) in EDGES.items()}
    means = {method: fmean(values) for method, values in averages.items()}
    wait_by_request = {method: [dict(id=row['id'], category=row['category'],
                          demand_ms=weight_ms(row, 'demand'), prefetch_ms=weight_ms(row, 'prefetch'),
                          steps=row['decode_steps'], demand_copies=row['decode_demand_copies'],
                          prefetch_copies=row['decode_prefetch_copies']) for row in rows]
                       for method, rows in diagnostic.items()}
    wait_means = {method: {name: fmean(row[name] for row in rows)
                          for name in ('demand_ms', 'prefetch_ms', 'demand_copies', 'prefetch_copies')}
                  for method, rows in wait_by_request.items()}
    delta_wait = paired([(a['category'], b['demand_ms']+b['prefetch_ms']-a['demand_ms']-a['prefetch_ms'])
                         for a, b in zip(*(wait_by_request[m] for m in cost.WAIT_METHODS), strict=True)], stratified=False)
    cpu = [row for run in timing for row in run[cost.FULL]]
    preparation_ms = fmean((r['delivery']['history_commit_ns']-r['fine_commit_only_ns']) / (1e6*r['decode_steps']) for r in cpu)
    commit_ms = fmean(r['fine_commit_only_ns'] / (1e6*r['decode_steps']) for r in cpu)
    late_prepares = sum(row['previous_prepare_after_next_head'] for row in cpu)
    token_transitions = sum(row['decode_steps'] - 1 for row in cpu)
    cpu_history = dict(preparation_ms_per_token=preparation_ms, commit_ms_per_token=commit_ms,
                       previous_prepare_after_next_head=late_prepares, token_transitions=token_transitions)
    csv_table(folder/'by_request.csv', [dict(id=rid, category=categories[i],
               **{method: averages[method][i] for method in METHODS}) for i, rid in enumerate(ids)])
    csv_table(folder/'weight_waits.csv', [dict(method=method, **row) for method, rows in wait_by_request.items() for row in rows])
    atomic_json(folder/'metrics.json', dict(requests=len(ids), decode_ms_per_token=means, comparisons=comparisons,
                weight_waits=wait_means, wait_difference=delta_wait, cpu_history=cpu_history,
                sampled_peak_bytes=proof['peak_sample_bytes']))
    lines = ['# 0.20 ms 八组动态预取的分段耗时', '',
             '同序 80 题中每类取首题，共 8 题。13 GB 采样目标，256 个分层槽。'
             '每方案两轮，第二轮逆序。每轮组内跨请求保留缓存，组间清空。正式计时关闭权重事件探针。', '',
             '| 配置 | Decode ms/Token |', '|---|---:|']
    lines += [f'| {LABEL[method]} | {means[method]:.3f} |' for method in METHODS]
    lines += ['', '| 开关差值 | Δ ms/Token | 95% 请求配对区间 |', '|---|---:|---:|']
    lines += [f"| {EDGE_LABEL[name]} | {value['difference']:+.3f} | [{value['low']:+.3f}, {value['high']:+.3f}] |"
              for name, value in comparisons.items()]
    lines += ['', '各项差值反映对应开关对 decode 的净影响。细库一项含查找空间变化。'
              f'完整版每 Token 后台准备 {preparation_ms:.3f} ms，提交 {commit_ms:.3f} ms。'
              f'上一步准备跨到下一步首组发布的情况为 {late_prepares}/{token_transitions}。', '',
              '| 独立探针轮 | 等按需发起的复制 ms/Token | 等在途预取 ms/Token | 合计 |', '|---|---:|---:|---:|']
    for method, v in wait_means.items():
        lines.append(f"| {LABEL[method]} | {v['demand_ms']:.3f} | {v['prefetch_ms']:.3f} | "
                     f"{v['demand_ms']+v['prefetch_ms']:.3f} |")
    lines += ['', f"权重显式等待在开启预取后的差值为 {delta_wait['difference']:+.3f} ms/Token，"
              f"配对区间 [{delta_wait['low']:+.3f}, {delta_wait['high']:+.3f}]。"
              '探针以 CUDA 模型流实际等待复制完成的区间计时，CPU 获得槽位和提交复制的成本单独留在 decode 墙钟里。', '',
              '全部对照保持生成、停止和原生路由一致。关闭预取的四组按需复制序列相同。'
              '有细库的两组保持预测及细库状态一致。结论用于这批小样本的瓶颈定位。']
    (folder/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in folder.iterdir()}


launch = rebind(controller.launch, ENTRY=ENTRY, UNIT=UNIT)
run = _derive(controller.run, (
    ("policy='author_runtime_residual'", "policy='rank6-exposed-cost', trial=FORMAT"),
    ("for name in cfg['source_sha256']:", "for name in cfg['sources']:"),
    ('requests=80, formal_completed=80', "requests=cfg['requests'], formal_completed=cfg['timing_runs']"),
    ("'waiting_for_gpu', requests=80", "'waiting_for_gpu', requests=cfg['requests']"),
    ('passed=True, requests=80, files=files', "passed=True, requests=cfg['requests'], files=files"),
), ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION, STAGE=STAGE, ARM=ARM, FORMAT=FORMAT,
   configuration=configuration, budget=budget, launch=launch, run_stage=run_stage, publish=publish, report=report)


def status():
    for path in (ROOT/'status.json', ROOT/'progress.json'):
        if path.is_file():
            print(read_json(path))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'run', 'worker', 'status', 'launch', 'report'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'audit':
        cfg = configuration()
        worker_factory()
        print(dict(requests=cfg['requests'], timing_runs=cfg['timing_runs'], binding=digest(cfg), budget=budget(64 << 20)))
    elif args.action == 'worker':
        worker(args.job)
    elif args.action == 'run':
        run()
    elif args.action == 'report':
        report(read_json(DIRECTORY/'config.json'))
    elif args.action == 'launch':
        print(shlex.join(launch()))
    else:
        status()
