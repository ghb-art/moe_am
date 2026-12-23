"""Paired eight-request timing of independent grouped scheduler factors."""

from argparse import ArgumentParser
from collections import Counter
from functools import partial
from pathlib import Path
from statistics import fmean
import shlex

from paper80_v2.resident import _derive
from . import single_layer_gain_majority_trial as sealed
from . import single_layer_gain_trial as base
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, now, read_json, sha_file
from .grouped_budget_compare import verify_native
from .residual_anchor_report import paired
from .shifted_rank6_cost import rebind


ENTRY = 'moe_am.single_layer_gain_factors_trial'
UNIT = 'moe-single-layer-gain-factors-13g-8-v2'
BASE = Path('/opt/moe/project/data/single_layer_gain_factors_8_v2')
ROOT, EXECUTION = BASE/'results', BASE/'execution'
ARM, FORMAT = base.ARM, base.FORMAT
DIRECTORY = ROOT/FORMAT/ARM
STAGE = 'single-layer-gain-factors'
METHODS = ('rank6', 'gain50', 'no_extra_drain', 'bypass', 'protect6')
ORDERS = (METHODS, METHODS[::-1])
LABELS = dict(rank6='原 0.20 ms 策略', gain50='完整 Top8 策略',
              no_extra_drain='关闭额外按需复制尾部等待',
              bypass='最近层被槽或锁阻塞时尝试后层一名', protect6='为新预取选槽时仅保护前六名')
budget = rebind(base.budget, BASE=BASE)


def configuration():
    cfg = sealed.configuration()
    proof = sealed.ROOT/'complete.json'
    checked_outputs(sealed.ROOT, read_json(proof)['files'])
    sources = dict(cfg['sources'])
    for name in (Path(__file__).name, 'single_layer_gain_schedule_factors.py'):
        sources[name] = sha_file(Path(__file__).with_name(name))
    return dict(cfg, sources=sources, frozen_references={**cfg['frozen_references'], str(proof): sha_file(proof)},
                timing_runs=8*len(METHODS)*len(ORDERS), orders=[list(order) for order in ORDERS],
                method_labels=LABELS, wait_methods=[])


def check_pair(runs):
    baseline = runs['rank6']
    for method in METHODS[1:]:
        for rank6, full, row in zip(baseline, runs['gain50'], runs[method], strict=True):
            verify_native(rank6, row)
            for key in ('forecast_order_sha256', 'retained_history_sha256', 'layers', 'input_d2h_bytes'):
                if rank6[key] != row[key]:
                    raise ValueError(f'Forecast, predictor or history mismatch: {method} {key}')
            for key in ('top8_hits', 'top8_actual'):
                if full['scheduling'][key] != row['scheduling'][key]:
                    raise ValueError('Top-eight candidate coverage changed')
            if row['decode_prefetch_copies'] != sum(row['scheduling']['starts_by_rank'].values()):
                raise ValueError('Rank totals differ from speculative copies')
            if method == 'no_extra_drain' and row['scheduling'].get('demand_completion_waits', 0):
                raise ValueError('The explicit demand-tail check remained active')
            if method == 'bypass':
                stats = row['scheduling']
                if not (0 <= stats.get('bypass_starts', 0) <= stats.get('bypass_attempts', 0)
                        <= stats.get('bypass_opportunities', 0)):
                    raise ValueError('Non-causal lookahead accounting')


def experiment(ctx, components, buffers, cfg, chosen, by_id, metadata, refroot, fresh, files, folder, guard,
               sampler, *, attempt):
    from . import paper1600_system_worker, single_layer_gain_schedule_factors

    pool, _ = buffers
    base.original.cost.runtime.capture_base(pool)
    pool.history_completion = [ctx.torch.cuda.Event(blocking=True) for _ in range(64)]
    for event in pool.history_completion:
        event.record(ctx.model_stream)
    ctx.model_stream.synchronize()
    counts, binding = Counter(), digest(cfg)
    for phase, order, rows, smoke in (
        ('smoke', METHODS, [by_id[rid] for rid in cfg['cases'][FORMAT]['smoke_ids']], True),
        *((f'timing/{index}', order, chosen, False) for index, order in enumerate(ORDERS))):
        runs = {}
        for method in order:
            restored = None if smoke else sealed.load_pass(folder, phase, method, rows, binding, files)
            if restored is not None:
                runs[method] = restored
                counts[phase] += len(restored)
                continue
            predictor, _ = fresh()
            model = base.original.cost.score.RankSix(cfg['rank6_score'], {}) if method == 'rank6' else None
            runs[method] = []
            for index, row in enumerate(rows):
                guard()
                sampler()
                rid = row['id']
                record, *_ = paper1600_system_worker._reference_for(row, metadata[rid], refroot, 'demand', ctx.torch)
                kwargs = dict(buffers=buffers, predictor=predictor, smoke=smoke)
                if method == 'rank6':
                    item = base.original.cost.collect(method, ctx, components, record, metadata[rid],
                                                      model=model, diagnose=False, **kwargs)
                else:
                    item = single_layer_gain_schedule_factors.measure_case(method, ctx, components, record,
                                                                          metadata[rid], **kwargs)
                path = folder/phase/method/f'{index:03d}.json'
                atomic_json(path, item)
                files[str(path.relative_to(folder))] = sha_file(path)
                runs[method].append(item)
                counts[phase] += 1
                atomic_json(ROOT/'progress.json', dict(phase=phase, method=method, request=index + 1,
                            counts=dict(counts), at=now()))
            if not smoke:
                guard()
                sampler()
                sealed.save_pass(folder, phase, method, rows, binding, files, attempt, sampler)
            print(phase, method, len(rows), flush=True)
        check_pair(runs)
    return dict(counts=dict(counts))


def report(cfg):
    proof = read_json(DIRECTORY/'measurement.json')
    checked_outputs(DIRECTORY, proof['files'])
    if not proof['passed'] or proof['binding'] != digest(cfg):
        raise ValueError('Unverified timing')
    ids = cfg['cases'][FORMAT]['ids']
    runs = []
    for index in range(len(ORDERS)):
        by_method = {m: [read_json(DIRECTORY/f'timing/{index}'/m/f'{j:03d}.json')
                         for j in range(len(ids))] for m in METHODS}
        if any([r['id'] for r in rows] != ids for rows in by_method.values()):
            raise ValueError('Paired request order changed')
        check_pair(by_method)
        runs.append(by_method)
    requests = []
    for i, rid in enumerate(ids):
        row = dict(id=rid, category=runs[0]['rank6'][i]['category'])
        for method in METHODS:
            samples = [run[method][i] for run in runs]
            row[method] = dict(decode_ms_per_token=fmean(r['decode_ms_per_token'] for r in samples),
                demand_per_token=fmean(r['decode_demand_copies']/r['decode_steps'] for r in samples),
                prefetch_per_token=fmean(r['decode_prefetch_copies']/r['decode_steps'] for r in samples))
        requests.append(row)
    means = {m: {k: fmean(row[m][k] for row in requests) for k in requests[0][m]} for m in METHODS}
    delta = {m: paired([(r['category'], r[m]['decode_ms_per_token'] - r['gain50']['decode_ms_per_token'])
                       for r in requests], stratified=False) for m in METHODS if m != 'gain50'}
    counters = {}
    for method in METHODS[1:]:
        total = Counter()
        for run in runs:
            for row in run[method]:
                total.update({k:v for k,v in row['scheduling'].items() if type(v) is int})
        counters[method] = dict(total)
    folder = ROOT/'report'
    folder.mkdir(exist_ok=True)
    metrics, summary = folder/'metrics.json', folder/'summary.md'
    receipts = [read_json(sealed.pass_receipt(DIRECTORY, f'timing/{i}', m))
                for i, order in enumerate(ORDERS) for m in order]
    atomic_json(metrics, dict(by_request=requests, means=means, minus_full_gain50=delta,
                per_round=[{m:fmean(r['decode_ms_per_token'] for r in trial[m]) for m in METHODS} for trial in runs],
                scheduling_counts=counters, attempts=sorted({r['attempt'] for r in receipts}),
                peak_sample_bytes=max(proof['peak_sample_bytes'], *(r['peak_sample_bytes'] for r in receipts))))
    lines = ['# 调度单因素实测', '', '八类各一题，每题每轮解码64步。两轮反序运行。', '',
             '| 策略 | ms/token | 按需复制/token | 预取复制/token | 相对完整 Top8 ms/token（95%配对区间） |',
             '|---|---:|---:|---:|---:|']
    for m in METHODS:
        v, d = means[m], delta.get(m)
        offset = '基准' if d is None else f"{d['difference']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]"
        lines.append(f"| {LABELS[m]} | {v['decode_ms_per_token']:.3f} | {v['demand_per_token']:.2f} | "
                     f"{v['prefetch_per_token']:.2f} | {offset} |")
    b = counters['bypass']
    lines.extend(['', f"后层旁路候选获得 {b.get('bypass_opportunities',0)} 次机会，"
             f"尝试 {b.get('bypass_attempts',0)} 次，实际启动 {b.get('bypass_starts',0)} 笔。"])
    summary.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return {str(path.relative_to(ROOT)):sha_file(path) for path in (summary, metrics, DIRECTORY/'config.json',
                                                                    DIRECTORY/'measurement.json')}


publish = rebind(base.publish, ROOT=ROOT)
launch = rebind(base.launch, ENTRY=ENTRY, UNIT=UNIT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=partial(publish, ARM))
run = rebind(base.run, ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION, STAGE=STAGE, configuration=configuration,
             budget=budget, launch=launch, run_stage=run_stage, publish=publish, report=report)


def worker(job):
    nonce = read_json(job)['attempt_nonce']
    base.original.rebind(base.original.worker_factory(), ROOT=ROOT, DIRECTORY=DIRECTORY,
                        EXECUTION=EXECUTION, budget=budget, experiment=partial(experiment, attempt=nonce))(job)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'worker', 'report', 'audit'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        print(shlex.join(launch()))
    elif args.action == 'audit':
        print(digest(configuration()), budget(64 << 20))
    elif args.action == 'worker':
        worker(args.job)
    elif args.action == 'report':
        report(read_json(DIRECTORY/'config.json'))
    else:
        run()
