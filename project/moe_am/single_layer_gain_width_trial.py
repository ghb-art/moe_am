"""Measure max candidate widths 6, 7, and 8 in a balanced eight-request crossover."""

from argparse import ArgumentParser
from collections import Counter
from functools import partial
from pathlib import Path
from statistics import fmean
import shlex

from paper80_v2.resident import _derive

from . import single_layer_gain_factors_trial as control
from . import single_layer_gain_threshold_review_trial as threshold
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, read_json, sha_file
from .grouped_budget_compare import verify_native
from .residual_anchor_report import paired
from .shifted_rank6_cost import rebind
from .single_layer_gain_width import WIDTHS


ENTRY = 'moe_am.single_layer_gain_width_trial'
UNIT = 'moe-single-layer-gain-width-13g-8-v1'
BASE = Path('/opt/moe/project/data/single_layer_gain_width_8_v1')
ROOT, EXECUTION = BASE/'results', BASE/'execution'
FORMAT, ARM = control.FORMAT, control.ARM
DIRECTORY = ROOT/FORMAT/ARM
STAGE = 'single-layer-gain-width'
METHODS = tuple(WIDTHS)
ORDERS = tuple(METHODS[i:] + METHODS[:i] for i in range(len(METHODS)))
LABELS = {method: f'Top{width}' for method, width in WIDTHS.items()}
COMPARISONS = (('top6', 'top8'), ('top7', 'top8'), ('top6', 'top7'))


def configuration():
    cfg = threshold.configuration()
    seal_path = threshold.ROOT/'complete.json'
    seal = read_json(seal_path)
    if not seal['passed']:
        raise ValueError('The gain-threshold control is incomplete')
    checked_outputs(threshold.ROOT, seal['files'])
    sources = {**cfg['sources'], **{name: sha_file(Path(__file__).with_name(name))
                                  for name in (Path(__file__).name, 'single_layer_gain_width.py')}}
    return dict(cfg, sources=sources, candidate_width=WIDTHS,
                frozen_references={**cfg['frozen_references'], str(seal_path): sha_file(seal_path)},
                timing_runs=cfg['requests'] * len(METHODS) * len(ORDERS),
                orders=[list(order) for order in ORDERS], method_labels=LABELS)


def validate(runs):
    for method, width in WIDTHS.items():
        for reference, row in zip(runs['top8'], runs[method], strict=True):
            verify_native(reference, row)
            for name in ('forecast_order_sha256', 'retained_history_sha256', 'layers', 'input_d2h_bytes'):
                if reference[name] != row[name]:
                    raise ValueError(f'{method} changed the original prediction or history: {name}')
            expected = {str(k): reference['prefix_coverage'][str(k)] for k in range(6, width + 1)}
            if row['prefix_coverage'] != expected:
                raise ValueError(f'{method} changed the forecast prefix or its coverage')
            stats = row['scheduling']
            starts = stats['starts_by_rank']
            if sum(starts.values()) != row['decode_prefetch_copies'] or any(int(k) > width for k in starts):
                raise ValueError(f'{method} copied an expert outside its prefix')
            if stats.get('demand_completion_waits', 0):
                raise ValueError('The extra physical demand-tail wait became active')


experiment = _derive(control.experiment, ((
    'import paper1600_system_worker, single_layer_gain_schedule_factors',
    'import paper1600_system_worker, single_layer_gain_width',
), (
    'single_layer_gain_schedule_factors.measure_case', 'single_layer_gain_width.measure_case',
)), ROOT=ROOT, METHODS=METHODS, ORDERS=ORDERS, check_pair=validate)


def report(cfg):
    proof = read_json(DIRECTORY/'measurement.json')
    checked_outputs(DIRECTORY, proof['files'])
    if not proof['passed'] or proof['binding'] != digest(cfg):
        raise ValueError('The candidate-width comparison is unverified')

    ids = cfg['cases'][FORMAT]['ids']
    rounds = []
    for index in range(len(ORDERS)):
        batch = {m: [read_json(DIRECTORY/f'timing/{index}'/m/f'{i:03d}.json') for i in range(len(ids))]
                 for m in METHODS}
        validate(batch)
        if any([r['id'] for r in rows] != ids or any(r['decode_steps'] != 64 for r in rows)
               for rows in batch.values()):
            raise ValueError('The benchmark request order or decode length changed')
        rounds.append(batch)

    def totals(rows, width):
        steps = sum(row['decode_steps'] for row in rows)
        coverage = [row['prefix_coverage'][str(width)] for row in rows]
        starts, hits = Counter(), Counter()
        for row in rows:
            starts.update(row['scheduling']['starts_by_rank'])
            hits.update(row['scheduling']['hits_by_rank'])
        return dict(decode_ms_per_token=fmean(r['decode_ms_per_token'] for r in rows),
                    demand_per_token=sum(r['decode_demand_copies'] for r in rows)/steps,
                    prefetch_per_token=sum(r['decode_prefetch_copies'] for r in rows)/steps,
                    candidate_recall=sum(r['hits'] for r in coverage)/sum(r['actual'] for r in coverage),
                    starts_by_rank=dict(starts), hits_by_rank=dict(hits))

    means = {m: totals([row for batch in rounds for row in batch[m]], WIDTHS[m]) for m in METHODS}
    by_round = [{m: totals(batch[m], WIDTHS[m]) for m in METHODS} for batch in rounds]
    by_request = [dict(id=rid, category=rounds[0]['top8'][i]['category'],
                       **{m: totals([batch[m][i] for batch in rounds], WIDTHS[m]) for m in METHODS})
                  for i, rid in enumerate(ids)]
    comparisons = {f'{a}_minus_{b}': paired([
        (r['category'], r[a]['decode_ms_per_token'] - r[b]['decode_ms_per_token']) for r in by_request
    ], stratified=False) for a, b in COMPARISONS}

    folder = ROOT/'report'
    folder.mkdir(exist_ok=True)
    summary, metrics = folder/'summary.md', folder/'metrics.json'
    atomic_json(metrics, dict(orders=ORDERS, means=means, by_round=by_round, by_request=by_request,
                              comparisons=comparisons, peak_sample_bytes=proof['peak_sample_bytes']))
    lines = ['# 分组预取 Top6、Top7、Top8 对照', '',
             '八类各一题，每题解码 64 步。三轮轮换顺序，每个策略在每个位置各运行一次。',
             '三个策略均采用 50% 零窗口门槛、最近层优先、按需优先、最多一笔预取在途。', '',
             '| 预取候选宽度 | 解码 ms/token | 候选覆盖率（真实 Top6，跳过首步） | 按需复制/token | 预取复制/token |',
             '|---|---:|---:|---:|---:|']
    for m, row in means.items():
        lines.append(f"| {LABELS[m]} | {row['decode_ms_per_token']:.3f} | {row['candidate_recall']:.2%} | "
                     f"{row['demand_per_token']:.2f} | {row['prefetch_per_token']:.2f} |")
    lines.extend(['', '| 解码耗时差值 | ms/token | 95% 请求配对区间 |', '|---|---:|---:|'])
    for a, b in COMPARISONS:
        row = comparisons[f'{a}_minus_{b}']
        lines.append(f"| {LABELS[a]} − {LABELS[b]} | {row['difference']:+.3f} | "
                     f"[{row['low']:+.3f}, {row['high']:+.3f}] |")
    summary.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {str(path.relative_to(ROOT)): sha_file(path) for path in (
        summary, metrics, DIRECTORY/'config.json', DIRECTORY/'measurement.json')}


budget = rebind(control.budget, BASE=BASE)
publish = rebind(control.publish, ROOT=ROOT)
launch = rebind(control.launch, ENTRY=ENTRY, UNIT=UNIT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=partial(publish, ARM))
run = rebind(control.run, ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION, STAGE=STAGE,
             configuration=configuration, budget=budget, launch=launch, run_stage=run_stage,
             publish=publish, report=report)


def worker(job):
    nonce = read_json(job)['attempt_nonce']
    control.base.original.rebind(control.base.original.worker_factory(), ROOT=ROOT, DIRECTORY=DIRECTORY,
        EXECUTION=EXECUTION, budget=budget, experiment=partial(experiment, attempt=nonce))(job)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'worker', 'audit'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        print(shlex.join(launch()))
    elif args.action == 'audit':
        print(digest(configuration()), budget(64 << 20))
    elif args.action == 'worker':
        worker(args.job)
    else:
        run()
