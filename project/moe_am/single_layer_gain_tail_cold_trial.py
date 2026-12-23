"""Test lower cache insertion priority for speculative ranks seven and eight."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path
import shlex

from paper80_v2.resident import _derive

from . import single_layer_gain_factors_trial as control
from . import single_layer_gain_policy as base
from . import single_layer_gain_schedule_factors as factors
from . import single_layer_gain_width_trial as width_trial
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import digest, read_json, sha_file
from .shifted_rank6_cost import rebind


ENTRY = 'moe_am.single_layer_gain_tail_cold_trial'
UNIT = 'moe-single-layer-gain-tail-cold-13g-8-v1'
BASE = Path('/opt/moe/project/data/single_layer_gain_tail_cold_8_v1')
ROOT, EXECUTION = BASE/'results', BASE/'execution'
FORMAT, ARM = control.FORMAT, control.ARM
DIRECTORY = ROOT/FORMAT/ARM
STAGE = 'single-layer-gain-tail-cold'
METHODS = ('no_extra_drain', 'tail_cold')
ORDERS = (METHODS, METHODS[::-1])
LABELS = {'no_extra_drain': 'Top8，常规 LRU 入槽', 'tail_cold': 'Top8，第 7、8 名入槽时沿用旧热度'}


def promote_prefetch(cache, key):
    arbiter = cache.coordinator
    step, layer, expert = arbiter._admitted
    if (layer, expert) != key:
        raise RuntimeError('The current cache commit differs from the admitted expert')
    event = arbiter.events[step, layer]
    if expert in event['ranked_prediction_ids']:
        return True
    event.setdefault('unpromoted_tail_ids', []).append(expert)
    return False


original_guard = factors.no_extra_submit.__globals__['defer']
cold_submission = factors.submission(original_guard, ((
    '            self._touch(slot)',
    '            if not ticket.speculative or promote_prefetch(self, ticket.key):\n'
    '                self._touch(slot)',
),), promote_prefetch=promote_prefetch)


def count_cold_starts(result):
    count = 0
    for event in result['gate_events']:
        unpromoted = event.get('unpromoted_tail_ids', ())
        allowed = set(event['prefetch_ids'][6:]).intersection(event.get('started_generations', ()))
        if len(set(unpromoted)) != len(unpromoted) or set(unpromoted) - allowed:
            raise ValueError('An unpromoted copy escaped the committed forecast tail')
        count += len(unpromoted)
    return count


measured = _derive(base.measure_case, ((
    '    return item',
    "    item['scheduling']['unpromoted_tail_copies'] = count_cold_starts(result)\n    return item",
),), LayerGain=factors.NoExtraDrain, count_cold_starts=count_cold_starts)
MEASURE = {'no_extra_drain': rebind(measured, submit_reserved=factors.no_extra_submit),
           'tail_cold': rebind(measured, submit_reserved=cold_submission)}


def measure_case(method, *args, **kwargs):
    item = MEASURE[method](*args, **kwargs)
    item['method'] = method
    stats = item['scheduling']
    tail_copies = sum(stats['starts_by_rank'].get(k, 0) for k in (7, 8))
    if stats['unpromoted_tail_copies'] != (tail_copies if method == 'tail_cold' else 0):
        raise ValueError('Physical tail copies differ from the insertion rule')
    if item['decode_prefetch_copies'] and stats.get('physical_guard_seen') != 1:
        raise ValueError('Missing the actual foreground priority guard')
    return item


def configuration():
    cfg = width_trial.configuration()
    seal = width_trial.ROOT/'complete.json'
    checked_outputs(width_trial.ROOT, read_json(seal)['files'])
    return dict(cfg, sources={**cfg['sources'], Path(__file__).name: sha_file(Path(__file__))},
                candidate_width={method: 8 for method in METHODS}, speculative_cold_ranks=[7, 8],
                frozen_references={**cfg['frozen_references'], str(seal): sha_file(seal)},
                timing_runs=cfg['requests']*len(METHODS)*len(ORDERS),
                orders=[list(order) for order in ORDERS], method_labels=LABELS)


check_pair = rebind(control.check_pair, METHODS=METHODS)


def validate(runs):
    baseline = runs['no_extra_drain']
    check_pair(dict(runs, rank6=baseline, gain50=baseline))
    evaluated = runs['tail_cold']
    if not any(row['scheduling']['unpromoted_tail_copies'] for row in evaluated):
        raise ValueError('The tail insertion policy was not exercised')
    if any(row['scheduling'].get('demand_completion_waits', 0) for row in evaluated):
        raise ValueError('Extra physical demand-tail waiting was active')


experiment = _derive(control.experiment, ((
    'import paper1600_system_worker, single_layer_gain_schedule_factors',
    'import paper1600_system_worker, single_layer_gain_tail_cold_trial',
), (
    'single_layer_gain_schedule_factors.measure_case', 'single_layer_gain_tail_cold_trial.measure_case',
)), ROOT=ROOT, METHODS=METHODS, ORDERS=ORDERS, check_pair=validate)


report = _derive(control.report, (
    ("runs[0]['rank6'][i]", "runs[0]['no_extra_drain'][i]"),
    ("r['gain50']['decode_ms_per_token']", "r['no_extra_drain']['decode_ms_per_token']"),
    ("m != 'gain50'", "m != 'no_extra_drain'"),
    ('minus_full_gain50=delta', 'minus_usual_insertion=delta'),
    ("'# 调度单因素实测'", "'# Top8 第 7、8 名的 LRU 入槽策略对照'"),
    ('相对完整 Top8', '相对常规入槽'),
    ("    b = counters['bypass']\n"
     '    lines.extend([\'\', f"后层旁路候选获得 {b.get(\'bypass_opportunities\',0)} 次机会，"\n'
     '             f"尝试 {b.get(\'bypass_attempts\',0)} 次，实际启动 {b.get(\'bypass_starts\',0)} 笔。"])\n',
     "    n = counters['tail_cold']['unpromoted_tail_copies']\n"
     "    lines.extend(['', f'正式计时共 {n} 笔第 7、8 名预取沿用旧槽位热度，真实取用后按原路径提升。'])\n"),
), ROOT=ROOT, DIRECTORY=DIRECTORY, METHODS=METHODS, ORDERS=ORDERS, LABELS=LABELS, check_pair=validate)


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
