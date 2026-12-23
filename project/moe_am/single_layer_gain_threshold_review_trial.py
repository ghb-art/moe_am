"""Paired eight-request review of the Top8 time and probability gain formula."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path
import shlex

from paper80_v2.resident import _derive

from . import single_layer_gain_factors_trial as control
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import digest, read_json, sha_file
from .shifted_rank6_cost import rebind


ENTRY = 'moe_am.single_layer_gain_threshold_review_trial'
UNIT = 'moe-single-layer-gain-threshold-review-13g-8-v1'
BASE = Path('/opt/moe/project/data/single_layer_gain_threshold_review_8_v1')
ROOT, EXECUTION = BASE/'results', BASE/'execution'
FORMAT, ARM = control.FORMAT, control.ARM
DIRECTORY = ROOT/FORMAT/ARM
STAGE = 'single-layer-gain-threshold-review'
METHODS = ('rank6', 'late40', 'no_extra_drain', 'late60', 'lead_credit')
ORDERS = (METHODS, METHODS[::-1])
LABELS = {'rank6': '原 0.20 ms 策略',
          'no_extra_drain': '零剩余时间阈值 50%', 'late40': '零剩余时间阈值 40%',
          'late60': '零剩余时间阈值 60%', 'lead_credit': '命中收益按剩余时间封顶'}


def configuration():
    cfg = control.configuration()
    seal = control.ROOT/'complete.json'
    checked_outputs(control.ROOT, read_json(seal)['files'])
    sources = dict(cfg['sources'])
    for name in (Path(__file__).name, 'single_layer_gain_threshold_review.py'):
        sources[name] = sha_file(Path(__file__).with_name(name))
    return dict(cfg, sources=sources,
                frozen_references={**cfg['frozen_references'], str(seal): sha_file(seal)},
                timing_runs=8*len(METHODS)*len(ORDERS), orders=[list(order) for order in ORDERS],
                method_labels=LABELS)


check_pair = rebind(control.check_pair, METHODS=METHODS)


def validate(runs):
    check_pair(dict(runs, gain50=runs['no_extra_drain']))
    if any(row['scheduling'].get('demand_completion_waits', 0) for arm in METHODS[1:] for row in runs[arm]):
        raise RuntimeError('Extra DMA waiting unexpectedly enabled')


experiment = _derive(control.experiment, ((
    'import paper1600_system_worker, single_layer_gain_schedule_factors',
    'import paper1600_system_worker, single_layer_gain_threshold_review',
), (
    'single_layer_gain_schedule_factors.measure_case', 'single_layer_gain_threshold_review.measure_case',
)), ROOT=ROOT, METHODS=METHODS, ORDERS=ORDERS, check_pair=validate)


report = _derive(control.report, (
    ("r['gain50']['decode_ms_per_token']", "r['no_extra_drain']['decode_ms_per_token']"),
    ("m != 'gain50'", "m != 'no_extra_drain'"),
    ('minus_full_gain50=delta', 'minus_late50=delta'),
    ("'# 调度单因素实测'", "'# Top8 收益公式与阈值对照'"),
    ('相对完整 Top8', '相对50%策略'),
    ('    b = counters[\'bypass\']\n'
     '    lines.extend([\'\', f"后层旁路候选获得 {b.get(\'bypass_opportunities\',0)} 次机会，"\n'
     '             f"尝试 {b.get(\'bypass_attempts\',0)} 次，实际启动 {b.get(\'bypass_starts\',0)} 笔。"])\n',
     "    lines.extend(['', '40%、50%、60% 对应错误预取损失权重 2/3、1、1.5。各组复用按需优先、最近层优先和单预取在途的调度器。'])\n"),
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
