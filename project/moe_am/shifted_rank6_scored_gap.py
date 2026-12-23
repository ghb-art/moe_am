"""Test idle-copy recovery while retaining the original 0.20 ms rank-six rule."""

from argparse import ArgumentParser
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2 import batch
from paper80_v2.resident import _derive

from . import shifted_rank6_gap_schedule as trial
from . import shifted_rank6_wake_retry as wake
from .common import digest, read_json, sha_file


ENTRY = 'moe_am.shifted_rank6_scored_gap'
UNIT = 'moe-shifted-rank6-scored-gap-13g-v1'
ROOT = trial.ROOT.with_name('deepseek_shifted_rank6_scored_gap_13g_v1')
EXECUTION = trial.EXECUTION.with_name(ROOT.name)
FORMAT = trial.FORMAT
DIRECTORY = ROOT/FORMAT/trial.ARM
STAGE = 'shifted-rank6-scored-gap'
CONTROL, COMBINED = ARMS = (trial.BASE, 'scored_gap_recovery')
ORDERS = (ARMS, ARMS[::-1])
LABELS = {CONTROL: '原版 0.20 ms', COMBINED: '原版＋漏发修复'}
original = trial.original
budget = partial(original.handoff.stream_budget, root=ROOT, execution=EXECUTION)
launch = original.rebind(original.controller.launch, ENTRY=ENTRY, UNIT=UNIT)
publish = original.rebind(original.publish, ROOT=ROOT)
run_stage = _derive(original.stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def process_for(model):
    """Keep RankSix.admit on its original layers and add an idle-only pass."""
    base = model.scheduler()
    scan = base.__globals__['_process'].__globals__['scan']
    if scan.__globals__['admit'] != model.admit or set(trial.cost.score.LAYERS) & trial.recovery.TAILS:
        raise ValueError('The scored rank-six rule no longer matches the group-tail scope')
    scan = original.rebind(scan, reserve_candidate=trial.recovery.idle_candidate)
    return _derive(wake.retry, ((
        '        if ranked.scan(arbiter, pending, count, inspect, reserve=False):\n'
        '            continue\n',
        '        if scan(arbiter, pending, count, inspect, reserve=False):\n'
        '            continue\n'
        '        if stream_idle(arbiter.cache) and scan(arbiter, pending, count, inspect, reserve=True):\n'
        "            stats['idle_fill_starts'] += 1\n"
        '            continue\n',
    ),), scan=scan, stream_idle=trial.recovery.stream_idle)


@contextmanager
def installed(model):
    process = process_for(model)
    replay = trial.cost.runtime.readback.REPLAY.measure_forecast
    with trial.recovery.installed(replay) as (_, stats):
        stats['progress_rechecks'] = 0
        scheduler = _derive(batch._run, (), _process=partial(process, stats=stats))
        with patch.object(model, 'scheduler', lambda: scheduler):
            yield scheduler, stats


def summarize_extended(row, result, method, *_):
    return trial.summarize_fill(row, result, method)


summarize_scored_fill = original.rebind(trial.cost.summarize_rank6,
    pair=SimpleNamespace(BASELINE=SimpleNamespace(summarize_case=summarize_extended)))

case = _derive(trial.case, (
    ('routing = (recovery.installed(cost.runtime.readback.REPLAY.measure_forecast) if method == FILL',
     'routing = (installed(baseline_model) if method == FILL'),
    ('        model = baseline_model if method == BASE else SimpleNamespace(native_ready={}, scheduler=lambda: scheduler)',
     '        model = baseline_model'),
    ('        summarize = summarize_fill if method == FILL else original.handoff.summarize\n'
     '        item = summarize(record, result, ARM)',
     '        item = summarize_scored_fill(record, result, ARM, predictor, 0, smoke,\n'
     '                                     model=model, native_ready=model.native_ready)'),
), FILL=COMBINED, installed=installed, summarize_scored_fill=summarize_scored_fill)

experiment = _derive(trial.experiment, ((
    "baseline_model = cost.score.RankSix(cfg['rank6_score'], {}) if method == BASE else None",
    "baseline_model = cost.score.RankSix(cfg['rank6_score'], {})",
),), ROOT=ROOT, ARMS=ARMS, ORDERS=ORDERS, DIAG_ARMS=ARMS, case=case)
diagnostics = original.rebind(trial.diagnostics, DIRECTORY=DIRECTORY, DIAG_ARMS=ARMS)


def configuration():
    cfg = trial.configuration()
    wake_seal = wake.ROOT/'complete.json'
    proof = read_json(wake_seal)
    if cfg['rank6_score']['threshold_ns'] != 200_000 or not proof['passed']:
        raise ValueError('Expected the original estimated-time rule and accepted wake-only result')
    original.checked_outputs(wake.ROOT, proof['files'])
    sources = (Path(__file__), Path(wake.__file__))
    return dict(cfg, sources={**cfg['sources'], **{p.name: sha_file(p) for p in sources}},
        frozen_references={**cfg['frozen_references'], str(wake_seal): sha_file(wake_seal)},
        orders=[list(order) for order in ORDERS], wait_methods=list(ARMS), timing_runs=32,
        compare_scored_rank6_both_arms=True)


def worker_factory():
    return original.rebind(original.worker_factory(), ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION,
                           budget=budget, experiment=experiment)


report = _derive(wake.report, (
    ("['# 防漏唤醒的单项对照'", "['# 0.20 ms 原版叠加漏发修复'"),
    ("'同序 8 题，13 GB、256 分层槽、单预取在途，关闭第六名估时阈值。'",
     "'同序 8 题，13 GB、256 分层槽、单预取在途，保留原 0.20 ms 第六名规则。'"),
    ("'按需复制保留原先的异步排队。'",
     "'组尾在主候选无可提交且物理复制流空闲时补搬第六名，沿用真实 Gate 截止和按需优先。'"),
    ("'decode_demand_copies', 'decode_prefetch_copies')",
     "'decode_demand_copies', 'decode_prefetch_copies', 'group_tail_rank6', 'group_tail_selected')"),
), ROOT=ROOT, DIRECTORY=DIRECTORY, ARMS=ARMS, ORDERS=ORDERS, LABELS=LABELS,
    diagnostics=diagnostics)


run = original.rebind(original.run, ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION, STAGE=STAGE,
                      configuration=configuration, budget=budget, launch=launch, run_stage=run_stage,
                      publish=publish, report=report)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('audit', 'worker', 'run', 'status', 'report'))
    cli.add_argument('--job', type=Path)
    args = cli.parse_args()
    if args.action == 'audit':
        cfg = configuration()
        worker_factory()
        print(dict(binding=digest(cfg), requests=cfg['requests'], timing=cfg['timing_runs'], budget=budget(64 << 20)))
    elif args.action == 'worker':
        worker_factory()(args.job)
    elif args.action == 'run':
        run()
    elif args.action == 'report':
        report(read_json(DIRECTORY/'config.json'))
    else:
        for path in (ROOT/'status.json', ROOT/'progress.json'):
            if path.is_file():
                print(read_json(path))
