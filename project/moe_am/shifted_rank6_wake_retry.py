"""Verify prefetch retry notifications without waiting on the demand FIFO tail."""

from argparse import ArgumentParser
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

from paper80_v2 import batch
from paper80_v2.resident import _derive

from . import cpu_background_runtime, deepseek_grouped_13g_current as ranked
from . import shifted_rank6_gap_schedule as previous
from .common import atomic_json, digest, read_json, sha_file


ENTRY = 'moe_am.shifted_rank6_wake_retry'
UNIT = 'moe-shifted-rank6-wake-retry-13g-v1'
ROOT = previous.ROOT.with_name('deepseek_shifted_rank6_wake_retry_13g_v1')
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
ARM, FORMAT = previous.ARM, previous.FORMAT
DIRECTORY = ROOT/FORMAT/ARM
STAGE = 'shifted-rank6-wake-retry'
CONTROL, RETRY = ARMS = (previous.ZERO, 'wake_retry')
ORDERS = (ARMS, ARMS[::-1])
LABELS = {CONTROL: '零估时门槛', RETRY: '零门槛＋通知重试'}
original, archived = previous.original, previous.archived
budget = partial(original.handoff.stream_budget, root=ROOT, execution=EXECUTION)
launch = original.rebind(original.controller.launch, ENTRY=ENTRY, UNIT=UNIT)
publish = original.rebind(original.publish, ROOT=ROOT)
run_stage = _derive(original.stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def retry(arbiter, stats):
    inspect = batch._process.__globals__['_inspect']
    while True:
        with arbiter.condition:
            if arbiter.stopping:
                return
            # The base thread starts with an empty dict before the batched
            # constructor replaces it with its Pending heap.
            if not arbiter.pending:
                arbiter.condition.wait()
                continue
            arbiter.pending.retire_completed()
            if not arbiter.pending:
                continue

        token = arbiter.inflight
        if token is not None and not token.query():
            arbiter._wait_copy_completion(token)
        arbiter.inflight = None
        with arbiter.condition:
            if arbiter.stopping:
                return
            pending = [item for _, item in sorted(arbiter.pending.heap) if not item.done]
            count = len(arbiter.events)
            progress = getattr(arbiter, 'copy_progress', 0)
        if ranked.scan(arbiter, pending, count, inspect, reserve=False):
            continue
        with arbiter.condition:
            if arbiter.stopping or not arbiter.pending or len(arbiter.events) != count:
                continue
            if getattr(arbiter, 'copy_progress', 0) != progress:
                stats['progress_rechecks'] += 1
                continue
            stats['fallback_retries'] += 1
            arbiter.condition.wait(arbiter.RETRY_SECONDS)


@contextmanager
def installed():
    stats = dict(progress_rechecks=0, fallback_retries=0)
    scheduler = _derive(batch._run, (), _process=partial(retry, stats=stats))
    with patch.object(cpu_background_runtime.BackgroundArbiter, 'pump', previous.recovery.pump):
        yield scheduler, stats


case = _derive(previous.case, ((
    'routing = (recovery.installed(cost.runtime.readback.REPLAY.measure_forecast) if method == FILL',
    'routing = (installed() if method == FILL',
),), FILL=RETRY, installed=installed, summarize_fill=original.handoff.summarize)
experiment = original.rebind(previous.experiment, ROOT=ROOT, ARMS=ARMS, ORDERS=ORDERS, DIAG_ARMS=ARMS, case=case)
diagnostics = original.rebind(previous.diagnostics, DIRECTORY=DIRECTORY, DIAG_ARMS=ARMS)


def configuration():
    cfg = previous.configuration()
    proof_path = previous.ROOT/'complete.json'
    proof = read_json(proof_path)
    if not proof['passed']:
        raise ValueError('Wake-only verification requires the completed idle recovery comparison')
    original.checked_outputs(previous.ROOT, proof['files'])
    return dict(cfg, sources={**cfg['sources'], Path(__file__).name: sha_file(Path(__file__))},
        frozen_references={**cfg['frozen_references'], str(proof_path): sha_file(proof_path)},
        timing_runs=cfg['requests']*len(ARMS)*len(ORDERS), orders=[list(order) for order in ORDERS],
        wait_methods=list(ARMS), idle_fill_layers=[])


def worker_factory():
    return original.rebind(original.worker_factory(), ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION,
                           budget=budget, experiment=experiment)


def report(cfg):
    proof = read_json(DIRECTORY/'measurement.json')
    original.checked_outputs(DIRECTORY, proof['files'])
    ids = cfg['cases'][FORMAT]['ids']
    expected = {'smoke': 4, 'timing/0': 16, 'timing/1': 16, 'diagnostic': 16}
    if proof['binding'] != digest(cfg) or proof['stream']['counts'] != expected:
        raise ValueError('The wake-only experiment is incomplete')
    fields = ('decode_ms_per_token', 'request_ms', 'decode_demand_copies', 'decode_prefetch_copies')
    rows = []
    for arm in ARMS:
        for i, rid in enumerate(ids):
            pair = [read_json(DIRECTORY/f'timing/{n}'/arm/f'{i:03d}.json') for n in range(len(ORDERS))]
            if any(row['id'] != rid or row['arm'] != arm for row in pair):
                raise ValueError('Wrong request or arm in the wake-only experiment')
            rows.append(dict(arm=arm, id=rid, category=pair[0]['category'],
                **{name: fmean(r[name] for r in pair) for name in fields},
                progress_rechecks=sum(r['scheduling'].get('progress_rechecks', 0) for r in pair),
                fallback_retries=sum(r['scheduling'].get('fallback_retries', 0) for r in pair)))
    means = {arm: {name: fmean(r[name] for r in rows if r['arm'] == arm) for name in fields} for arm in ARMS}
    differences = {name: original.paired([(a['category'], b[name]-a[name])
        for a, b in zip(rows[:len(ids)], rows[len(ids):], strict=True)], stratified=False) for name in fields}
    diag = diagnostics(ids)
    folder = ROOT/'report'
    folder.mkdir(exist_ok=True)
    original.csv_table(folder/'by_request.csv', rows)
    atomic_json(folder/'metrics.json', dict(means=means, differences=differences, diagnostic=diag,
        progress_rechecks=sum(row['progress_rechecks'] for row in rows),
        fallback_retries=sum(row['fallback_retries'] for row in rows), peak_sample_bytes=proof['peak_sample_bytes']))
    lines = ['# 防漏唤醒的单项对照', '',
             '同序 8 题，13 GB、256 分层槽、单预取在途，关闭第六名估时阈值。'
             '新版在前一笔预取完成后重新取最新队列。前台提交进度已改变时直接重查。'
             '按需复制保留原先的异步排队。', '',
             '| 配置 | Decode ms/Token | 按需复制/题 | 预取复制/题 | 探针轮漏发 | 探针轮等待 ms/Token |',
             '|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        values, obs = means[arm], diag['methods'][arm]
        lines.append(f"| {LABELS[arm]} | {values['decode_ms_per_token']:.3f} | {values['decode_demand_copies']:.1f} | "
                     f"{values['decode_prefetch_copies']:.1f} | {obs['counts']['idle_unsent']:,} | "
                     f"{sum(obs['wait_ms'].values())+obs['other_wait_ms']:.3f} |")
    d = differences['decode_ms_per_token']
    lines += ['', f"同题差值 {d['difference']:+.3f} ms/Token，95% 配对区间 [{d['low']:+.3f}, {d['high']:+.3f}]。"
              f"探针轮同一需求里有 {diag['now_prefetched_without_redemand']:,} 笔转为预取且未发起按需重载。",
              '', '两轮主计时在探针轮之外。原生路由、生成、预测名次和细库一致。']
    (folder/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in folder.iterdir()}


run = original.rebind(original.run, ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION, STAGE=STAGE,
                      configuration=configuration, budget=budget, launch=launch,
                      run_stage=run_stage, publish=publish, report=report)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('audit', 'worker', 'run', 'status'))
    cli.add_argument('--job', type=Path)
    args = cli.parse_args()
    if args.action == 'audit':
        cfg = configuration()
        worker_factory()
        print(dict(requests=cfg['requests'], timing=cfg['timing_runs'], binding=digest(cfg), budget=budget(64 << 20)))
    elif args.action == 'worker':
        worker_factory()(args.job)
    elif args.action == 'run':
        run()
    else:
        for path in (ROOT/'status.json', ROOT/'progress.json'):
            if path.is_file():
                print(read_json(path))
