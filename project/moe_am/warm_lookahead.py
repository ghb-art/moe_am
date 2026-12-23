"""Compare Top-6, and Top-6/5/4 lookahead on the same warm WildChat stream."""

import argparse
from collections import Counter
import csv
import fcntl
import json
from pathlib import Path
import shlex
from statistics import fmean

from . import idle_twoahead as trial
from .cache_followup_live import require, write_csv
from .cache_followup_report import paired_bootstrap
from .common import atomic_json, digest, now, read_json, sha_file


ROOT = trial.ROOT.with_name('deepseek_wildchat_lru24g_lookahead654_v2')
EXECUTION = trial.EXECUTION.with_name(ROOT.name)
UNIT = 'moe-wildchat-lookahead654-v2'
JOBS = (('smoke', 'E', 0), ('timing', 'E', 0), ('timing', 'B', 0))
NATIVE = ('id', 'category', 'decode_steps', 'generated_sha256', 'native_expert_sha256', 'stop_reason')


def cell(stage, arm, round_no):
    return ROOT / 'runs' / stage / arm / f'r{round_no}'


def publish(phase, **fields):
    atomic_json(ROOT / 'status.json', dict(phase=phase, updated=now(), **fields))


def budget(extra=0):
    measured = trial.disk_budget(extra, root=ROOT, execution=EXECUTION)
    require(measured['new_bytes'] + extra <= 64 << 20, 'Experiment result budget exceeded')
    return measured


def configuration():
    from .warm_lookahead_policy import CAPS

    frozen = trial.ROOT / 'config.json'
    cfg = read_json(frozen)
    require(cfg == trial.configuration(), 'Frozen warm stream changed')
    sources = dict(cfg['sources'])
    for name in ('moe_am/warm_lookahead.py', 'moe_am/warm_lookahead_policy.py',
                 'tests/test_warm_lookahead.py'):
        path = trial.PROJECT / name
        sources[name] = sha_file(path)
    return dict(cfg, sources=sources, new_rounds=1, reference_configuration_sha256=sha_file(frozen),
                lookahead_caps={str(h): k for h, k in CAPS.items()},
                benchmark_jobs=[list(job) for job in JOBS],
                arms={'B': 'one-ahead Top-6', 'E': 'lookahead Top-6/5/4'},
                priority='native demand first, then closest Token/layer, then descending forecast score',
                update='one stateful real-data match per source; same-row residual chain; replace pending work with closer forecast')


def _read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def _cell(stage, arm, configuration):
    folder = cell(stage, arm, 0)
    proof = folder / 'complete.json'
    owner = read_json(ROOT / 'owners' / f'{stage}_{arm.lower()}.json')
    receipt = read_json(proof)
    count = 2 if stage == 'smoke' else 80
    require(owner['sha256'] == sha_file(proof) and owner['proof'] == str(proof)
            and (receipt['passed'], receipt['stage'], receipt['arm'], receipt['rows'], receipt['binding'],
                 receipt['order_sha256']) == (
                True, stage, arm, count, digest(configuration), configuration['order_sha256'])
            and sha_file(receipt['setup_path']) == receipt['setup_sha256'], 'Unverified worker receipt')
    trial.baseline.checked_outputs(folder, receipt['files'])
    rows = _read_csv(folder / 'requests.csv')
    require([int(r['index']) for r in rows] == list(range(count)), 'Missing request result')
    return receipt, rows


def forecasts(result, labels, previews):
    from .warm_lookahead_policy import CAPS

    steps = result['decode_steps']
    normal = result['gate_events']
    require(len(normal) == steps * 25, 'One-ahead forecast coverage changed')
    gate_ns = {(row['step'], row['target']): row['native_gate_cpu_ns'] for row in normal}
    started = Counter()
    counts = {h: Counter() for h in CAPS}
    for group, horizon in ((normal, 1), (previews, None)):
        for row in group:
            h = horizon or row['horizon']
            n = counts[h]
            step, layer = row['step'], row['target']
            n['attempts'] += 1
            ids = row['schedule_ids'] if h == 1 else row['ranked_ids'][:CAPS[h]]
            require(len(ids) in (0, CAPS[h]), 'Rank cap changed')
            if ids:
                n['valid'] += 1
            ready = row['cpu_ready_ns'] if h == 1 else row['ready_ns']
            n['id_before_gate'] += bool(ids) and ready < gate_ns[step, layer]
            true = set(labels[step][layer - 1])
            n['hits'] += len(true.intersection(ids))
            copies = row.get('started_generations', {})
            require(set(copies).issubset(ids) and len(copies) == row.get('new_prefetch_copies_started', 0),
                    'A submitted copy escaped its forecast prefix')
            n['copies'] += len(copies)
            n['selected'] += len(true.intersection(copies))
            if copies:
                started.update((layer, expert) for expert in copies)
    physical = Counter((e['layer'], e['expert']) for e in result['transfers']
                       if e['phase'] == 'decode' and e['kind'] == 'prefetch')
    require(physical == started, 'Forecast copy ledger differs from physical transfers')
    fields = ('attempts', 'valid', 'id_before_gate', 'hits', 'copies', 'selected')
    out = {f'h{h}_{key}': n[key] for h, n in counts.items() for key in fields}
    out['twoahead_started'] = counts[2]['copies'] + counts[3]['copies']
    return out


def worker(path):
    from types import SimpleNamespace
    from paper80_v2.resident import _derive
    from . import idle_twoahead_worker as previous, warm_lookahead_policy as policy

    control = SimpleNamespace(ROOT=ROOT, EXECUTION=EXECUTION, PROJECT=trial.PROJECT, baseline=trial.baseline,
                              schedule=lambda: JOBS, cell=cell)
    process = policy.prepare_worker()
    execute = _derive(previous.worker, (
        ("local, more = arm != 'A', arm in ('C', 'D')", "local, more = True, arm == 'E'"),
        ("f'idle2_{phase}_{arm.lower()}_r{round_no}'", "f'look654_{phase}_{arm.lower()}_r{round_no}'"),
        ('label_rows = record[\'expert_ids\'].tolist() if more or diagnostic else None',
         'label_rows = record[\'expert_ids\'].tolist()'),
        ("hints = scopes.enter_context(scheduler.installed(enabled=True, diagnostic=diagnostic)) if job['arm'] == 'D' else None",
         "if more:\n                scopes.enter_context(policy.installed(process))\n            hints = None"),
        ("if hints is not None:\n                    hints.offer(event['step'], event['target'], event['ranked_ids'], id_ready_ns=event['ready_ns'],\n"
         "                                prediction_started_ns=event['started_ns'], request_id=event['request_id'],\n"
         "                                fallback_reason=event['fallback_reason'])",
         "policy.offer(ctx.sink.arbiter, event)"),
        ("result['_early'] = early_fields(preview_events, label_rows, hint_summary)",
         "result['_early'] = forecasts(result, label_rows, preview_events)"),
        ("attention_percent=cfg['attention_percent'])",
         "attention_percent=cfg['attention_percent'], forecast_top_k=cfg['lookahead_caps'] if more else {'1': 6})"),
    ), control=control, policy=policy, process=process, forecasts=forecasts)
    execute(path)


def _metrics(row):
    steps = int(row['decode_steps'])
    return dict(decode_ms_per_token=float(row['decode_ms']) / steps,
                request_ms=float(row['request_ms']), tail_drain_ms=float(row['tail_drain_ms']),
                demand_per_request=int(row['decode_demand_copies']),
                prefetch_per_request=int(row['decode_prefetch_copies']),
                copies_per_request=int(row['decode_demand_copies']) + int(row['decode_prefetch_copies']),
                copy_bytes_per_request=int(row['decode_transfer_bytes']))


def report(cfg):
    refs = Path(cfg['reference_root'])
    cells = {arm: _cell('timing', arm, cfg) for arm in ('B', 'E')}
    demand_cells = []
    for r in range(3):
        parent = refs / 'runs' / 'timing' / 'lru' / 'demand' / f'r{r}'
        proof = parent / 'complete.json'
        require(cfg['references'][str(proof)] == sha_file(proof), 'Changed historical LRU reference')
        old = read_json(proof)
        trial.baseline.checked_outputs(parent, old['files'])
        demand_cells.append((old, _read_csv(parent / 'requests.csv')))
    native = [[row[k] for k in NATIVE] for row in cells['B'][1]]
    require(all([[row[k] for k in NATIVE] for row in rows] == native
                for _, rows in [cells['E'], *demand_cells])
            and sum(int(row['decode_steps']) for row in cells['B'][1]) == 5093,
            'Native route, generation or request stream differs')
    require([row['prediction_sha256'] for row in cells['B'][1]] ==
            [row['prediction_sha256'] for row in cells['E'][1]], 'Near-layer forecasts changed')

    groups = {}
    system = []
    for arm, runs in (('A', demand_cells), ('B', [cells['B']]), ('E', [cells['E']])):
        rows = runs[0][1]
        metrics = [[_metrics(row) for row in rep] for _, rep in runs]
        keys = tuple(metrics[0][0])
        groups[arm] = [dict(id=row['id'], category=row['category'],
                            **{k: fmean(rep[i][k] for rep in metrics) for k in keys})
                       for i, row in enumerate(rows)]
        system.append(dict(arm=arm, rounds=len(runs), requests=len(rows),
                           **{k: fmean(row[k] for row in groups[arm]) for k in keys},
                           continuous_wall_s=fmean(mark['wall']['continuous_ms'] / 1000 for mark, _ in runs),
                           max_sample_bytes=max(int(r['device_sample_peak']) for _, rr in runs for r in rr)))
    paired = []
    for reference in ('B', 'A'):
        for metric in keys:
            diffs = [x[metric] - y[metric] for x, y in zip(groups['E'], groups[reference], strict=True)]
            ci = paired_bootstrap(diffs, [row['category'] for row in groups['E']])
            paired.append(dict(baseline=reference, metric=metric, difference=ci[0], lo95=ci[1], hi95=ci[2]))
    horizons = []
    for arm in ('B', 'E'):
        rows = cells[arm][1]
        for horizon in (1, 2, 3) if arm == 'E' else (1,):
            fields = ('attempts', 'valid', 'id_before_gate', 'hits', 'copies', 'selected')
            stats = {key: sum(int(r[f'h{horizon}_{key}']) for r in rows) for key in fields}
            tops = cfg['lookahead_caps'][str(horizon)]
            require(stats['attempts'] == (24 if horizon == 3 else 25) * 5093
                    and 0 <= stats['selected'] <= stats['copies'] <= stats['valid'] * tops,
                    'Lookahead results do not reconcile')
            horizons.append(dict(arm=arm, ahead=horizon, top_k=tops, **stats,
                                 recall_of_native_top6=stats['hits'] / (6 * stats['attempts']),
                                 id_timely_fraction=stats['id_before_gate'] / stats['attempts'],
                                 copies_per_request=stats['copies'] / 80,
                                 copied_id_in_native_top6=stats['selected'] / stats['copies']
                                 if stats['copies'] else None))
        require(sum(r['copies'] for r in horizons if r['arm'] == arm) ==
                sum(int(r['decode_prefetch_copies']) for r in rows), 'Lost physical copies in horizon report')

    output = ROOT / 'report'
    output.mkdir(exist_ok=True)
    budget(1 << 20)
    write_csv(output / 'system.csv', system)
    write_csv(output / 'paired.csv', paired)
    write_csv(output / 'by_horizon.csv', horizons)
    write_csv(output / 'by_request.csv', [dict(arm=arm, **r) for arm, rr in groups.items() for r in rr])
    names = {'A': '按需 LRU（历史三轮）', 'B': '一层 Top-6', 'E': '三层 Top-6/5/4'}
    lines = ['# WildChat 80 题三层预取对照', '',
             '一层和三层各实测一轮，同一 80 题、同一顺序、同样的 5,093 个 decode。按需 LRU 引用已有三轮。',
             '权重采用 BF16，24 GB 显存采样目标，895 个分层 LRU 槽，第一个 MoE 层常驻，最多一笔预取复制在途。',
             '两组正常的一层预测、模型原生专家、生成和停止原因逐题一致。三层法从同一个历史行续算远两层。',
             '真实需求优先，待发预取按较近目标排序。同一目标的较近预测替换待发任务，已提交复制按原顺序完成。', '',
             '| 组别 | decode ms/Token | 完整请求 ms | 按需复制/题 | 预取复制/题 | 总复制/题 | 80 题连续秒 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    lines += [f"| {names[r['arm']]} | {r['decode_ms_per_token']:.3f} | {r['request_ms']:.2f} | "
              f"{r['demand_per_request']:.1f} | {r['prefetch_per_request']:.1f} | "
              f"{r['copies_per_request']:.1f} | {r['continuous_wall_s']:.2f} |" for r in system]
    for comparison in paired:
        if comparison['metric'] == 'decode_ms_per_token':
            r = comparison
            lines += ['', f"三层法减{names[r['baseline']]}为 **{r['difference']:+.3f} ms/Token** "
                      f"（配对 95% 区间 {r['lo95']:+.3f} 至 {r['hi95']:+.3f}）。"]
    lines += ['', '| 组别 | 提前层数 | 候选数 | 覆盖真实 Top-6 | ID 在 Gate 前 | 实际预取/题 | 所复制 ID 属于真实 Top-6 |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in horizons:
        selected = r['copied_id_in_native_top6']
        right = f'{selected:.2%}' if selected is not None else '—'
        lines.append(f"| {names[r['arm']]} | {r['ahead']} | {r['top_k']} | "
                     f"{r['recall_of_native_top6']:.2%} | {r['id_timely_fraction']:.2%} | "
                     f"{r['copies_per_request']:.1f} | {right} |")
    lines += ['', '覆盖率按适用目标和真实六个专家计算，Top-5、Top-4 的理论上限分别是 5/6、4/6。'
              '第三个提前层从物理第 3 层起有预测。ID 就绪指 CPU 交给调度器的时间，'
              '专家在真实 Gate 前复制完成的比例本轮未测。',
              '每题等权，按类别做 2,000 次配对重采样。每组只新测一轮，区间描述题间波动。', '']
    (output / 'summary.md').write_text('\n'.join(lines), encoding='utf8')
    return {p.name: sha_file(p) for p in sorted(output.iterdir()) if p.is_file()}


def launch_command():
    command = trial.launch_command()
    return [f'--unit={UNIT}' if arg == f'--unit={trial.UNIT}' else
            'moe_am.warm_lookahead' if arg == 'moe_am.idle_twoahead' else arg for arg in command]


def run():
    from paper80_v2.resident import _derive
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            cfg = configuration()
            path = ROOT / 'config.json'
            require(not path.exists() or read_json(path) == cfg, 'Frozen experiment configuration changed')
            if (ROOT / 'complete.json').exists():
                return
            budget(16 << 20)
            atomic_json(path, cfg)
            (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch_command()) + '\n\n'
                                               'python3 -B -m moe_am.warm_lookahead status\n', encoding='utf8')
            attempt = _derive(trial.baseline.stage_attempt,
                              (("'moe_am.cache_followup_live'", "'moe_am.warm_lookahead'"),),
                              ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)
            publish('contracts')
            attempt('look654_contracts', ROOT / 'contracts.json',
                    ['python3', '-B', '-m', 'tests.test_warm_lookahead', '--contracts', str(ROOT)])
            for stage, arm, round_no in JOBS:
                if stage == 'timing':
                    _, smoke = _cell('smoke', 'E', cfg)
                    require(all(int(r['decode_steps']) == 8 and int(r['h2_valid']) > 0 and
                                int(r['h3_valid']) > 0 for r in smoke), 'Two-horizon smoke incomplete')
                folder = cell(stage, arm, round_no)
                publish(stage, arm=arm, progress=str(folder / 'progress.json'))
                job = dict(stage=stage, arm=arm, policy='lru', round=round_no, binding=digest(cfg),
                           output=str(folder), config_sha256=sha_file(path))
                attempt(f'{stage}_{arm.lower()}', folder / 'complete.json', None, gpu=True, job=job)
            publish('report')
            files = report(cfg)
            atomic_json(ROOT / 'complete.json', dict(passed=True, files=files, config_sha256=sha_file(path)))
            publish('complete', report=str(ROOT / 'report' / 'summary.md'))
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('worker', 'run', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'worker':
        worker(args.job)
    elif args.action == 'run':
        run()
    else:
        status = ROOT / 'status.json'
        state = read_json(status) if status.exists() else dict(phase='not_started')
        if 'progress' in state and Path(state['progress']).exists():
            state['requests'] = read_json(Path(state['progress']))
        print(json.dumps(state, ensure_ascii=False, indent=2))
