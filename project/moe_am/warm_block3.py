"""Measure three-layer blocks with the same 24 GB warm WildChat worker."""

import argparse
from collections import Counter, defaultdict
import fcntl
from pathlib import Path
import shlex
from statistics import fmean

from . import warm_lookahead as rolling
from .cache_followup_live import fingerprint, require, write_csv
from .cache_followup_report import paired_bootstrap
from .common import atomic_json, digest, now, read_json, sha_file


ROOT = rolling.ROOT.with_name('deepseek_wildchat_lru24g_block3_v1')
EXECUTION = rolling.EXECUTION.with_name(ROOT.name)
UNIT = 'moe-wildchat-block3-v1'
JOBS = (('smoke', 'S', 0), ('timing', 'S', 0))
trial = rolling.trial


def cell(stage, arm, round_no):
    return ROOT / 'runs' / stage / arm / f'r{round_no}'


def publish(phase, **fields):
    atomic_json(ROOT / 'status.json', dict(phase=phase, updated=now(), **fields))


def budget(extra=0):
    measured = trial.disk_budget(extra, root=ROOT, execution=EXECUTION)
    require(measured['new_bytes'] + extra <= 64 << 20, 'Experiment result budget exceeded')
    return measured


def configuration():
    from .warm_block3_policy import ANCHORS

    path = rolling.ROOT / 'config.json'
    cfg = read_json(path)
    done = read_json(rolling.ROOT / 'complete.json')
    require(cfg == rolling.configuration() and done['config_sha256'] == sha_file(path) and done['passed'],
            'Previous lookahead experiment changed')
    trial.baseline.checked_outputs(rolling.ROOT / 'report', done['files'])
    sources = dict(cfg['sources'])
    for name in ('moe_am/warm_block3.py', 'moe_am/warm_block3_policy.py',
                 'moe_am/warm_block3_probe.py', 'tests/test_warm_block3.py'):
        sources[name] = sha_file(trial.PROJECT / name)
    return dict(cfg, sources=sources, old_result_sha256=sha_file(rolling.ROOT / 'complete.json'),
                source_layers=[anchor - 1 for anchor in ANCHORS], new_rounds=1,
                benchmark_jobs=[list(job) for job in JOBS], arms={'S': 'three-layer blocks Top-6/5/4'},
                copy_rule='native demand then earliest target deadline and descending score; one H2D worker',
                diagnostic='GPU events on the two smoke requests, formal timings without the cycle probes')


def _cell(stage, cfg):
    from paper80_v2.resident import _derive

    reader = _derive(rolling._cell, (), ROOT=ROOT, cell=cell)
    return reader(stage, 'S', cfg)


def forecast_counts(result, labels, previews):
    from .warm_block3_policy import ANCHORS, CAPS, horizon

    delivered = {(g['step'], g['target']): g for g in result['gate_events']}
    steps = result['decode_steps']
    invalid = {(e['step'], e['target']) for e in previews if not e['ranked_ids']}
    expected = {(s, l) for s in range(steps) for l in range(2, 27)}
    require(set(delivered) == expected - invalid and len(delivered) == len(result['gate_events']),
            'Each target must receive its single block forecast or have a recorded fallback')
    counts = {h: Counter(attempts=sum(horizon(l) == h for l in range(2, 27)) * steps) for h in CAPS}
    started = Counter()
    for (step, layer), event in delivered.items():
        h = horizon(layer)
        width = CAPS[h]
        ids = event['schedule_ids'][:width]
        n = counts[h]
        n['valid'] += 1
        n['id_before_gate'] += event['cpu_ready_ns'] < event['native_gate_cpu_ns']
        true = set(labels[step][layer - 1])
        n['hits'] += len(true.intersection(ids))
        actual = event.get('started_generations', {})
        require(event['prefetch_top_k'] == width and len(ids) == width and set(actual).issubset(ids)
                and len(actual) == event['new_prefetch_copies_started'], 'A copy escaped its target rank prefix')
        n['copies'] += len(actual)
        n['selected'] += len(true.intersection(actual))
        started.update((layer, expert) for expert in actual)
    physical = Counter((e['layer'], e['expert']) for e in result['transfers']
                       if e['phase'] == 'decode' and e['kind'] == 'prefetch')
    require(physical == started and len(result['prediction_events']) == steps * len(ANCHORS),
            'Physical copy or anchor retrieval count differs')
    counts_fields = ('attempts', 'valid', 'id_before_gate', 'hits', 'copies', 'selected')
    out = {f'h{h}_{key}': c[key] for h, c in counts.items() for key in counts_fields}
    out.update(twoahead_started=counts[2]['copies'] + counts[3]['copies'],
               history_lookups=len(result['prediction_events']),
               auxiliary_route_ns=sum(e['core_ns'] for e in previews),
               forecast_sha256=fingerprint([(*key, row['schedule_ids']) for key, row in delivered.items()]))
    return out


def worker(path):
    from types import SimpleNamespace
    from unittest.mock import patch
    from paper80_v2 import batch
    from paper80_v2.resident import _derive
    from . import idle_twoahead_worker as previous, warm_block3_policy as policy, warm_block3_probe as probe

    control = SimpleNamespace(ROOT=ROOT, EXECUTION=EXECUTION, PROJECT=trial.PROJECT, baseline=trial.baseline,
                              schedule=lambda: JOBS, cell=cell)
    base_row = _derive(previous.request_row, (
        ('normal_sha = base._checked_predictions(result, local)', "normal_sha = result['_early']['forecast_sha256']"),
        ("'stop_reason', 'prediction_sha256'):", "'stop_reason'):"),
    ))
    save = _derive(previous.worker, (
        ("local, more = arm != 'A', arm in ('C', 'D')", 'local, more = True, True'),
        ("f'idle2_{phase}_{arm.lower()}_r{round_no}'", "f'block3_{phase}_{arm.lower()}_r{round_no}'"),
        ('handles, wall = {}, {}', 'handles, wall, windows, finishes = {}, {}, [], []'),
        ("diagnostic = phase == 'diagnose' and not warming", "diagnostic = phase == 'smoke' and not warming"),
        ("obs = scopes.enter_context(diagnose.capture(ctx, record['id'], label_rows, arm=job['arm'])) if diagnostic else None",
         "obs = scopes.enter_context(probe.capture(ctx)) if diagnostic else None"),
        ("            hints = scopes.enter_context(scheduler.installed(enabled=True, diagnostic=diagnostic)) if job['arm'] == 'D' else None\n",
         ''),
        ("            def publish(event):\n"
         "                if hints is not None:\n"
         "                    hints.offer(event['step'], event['target'], event['ranked_ids'], id_ready_ns=event['ready_ns'],\n"
         "                                prediction_started_ns=event['started_ns'], request_id=event['request_id'],\n"
         "                                fallback_reason=event['fallback_reason'])\n\n", ''),
        ('with predictor.installed(ctx, publish) if more else nullcontext() as previews:',
         'with policy.installed(ctx) as previews:'),
        ("        hint_summary = hints.summary() if hints is not None else None\n"
         "        result['_early'] = early_fields(preview_events, label_rows, hint_summary)",
         "        result['_early'] = forecast_counts(result, label_rows, preview_events)"),
        ("result['_diagnostic'] = obs.resolve(result, hint_summary)",
         "result['_cycle_probe'] = obs.resolve(result)"),
        ('            del result\n            done = index + 1', 
         "            if '_cycle_probe' in result:\n"
         "                cycles, transfer_ends = result['_cycle_probe']\n"
         "                windows.extend(dict(index=index, **x) for x in cycles)\n"
         "                finishes.extend(dict(index=index, **x) for x in transfer_ends)\n"
         "            del result\n            done = index + 1"),
        ("    if layer_rows:\n        base.write_csv(out / 'layers.csv', layer_rows)\n"
         "        files['layers.csv'] = sha_file(out / 'layers.csv')",
         "    if phase == 'smoke':\n"
         "        for name, rows in (('windows.csv', windows), ('copy_completion.csv', finishes)):\n"
         "            base.write_csv(out / name, rows)\n"
         "            files[name] = sha_file(out / name)"),
        ("handles['runner'] = resident._runner()", "handles['runner'] = policy.runner()"),
    ), control=control, policy=policy, probe=probe, request_row=base_row, forecast_counts=forecast_counts)
    with patch.object(batch, '_submit', policy.submit()):
        save(path)


def cycle_report(cfg, output):
    from .warm_block3_probe import EVENT_RESOLUTION_NS

    _, requests = _cell('smoke', cfg)
    folder = cell('smoke', 'S', 0)
    windows = rolling._read_csv(folder / 'windows.csv')
    transfers = rolling._read_csv(folder / 'copy_completion.csv')
    require(len(windows) == 400 and len(requests) == 2 and
            sum(int(row['copies']) for row in transfers) ==
            sum(int(row['decode_prefetch_copies']) for row in requests),
            'Incomplete two-request GPU cycle probes')
    blocks = defaultdict(dict)
    periods = []
    for row in windows:
        i, step, source, period, duration, own, all_h2d = map(int, (
            row[k] for k in ('index', 'step', 'group_source', 'period', 'window_ns',
                             'block_prefetch_ns', 'any_expert_h2d_ns')))
        group = blocks[i, step, source]
        require(period not in group and 0 <= own <= all_h2d <= duration, 'Bad overlap interval')
        group[period] = own > EVENT_RESOLUTION_NS
        periods.append((period, duration, own, all_h2d))
    by_period = []
    for p in range(1, 4):
        items = [v for v in periods if v[0] == p]
        duration = sum(v[1] for v in items)
        by_period.append(dict(period=p, windows=len(items),
                              windows_with_group_prefetch=sum(v[2] > EVENT_RESOLUTION_NS for v in items),
                              group_prefetch_fraction=sum(v[2] for v in items) / duration,
                              any_expert_h2d_fraction=sum(v[3] for v in items) / duration))
    totals = [v for v in blocks.values() if len(v) == 3]
    require(len(totals) == 128, 'Partial blocks included in the three-period denominator')
    physical = sum(int(row['copies']) for row in transfers)
    pre_gate = sum(int(row['before_gate']) for row in transfers)
    uncertain = sum(int(row['uncertain']) for row in transfers)
    require(physical == pre_gate + uncertain + sum(int(row['after_gate']) for row in transfers),
            'GPU copy completion counts differ')
    measured = dict(full_blocks=len(totals), filled_all_periods=sum(all(v.values()) for v in totals),
                    copies=physical, before_gate=pre_gate, uncertain=uncertain)
    write_csv(output / 'by_period.csv', by_period)
    atomic_json(output / 'overlap.json', measured)
    return by_period, measured


def report(cfg):
    receipt, new = _cell('timing', cfg)
    prev_cfg = read_json(rolling.ROOT / 'config.json')
    for arm in ('B', 'E'):
        _, old = rolling._cell('timing', arm, prev_cfg)
        require([[r[k] for k in rolling.NATIVE] for r in new] == [[r[k] for k in rolling.NATIVE] for r in old],
                'Greedy output, native router or request order differs')
    require(sum(int(r['decode_steps']) for r in new) == 5093, 'Incomplete fixed 80-request workload')
    measured = [rolling._metrics(row) for row in new]
    summary = rolling._read_csv(rolling.ROOT / 'report/system.csv')
    comparison = rolling._read_csv(rolling.ROOT / 'report/by_request.csv')
    result = dict(arm='S', rounds=1, requests=len(new),
                  **{key: fmean(r[key] for r in measured) for key in measured[0]},
                  continuous_wall_s=receipt['wall']['continuous_ms'] / 1000,
                  max_sample_bytes=max(int(row['device_sample_peak']) for row in new))
    summary.append(result)
    deltas = []
    for mode in ('A', 'B', 'E'):
        lookup = {r['id']: r for r in comparison if r['arm'] == mode}
        for key in measured[0]:
            diffs = [m[key] - float(lookup[r['id']][key]) for m, r in zip(measured, new, strict=True)]
            d, lo, hi = paired_bootstrap(diffs, [r['category'] for r in new])
            deltas.append(dict(baseline=mode, metric=key, difference=d, lo95=lo, hi95=hi))

    horizons = []
    for h in range(1, 4):
        names = ('attempts', 'valid', 'id_before_gate', 'hits', 'copies', 'selected')
        values = {k: sum(int(r[f'h{h}_{k}']) for r in new) for k in names}
        require(values['attempts'] == (9 if h == 1 else 8) * 5093 and
                values['selected'] <= values['copies'], 'Block coverage differs')
        horizons.append(dict(horizon=h, top_k=cfg['lookahead_caps'][str(h)], **values,
                             recall_top6=values['hits'] / (6 * values['attempts']),
                             copies_per_request=values['copies'] / 80))

    output = ROOT / 'report'
    output.mkdir(exist_ok=True)
    budget(1 << 20)
    periods, overlap = cycle_report(cfg, output)
    write_csv(output / 'system.csv', summary)
    write_csv(output / 'paired.csv', deltas)
    write_csv(output / 'by_horizon.csv', horizons)
    names = {'A': '按需 LRU', 'B': '逐层一层 Top-6', 'E': '逐层滚动 Top-6/5/4', 'S': '每三层 Top-6/5/4'}
    lookup_count = sum(int(r['history_lookups']) for r in new)
    lines = ['# 每三层预测一次的 WildChat 80 题实测', '',
             '从物理第 1 层 attention 完成触发，第 2–4 层分别取 Top-6、Top-5、Top-4。之后每三层触发一次，末组只预测第 26 层。',
             f'每个 decode Token 做 9 次真实历史检索，本轮共 {lookup_count:,} 次。中间层继续提交真实 a/m 键用于细库维护。',
             '搬运线程按目标截止顺序尽快提交缺失项，真实需求优先，保留一个预取在途。'
             '沿用 24 GB 采样目标、895 槽和相同的暖缓存请求流。原生专家选择、生成和停止原因逐题一致。',
             '每三层组新测一轮，其余组引用已封存的同一 80 题。', '',
             '| 方法 | Decode ms/Token | 完整请求 ms/题 | 按需复制/题 | 预取复制/题 | 总复制/题 |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for row in summary:
        lines.append(f"| {names[row['arm']]} | {float(row['decode_ms_per_token']):.3f} | "
                     f"{float(row['request_ms']):.2f} | {float(row['demand_per_request']):.1f} | "
                     f"{float(row['prefetch_per_request']):.1f} | {float(row['copies_per_request']):.1f} |")
    for row in deltas:
        if row['metric'] == 'decode_ms_per_token':
            lines.append(f"\n新策略减{names[row['baseline']]}为 {row['difference']:+.3f} ms/Token"
                         f"（配对 95% 区间 {row['lo95']:+.3f} 至 {row['hi95']:+.3f}）。")
    lines += ['', '区间按八类做请求级配对重采样，描述固定题间波动。', '',
              '## 两题 GPU 时间线', '',
              '| 组内周期 | 有本组预取的窗口 | 本组预取占窗口时间 | 全部专家 H2D 占窗口时间 |',
              '| --- | ---: | ---: | ---: |']
    for r in periods:
        lines.append(f"| {r['period']} | {r['windows_with_group_prefetch']}/{r['windows']} | "
                     f"{r['group_prefetch_fraction']:.1%} | {r['any_expert_h2d_fraction']:.1%} |")
    lines += ['', f"完整三层组中，{overlap['filled_all_periods']}/{overlap['full_blocks']} 组三个周期均有本组预取。"
                   f"已发出的 {overlap['copies']} 笔物理预取中，{overlap['before_gate']} 笔在目标 Gate 标记前结束，"
                   f"{overlap['uncertain']} 笔落在事件分辨率内。",
              '窗口从一层 attention 结束到下一层 attention 结束，含提交间隙和等待。该诊断衡量推进期间的搬运，'
              '逐算子并行和 Gate 时是否仍驻留未测。探针仅用于试跑的两题各 8 个 decode，正式计时独立执行。', '']
    (output / 'summary.md').write_text('\n'.join(lines), encoding='utf8')
    return {p.name: sha_file(p) for p in sorted(output.iterdir()) if p.is_file()}


def launch_command():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else
            'moe_am.warm_block3' if arg == 'moe_am.idle_twoahead' else arg
            for arg in trial.launch_command()]


def run():
    from paper80_v2.resident import _derive
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            cfg, path = configuration(), ROOT / 'config.json'
            require(not path.exists() or read_json(path) == cfg, 'Frozen block-three experiment changed')
            if (ROOT / 'complete.json').exists():
                return
            budget(16 << 20)
            atomic_json(path, cfg)
            (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch_command()) + '\n\n'
                                               'python3 -B -m moe_am.warm_block3 status\n', encoding='utf8')
            attempt = _derive(trial.baseline.stage_attempt,
                              (("'moe_am.cache_followup_live'", "'moe_am.warm_block3'"),),
                              ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)
            publish('contracts')
            attempt('block3_contracts', ROOT / 'contracts.json',
                    ['python3', '-B', '-m', 'tests.test_warm_block3', '--contracts', str(ROOT)])
            for stage, arm, round_no in JOBS:
                if stage == 'timing':
                    _, smoke = _cell('smoke', cfg)
                    require(all(int(r['decode_steps']) == 8 and int(r['history_lookups']) == 8 * 9
                                and int(r['h2_valid']) > 0 and int(r['h3_valid']) > 0 for r in smoke),
                            'Two real smoke requests must complete all block anchors')
                folder = cell(stage, arm, round_no)
                publish(stage, progress=str(folder / 'progress.json'))
                job = dict(stage=stage, arm=arm, policy='lru', round=round_no, binding=digest(cfg),
                           output=str(folder), config_sha256=sha_file(path))
                attempt(f'{stage}_s', folder / 'complete.json', None, gpu=True, job=job)
            publish('report')
            files = report(cfg)
            atomic_json(ROOT / 'complete.json', dict(passed=True, files=files, config_sha256=sha_file(path)))
            publish('complete', report=str(ROOT / 'report' / 'summary.md'))
        except BaseException as exc:
            publish('interrupted', error=repr(exc))
            raise


if __name__ == '__main__':
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('worker', 'run', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'worker':
        worker(args.job)
    elif args.action == 'run':
        run()
    else:
        path = ROOT / 'status.json'
        state = read_json(path) if path.exists() else dict(phase='not_started')
        if 'progress' in state and Path(state['progress']).exists():
            state['requests'] = read_json(Path(state['progress']))
        print(json.dumps(state, ensure_ascii=False, indent=2))
