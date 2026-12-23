"""Measure the 6/5/4/3 rank cap with the frozen warm-cache grid worker."""

import argparse
import json
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import warm_block_grid as reference, warm_block_grid_live as live
from .cache_followup_live import require, write_csv
from .cache_followup_queue import PROJECT, checked_outputs
from .cache_followup_report import paired_bootstrap
from .common import read_json, sha_file


CODE = '6543'
BASELINE = '6544'
ENTRY = 'moe_am.warm_block_6543'
ROOT = reference.ROOT.with_name('deepseek_wildchat_lru24g_block_6543_v1')
EXECUTION = reference.EXECUTION.with_name(ROOT.name)
UNIT = 'moe-wildchat-block-6543-v1'
OUTPUT = ROOT / 'grid'

publish = _derive(reference.publish, (), ROOT=ROOT)
budget = _derive(reference.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)
read_cell = _derive(reference.read_cell, (), OUTPUT=OUTPUT)


def configuration():
    path = reference.ROOT / 'config.json'
    cfg = read_json(path)
    seal_path = reference.ROOT / 'complete.json'
    seal = read_json(seal_path)
    require(seal['passed'] and seal['config_sha256'] == sha_file(path)
            and cfg == reference.configuration(), 'Frozen grid configuration changed')
    checked_outputs(reference.ROOT / 'report', seal['files'])
    reference.read_cell(BASELINE, cfg)
    baseline_path = reference.OUTPUT / BASELINE / 'complete.json'
    caps = [int(k) for k in CODE]
    require(cfg['plans'][BASELINE][:3] == caps[:3]
            and cfg['plans'][BASELINE][3] == caps[3] + 1, 'Changed more than the fourth rank cap')
    return dict(cfg, plans={CODE: caps}, run_order=[CODE], arms={CODE: 'block4 Top-6/5/4/3'},
                scope='same 80 requests in order; warm stream for 6543; sealed 6544 comparison',
                sources={**cfg['sources'], str(Path(__file__).relative_to(PROJECT)):
                         sha_file(__file__)},
                comparison=dict(code=BASELINE, root=str(reference.ROOT),
                                seal_sha256=sha_file(seal_path), cell_sha256=sha_file(baseline_path)))


def report(cfg):
    comparison = cfg['comparison']
    require(sha_file(reference.ROOT / 'complete.json') == comparison['seal_sha256']
            and sha_file(reference.OUTPUT / BASELINE / 'complete.json') == comparison['cell_sha256'],
            'The registered 6544 reference changed')
    baseline_cfg = read_json(reference.ROOT / 'config.json')
    old_receipt, old = reference.read_cell(BASELINE, baseline_cfg)
    new_receipt, new = read_cell(CODE, cfg)
    fields = (*reference.rolling.NATIVE, 'prediction_sha256')
    require(all(tuple(a[key] for key in fields) == tuple(b[key] for key in fields)
                for a, b in zip(old, new, strict=True)), 'Native outcomes or full predicted ranking changed')

    summary, horizons, by_request, cycles = [], [], [], []
    for code, rows, receipt, cell_cfg, directory in (
        (BASELINE, old, old_receipt, baseline_cfg, reference.OUTPUT),
        (CODE, new, new_receipt, cfg, OUTPUT),
    ):
        details = reference.quality(code, rows, cell_cfg)
        horizons.extend(details)
        cycles.extend(dict(code=code, **r) for r in reference.rolling._read_csv(directory / code / 'cycles.csv'))
        metrics = [reference.rolling._metrics(row) for row in rows]
        for row, values in zip(rows, metrics, strict=True):
            values['cpu_prediction_ms_per_token'] = (int(row['prediction_core_ns']) +
                int(row['auxiliary_route_ns'])) / (1e6 * int(row['decode_steps']))
            by_request.append(dict(code=code, id=row['id'], category=row['category'], **values))
        summary.append(dict(code=code, requests=len(rows), real_decode=sum(int(r['decode_steps']) for r in rows),
                            **{key: fmean(row[key] for row in metrics) for key in metrics[0]},
                            recall_top6=sum(r['hits'] for r in details) / (6 * sum(r['attempts'] for r in details)),
                            continuous_wall_s=receipt['wall']['continuous_ms'] / 1000,
                            max_sample_bytes=max(int(r['device_sample_peak']) for r in rows)))

    paired = []
    start, end = summary
    for metric in ('decode_ms_per_token', 'request_ms', 'demand_per_request', 'prefetch_per_request',
                   'copies_per_request', 'cpu_prediction_ms_per_token'):
        ds = [b[metric] - a[metric] for a, b in zip(by_request[:len(old)], by_request[len(old):], strict=True)]
        mean, lo, hi = paired_bootstrap(ds, [r['category'] for r in old])
        paired.append(dict(code=CODE, reference=BASELINE, metric=metric, difference=mean, lo95=lo, hi95=hi))

    output = ROOT / 'report'
    output.mkdir(exist_ok=True)
    budget(2 << 20)
    for name, rows in (('system', summary), ('paired', paired), ('by_horizon', horizons),
                       ('by_request', by_request), ('by_cycle', cycles)):
        write_csv(output / f'{name}.csv', rows)
    lines = ['# 6/5/4/3 预取实测', '',
             '同序 80 题，各有 5,093 次真实 decode。24 GB 采样目标、895 槽分层 LRU、每组流内暖缓存。',
             '6/5/4/3 新测一轮，6/5/4/4 复用已封存的一轮。两组生成、原生路由和完整预测排序逐题一致。', '',
             '| 组合 | Decode ms/Token | 完整请求秒 | 按需复制/题 | 预取复制/题 | 总复制/题 | 真实 Top-6 覆盖 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in summary:
        lines.append(f"| {row['code']} | {row['decode_ms_per_token']:.3f} | {row['request_ms']/1000:.3f} | "
                     f"{row['demand_per_request']:.2f} | {row['prefetch_per_request']:.2f} | "
                     f"{row['copies_per_request']:.2f} | {row['recall_top6']:.2%} |")
    lines.extend(['', f"每题总复制变化 {end['copies_per_request'] - start['copies_per_request']:+.2f} 次。",
                  '配对区间按请求分层重采样 2,000 次。单轮跨时段对照仍受运行时波动影响。', '',
                  '[逐题配对区间](paired.csv) · [分位置复制](by_horizon.csv) · [两个诊断请求](by_cycle.csv)', ''])
    (output / 'summary.md').write_text('\n'.join(lines), encoding='utf8')
    return {p.name: sha_file(p) for p in sorted(output.iterdir()) if p.is_file()}


def launch_command():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == 'moe_am.warm_block_grid' else arg
            for arg in reference.launch_command()]


run = _derive(reference.run, (
    ('moe_am.warm_block_grid_live', ENTRY),
    ('python3 -B -m moe_am.warm_block_grid status', f'python3 -B -m {ENTRY} status'),
), ROOT=ROOT, EXECUTION=EXECUTION, OUTPUT=OUTPUT, configuration=configuration, report=report,
    publish=publish, budget=budget, launch_command=launch_command)

worker = _derive(live.worker, (
    ('total_plans=9', "total_plans=len(cfg['plans'])"),
    ("artifact['completed'] == 720", "artifact['completed'] == cfg['requests']"),
    ('completed=720, at=now()', "completed=artifact['completed'], at=now()"),
), grid=SimpleNamespace(ROOT=ROOT, EXECUTION=EXECUTION, OUTPUT=OUTPUT, CODES=(CODE,),
                        reference=reference.reference, budget=budget, read_cell=read_cell))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'worker', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.command == 'run':
        run()
    elif args.command == 'worker':
        if args.job is None:
            parser.error('worker requires --job')
        worker(args.job)
    else:
        status = ROOT / 'status.json'
        state = read_json(status) if status.is_file() else dict(phase='not_started')
        progress = OUTPUT / 'progress.json'
        if progress.is_file():
            state['grid'] = read_json(progress)
        print(json.dumps(state, ensure_ascii=False, indent=2))
