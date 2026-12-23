"""Run one guarded, layer-by-layer diagnostic of the sealed 6544 strategy."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import warm_block_grid as reference, warm_block_grid_live as live
from .cache_followup_live import require, write_csv
from .cache_followup_queue import PROJECT, checked_outputs
from .common import read_json, sha_file
from .paper1600_system_worker import _atomic_bytes
from .warm_block_backlog_probe import capture


CODE = '6544'
ENTRY = 'moe_am.warm_block_6544_backlog'
ROOT = reference.ROOT.with_name('deepseek_wildchat_lru24g_block_6544_backlog_v1')
EXECUTION = reference.EXECUTION.with_name(ROOT.name)
UNIT = 'moe-wildchat-block-6544-backlog-v1'
OUTPUT = ROOT / 'grid'

publish = _derive(reference.publish, (), ROOT=ROOT)
budget = _derive(reference.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)
read_cell = _derive(reference.read_cell, (), OUTPUT=OUTPUT)


def baseline(cfg=None):
    source = reference.ROOT / 'config.json'
    frozen = read_json(source)
    seal = read_json(reference.ROOT / 'complete.json')
    require(seal['passed'] and seal['config_sha256'] == sha_file(source), 'Missing sealed 6544 configuration')
    checked_outputs(reference.ROOT / 'report', seal['files'])
    proof = reference.OUTPUT / CODE / 'complete.json'
    if cfg is not None:
        require(cfg['baseline_cell_sha256'] == sha_file(proof), 'Sealed 6544 cell changed')
    receipt, rows = reference.read_cell(CODE, frozen)
    require(receipt['ordered_caps'] == [6, 5, 4, 4], 'Wrong reference rank cap')
    return frozen, rows


def configuration():
    cfg, _ = baseline()
    require(cfg == reference.configuration(), 'Sealed grid source or configuration changed')
    sources = dict(cfg['sources'])
    for path in (Path(__file__), Path(__file__).with_name('warm_block_backlog_probe.py')):
        sources[str(path.relative_to(PROJECT))] = sha_file(path)
    return dict(cfg, sources=sources, plans={CODE: cfg['plans'][CODE]}, run_order=[CODE],
                arms={CODE: cfg['arms'][CODE]}, baseline_cell_sha256=sha_file(reference.OUTPUT / CODE / 'complete.json'),
                scope='layer-transfer diagnostic only; original 80-request warm stream and exact 6544 policy',
                diagnostic='GPU Gate before execution, native IDs before demand acquire, physical H2D and consumer dependencies')


def save_layers(directory, index, row, events):
    name = f'layer_events/{index:03d}.json.gz'
    payload = json.dumps(dict(index=index, id=row['id'], events=events), separators=(',', ':')).encode()
    packed = gzip.compress(payload, compresslevel=1, mtime=0)
    budget(len(packed) + (1 << 16))
    path = directory / name
    _atomic_bytes(path, packed)
    return name, sha_file(path)


def update_layer(out, event):
    out['steps'] += 1
    for key in ('prefetches', 'prefetch_pending_at_gate', 'prefetch_gate_uncertain',
                'needed_prefetch_pending_at_gate', 'needed_prefetch_pending_at_demand',
                'expired_candidates', 'expired_known_missing', 'expired_then_demand',
                'demand_copies', 'demand_dependency_ns', 'prefetch_dependency_ns'):
        out[key] += event[key]
    out['gate_pending_steps'] += bool(event['prefetch_pending_at_gate'])
    out['needed_gate_pending_steps'] += bool(event['needed_prefetch_pending_at_gate'])
    out['needed_demand_pending_steps'] += bool(event['needed_prefetch_pending_at_demand'])
    out['demand_copy_steps'] += bool(event['demand_copies'])
    for stage in ('gate', 'demand'):
        out[f"{stage}_{event[f'{stage}_activity']}_steps"] += 1
    out['new_demand_while_other_prefetch_steps'] += bool(event['demand_copies']) and (
        event['demand_activity'] in ('earlier_prefetch', 'later_prefetch'))


def report(cfg):
    from .warm_block_grid_policy import prepare

    _, old = baseline(cfg)
    receipt, rows = read_cell(CODE, cfg)
    fields = (*reference.rolling.NATIVE, 'prediction_sha256')
    require(all(all(a[key] == b[key] for key in fields) for a, b in zip(old, rows, strict=True)),
            'Probe changed generation, native route or predicted ranking')
    totals, carried, waits = {layer: Counter() for layer in range(1, 27)}, Counter(), Counter()
    folder = OUTPUT / CODE
    for index, row in enumerate(rows):
        name = f'layer_events/{index:03d}.json.gz'
        require(name in receipt['files'], 'Missing sealed request layer trace')
        with gzip.open(folder / name, 'rt', encoding='utf8') as stream:
            trace = json.load(stream)
        steps, rid, events = int(row['decode_steps']), row['id'], trace['events']
        require((trace['index'], trace['id']) == (index, rid) and [(e['step'], e['layer']) for e in events]
                == [(s, l) for s in range(steps) for l in totals], 'Lost physical-layer measurement')
        for key, count in (('prefetches', 'decode_prefetch_copies'), ('demand_copies', 'decode_demand_copies')):
            require(sum(e[key] for e in events) == int(row[count]), 'Layer copies differ from physical receipt')
        for event in events:
            layer = event['layer']
            update_layer(totals[layer], event)
            for stage in ('gate', 'demand'):
                activity = event[f'{stage}_activity']
                if activity in ('earlier_prefetch', 'earlier_demand', 'later_prefetch'):
                    source_step, source_layer, _ = event[f'{stage}_copy']
                    carried[stage, layer, activity, source_layer, event['step'] - source_step] += 1
            for kind in ('demand', 'prefetch'):
                value = event[f'{kind}_dependency_ns']
                if value:
                    waits[layer, kind] += 1
    require(all(c['steps'] == 5093 for c in totals.values()), 'Incomplete 80-request stream')
    plan = prepare(tuple(cfg['plans'][CODE]))
    columns = sorted(set().union(*totals.values()))
    by_layer = [dict(layer=layer, horizon=plan.horizon(layer) if layer >= 2 else 0,
                     **{key: counts[key] for key in columns},
                     gate_pending_rate=counts['gate_pending_steps']/counts['steps'],
                     demand_needed_pending_rate=counts['needed_demand_pending_steps']/counts['steps'],
                     demand_dependency_steps=waits[layer, 'demand'],
                     prefetch_dependency_steps=waits[layer, 'prefetch']) for layer, counts in totals.items()]
    origins = [dict(checkpoint=checkpoint, layer=l, activity=activity, copy_target=source,
                    token_distance=distance, steps=count)
               for (checkpoint, l, activity, source, distance), count in sorted(carried.items())]
    report = ROOT / 'report'
    report.mkdir(exist_ok=True)
    budget(2 << 20)
    write_csv(report / 'by_layer.csv', by_layer)
    if origins:
        write_csv(report / 'other_copy_origins.csv', origins)
    lines = ['# 6544 专家搬运积压诊断', '',
             '同序 80 道 WildChat、5,093 个 decode Token，逐 Token 记录全部 26 个 MoE 层。'
             '第 0 层是 dense FFN。第 1 层 64 个专家常驻。',
             'GPU 事件以同一设备时钟对齐。4 微秒边界内归入不确定。'
             '本层预取已提交但在目标 Gate 开始时尚未完成，计入该步。更早目标占流只统计实测复制区间穿过检查点。',
             '真实需求点是本层 Top-6 已交付、首个真实专家尚未获取的 GPU 标记。'
             '等待取真实模型流依赖标记到所需复制完成的区间。诊断探针带有开销。', '',
             '| 物理层 | 组内位置 | 本层预取未完步数 | 真实需求点仍未完的入选预取 | 更早预取占用 Gate 步数 | 更早按需占用 Gate 步数 | 平均依赖等待 µs/步 |',
             '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in by_layer:
        wait = (r['demand_dependency_ns'] + r['prefetch_dependency_ns']) / (1000*r['steps'])
        counts = totals[r['layer']]
        lines.append(f"| {r['layer']} | {r['horizon'] or '常驻'} | {r['gate_pending_steps']} | "
                     f"{r['needed_prefetch_pending_at_demand']} | {counts['gate_earlier_prefetch_steps']} | "
                     f"{counts['gate_earlier_demand_steps']} | {wait:.1f} |")
    lines += ['', '[逐层统计](by_layer.csv) · [每层复制与预测账本](../grid/6544/requests.csv)', '']
    (report / 'summary.md').write_text('\n'.join(lines), encoding='utf8')
    return {p.name: sha_file(p) for p in sorted(report.iterdir()) if p.is_file()}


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
    ('            result = base.local_request',
     "            trace = stack.enter_context(capture(ctx)) if not active['short'] else None\n"
     '            result = base.local_request'),
    ('        return result\n\n    def progress',
     "        if trace is not None:\n            result['_layer_trace'] = trace.resolve(result, record['expert_ids'].tolist())\n"
     '        return result\n\n    def progress'),
    ('            measured = []', '            measured, traces = [], {}'),
    ('                del result\n                n = index + 1',
     "                name, identity = save_layers(folder, index, row, result['_layer_trace'])\n"
     '                traces[name] = identity\n                del result\n                n = index + 1'),
    ('files={name: sha_file(folder / name) for name in names}',
     'files={**traces, **{name: sha_file(folder / name) for name in names}}'),
), grid=SimpleNamespace(ROOT=ROOT, EXECUTION=EXECUTION, OUTPUT=OUTPUT, CODES=(CODE,),
                        reference=reference.reference, budget=budget, read_cell=read_cell),
    capture=capture, save_layers=save_layers)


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
