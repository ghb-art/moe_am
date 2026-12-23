"""Read accepted standalone-engine receipts and compare the frozen 1600 requests."""

from argparse import ArgumentParser
import csv
from pathlib import Path
from statistics import fmean, quantiles
import subprocess
from time import sleep

from . import native_ports_13g as ports
from .cache_followup_queue import checked_outputs
from .common import atomic_json, now, read_json, sha_file
from .paper1600_report import paired_system


BASE = ports.base
ROOT = BASE.ROOT / 'report_comparison'
ENGINES = (BASE.ENGINE, *ports.ENGINES)
LABELS = {'moe_infinity': 'MoE-Infinity 原生引擎＋EAM', 'finemoe': 'FineMoE 原生缓存和激活图',
          'fate': 'Fate ARC＋INT2/INT4', 'dali': 'DALI 论文独立实现',
          'speculating_experts': 'Speculating Experts / YALIS', 'demand': '本项目按需 LRU',
          'readback_handoff': '本项目新八组，仅延后交接'}
URLS = {'moe_infinity': 'https://github.com/EfficientMoE/MoE-Infinity/tree/a306c25df26f0669d3d3636cf1e417e48bf057c1',
        'finemoe': 'https://github.com/IntelliSys-Lab/FineMoE-EuroSys26/tree/80717e96e6f52aaad6032b8844d6973a2daccca6',
        'fate': 'https://github.com/FFFzy/Fate_open/tree/f7c0eebc9648b0335c2f18a85acf88a438096480',
        'dali': 'https://arxiv.org/html/2602.03495v1#S4',
        'speculating_experts': 'https://github.com/axonn-ai/yalis/tree/b1970f7881129d92448e2f83b0702fea48644b92'}


def label(engine):
    name = 'infinity' if engine == BASE.ENGINE else engine.replace('_', '-')
    return 'native-' + name + '-13g'


def status(engine):
    parent = BASE.ROOT / engine
    path = BASE.ROOT / 'status.json' if engine == BASE.ENGINE else parent / 'status.json'
    result = read_json(path) if path.is_file() else {'phase': 'not_queued'}
    if (parent / 'progress.json').is_file() and result['phase'] not in ('complete', 'infinity_complete'):
        result = dict(result, progress=read_json(parent / 'progress.json'))
    attempt = result.get('attempt')
    if not attempt and 'progress' in result:
        attempt = parent / 'attempts' / result['progress']['attempt']
    if attempt and Path(attempt).is_dir():
        result['formal_requests_written'] = len(list((Path(attempt) / 'formal').glob('[0-9][0-9][0-9][0-9].json')))
    return result


def accepted(engine, expected):
    parent = BASE.ROOT / engine
    owner_path = BASE.ROOT / 'owners' / (label(engine) + '.json')
    if not owner_path.is_file():
        return None
    owner = read_json(owner_path)
    path, guard = parent / 'measurement.json', Path(owner['attempt'])
    if (owner['proof'] != str(path) or owner['sha256'] != sha_file(path) or
            owner['terminal_sha256'] != sha_file(guard / 'terminal.json') or
            owner['release_sha256'] != sha_file(guard / 'release.json')):
        raise ValueError(f'{engine} accepted run identity changed')
    receipt = read_json(path)
    if receipt['passed'] is not True or receipt['peak_sample_bytes'] > 13_000_000_000:
        raise ValueError(f'{engine} accepted receipt violates the common budget')
    checked_outputs(parent, receipt['files'])
    directory = Path(receipt['attempt']) / 'formal'
    final = read_json(directory / 'complete.json')
    if final['requests'] != len(expected):
        raise ValueError(f'{engine} has an incomplete formal stream')
    rows = [read_json(directory / f'{n:04d}.json') for n in range(len(expected))]
    for row, source in zip(rows, expected, strict=True):
        if any(row[k] != source[k] for k in ('id', 'category', 'input_ids_sha256')):
            raise ValueError(f'{engine} changed the frozen input or order')
        if row['decode_steps'] != len(row['generated_ids']) - 1:
            raise ValueError(f'{engine} measured a different number of decode steps')
    return rows, receipt, final


def csv_table(path, rows):
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    temporary.replace(path)


def statistics(items):
    values = [row['decode_ms'] / row['decode_steps'] for row in items if row['decode_steps']]
    tokens = sum(row['decode_steps'] for row in items)
    if not values:
        raise ValueError('No real decode measured')
    milliseconds = sum(row['decode_ms'] for row in items if row['decode_steps'])
    return dict(requests=len(items), decode_requests=len(values), decode_tokens=tokens,
                decode_ms_per_token=fmean(values), decode_p95_ms_per_token=quantiles(values, n=100)[94],
                aggregate_tokens_per_second=tokens * 1000 / milliseconds,
                full_request_ms=fmean(row['request_ms'] for row in items),
                mean_generated_tokens=fmean(len(row['generated_ids']) for row in items),
                natural_eos_requests=sum(row['stop_reason'] == 'eos' for row in items))


def report():
    BASE.budget(12 << 20)
    ROOT.mkdir(exist_ok=True)
    config = read_json(BASE.ROOT / 'config.json')
    expected = BASE.inputs(config)
    prior = BASE.previous
    old_config = read_json(prior.ROOT / 'config.json')['cases']['13g_1600']
    sources = {}
    for method in prior.METHODS:
        path = prior.ROOT / '13g_1600' / method / 'measurement.json'
        if path.is_file():
            rows, receipt = prior.compiled_rows('13g_1600', old_config, method)
            for row, frozen in zip(rows, expected, strict=True):
                if row['id'] != frozen['id'] or row['category'] != frozen['category']:
                    raise ValueError('Same-budget references have a different request order')
            sources[method] = rows, receipt, {}
    for engine in ENGINES:
        result = accepted(engine, expected)
        if result is not None:
            sources[engine] = result
    means, category_rows, request_rows = {}, [], []
    for name, (items, receipt, final) in sources.items():
        metrics = statistics(items)
        metrics['peak_sample_bytes'] = receipt['peak_sample_bytes']
        metrics['setup_ms'] = final.get('setup_ms')
        metrics['settings'] = final.get('settings')
        if 'demand' in sources:
            reference = sources['demand'][0]
            metrics['same_generated_sequence'] = sum(a['generated_ids'] == b['generated_ids']
                                                     for a, b in zip(reference, items, strict=True))
            metrics['paired_vs_demand_ms_per_token'] = paired_system(
                reference, items, 'decode_ms_per_token', block_size=40)
        means[name] = metrics
        for category in dict.fromkeys(row['category'] for row in items):
            subset = [row for row in items if row['category'] == category]
            if any(row['decode_steps'] for row in subset):
                category_rows.append(dict(engine=name, category=category, **statistics(subset)))
        for row in items:
            request_rows.append(dict(engine=name, id=row['id'], category=row['category'],
                                     decode_steps=row['decode_steps'], decode_ms=row['decode_ms'],
                                     request_ms=row['request_ms'], stop_reason=row['stop_reason']))
    remaining = {name: status(name) for name in ENGINES if name not in means}
    from . import shifted_compact_13g as compact

    compact_receipt = compact.ROOT / 'complete.json'
    history = None
    if compact_receipt.is_file():
        seal = read_json(compact_receipt)
        checked_outputs(compact.ROOT, seal['files'])
        history = read_json(compact.ROOT / 'report/summary.json')
    atomic_json(ROOT / 'summary.json', dict(at=now(), input_sha256=config['input_sha256'],
                sampled_cap_bytes=13_000_000_000, means=means, remaining=remaining,
                compact_history_80=history))
    if request_rows:
        csv_table(ROOT / 'decode_by_request.csv', request_rows)
        csv_table(ROOT / 'by_category.csv', category_rows)
    lines = ['# DeepSeek-V2-Lite · WildChat 1600 题 · 13 GB', '',
             '相同输入 ID、请求顺序、greedy、batch 1 和最多 65 个新 Token。',
             '主指标为每题 decode ms/Token 的等权平均。配对差值采用类内连续 40 题分块、',
             '2,000 次 bootstrap。显存列为 NVML 抽样峰值。', '',
             '| 系统 | 题数 | Decode ms/Token | 吞吐 Token/s | 较按需 LRU Δ ms/Token | 显存 GB | 生成一致题数 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name, row in sorted(means.items(), key=lambda item: item[1]['decode_ms_per_token']):
        pair = row.get('paired_vs_demand_ms_per_token')
        change = '—' if pair is None else f"{pair['difference']:+.3f}"
        lines.append(f"| {LABELS[name]} | {row['requests']} | {row['decode_ms_per_token']:.3f} | "
                     f"{row['aggregate_tokens_per_second']:.2f} | {change} | "
                     f"{row['peak_sample_bytes'] / 1e9:.3f} | {row.get('same_generated_sequence', '—')} |")
    if remaining:
        lines += ['', '等待通过真实 smoke 或完成 1600 题的系统']
        lines.extend(f'- {LABELS[name]} · `{item["phase"]}`' for name, item in remaining.items())
    if history:
        lines += ['', '## 本项目粗细库精简对照，配对 80 题', '',
                  '| 库格式 | Decode ms/Token | Recall@6 | 数据 MB |',
                  '|---|---:|---:|---:|']
        for fmt, name in ((compact.LEGACY, '原库'), (compact.COMPACT, '精简库')):
            row = history['means'][fmt]
            payload = sum(row['payload'].values()) / 1e6
            lines.append(f"| {name} | {row['decode_ms_per_token']:.3f} | {row['recall']:.4f}% | {payload:.3f} |")
    lines += ['', 'Fate 保留量化与 ARC。Speculating Experts 直接执行预测路由。'
              '两组可能产生不同的 Token 序列，结果同时给出真实生成长度和一致性。', '',
              'DALI 采用论文算法与 PyTorch BF16 专家算子。FineMoE 与 YALIS 的 DeepSeek 接入保留各自的缓存或搬运层。', '']
    lines.extend(f'- [{LABELS[name]} 源码或论文]({url})' for name, url in URLS.items())
    tmp = ROOT / 'summary.md.tmp'
    tmp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    tmp.replace(ROOT / 'summary.md')


def watch():
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    units = (BASE.UNIT, *(ports.unit(engine) for engine in ports.ENGINES))
    last = None
    while True:
        current = tuple(subprocess.run(['systemctl', 'show', '--value', '-p', 'ActiveState', unit],
                                       check=True, text=True, capture_output=True, timeout=5).stdout.strip()
                        for unit in units)
        if current != last:
            report()
            last = current
        if all(state in ('inactive', 'failed') for state in current):
            return
        sleep(30)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['report', 'watch'])
    args = parser.parse_args()
    (report if args.action == 'report' else watch)()
