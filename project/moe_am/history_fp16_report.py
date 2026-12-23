"""Same-round FP32 versus hardware-FP16 historical-key CPU replay report.

This module consumes sealed receipts only.  It does not launch an experiment,
load a model, initialize CUDA, or replace the frozen twelve-format report.
"""
from itertools import zip_longest
from pathlib import Path
import gzip
import json
import random
import statistics

from .common import atomic_json, now, read_json, sha_file

DEFAULT_ROOT = Path('/opt/moe/data/results/deepseek_history_fp16_hardware_v1')
OLD_ROOT = Path('/opt/moe/data/results/deepseek_history_bitwidth_v1')


def ci(values):
    values = list(values)
    if not values:
        raise ValueError('A paired interval requires observed requests')
    rng = random.Random(17)
    means = sorted(statistics.mean(values[rng.randrange(len(values))] for _ in values)
                   for _ in range(2000))
    return [means[49], means[1949]]


def _checked(path, expected):
    if not isinstance(expected, str) or sha_file(path) != expected:
        raise ValueError('Sealed report input SHA differs: ' + str(path))
    return read_json(path)


def _mean_present(values):
    values = [x for x in values if x is not None]
    return None if not values else statistics.mean(values)


def _max_present(values):
    values = [x for x in values if x is not None]
    return None if not values else max(values)


def _same_precision_events(new_folder, old_folder, proof, identity, rid):
    """Independently verify the already-tested, same-format numerical contract."""
    if (not proof.get('passed') or proof.get('identity') != identity
            or proof.get('equivalence_to_old_format') is not True):
        raise ValueError('Same-format equivalence receipt is required')
    old_proof = read_json(old_folder / 'complete.json')
    for folder, receipt in ((new_folder, proof), (old_folder, old_proof)):
        for name, field in (('events.jsonl.gz', 'events_sha256'), ('metrics.json', 'metrics_sha256')):
            if sha_file(folder / name) != receipt.get(field):
                raise ValueError('Numerical equivalence source changed: ' + str(folder / name))
    count = 0
    with gzip.open(new_folder / 'events.jsonl.gz', 'rt') as current, \
            gzip.open(old_folder / 'events.jsonl.gz', 'rt') as reference:
        for left, right in zip_longest(current, reference):
            if left is None or right is None:
                raise ValueError('Same-format event count differs')
            a, b = json.loads(left), json.loads(right)
            expected = (count // 25, count % 25 + 2)
            if (a.get('request_id') != rid or b.get('request_id') != rid
                    or (a.get('decode_step'), a.get('target_layer')) != expected
                    or (b.get('decode_step'), b.get('target_layer')) != expected):
                raise ValueError('Same-format event identity/order differs')
            for field in ('candidate', 'fallback_reason', 'state_sha256', 'ids', 'truth_ids'):
                if a.get(field) != b.get(field):
                    raise ValueError('Hardware decode changed ' + field + ' at ' + str((rid, *expected)))
            count += 1
    if count != 1600:
        raise ValueError('Each same-format request must contain 1600 events')
    return {'events': count, 'old_receipt_sha256': sha_file(old_folder / 'complete.json'),
            'old_events_sha256': old_proof['events_sha256'],
            'current_events_sha256': proof['events_sha256']}


def report(root=None):
    import numpy as np
    from . import history_fp16_hardware as main
    from .cpu_overlap_report import _csv

    root = DEFAULT_ROOT if root is None else Path(root)
    cfg = read_json(root / 'run_config.json')
    identity = cfg['identity']
    accuracy = read_json(root / 'accuracy/complete.json')
    benchmark = read_json(root / 'benchmark/complete.json')
    expected_combos = {main.combo_name(v, k) for v, k in main.COMBINATIONS}
    if expected_combos != {'v8_k32', 'v8_k16'}:
        raise ValueError('This report is limited to the two fixed value8 configurations')
    if (not accuracy.get('passed') or not benchmark.get('passed')
            or accuracy.get('identity') != identity or benchmark.get('identity') != identity
            or set(accuracy.get('combinations', {})) != expected_combos
            or benchmark.get('groups') != 6 or benchmark.get('requests') != 30):
        raise ValueError('Two complete same-round accuracy sets and six timing groups are required')
    old_cfg = read_json(OLD_ROOT / 'run_config.json')
    old_accuracy = read_json(OLD_ROOT / 'accuracy/complete.json')
    if not old_accuracy.get('passed') or old_accuracy.get('identity') != old_cfg.get('identity'):
        raise ValueError('Frozen previous precision experiment is required')

    quality = {}
    layer_rows, request_rows, summaries = [], [], {}
    timing_rows, timing_events, timing_layers, setup = [], [], [], []
    numerical = {}
    timing_by_request = {}
    accuracy_ids = timing_ids = None
    for vb, kb in main.COMBINATIONS:
        combo = main.combo_name(vb, kb)
        part = accuracy['combinations'][combo]
        folder = root / 'accuracy' / combo
        if (not part.get('passed') or part.get('identity') != identity
                or part.get('requests') != 50 or part.get('events') != 80000
                or part.get('main_events') != 78750 or part.get('cold_events') != 1250
                or len(part.get('request_receipts', {})) != 50
                or read_json(folder / 'complete.json') != part):
            raise ValueError('Each precision needs 50 requests and 80000 sealed events')
        ids = set(part['request_receipts'])
        if accuracy_ids is None:
            accuracy_ids = ids
        elif ids != accuracy_ids:
            raise ValueError('Quality requests differ between configurations')
        numerical[combo] = {}
        for rid, expected_sha in sorted(part['request_receipts'].items()):
            d = folder / rid.replace(':', '_')
            proof = _checked(d / 'complete.json', expected_sha)
            old_d = OLD_ROOT / 'accuracy' / combo / rid.replace(':', '_')
            old_part = old_accuracy['combinations'][combo]
            if sha_file(old_d / 'complete.json') != old_part['request_receipts'][rid]:
                raise ValueError('Previous same-format request is no longer sealed')
            numerical[combo][rid] = _same_precision_events(d, old_d, proof, identity, rid)
            metric = read_json(d / 'metrics.json')
            if metric != read_json(old_d / 'metrics.json'):
                raise ValueError('Same-format request quality changed')
            for scope in ('main', 'cold'):
                quality[combo, rid, scope] = metric['results'][scope]
                request_rows.append({'combo': combo, 'request_id': rid, 'scope': scope,
                                     **metric['results'][scope]})
            if len(metric['layers']) != 50:
                raise ValueError('All 25 targets, main and cold, must be reported')
            layer_rows.extend(dict(row, combo=combo, value_bits=vb, key_bits=kb)
                              for row in metric['layers'])

        values, token, commit, request_wall = [], [], [], {}
        rss, pss, hwm, workspace, per_layer = [], [], [], [], {l: [] for l in range(2, 27)}
        for rnd in range(3):
            d = root / 'benchmark' / combo / str(rnd)
            seal = _checked(d / 'complete.json', benchmark['receipts'][f'{combo}/{rnd}'])
            if (not seal.get('passed') or seal.get('identity') != identity
                    or seal.get('requests') != 5 or len(seal.get('request_receipts', {})) != 5):
                raise ValueError('Every timing group needs five complete requests')
            current_ids = set(seal['request_receipts'])
            if timing_ids is None:
                timing_ids = current_ids
            elif timing_ids != current_ids:
                raise ValueError('Timing request identities differ across methods or rounds')
            setup.append({'combo': combo, 'round': rnd, 'build_ms': seal['build_ms'],
                          'warmup_ms': seal['warmup_ms']})
            for rid, expected_sha in sorted(seal['request_receipts'].items()):
                f = d / rid.replace(':', '_')
                proof = _checked(f / 'complete.json', expected_sha)
                if (not proof.get('passed') or proof.get('identity') != identity
                        or sha_file(f / 'timing.npz') != proof.get('timing_sha256')):
                    raise ValueError('Timing request or NPZ changed')
                with np.load(f / 'timing.npz') as z:
                    events, tokens = z['events'], z['tokens']
                if (events.shape != (1600, 3) or tokens.shape != (64, 3)
                        or not np.isfinite(events).all() or not np.isfinite(tokens).all()
                        or (events < 0).any() or (tokens < 0).any()
                        or not np.equal(tokens[:, 2], 25).all()):
                    raise ValueError('Timing event grid or values differ')
                event_mean = float(events[:, 0].mean())
                token_mean = float(tokens[:, 0].mean() / 1000)
                commit_mean = float(tokens[:, 1].mean() / 1000)
                wall = proof.get('predictor_replay_wall_ms', proof.get('prediction_replay_wall_ms'))
                if type(wall) not in (int, float) or not np.isfinite(wall) or wall < 0:
                    raise ValueError('Measured CPU replay wall time is missing')
                cpu = proof['CPU_after']
                row = {'combo': combo, 'request_id': rid, 'round': rnd,
                       'prediction_mean_us': event_mean,
                       'prediction_p50_us': float(np.quantile(events[:, 0], .5)),
                       'prediction_p95_us': float(np.quantile(events[:, 0], .95)),
                       'token_mean_ms': token_mean, 'commit_mean_ms': commit_mean,
                       'predictor_replay_wall_ms': wall, 'workspace_bytes': proof['workspace_bytes'],
                       'CPU_RSS_bytes': cpu.get('VmRSS_bytes'), 'CPU_PSS_bytes': cpu.get('Pss_bytes'),
                       'CPU_high_water_RSS_bytes': cpu.get('VmHWM_bytes')}
                timing_rows.append(row)
                timing_by_request.setdefault((combo, rid), []).append(row)
                values.extend(events[:, 0].tolist())
                token.extend((tokens[:, 0] / 1000).tolist())
                commit.extend((tokens[:, 1] / 1000).tolist())
                request_wall.setdefault(rid, []).append(wall)
                rss.append(cpu.get('VmRSS_bytes'));pss.append(cpu.get('Pss_bytes'))
                hwm.append(cpu.get('VmHWM_bytes'));workspace.append(proof['workspace_bytes'])
                for i, event in enumerate(events):
                    layer = i % 25 + 2
                    per_layer[layer].append(float(event[0]))
                    timing_events.append({'combo': combo, 'request_id': rid, 'round': rnd,
                                          'decode_step': i // 25, 'target_layer': layer,
                                          'CPU_ready_us': float(event[0]),
                                          'raw_candidates': int(event[1]), 'valid_candidates': int(event[2])})
        for layer, samples in per_layer.items():
            timing_layers.append({'combo': combo, 'target_layer': layer, 'events': len(samples),
                                  'prediction_mean_us': statistics.mean(samples),
                                  'prediction_p50_us': float(np.quantile(samples, .5)),
                                  'prediction_p95_us': float(np.quantile(samples, .95))})
        summaries[combo] = {'combo': combo, 'value_bits': vb, 'key_bits': kb,
                            'key_conversion': 'direct FP32' if kb == 32 else 'hardware F16C FP16 to FP32',
                            'main': part['results']['main'], 'cold': part['results']['cold'],
                            'storage': part['storage'], 'equivalence_to_old_format': True,
                            'prediction_mean_us': statistics.mean(values),
                            'prediction_p50_us': float(np.quantile(values, .5)),
                            'prediction_p95_us': float(np.quantile(values, .95)),
                            'token_mean_ms': statistics.mean(token), 'commit_mean_ms': statistics.mean(commit),
                            'request_replay_mean_ms': statistics.mean(statistics.mean(v) for v in request_wall.values()),
                            'request_replay_ms': {r: statistics.mean(v) for r, v in request_wall.items()},
                            'native_workspace_peak_bytes': max(workspace),
                            'CPU_RSS_mean_bytes': _mean_present(rss), 'CPU_PSS_mean_bytes': _mean_present(pss),
                            'CPU_high_water_RSS_peak_bytes': _max_present(hwm)}

    left, right = 'v8_k16', 'v8_k32'
    paired = []
    for scope in ('main', 'cold'):
        for metric in ('recall_at6', 'exact_set_rate', 'fallback_rate'):
            delta = [quality[left, rid, scope][metric] - quality[right, rid, scope][metric]
                     for rid in sorted(accuracy_ids)]
            bounds = ci(delta)
            paired.append({'left': left, 'right': right, 'scope': scope, 'metric': metric,
                           'requests': 50, 'delta': statistics.mean(delta),
                           'ci_low': bounds[0], 'ci_high': bounds[1]})
    for metric in ('prediction_mean_us', 'token_mean_ms', 'commit_mean_ms', 'predictor_replay_wall_ms'):
        request_averages = {combo: {rid: statistics.mean(row[metric] for row in timing_by_request[combo, rid])
                                   for rid in timing_ids} for combo in (left, right)}
        delta = [request_averages[left][rid] - request_averages[right][rid] for rid in sorted(timing_ids)]
        bounds = ci(delta)
        paired.append({'left': left, 'right': right, 'scope': 'same_round_replay', 'metric': metric,
                       'requests': 5, 'delta': statistics.mean(delta), 'ci_low': bounds[0], 'ci_high': bounds[1],
                       'delta_percent_of_reference_mean': 100 * statistics.mean(delta) /
                           statistics.mean(request_averages[right].values())})

    quality_layers = []
    for combo in sorted(expected_combos):
        for scope in ('main', 'cold'):
            for layer in range(2, 27):
                selected = [r for r in layer_rows if r['combo'] == combo and r['scope'] == scope
                            and r['target_layer'] == layer]
                if len(selected) != 50 or len({r['request_id'] for r in selected}) != 50:
                    raise ValueError('Layer quality must include each of fifty requests once')
                metric_names = quality[combo, sorted(accuracy_ids)[0], scope]
                quality_layers.append({'combo': combo, 'scope': scope, 'target_layer': layer, 'requests': 50,
                                       **{name: statistics.mean(r[name] for r in selected) for name in metric_names}})

    prepare = read_json(root / 'prepare.json')
    microbenchmark = prepare.get('decode_microbenchmark')
    out = root / 'report'
    main.space(16 << 20)
    out.mkdir(parents=True, exist_ok=True)
    summary_rows = [{k: v for k, v in s.items() if k not in ('main', 'cold', 'storage', 'request_replay_ms')}
                    | s['main'] | s['storage'] for s in summaries.values()]
    outputs = []
    for name, data in (('summary.csv', summary_rows), ('quality_by_request.csv', request_rows),
                       ('quality_by_layer_request.csv', layer_rows), ('quality_by_layer.csv', quality_layers),
                       ('paired_differences.csv', paired), ('timing_by_request.csv', timing_rows),
                       ('timing_events.csv', timing_events), ('timing_by_layer.csv', timing_layers), ('setup.csv', setup)):
        _csv(out / name, data);outputs.append(name)
    if microbenchmark is not None:
        atomic_json(out / 'decode_microbenchmark.json', microbenchmark)
        outputs.append('decode_microbenchmark.json')
    result = {'passed': True, 'complete': True, 'identity': identity,
              'config_sha256': sha_file(root / 'run_config.json'), 'prepare_sha256': sha_file(root / 'prepare.json'),
              'accuracy_sha256': sha_file(root / 'accuracy/complete.json'),
              'benchmark_sha256': sha_file(root / 'benchmark/complete.json'),
              'combinations': summaries, 'paired': paired, 'equivalence_to_old_format': numerical,
              'old_precision_config_sha256': sha_file(OLD_ROOT / 'run_config.json'),
              'old_precision_accuracy_sha256': sha_file(OLD_ROOT / 'accuracy/complete.json'),
              'accuracy_requests': 50, 'events_per_config': 80000, 'main_events_per_config': 78750,
              'cold_events_per_config': 1250, 'benchmark_requests': 5, 'rounds': 3,
              'actual_benchmark_runs': 30, 'decode_microbenchmark': microbenchmark,
              'scope': 'CPU predictor replay only; no new generation, GPU, expert transport or real decode timing.',
              'timing_boundary': 'Event wall includes true branch reading/reconstruction, query processing, key decode/search, values, gamma/Gate, CPU IDs and online key staging. Token wall additionally includes commit and online value compression.',
              'memory_scope': 'Packed offline history includes scales/factors/status, not total process memory. RSS/PSS, request buffers and decoding workspace are separate.',
              'at': now()}
    atomic_json(out / 'summary.json', result);outputs.append('summary.json')
    lines = ['# FP16硬件解码与FP32键：同轮CPU回放对照', '',
             '两组均为8位历史a/m、提前一层联合检索、gamma-only Top6；50条GSM8K，目标层2–26。主集78,750事件，首decode的1,250事件单列。',
             'FP16键通过硬件F16C转换到复用的FP32工作区，然后执行原归一化因子乘法与同一BLAS检索。FP32组直接检索原键。两组各自对旧同格式80,000个事件逐项核对候选、回退、BF16状态SHA、预测ID和真实ID，全部一致。', '',
             '| a/m / 键 | 主集Recall@6 | 完整命中 | CPU均值/P50/P95 μs | Token总/commit ms | 请求回放 ms | 数值历史 MB | 解码工作区 MB | RSS/PSS MB |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for vb, kb in main.COMBINATIONS:
        s = summaries[main.combo_name(vb, kb)];m = s['main']
        rss_text = '未测' if s['CPU_RSS_mean_bytes'] is None else f"{s['CPU_RSS_mean_bytes']/1e6:.2f}"
        pss_text = '未测' if s['CPU_PSS_mean_bytes'] is None else f"{s['CPU_PSS_mean_bytes']/1e6:.2f}"
        lines.append(f"| {vb}/{kb} | {100*m['recall_at6']:.5f}% | {100*m['exact_set_rate']:.5f}% | "
                     f"{s['prediction_mean_us']:.3f}/{s['prediction_p50_us']:.3f}/{s['prediction_p95_us']:.3f} | "
                     f"{s['token_mean_ms']:.4f}/{s['commit_mean_ms']:.4f} | {s['request_replay_mean_ms']:.3f} | "
                     f"{s['storage']['offline_history_bytes']/1e6:.3f} | {s['native_workspace_peak_bytes']/1e6:.3f} | {rss_text}/{pss_text} |")
    lines += ['', '| FP16硬件−FP32 | 差值 | 请求级95%区间 |', '|---|---:|---:|']
    for item in paired:
        if item['scope'] == 'cold':
            continue
        factor = 100 if item['scope'] == 'main' else 1
        unit = '百分点' if item['scope'] == 'main' else ('μs' if item['metric'].endswith('_us') else 'ms')
        lines.append(f"| {item['metric']} | {item['delta']*factor:+.6f} {unit} | "
                     f"[{item['ci_low']*factor:+.6f}, {item['ci_high']*factor:+.6f}] |")
    lines += ['', '准确率先在请求内按层平均，再请求等权；计时先请求内平均三轮，再五请求等权。差值区间为seed17、2,000次请求级配对bootstrap，质量50题，耗时5题；历史库重叠下的区间只描述当前数据条件。',
              '上述单次时间为完整CPU预测事件，不是键转换或纯检索分项。在线键编码在事件内；Token完整提交、在线value压缩与维护在Token墙钟内。P50/P95来自各组完整24,000事件，未把未来Token批量查询当单事件时延。',
              '本轮仅比较CPU回放，不含GPU模型推进、D2H、专家H2D或缓存调度，不能据此声称真实端到端加速。历史约719/273 μs仅为旧实现资料，不用于本轮加速率。',
              '容量是压缩历史数组字节，包含FP32尺度/归一化因子和packed状态；不等于RSS/PSS。旧BF16审计轨迹与原模型保留，CPU运行库、分配器驻留、当前请求及临时解码区另计。']
    lines += ['', '独立解码微基准：' + ('prepare.json未提供，标为未测。' if microbenchmark is None else
                                       '采用prepare.json中的独立收据，原样保存在summary.json/decode_microbenchmark；不以完整预测差值冒充解码时间。')]
    if microbenchmark is not None:
        lines += ['', '```json', json.dumps(microbenchmark, ensure_ascii=False, indent=2), '```']
    (out / 'summary.md').write_text('\n'.join(lines) + '\n');outputs.append('summary.md')
    atomic_json(out / 'publication.json', {'passed': True, 'identity': identity,
                'outputs': {name: sha_file(out / name) for name in outputs}, 'at': now()})
    return result
