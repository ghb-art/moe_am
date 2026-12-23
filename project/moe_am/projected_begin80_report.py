"""Pair formal and separately instrumented 6544 timing on the same 80 WildChat requests."""
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import fmean

from .cache_followup_live import require, write_csv
from .common import atomic_json, read_json, sha_file
from .paired_residual_6544_report import quality
from .paired_residual_live import NATIVE
from .projected_progress_report import paired_range, request_draws
from .warm_block_handoff_bench import read_cell

LABELS = {'lru': '按需 LRU', 'new6544': '原版 6544', 'deferred_begin': '合并通知 6544'}
PAIRS = (('deferred_begin', 'new6544'), ('deferred_begin', 'lru'), ('new6544', 'lru'))
FORECAST = ('anchor_metadata_sha256', 'prediction_sha256', 'forecast_sha256')
QUALITY_COUNTS = tuple(f'h{h}_{field}' for h in range(1, 5)
                       for field in ('main_events', 'top6_hits', 'top6_exact', 'prefix_hits', 'offered_main'))
QUIET = ('decode_ms_per_token', 'request_ms', 'prefill_ms', 'tail_drain_ms', 'demand_copies', 'prefetch_copies')
OPENING = ('root_to_dense_ms', 'root_to_dense_ffn_ms', 'previous_root_exit_to_root_ms',
           'previous_root_exit_to_dense_ms')


def checked_opening(folder, index, steps, files):
    def samples(prefix, count):
        name = f'{prefix}{index}.json'
        require(name in files, f'Unsealed diagnostic file {folder/name}')
        values = read_json(folder/name)
        require(len(values) == count and all(len(row) == 2 and all(isfinite(v) for v in row)
                                             and 0 <= row[0] <= row[1] for row in values),
                f'Invalid model-stream intervals {folder/name}')
        return [fmean(v[column] for v in values) if values else None for column in range(2)]
    opened = samples('opening', steps)
    adjacent = samples('adjacent', steps - 1)
    return dict(zip(OPENING, opened + adjacent, strict=True))


def request_row(item, phase, method):
    steps = int(item['decode_steps'])
    result = dict(phase=phase, method=method, index=int(item['index']), request_id=item['id'],
                  category=item['category'], steps=steps)
    result.update({k: None for k in (*QUIET, *OPENING, 'recall_at_6', 'exact_top6', 'offered_coverage')})
    if phase == 'quiet':
        result.update(decode_ms_per_token=float(item['decode_ms'])/steps, request_ms=float(item['request_ms']),
                      prefill_ms=float(item['prefill_ms']), tail_drain_ms=float(item['tail_drain_ms']),
                      demand_copies=int(item['decode_demand_copies']), prefetch_copies=int(item['decode_prefetch_copies']))
    if method != 'lru':
        values = quality(item, range(1, 5))
        require(values.pop('events') == 25 * (steps-1), 'Wrong main-event count in 6544 stream')
        result.update(values)
    return result


def report(root, cfg):
    root = Path(root)
    methods = tuple(LABELS)
    stages = ('quiet', 'diagnostic')
    ordered = {}
    raw = {}
    evidence = {}
    rows = []
    for run, phase in enumerate(stages):
        for method in methods:
            receipt, items = read_cell(root/'full', cfg, run, method, 80)
            folder = root/'full'/f'r{run}'/method
            evidence[str(folder.relative_to(root))] = sha_file(folder/'complete.json')
            raw[phase, method] = items
            ordered[phase, method] = []
            for i, item in enumerate(items):
                row = request_row(item, phase, method)
                if phase == 'diagnostic':
                    row.update(checked_opening(folder, i, row['steps'], receipt['files']))
                ordered[phase, method].append(row)
                rows.append(row)

    categories = [row['category'] for row in raw['quiet', 'lru']]
    strata = Counter(categories)
    require(len(strata) == 8 and set(strata.values()) == {10}, 'Expected 10 prompts per category')
    native = raw['quiet', 'lru']
    predicted = raw['quiet', 'new6544']
    for i in range(80):
        for phase in stages:
            for method in methods:
                item = raw[phase, method][i]
                require(all(item[k] == native[i][k] for k in NATIVE),
                        f'Generation, native routing or prompt mismatch at {phase}/{method}/{i}')
                if method != 'lru':
                    require(all(item[k] and item[k] == predicted[i][k] for k in (*FORECAST, *QUALITY_COUNTS)),
                            f'6544 prediction or accuracy mismatch at {phase}/{method}/{i}')

    draws = request_draws(categories)
    system, paired = [], []
    for method in methods:
        summary = dict(method=method, requests=len(native), steps=sum(int(x['decode_steps']) for x in native))
        for metrics, phase in ((QUIET, 'quiet'), (OPENING, 'diagnostic'),
                               (('recall_at_6', 'exact_top6', 'offered_coverage'), 'quiet')):
            for key in metrics:
                values = [row[key] for row in ordered[phase, method] if row[key] is not None]
                summary[key] = fmean(values) if values else None
        system.append(summary)
    for phase, fields in zip(stages, (QUIET, OPENING), strict=True):
        for treatment, control in PAIRS:
            for key in fields:
                values = [x[key] - y[key] for x, y in zip(ordered[phase, treatment], ordered[phase, control],
                                                           strict=True)]
                low, high = paired_range(values, draws)
                paired.append(dict(phase=phase, candidate=treatment, control=control, metric=key,
                                   requests=len(values), mean_difference=fmean(values), lower95=low, upper95=high))

    path = root/'report'
    path.mkdir(exist_ok=True)
    by_method = {row['method']: row for row in system}
    lines = ['# WildChat 80 题的 6544 首次唤醒对照', '',
             '三个方法使用相同的 80 题暖缓存请求顺序，每组实测 5,093 个 decode 步。原版在 Token 开头发一条开始消息，'
             '合并版将其与第 0 层首批真实输入一并交给同一 CPU 线程。', '',
             '| 方法 | 完整 decode ms/Token | 完整请求 ms | 进入模型至第 0 层 ms | 上个 Token 退出模型至本步进入第 0 层 ms |',
             '|---|---:|---:|---:|---:|']
    for method, item in by_method.items():
        lines.append(f"| {LABELS[method]} | {item['decode_ms_per_token']:.3f} | {item['request_ms']:.2f} | "
                     f"{item['root_to_dense_ms']:.3f} | {item['previous_root_exit_to_dense_ms']:.3f} |")
    lines += ['', '前两项取无逐层探针的正式轮，后两项取单独的模型流 CUDA events 诊断轮。'
              '跨 Token 一栏只包含同一请求内的 5,013 对相邻步。各指标先在请求内平均，再对请求等权。', '',
              '| 配对差值 | 完整 decode ms/Token［95% 区间］ | 完整请求 ms［95% 区间］ | '
              '进入模型至第 0 层 ms［95% 区间］ | 跨 Token 至第 0 层 ms［95% 区间］ |',
              '|---|---:|---:|---:|---:|']
    for a, b in PAIRS:
        diffs = {d['metric']: d for d in paired if (d['candidate'], d['control']) == (a, b)}
        formatted = [f"{x['mean_difference']:+.3f} [{x['lower95']:+.3f}, {x['upper95']:+.3f}]"
                     for x in (diffs[k] for k in ('decode_ms_per_token', 'request_ms', 'root_to_dense_ms',
                                                  'previous_root_exit_to_dense_ms'))]
        lines.append(f"| {LABELS[a]} 减 {LABELS[b]} | " + ' | '.join(formatted) + ' |')
    item = by_method['deferred_begin']
    lines += ['', '负差值表示用时缩短。区间对八类请求分别整题配对重采样 2,000 次，seed 17；'
              '每组无探针正式运行一轮，区间仅描述这批题，不包含重启进程或改换组别执行次序后的波动。', '',
              f"三组的生成 ID、停止原因和原生专家选择逐请求一致。两种 6544 的历史匹配与预测 ID 摘要逐请求相同。"
              f"排除首 decode 后，两个预测组的 Recall@6 均为 {item['recall_at_6']:.2%}，"
              f"完整 Top-6 集合命中率均为 {item['exact_top6']:.2%}。"]
    write_csv(path/'requests.csv', rows)
    write_csv(path/'system.csv', system)
    write_csv(path/'paired.csv', paired)
    (path/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf8')
    atomic_json(path/'provenance.json', dict(
        stages=dict(quiet=0, diagnostic=1), cell_receipt_sha256=evidence, config_sha256=sha_file(root/'config.json'),
        paired_requests=80, steps_per_arm=system[0]['steps'], adjacent_pairs_per_arm=system[0]['steps']-80,
        strata=dict(strata), bootstrap_seed=17, bootstrap_draws=2000,
        native_fields=list(NATIVE), prediction_fields=list(FORECAST), quality_count_fields=list(QUALITY_COUNTS)))
    return {name: sha_file(path/name) for name in ('summary.md', 'requests.csv', 'system.csv', 'paired.csv',
                                                  'provenance.json')}
