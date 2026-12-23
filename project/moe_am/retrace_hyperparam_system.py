"""Matched 428-slot timing for prefetch width and rank-six admission."""

from collections import Counter
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_token_cache_runtime as runtime
from . import wildchat1600_runtime as live
from .common import atomic_json, digest, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .deepseek_shifted_groups import Layout
from .retrace_hyperparams import (ENTRY, EXECUTION, GPU_CASES, ROOT, TIMING_REQUESTS, VALIDATION,
                                  budget, progress, queue, stream)


@dataclass(frozen=True)
class TimingLayout(Layout):
    widths: tuple = ()

    @property
    def caps(self):
        return self.widths


def directory(family, method):
    if family != 'deepseek':
        raise ValueError('This timing sweep uses the DeepSeek rank-six scheduler')
    return ROOT / 'system' / method


def cohort():
    rows, _ = stream()
    return rows, dict(rows_sha256=sha_file(VALIDATION), order_sha256=queue.order_sha256([r['id'] for r in rows]))


def workspace():
    return patch.multiple(queue, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, COUNT=TIMING_REQUESTS,
                          directory=directory, cohort=cohort, budget=budget)


class Requests(live.Requests):
    def progress(self, phase):
        progress(phase, arm=self.method, completed=self.index, total=len(self.rows))

    def save(self, item, stats):
        from shutil import disk_usage

        self.guard()
        row = self.rows[self.index]
        steps = item['decode_steps']
        demand, prefetch = (stats[f'decode_{kind}_copies'] for kind in ('demand', 'prefetch'))
        payload = self.cfg['expert_slot_bytes'] // self.cfg['expert_slots']
        times = {key: item[key] for key in ('prefill_ms', 'ttft_ms', 'decode_ms', 'tpot_ms', 'request_ms', 'drain_ms')}
        if (item['id'] != row['id'] or item['category'] != row['category']
                or item['input_ids_sha256'] != row['input_ids_sha256']
                or len(item['generated_ids']) != steps + 1 or not 0 <= steps < self.cfg['max_new_tokens']
                or len(stats['native_ids']) != steps or stats['decode_copy_bytes'] != (demand + prefetch) * payload
                or any(not isfinite(v) or v < 0 for k, v in times.items()
                       if steps or k not in ('decode_ms', 'tpot_ms'))):
            raise ValueError('Invalid input, output or physical copy accounting in schedule sweep')
        record = dict(index=self.index, binding=self.job['binding'], id=row['id'], category=row['category'],
                      source_input_sha256=row['input_ids_sha256'], attempt=self.job['attempt_nonce'],
                      native_sha256=digest(stats['native_ids']), forecast_sha256=digest(stats['ranked_ids']),
                      generated_ids=item['generated_ids'], stop_reason=item['stop_reason'], decode_steps=steps,
                      **times, decode_demand_copies=demand, decode_prefetch_copies=prefetch,
                      prefill_demand_copies=stats['prefill_demand_copies'],
                      decode_copy_bytes=stats['decode_copy_bytes'], decode_total_copies=demand+prefetch,
                      **{key: stats[key] for key in ('recall', 'exact', 'forecast_events', 'on_time_forecasts',
                                                   'probability_evictions', 'rank6_by_layer')})
        record['request_ms'] += times['drain_ms']
        path = self.folder / 'requests' / f'{self.index:04d}.json'
        if self.method != 'score20':
            baseline = read_json(self.folder.with_name('score20') / 'requests' / path.name)
            keys = ('id', 'source_input_sha256', 'native_sha256', 'generated_ids', 'stop_reason',
                    'decode_steps', 'forecast_sha256')
            if any(record[key] != baseline[key] for key in keys):
                raise ValueError(f'The scheduler changed native output or predicted rankings at {path}')
        if path.exists() or disk_usage(ROOT).free < (20 << 30) + (1 << 20):
            raise RuntimeError(f'Cannot safely commit timing request {path}')
        atomic_json(path, record)
        self.index += 1
        if self.index == 1 or self.index % 10 == 0:
            self.progress('measuring')
            print(f'{self.method} {self.index}/{len(self.rows)}', flush=True)


def smoke(run, engine, measure):
    from .finemoe_prefill_overlap import audit_prefill

    compare = audit_prefill(measure)
    observed = []
    for row in run.rows[:2]:
        run.guard()
        out = compare(engine, row, 9)
        stats = engine.summarize(out['decode_steps'])
        if (out['id'] != row['id'] or out['input_ids_sha256'] != row['input_ids_sha256']
                or out['decode_steps'] != 8 or len(stats['native_ids']) != 8):
            raise ValueError('Expected two eight-decode smoke requests')
        observed.append(dict(id=out['id'], input_ids_sha256=out['input_ids_sha256'],
                             generated_ids=out['generated_ids'], stop_reason=out['stop_reason'],
                             native_sha256=digest(stats['native_ids']), forecast_sha256=digest(stats['ranked_ids']),
                             gate=out['prefill_gate_sha256'], mlp=out['prefill_moe_sha256']))
    path = run.folder / 'smoke.json'
    reference = run.folder.with_name('score20') / path.name
    if (reference.exists() and read_json(reference) != observed
            or path.exists() and read_json(path) != observed):
        raise ValueError('A prefetch parameter changed the smoke outputs')
    atomic_json(run.attempt / 'smoke.json', observed)
    atomic_json(path, observed)
    engine.cache.clear()
    scheduler = engine.predictor
    scheduler.model = type(scheduler.model)(run.cfg['rank6_score'], {})


def build_engine(run, lifetime):
    from . import deepseek_oneahead_groups_80 as one
    from . import shifted_rank6_score_13g_80 as rank6

    cfg = run.cfg
    groups = tuple((g['source'], tuple(g['targets'])) for g in cfg['groups'])
    layout = TimingLayout(groups, tuple(cfg['caps']))
    if (layout.groups != one.PLAN.groups or len(layout.caps) != 26
            or any(width not in (5, 6) for width in layout.caps)
            or any(width == 5 for i, width in enumerate(layout.caps, 1) if i in cfg['rank6_layers'])
            or cfg['token_local_weights'] or cfg['fine_records'] != 64 or cfg['coarse_records'] != 384):
        raise ValueError('The scheduler case changed cache residency, prediction or library capacity')
    # Keep the plan and rank-six layer set installed through the worker drain.
    lifetime.enter_context(patch.object(one, 'PLAN', layout))
    lifetime.enter_context(patch.object(rank6, 'LAYERS', tuple(cfg['rank6_layers'])))
    return rebind(runtime.run_engine, smoke=smoke)(run, lifetime, budget)


engine = rebind(live.engine, Requests=Requests, deep_engine=build_engine)
worker = _derive(live.worker, (
    ("    atomic_json(run.folder / 'measurement.json', dict(",
     "    files['smoke.json'] = sha_file(run.folder / 'smoke.json')\n"
     "    atomic_json(run.folder / 'measurement.json', dict("),
), Requests=Requests)


def execute(action, job):
    if job is None:
        raise ValueError('Missing guarded experiment job')
    with workspace():
        (worker if action == 'worker' else engine)(job)


def timing_rows(method, rows):
    folder = directory('deepseek', method)
    owner_path = ROOT / 'owners' / f'schedule-{method}.json'
    proof_path = folder / 'measurement.json'
    if not owner_path.exists():
        return None
    owner, proof = read_json(owner_path), read_json(proof_path)
    cfg = read_json(folder / 'config.json')
    attempt = Path(owner['attempt'])
    if (owner['sha256'] != sha_file(proof_path) or owner['terminal_sha256'] != sha_file(attempt/'terminal.json')
            or owner['release_sha256'] != sha_file(attempt/'release.json') or not queue.usable(attempt, True)
            or not proof['passed'] or proof['requests'] != len(rows) or proof['binding'] != digest(cfg)
            or proof['peak_sample_bytes'] > cfg['gpu_sample_bytes']):
        raise ValueError(f'Invalid timing receipt for {method}')
    queue.checked_outputs(folder, proof['files'])
    records = queue.completed_rows(folder, rows, proof['binding'])
    if len(records) != len(rows):
        raise ValueError(f'Timing request count differs for {method}')
    for r in records:
        r['decode_ms_per_token'] = r['decode_ms']/r['decode_steps'] if r['decode_steps'] else None
    return records, proof


def report_results():
    from .paper1600_report import paired_system

    output = ROOT / 'report'
    rows, _ = stream()
    results = {a: measurement for a in GPU_CASES if (measurement := timing_rows(a, rows)) is not None}
    timing, paired, replay = {}, {}, {}
    fields = ('prefill_ms', 'ttft_ms', 'decode_ms_per_token', 'tpot_ms', 'request_ms', 'drain_ms',
              'decode_demand_copies', 'decode_prefetch_copies', 'decode_total_copies',
              'decode_copy_bytes', 'recall', 'exact')
    for arm, (records, proof) in results.items():
        means = {}
        for field in fields:
            values = [r[field] for r in records if r[field] is not None]
            means[field] = fmean(values) if values else None
        events = Counter()
        for row in records:
            for r in row['rank6_by_layer'].values():
                events.update(r)
        timing[arm] = dict(**means, requests=len(records), rank6=dict(events),
                           peak_sample_bytes=proof['peak_sample_bytes'], segments=len(proof['segments']))
        control = 'static_mixed' if arm in ('static5', 'static6') else 'score20'
        if arm != control and control in results:
            paired[arm] = dict(control=control, **{
                field: paired_system(results[control][0], records, field, block_size=1)
                for field in ('decode_ms_per_token', 'request_ms', 'decode_total_copies')})

    lines = ['# ReTrace 超参数对照', '',
             '各组每次只改表中指定的参数。DeepSeek 回放使用原 WildChat 开发 80 题。'
             'Qwen 回放使用原 GSM8K 50 条轨迹，沿用十折和折内请求顺序。'
             '主召回统计逐目标层并排除首个 decode，首步另列。'
             'CPU 回放时间包含真实历史提交，DeepSeek 不含事后评分，Qwen 含回放内评分。', '']
    files = []
    for model in ('deepseek', 'qwen'):
        folder = ROOT / 'replay' / model
        if not (folder / 'complete.json').exists():
            continue
        receipt = read_json(folder / 'complete.json')
        queue.checked_outputs(folder, receipt['files'])
        replay[model] = metrics = read_json(folder / 'metrics.json')
        files += [folder / 'complete.json', folder / 'metrics.json']
        lines.extend((f'## {model} 离线回放', '',
                      '| 变量 | 设置 | 组数 | Recall % | 完整命中 % | 首步 Recall % | CPU ms/Token |',
                      '|---|---|---:|---:|---:|---:|---:|'))
        for arm, stats in metrics.items():
            case = stats['case']
            lines.append(f"| {case['axis']} | {arm} | {len(case['groups'])} | {stats['recall']:.3f} | "
                         f"{stats['exact']:.3f} | {stats['cold_recall']:.3f} | {stats['cpu_ms_per_token']:.3f} |")
        lines.append('')
    labels = dict(static5='全层固定 5', static6='全层固定 6', static_mixed='保留混合 5/6 且无动态准入',
                  score10='混合 5/6，0.10 ms', score20='混合 5/6，0.20 ms', score30='混合 5/6，0.30 ms')
    lines += ['## DeepSeek 真实 decode', '',
              '每组同序运行 80 道开发题。13 GB、428 个分层专家槽、跨 Token 复用、'
              '概率换出、组边界、历史库及真实路由保持一致。时延采用整段 decode 墙钟。', '',
              '| 设置 | 完成请求 | Decode ms/Token | TPOT ms | TTFT ms | 请求秒 | 按需／预取复制每题 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for arm, m in timing.items():
        lines.append(f"| {labels[arm]} | {m['requests']} | {m['decode_ms_per_token']:.3f} | {m['tpot_ms']:.3f} | "
                     f"{m['ttft_ms']:.3f} | {m['request_ms']/1000:.3f} | "
                     f"{m['decode_demand_copies']:.1f}／{m['decode_prefetch_copies']:.1f} |")
        files.extend((ROOT / 'owners' / f'schedule-{arm}.json', directory('deepseek', arm) / 'measurement.json'))
    lines += ['', '配对表使用相同请求。宽度对照以固定混合 5/6 为参照，阈值对照以 0.20 ms 为参照。', '',
              '| 方案 | 参照 | Decode 差值 ms/Token | 95% 区间 |',
              '|---|---|---:|---:|']
    for arm, p in paired.items():
        d = p['decode_ms_per_token']
        lines.append(f"| {labels[arm]} | {labels[p['control']]} | {d['difference']:+.3f} | "
                     f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] |")
    budget(8 << 20)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'metrics.json', dict(timing=timing, paired=paired, replay=replay))
    temp = output / 'summary.tmp'
    temp.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    temp.replace(output / 'summary.md')
    files += [output / 'summary.md', output / 'metrics.json', ROOT / 'config.json', ROOT / 'REPRODUCE.txt']
    return {str(path.relative_to(ROOT)): sha_file(path) for path in files}
