"""Test two individual delivery changes on the original shifted eight groups."""

import argparse
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path
from statistics import fmean, median
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_shifted_readback_packed_80 as frozen
from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, read_json, sha_file
from .grouped_budget_compare import verify_native
from .residual_anchor_report import paired


phase = frozen.latest.phase
runtime = frozen.latest.runtime
trial = frozen.trial
ROOT = frozen.ROOT.with_name('deepseek_shifted_selective_13g_80_v1')
EXECUTION = frozen.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.deepseek_shifted_selective_80'
UNIT = 'moe-deepseek-shifted-selective-13g-80-v1'
STAGE = 'shifted-selective-80'
BASELINE = 'shifted'
METHODS = (BASELINE, 'readback_handoff', 'packed_history')
ORDERS = (METHODS,)
LABELS = dict(shifted='修改前的新八组', readback_handoff='仅延后交接',
              packed_history='仅合并历史回传')
SOURCES = (*frozen.SOURCES, Path(__file__))
budget = frozen.rebind(frozen.budget, ROOT=ROOT, EXECUTION=EXECUTION)
publish = frozen.rebind(frozen.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration():
    previous, previous_sha = frozen.accepted(frozen.ROOT, 'shifted-readback-packed-80')
    original, original_sha = frozen.accepted(trial.ROOT, 'shifted-groups-13g-80')
    keys = ('ids', 'smoke_ids', 'predictor', 'native_sha256', 'shifted_groups', 'shifted_caps',
            'full_ids', 'expert_slots', 'gpu_sample_bytes', 'allocator_bytes',
            'window', 'max_speculative_inflight')
    if len(original['ids']) != 80 or any(previous[k] != original[k] for k in keys):
        raise ValueError('The original eight-group workload or cache differs')
    checked_outputs(Path(__file__).parent, previous['sources'])
    return dict(previous, methods=list(METHODS), orders=[list(METHODS)],
                sources={**previous['sources'], Path(__file__).name: sha_file(Path(__file__))},
                prior_combined_measurement_sha256=previous_sha,
                original_measurement_sha256=original_sha,
                changes={BASELINE: [], 'readback_handoff': ['readback_handoff'],
                         'packed_history': ['packed_history']},
                measurement_notes=[
                    'All arms retain the original eight groups, 256 expert slots, and residual model.',
                    'The packing arm retains the original pre-norm group handoff and scoring order.',
                    'Each arm resets stream state at the start and then follows the same 80 requests.',
                    'Formal timing is unprobed, with separate two-request diagnostics.',
                ])


def measure_delivery(method, ctx, components, record, metadata, *, maximum, buffers,
                     predictor, smoke, probe=None):
    pool, _ = buffers
    capture = runtime.capture_base(pool)
    with ExitStack() as stack:
        if method == 'readback_handoff':
            capture = stack.enter_context(runtime.readback_handoff(capture))
        elif method == 'packed_history':
            if not hasattr(pool, 'history_pack_slot'):
                pool.history_pack_slot = ctx.torch.empty(
                    (54, 2048), dtype=ctx.torch.bfloat16, device=ctx.model_stream.device)
            capture = runtime.packed_capture(capture, pool.history_pack_slot)
        elif method != BASELINE:
            raise ValueError(f'Unknown eight-group delivery method: {method}')
        if probe is not None:
            capture = probe.capture_class(capture, False)
        stack.enter_context(patch.object(pool, 'shifted_capture', capture))
        return trial.shifted.measure(ctx, components, record, metadata, maximum=maximum,
                                     buffers=buffers, predictor=predictor, smoke=smoke)


measure = frozen.rebind(phase.measure, runtime=SimpleNamespace(measure=measure_delivery))


def verify_reference(item, part, index):
    old = read_json(frozen.ROOT/part/runtime.READBACK_PACKED/f'{index:03d}.json')
    verify_native(item, old)
    for name in ('forecast_order_sha256', 'history_sha256', 'layers', 'input_d2h_bytes'):
        if item[name] != old[name]:
            raise ValueError(f'{item["method"]} changed {name} for {item["id"]}')


def worker(job):
    factory = frozen.rebind(phase.worker_source, ROOT=ROOT, METHODS=METHODS, ORDERS=ORDERS,
                            budget=budget, measure=measure, verify_reference=verify_reference)
    factory()(job)


def report(root, cfg):
    receipt = read_json(root/'measurement.json')
    counts = dict(smoke=len(METHODS)*len(cfg['smoke_ids']), **{'timing/0': len(METHODS)*len(cfg['ids'])})
    if not receipt['passed'] or receipt['binding'] != digest(cfg) or receipt['counts'] != counts:
        raise ValueError('The eight-group comparison is incomplete')
    checked_outputs(root, receipt['files'])
    read_streams = frozen.rebind(frozen.latest.read_streams, METHODS=METHODS)
    timing = tuple(read_streams(root, 'timing/0', cfg['ids']))
    metrics = ('decode_ms_per_token', 'request_ms', 'prefill_ms', 'tail_ms',
               'decode_demand_copies', 'decode_prefetch_copies', 'input_d2h_bytes')
    means, rows, comparisons = {}, [], []
    for method, items in zip(METHODS, zip(*timing, strict=True), strict=True):
        means[method] = {metric: fmean(r[metric] for r in items) for metric in metrics}
        for item in items:
            leads = [lead for lead in item['head_lead_ms'] if lead is not None]
            rows.append(dict(id=item['id'], category=item['category'], method=method,
                             decode_steps=item['decode_steps'], recall=item['recall'],
                             exact=item['exact'], median_head_lead_ms=median(leads) if leads else None,
                             **{metric: item[metric] for metric in metrics}))
    for before, after in combinations(range(len(METHODS)), 2):
        for field in ('decode_ms_per_token', 'request_ms'):
            deltas = [(r[before]['category'], r[after][field] - r[before][field]) for r in timing]
            comparisons.append(dict(method=METHODS[after], reference=METHODS[before], metric=field,
                                    faster_requests=sum(value < 0 for _, value in deltas), **paired(deltas)))
    supported = [r['method'] for r in comparisons if r['reference'] == BASELINE
                 and r['metric'] == 'decode_ms_per_token' and r['high'] < 0.]
    selected = min(supported, key=lambda name: means[name]['decode_ms_per_token']) if supported else BASELINE
    fastest = min(METHODS, key=lambda name: means[name]['decode_ms_per_token'])
    folder = root/'report'
    folder.mkdir(exist_ok=True)
    write_csv(folder/'timing_by_request.csv', rows)
    write_csv(folder/'paired.csv', comparisons)
    atomic_json(folder/'summary.json', dict(means=means, paired=comparisons, fastest_observed=fastest,
                selected=selected, requests=receipt['counts'], gpu_sample_peak_bytes=receipt['peak_sample_bytes']))
    sections = [
        '# 13 GB 新八组的两项单独改动',
        '',
        '三组各用相同顺序的 80 道题跑一轮。每组开始时清空逻辑缓存，组内跨请求复用缓存。'
        '正式计时关闭逐层探针。全部请求核对原生路由、生成、预测排序和细库摘要。',
        '',
        '| 方法 | Decode ms/Token | 完整请求 ms | 按需复制/题 | 预取复制/题 |',
        '|---|---:|---:|---:|---:|',
    ]
    for method, avg in means.items():
        sections.append(f"| {LABELS[method]} | {avg['decode_ms_per_token']:.3f} | {avg['request_ms']:.2f} "
                        f"| {avg['decode_demand_copies']:.1f} | {avg['decode_prefetch_copies']:.1f} |")
    sections += ['', 'Decode 差值按类别内整题配对重采样 2,000 次。']
    for row in comparisons:
        if row['metric'] == 'decode_ms_per_token':
            sections.append(f"- {LABELS[row['method']]}减{LABELS[row['reference']]}为 "
                            f"{row['difference']:+.3f} ms/Token，95% 区间"
                            f" [{row['low']:+.3f}, {row['high']:+.3f}]，更快 {row['faster_requests']}/80 题。")
    sections += ['', f"本轮均值最快的是**{LABELS[fastest]}**。"
                     f"按配对区间支持的收益，采用**{LABELS[selected]}**。"]
    (folder/'summary.md').write_text('\n'.join(sections)+'\n', encoding='utf-8')
    return {str(p.relative_to(root)): sha_file(p) for p in sorted(folder.iterdir())}


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == frozen.ENTRY else arg
            for arg in frozen.launch()]


run = _derive(trial.base.control, (
    ("arm='deepseek13g'", "arm='shifted_selective_80'"),
    ("run_stage('deepseek13g'", f'run_stage({STAGE!r}'),
    ('comparison.report(ROOT, config)', 'report(ROOT, config)'),
), ROOT=ROOT, EXECUTION=EXECUTION, SOURCES=SOURCES, configuration=configuration,
   budget=budget, publish=publish, run_stage=run_stage, report=report, launch=launch)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        run()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            path = ROOT/name
            if path.is_file():
                print(path.read_text())
