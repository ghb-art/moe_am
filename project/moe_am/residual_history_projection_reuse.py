"""Measure Gate projection reuse on the early fine-history path."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from types import FunctionType

from paper80_v2.resident import _derive

from . import residual_history_early as baseline
from . import residual_history_projection_reuse_runtime as runtime
from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import atomic_json, digest, read_json, sha_file
from .residual_anchor_report import paired


ROOT = baseline.ROOT.with_name('deepseek_residual_history_projection_reuse_v1')
EXECUTION = baseline.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.residual_history_projection_reuse'
UNIT = 'moe-residual-history-projection-reuse-20261127-v1'
SOURCES = (Path(__file__), Path(runtime.__file__))
METHODS = ('early', 'reuse')
ORDERS = (METHODS, METHODS[::-1])
previous = baseline.previous
budget = _derive(previous.existing.balance.previous.previous.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)
publish = _derive(previous.existing.balance.old_publish, (), ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration():
    folder = baseline.ROOT
    cfg = read_json(folder/'config.json')
    seal, measured = (read_json(folder/f'{name}.json') for name in ('complete', 'measurement'))
    owner = read_json(folder/'owners/residual_history_early.json')
    if (cfg != baseline.configuration() or not seal['passed'] or not measured['passed']
            or measured['binding'] != digest(cfg) or not usable(Path(owner['attempt']), True)
            or seal['measurement_sha256'] != owner['sha256']
            or sha_file(folder/'measurement.json') != owner['sha256']):
        raise ValueError('Expected the accepted early fine-history baseline')
    checked_outputs(folder, seal['files'])
    checked_outputs(folder, measured['files'])
    paths = (*SOURCES, Path(runtime.reuse_predictor_type.__wrapped__.__code__.co_filename),
             Path(__file__).with_name('paired_residual_speed_core.py'))
    return dict(cfg, methods=list(METHODS), orders=[list(order) for order in ORDERS],
                sources={**cfg['sources'], **{p.name: sha_file(p) for p in paths}},
                early_receipt_sha256=owner['sha256'], reuse_scope='same_decode_token_and_target_gate')


def projection_stats(request, arm, smoke):
    considered = request.projected_records * len(request.plan.earlier)
    reused = getattr(request, 'reused_projections', 0)
    recomputed = getattr(request, 'recomputed_projections', considered)
    checked = getattr(request, 'checked_projections', 0)
    if (considered != reused + recomputed or (arm == 'reuse' and considered and not reused)
            or checked != (reused if smoke else 0)):
        raise ValueError('Incomplete projection reuse or exactness receipt')
    return dict(delta_ns=request.delta_ns, projected_records=request.projected_records,
                reused=reused, recomputed=recomputed, checked=checked)


measure = _derive(baseline.measure, (
    ("if arm == 'early' and not hasattr(pool, 'history_completion'):",
     "if not hasattr(pool, 'history_completion'):"),
    ("    if arm == 'early':", "    if arm in METHODS:"),
    ("    result['_early_history'] = dict(layer2=rows, fine_sha256=fine_digest(predictor.state),\n"
     "                                    steps_committed=steps, early=early_stats)",
     "    result['_early_history'] = dict(layer2=rows, fine_sha256=fine_digest(predictor.state),\n"
     "                                    steps_committed=steps, early=early_stats,\n"
     "                                    projection=projection_stats(actor.request, arm, smoke))"),
), METHODS=METHODS, runtime=runtime, projection_stats=projection_stats)


def verify(streams, *, smoke=False):
    baseline.verify({'normal': streams['early'], 'early': streams['reuse']}, smoke=smoke)
    for i, (a, b) in enumerate(zip(streams['early'], streams['reuse'], strict=True)):
        a_history, b_history = a['history'], b['history']
        pa, pb = a_history['projection'], b_history['projection']
        if (pa['reused'] or pa['projected_records'] != pb['projected_records']
                or pa['recomputed'] != pb['reused'] + pb['recomputed']):
            raise ValueError('Early preparation changed the eligible projection count')
        if not smoke:
            old = read_json(baseline.ROOT/f'timing0/early/{i:03d}.json')
            if old['id'] != a['id'] or old['history']['fine_sha256'] != a_history['fine_sha256']:
                raise ValueError('Both trial arms must preserve the original early-history rows')


worker = FunctionType(baseline.worker.__code__, dict(baseline.worker.__globals__,
    ROOT=ROOT, budget=budget, METHODS=METHODS, ORDERS=ORDERS, measure=measure, verify=verify))


METRICS = (*baseline.METRICS[:2],
    ('delta_ms_per_token', '细库 Gate 增量计算，ms/Token'),
    ('history_cpu_ms', '细库 CPU 处理合计，ms/Token'),
    ('decode_ms_per_token', '完整 decode，ms/Token'),
    ('request_ms', '完整请求，ms'))


def report(cfg):
    proof = read_json(ROOT/'measurement.json')
    n = len(ORDERS) * len(cfg['heldout_ids'])
    if not proof['passed'] or proof['binding'] != digest(cfg) or proof['requests'] != 2*n:
        raise ValueError('Incomplete Gate projection reuse trial')
    checked_outputs(ROOT, proof['files'])
    rows, samples, counts = [], defaultdict(list), defaultdict(lambda: defaultdict(int))
    for j in range(len(ORDERS)):
        for i, rid in enumerate(cfg['heldout_ids']):
            for arm in METHODS:
                raw = read_json(ROOT/f'timing{j}'/arm/f'{i:03d}.json')
                history = raw['history']
                steps = raw['decode_steps']
                if raw['id'] != rid or history['steps_committed'] != steps or len(history['layer2']) != steps:
                    raise ValueError('Unexpected request order or incomplete publications')
                layer2 = history['layer2'][1:]
                if any(e['schedule_size'] != 6 for e in layer2):
                    raise ValueError('Expected layer-2 Top-6 for every timing observation')
                delta = history['projection']
                row = dict(id=rid, method=arm, round=j+1, steps=steps,
                    release_to_id_ms=fmean(e['id_ready_cpu_ns']-e['release_cpu_ns'] for e in layer2)/1e6,
                    id_lead_ms=fmean(e['gate_pre_cpu_ns']-e['id_ready_cpu_ns'] for e in layer2)/1e6,
                    delta_ms_per_token=delta['delta_ns']/steps/1e6,
                    history_cpu_ms=raw['queue']['history_commit_ns']/steps/1e6,
                    decode_ms_per_token=raw['decode_ms_per_token'], request_ms=raw['request_ms'],
                    reused=delta['reused'], recomputed=delta['recomputed'],
                    projected_records=delta['projected_records'],
                    late_layer2=sum(e['gate_pre_cpu_ns'] < e['id_ready_cpu_ns'] for e in layer2),
                    layer2_events=len(layer2))
                rows.append(row)
                samples[rid, arm].append(row)
                for k in ('steps', 'reused', 'recomputed', 'projected_records', 'late_layer2', 'layer2_events'):
                    counts[arm][k] += row[k]
    by_request = {arm: {rid: {k: fmean(r[k] for r in samples[rid, arm]) for k, _ in METRICS}
                        for rid in cfg['heldout_ids']} for arm in METHODS}
    means = {arm: {k: fmean(row[k] for row in by_request[arm].values()) for k, _ in METRICS} for arm in METHODS}
    effects = {k: paired([('all', by_request['reuse'][rid][k]-by_request['early'][rid][k])
                         for rid in cfg['heldout_ids']], stratified=False) for k, _ in METRICS}
    audited = sum(read_json(ROOT/f'smoke/reuse/{i:03d}.json')['history']['projection']['checked'] for i in range(2))
    out = ROOT/'report'
    out.mkdir(exist_ok=True)
    write_csv(out/'timing_by_request.csv', rows)
    atomic_json(out/'metrics.json', dict(means=means, reuse_minus_early=effects, counts=counts,
                fp32_bitwise_checks=audited, peak_gpu_sample_bytes=proof['peak_sample_bytes'],
                worker_seconds=proof['seconds']))
    lines = ['# 提前准备细库时复用 Gate 投影', '',
        f'WildChat 八类各一题，两个方案各两轮、顺序反转，共 {2*n} 次完整请求。二者都在第 26 层 attention 后准备细库。',
        f'首次短程重算并逐位核对了 {audited} 个 FP32 源投影。正式运行核对细库记录、LRU 顺序、预测排序、真实路由和生成。', '',
        '| 指标 | 提前准备 | 提前准备＋复用 | 复用减对照 [95% 区间] |', '|---|---:|---:|---:|']
    for key, label in METRICS:
        ci = effects[key]
        lines.append(f"| {label} | {means['early'][key]:.3f} | {means['reuse'][key]:.3f} | "
                     f"{ci['difference']:+.3f} [{ci['low']:+.3f}, {ci['high']:+.3f}] |")
    saved, total = counts['reuse']['reused'], counts['early']['recomputed']
    lines += ['', f'正式复用 {saved:,}/{total:,} 次源残差投影，平均每 decode Token 复用 {saved/counts["reuse"]["steps"]:.2f} 次。',
        f"第 2 层 ID 晚于 Gate 的次数为原版 {counts['early']['late_layer2']}/{counts['early']['layer2_events']}，"
        f"复用后 {counts['reuse']['late_layer2']}/{counts['reuse']['layer2_events']}。",
        '第 2 层统计排除首步。预测交接、ID 到达及 Gate 入口沿用 CPU 单调时钟。Gate 增量计算计时含尚需执行的目标投影和减法。',
        '先按请求平均两轮，再做 2,000 次整请求配对 bootstrap。', '']
    (out/'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in out.iterdir() if p.is_file()}


control = _derive(previous.control, (("arm='residual_layer_topk'", "arm='residual_history_projection_reuse'"),
    ("run_stage('residual_layer_topk',", "run_stage('residual_history_projection_reuse',")),
    ROOT=ROOT, EXECUTION=EXECUTION, SOURCES=SOURCES, configuration=configuration, budget=budget,
    publish=publish, run_stage=run_stage, report=report, launch=lambda: launch())


def launch():
    return previous.existing.balance.previous.previous.launch(ENTRY, UNIT)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('audit', 'run', 'worker', 'status'))
    cli.add_argument('--job', type=Path)
    args = cli.parse_args()
    if args.action == 'audit':
        print(configuration())
    elif args.action == 'run':
        control()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            if (ROOT/name).is_file():
                print((ROOT/name).read_text())
