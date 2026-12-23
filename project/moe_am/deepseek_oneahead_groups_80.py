"""Compare one-layer and two-layer group triggers on the sealed 80 requests."""

from contextlib import contextmanager
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_fixed_groups_80 as base
from .common import atomic_json, read_json, sha_file


ENTRY = 'moe_am.deepseek_oneahead_groups_80'
UNIT = 'moe-deepseek-oneahead-groups-428-80-v1'
ROOT = base.ROOT.with_name('deepseek_oneahead_groups_428_80_v1')
EXECUTION = base.EXECUTION.with_name(ROOT.name)
ARM = base.ARM
REFERENCE = base.ROOT / ARM
LABELS = {ARM: '组首前一层触发'}
PLAN = base.groups.shifted.Layout(tuple((targets[0] - 1, targets) for _, targets in base.groups.PLAN.groups))
READBACK_LAYERS = frozenset(source for source, _ in PLAN.groups if source)


@contextmanager
def installed():
    with patch.multiple(base.groups, PLAN=PLAN, READBACK_LAYERS=READBACK_LAYERS), base.groups.installed():
        yield


rebind = base.rebind
budget = rebind(base.budget, ROOT=ROOT, EXECUTION=EXECUTION)
publish = rebind(base.publish, ROOT=ROOT)
launch = rebind(base.launch, UNIT=UNIT, ENTRY=ENTRY)
stage = _derive(base.timings.stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                ROOT=ROOT, EXECUTION=EXECUTION, budget=budget)
read_measurement = rebind(base.read_measurement, ROOT=ROOT)
restore_binary = rebind(base.restore_binary, REFERENCE=REFERENCE)
worker = rebind(base.worker, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, publish=publish,
                native=SimpleNamespace(build=restore_binary))
engine = rebind(base.engine, budget=budget, groups=SimpleNamespace(installed=installed, READBACK_LAYERS=READBACK_LAYERS))
checked_rows = rebind(base.checked_rows, read_measurement=read_measurement)


def configurations():
    seal = read_json(base.ROOT / 'complete.json')
    if not seal['passed'] or seal['requests_per_method'] != 80:
        raise ValueError('Expected the sealed DeepSeek eight-group comparison')
    base.timings.checked_outputs(base.ROOT, seal['files'])
    original = read_json(REFERENCE / 'config.json')
    if (original['expert_slots'] != 428 or original['gpu_sample_bytes'] != 13_000_000_000
            or original['groups'] != base.groups.configuration()['groups']
            or original['caps'] != list(PLAN.caps)):
        raise ValueError('The previously measured cache, target groups or caps differ')
    cohort = base.timings.baseline.load_cohort(original)
    _, proof = base.checked_rows(ARM, original, cohort)
    source = Path(__file__)
    cfg = dict(original, groups=[dict(source=l, targets=list(targets)) for l, targets in PLAN.groups],
               reference_attempt=proof['attempt'],
               source_sha256={**original['source_sha256'], source.name: sha_file(source)})
    base.timings.sources_for(base.prior.base.REFERENCE, cfg)
    return {ARM: cfg}, cohort


def measures(rows, peak):
    return dict(**base.timing(rows), quality=base.quality(rows), all_moe_layers=base.quality(rows, 1),
                peak_sample_bytes=peak,
                forecast_offer_pct=100*fmean(r['on_time_forecasts']/r['forecast_events']
                                              for r in rows if r['forecast_events']),
                **{key: fmean(r[key] for r in rows) for key in
                   ('decode_demand_copies', 'decode_prefetch_copies')})


def report(cfgs, cohort):
    selected, proof = checked_rows(ARM, cfgs[ARM], cohort)
    original = read_json(REFERENCE / 'config.json')
    earlier, old_proof = base.checked_rows(ARM, original, cohort)
    metrics = {'lead_two': measures(earlier, old_proof['peak_sample_bytes']),
               'lead_one': measures(selected, proof['peak_sample_bytes'])}
    paired = base.prior.base.paired_delta
    changes = {name: paired([fn(r) for r in earlier], [fn(r) for r in selected]) for name, fn in (
        ('prefill_ms', lambda r: r['prefill_ms']),
        ('decode_ms_per_token', lambda r: r['decode_ms'] / r['decode_steps']),
        ('request_ms', lambda r: r['request_ms']),
    )}
    out = ROOT / 'report'
    out.mkdir(exist_ok=True)
    atomic_json(out / 'metrics.json', dict(methods=metrics, paired_changes=changes,
                source_layers=[l for l, _ in PLAN.groups], paired_native_agreement=len(selected)))
    lines = ['# DeepSeek-V2-Lite · 八组触发距离 · WildChat 80 题', '',
             '同题同序、13 GB 显存采样目标、428 个分层专家槽。两组使用相同的预测目标、历史库、'
             '每层预取配额和 Prefill 路径。首组均由第 0 层触发。新版其余各组从组首前一层触发。', '',
             '| 设置 | Recall@6 | 完整 Top-6 | Prefill ms | Decode ms/Token | Decode Token/s | 完整请求秒 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for key, label in (('lead_two', '组首前两层，已封存'), ('lead_one', '组首前一层，本轮')):
        row = metrics[key]
        q = row['quality']
        lines.append(f"| {label} | {q['recall']:.2f}% | {q['exact']:.2f}% | {row['prefill_ms']:.3f} |"
                     f" {row['decode_ms_per_token']:.3f} | {row['decode_tokens_per_second']:.2f} |"
                     f" {row['request_seconds']:.3f} |")
    lines.extend(('', '| 设置 | 及时提交预测比例 | Decode 按需复制/题 | Decode 预取复制/题 |',
                  '|---|---:|---:|---:|'))
    for key, label in (('lead_two', '组首前两层'), ('lead_one', '组首前一层')):
        row = metrics[key]
        lines.append(f"| {label} | {row['forecast_offer_pct']:.2f}% | {row['decode_demand_copies']:.1f} |"
                     f" {row['decode_prefetch_copies']:.1f} |")
    lines.extend(('', '准确率按物理第 2–26 层和请求等权，排除首个 Decode。预测提交比例按调度器接收计。'
                  '两题短测核对 Prefill Gate 和 MoE 输出。80 题的生成、停止原因和原生路由逐题匹配。',
                  '两组来自同序独立运行。每组正式计时一轮，配对区间只覆盖本批请求间的差异。', ''))
    (out / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    paths = [*out.iterdir(), ROOT / 'REPRODUCE.txt', ROOT / ARM / 'config.json',
             ROOT / ARM / 'measurement.json', ROOT / 'owners' / f'ttft-{ARM}.json']
    return {str(path.relative_to(ROOT)): sha_file(path) for path in paths}


run = rebind(base.run, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish, launch=launch,
             stage=stage, configurations=configurations, checked_rows=checked_rows, report=report)
main = rebind(base.main, ROOT=ROOT, LABELS=LABELS, budget=budget, launch=launch, configurations=configurations,
              worker=worker, engine=engine, run=run)


if __name__ == '__main__':
    main()
