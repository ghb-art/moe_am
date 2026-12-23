"""Measure the sealed 0.20 ms rank-six policy on FineMoE for the same 80 requests."""

from collections import Counter
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import finemoe_rank6_native as native
from . import finemoe_residual_80 as base
from . import finemoe_residual_report as descriptions
from . import shifted_rank6_score_13g_80 as short
from . import shifted_rank6_score_13g_1600 as long
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import read_json, sha_file


ENTRY = 'moe_am.finemoe_rank6_80'
UNIT = 'moe-finemoe-rank6-13g-80-v1'
ROOT = base.ROOT.with_name('deepseek_finemoe_rank6_13g_80_v1')
EXECUTION = base.EXECUTION.with_name(ROOT.name)
DIRECTORY = ROOT / base.ARM
budget = partial(base.stream_budget, root=ROOT, execution=EXECUTION)
publish = short.rebind(base.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=partial(publish, base.ARM))


def validate_policy(cfg):
    if (cfg['rank6_score'] != short.POLICY or cfg['rank6_layers'] != list(short.LAYERS)
            or cfg['rank6_fallback_top5'] != sorted(short.STATIC_TOP5)
            or cfg['expert_slots'] != 256 or cfg['expert_slot_bytes'] != 4_429_185_024
            or (cfg['gpu_sample_bytes'], cfg['allocator_bytes']) != (13_000_000_000, 11_000_000_000)):
        raise ValueError('Expected the sealed 0.20 ms policy and 256-slot, 13 GB experiment')


def scored_config(root):
    source = root / 'config.json'
    receipt = read_json(root / 'complete.json')
    if receipt['passed'] is not True or receipt['config_sha256'] != sha_file(source):
        raise ValueError(f'Unsealed dynamic-preload reference at {root}')
    checked_outputs(root, receipt['files'])
    return read_json(source)['arms']['scored_rank6']


def configuration():
    cfg = base.configuration()
    latest, reference = scored_config(long.ROOT), scored_config(short.ROOT)
    model_80 = reference['cases'][long.FORMAT]
    model_1600 = latest['cases'][long.FORMAT]
    summary = read_json(long.ROOT / 'summary.json')
    value = summary['means']['scored_rank6']['decode_ms_per_token']
    if (summary['requests'] != 1600 or round(value, 2) != 76.01
            or summary['threshold_ns'] != 200_000 or summary['top6_and_outputs_equal'] is not True
            or model_80['ids'] != cfg['request_ids'] or model_80['rows_sha256'] != cfg['input_sha256']):
        raise ValueError('Unexpected 76.01 ms/Token experiment or 80-request reference')
    for local in (latest, reference):
        if any(local[src] != cfg[dest] for src, dest in (('predictor', 'predictor'),
                ('shifted_groups', 'groups'), ('shifted_caps', 'caps'), ('model_revision', 'model_revision'))):
            raise ValueError('The original predictor or group geometry changed')
    for field in ('gpu_sample_bytes', 'allocator_bytes', 'expert_slots', 'layer_slots'):
        if model_80[field] != model_1600[field]:
            raise ValueError(f'Dynamic reference changed {field}')
    for field in ('gpu_sample_bytes', 'allocator_bytes', 'expert_slots'):
        cfg[field] = model_1600[field]
    cfg.update(expert_slot_bytes=cfg['expert_slots'] * 17_301_504,
               rank6_score=latest['rank6_score'], rank6_layers=latest['changed_layers'],
               rank6_fallback_top5=sorted(short.STATIC_TOP5),
               original_decode_ms_per_token_1600=value,
               fine_bank_format=long.FORMAT,
               provenance='FineMoE native dispatcher and expert graphs with dynamic rank-six admission')
    if reference['rank6_score'] != latest['rank6_score'] or reference['changed_layers'] != latest['changed_layers']:
        raise ValueError('The 80-request dynamic reference uses a different policy')
    for file in ('finemoe_rank6_80.py', 'finemoe_rank6_runtime.py', 'finemoe_rank6_native.py'):
        cfg['source_sha256'][file] = sha_file(base.SOURCES / file)
    for file in ('shifted_rank6_score_13g_80.py', 'shifted_penultimate_top5_13g_80.py'):
        cfg['source_sha256'][file] = latest['sources'][file]
    for root in (long.ROOT, short.ROOT):
        for file in ('config.json', 'complete.json', 'summary.json'):
            cfg['artifacts'][str(root / file)] = sha_file(root / file)
    checked_outputs(base.SOURCES, cfg['source_sha256'])
    validate_policy(cfg)
    return cfg


def rank6_totals(rows, layers):
    counts = {str(layer): Counter() for layer in layers}
    for row in rows:
        if tuple(sorted(map(int, row['rank6_by_layer']))) != tuple(sorted(layers)):
            raise ValueError('Incomplete rank-six layer accounting')
        if sum(layer.get('started', 0) for layer in row['rank6_by_layer'].values()) > row['decode_prefetch_copies']:
            raise ValueError('Rank-six submissions exceed all physical prefetches')
        for layer, values in row['rank6_by_layer'].items():
            if values.get('started', 0) != values.get('score_allow', 0) + values.get('fallback_allow', 0):
                raise ValueError('A rank-six copy has no native admission receipt')
            counts[layer].update(values)
    return {layer: dict(counter) for layer, counter in counts.items()}


def rank6_report(path, observed, cfg):
    rows = rank6_totals(observed, cfg['rank6_layers'])
    descriptions.csv_table(path / 'rank6_by_layer.csv', [dict(layer=k, **{
        key: row.get(key, 0) for key in ('observed_missing', 'selected_when_missing', 'started',
        'started_and_selected', 'score_allow', 'score_skip', 'fallback_allow', 'fallback_skip')})
        for k, row in rows.items()])
    total = Counter()
    for layer in rows.values():
        total.update(layer)
    return dict(by_layer=rows, totals=dict(total))


write_report = _derive(descriptions.report, (
    ("    atomic_json(path / 'metrics.json', dict(methods=methods, differences=differences))",
     "    admission = rank6_report(path, observed, cfg)\n"
     "    atomic_json(path / 'metrics.json', dict(methods=methods, differences=differences, rank6=admission,\n"
     "                original_decode_ms_per_token_1600=cfg['original_decode_ms_per_token_1600']))"),
    ("'hybrid': '残差预测＋FineMoE'", "'hybrid': '残差预测＋0.20 ms 动态预取＋FineMoE'"),
    ("'ours': '原引擎＋残差预测，先前同序 80 题'", "'ours': '原引擎＋0.20 ms 动态预取，先前同序 80 题'"),
    ("'原引擎使用 256 个分层槽，FineMoE 使用 352 个全局槽。'",
     "'原引擎使用 256 个分层槽，迁移版使用 FineMoE 的 256 个全局槽。'\n"
     "              '先前原生 FineMoE 的 352 槽结果作为不同容量的参考。'"),
    ("    summary = path / 'summary.md'",
     "    counts = admission['totals']\n"
     '    lines += [\'\', f"最新 1,600 题的原引擎设置测得 {cfg[\'original_decode_ms_per_token_1600\']:.2f} ms/Token。"\n'
     '              "动态准入只用于八个指定层的第六名。沿用 0.20 ms 阈值、三步窗口、0.70 ms 搬运上限和原冷启动规则。"\n'
     '              f"FineMoE 实际提交第六名 {counts.get(\'started\', 0):,} 笔，其中真实 Gate 选中 "\n'
     '              f"{counts.get(\'started_and_selected\', 0):,} 笔。得分拒绝 {counts.get(\'score_skip\', 0):,} 笔。"]\n'
     "    summary = path / 'summary.md'"),
), rank6_report=rank6_report)


def report(cfg):
    rows = base.baseline.load_cohort(cfg)
    read = short.rebind(base.tables.accepted, BASE=SimpleNamespace(ROOT=ROOT))
    observed, proof, final = read(base.ARM, rows)
    old_fine, old_proof, old_final = base.baseline._read_accepted('finemoe', rows)
    reference = scored_config(short.ROOT)
    read_original = short.rebind(short.pair.BASELINE.read_measurement, ROOT=short.ROOT / 'scored_rank6')
    old_ours, _, _, old_peak = read_original(long.FORMAT, reference)
    budget(12 << 20)
    return write_report(ROOT, cfg, observed, proof, final, old_fine, old_proof, old_final, old_ours, old_peak)


worker = short.rebind(base.worker, ROOT=ROOT, ENTRY=ENTRY, publish=publish, copies=native)
run_engine = _derive(base.run_engine, (
    ('    verify_layout(', '    validate_policy(cfg)\n    verify_layout('),
    ('    from .finemoe_residual_runtime import FineMoEResidual',
     '    from .finemoe_rank6_runtime import FineMoERankSix as FineMoEResidual'),
), validate_policy=validate_policy, budget=budget, ARM='finemoe_rank6')
launch = short.rebind(base.launch, UNIT=UNIT, ENTRY=ENTRY)
run = _derive(base.run, (("policy='author_runtime_residual'", "policy='author_runtime_rank6_020ms'"),),
              configuration=configuration, budget=budget, ROOT=ROOT, DIRECTORY=DIRECTORY,
              EXECUTION=EXECUTION, publish=publish, run_stage=run_stage, report=report, launch=launch)
status = short.rebind(base.status, ROOT=ROOT)
main = short.rebind(base.main, worker=worker, run_engine=run_engine, run=run, report=report,
                    configuration=configuration, DIRECTORY=DIRECTORY, launch=launch, status=status, budget=budget)


if __name__ == '__main__':
    main()
