"""Measure author FineMoE with 256 global slots on the paired 80 requests."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import finemoe_rank6_80 as hybrid
from . import finemoe_residual_80 as harness
from . import native_baselines_80 as baseline
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .finemoe_residual_report import decode, equal_output, paired
from .native_baselines_report import accepted, csv_table, label, statistics


ARM = 'finemoe'
ENTRY = 'moe_am.finemoe_native256_80'
UNIT = 'moe-finemoe-native256-13g-80-v1'
ROOT = baseline.ROOT.with_name('deepseek_finemoe_native256_13g_80_v1')
EXECUTION = baseline.EXECUTION.with_name(ROOT.name)
DIRECTORY = ROOT / ARM
STAGE = label(ARM)
SLOTS, EXPERT_BYTES = 256, 17_301_504
budget = partial(harness.stream_budget, root=ROOT, execution=EXECUTION)
publish = rebind(harness.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=partial(publish, ARM))


def configuration():
    cohort = baseline.workload_config()
    rows = baseline.load_cohort(cohort)
    reference, migration = baseline.ROOT / ARM, hybrid.DIRECTORY
    cfg = read_json(reference / 'config.json')
    _, receipt, final = baseline._read_accepted(ARM, rows)
    comparison = read_json(migration / 'config.json')
    if (receipt['binding'] != digest(cfg) or final['settings']['capacity'] != 352
            or final['settings']['weight_bytes'] != 352 * EXPERT_BYTES
            or comparison['expert_slots'] != SLOTS):
        raise ValueError('The accepted author or migration slot count changed')
    for field in (*cohort, 'model_revision', 'max_new_tokens', 'gpu_sample_bytes', 'allocator_bytes'):
        if cfg[field] != comparison[field] or (field in cohort and cfg[field] != cohort[field]):
            raise ValueError(f'The paired workload or model settings changed: {field}')

    sources = harness.SOURCES
    cfg['source_sha256']['native_baselines_80.py'] = sha_file(sources / 'native_baselines_80.py')
    for name in (Path(__file__).name, 'finemoe_residual_80.py', 'finemoe_residual_report.py',
                 'native_baselines_report.py', 'finemoe_rank6_80.py'):
        cfg['source_sha256'][name] = sha_file(sources / name)
    checked_outputs(sources, cfg['source_sha256'])
    for path in (reference / 'config.json', reference / 'measurement.json',
                 migration / 'config.json', migration / 'measurement.json'):
        cfg['artifacts'][str(path)] = sha_file(path)
    return dict(cfg, expert_slots=SLOTS, expert_slot_bytes=SLOTS * EXPERT_BYTES,
                reference_attempt=receipt['attempt'], reference_config_sha256=sha_file(reference / 'config.json'))


def verify_phase(folder, cfg, phase, result):
    settings = result['settings']
    if (settings['capacity'] != cfg['expert_slots'] or settings['weight_bytes'] != cfg['expert_slot_bytes']):
        raise ValueError('The initialized author cache has the wrong slot geometry')
    if phase == 'smoke':
        reference = Path(cfg['reference_attempt']) / 'smoke'
        for index in range(2):
            name = f'{index:04d}.json'
            old, new = read_json(reference / name), read_json(folder / phase / name)
            if new['id'] != old['id'] or not equal_output(new, old):
                raise ValueError(f'The smoke output differs from the author reference at request {index}')


worker = _derive(harness.ports.worker, (
    ("'moe_am.' + cfg['module'], '--config'", f'{ENTRY!r}, "engine", "--config"'),
    ("base.child(args, folder / f'{phase}.log', env, lease, sample)",
     "base.child(args, folder / f'{phase}.log', env, lease, sample, timeout=600 if phase == 'smoke' else None)"),
    ("                raise ValueError(f'{engine} returned an incomplete {phase} receipt')",
     "                raise ValueError(f'{engine} returned an incomplete {phase} receipt')\n"
     "            verify_phase(folder, cfg, phase, result)"),
), base=SimpleNamespace(ROOT=ROOT, SOURCE=harness.SOURCES, child=baseline.base.child),
    publish=publish, verify_phase=verify_phase)


def cap_initializer(original):
    return _derive(original, (
        ('    slots = min(budget // expert_bytes, len(weights))',
         "    slots = config['expert_slots']\n"
         "    if slots * expert_bytes != config['expert_slot_bytes'] or slots > min(budget // expert_bytes, len(weights)):\n"
         "        raise ValueError('The author cache budget does not support the fixed slot count')"),
    ))


def run_engine(args):
    from .native_finemoe_13g import DeepSeekFineMoE, torch

    cfg = read_json(args.config)
    if (torch.__version__ != '2.11.0+cu130' or cfg['expert_slots'] != SLOTS
            or cfg['expert_slot_bytes'] != SLOTS * EXPERT_BYTES
            or sha_file(args.model / 'model.safetensors.index.json') != cfg['model_index_sha256']):
        raise ValueError('The model, runtime or 256-slot identity differs')
    with patch.object(DeepSeekFineMoE, '__init__', cap_initializer(DeepSeekFineMoE.__init__)):
        baseline.run_engine(args)


def summarize(rows, receipt, final):
    settings = final['settings']
    result = dict(statistics(rows), slots=settings['capacity'], peak_bytes=receipt['peak_sample_bytes'],
                  allocated_peak_bytes=final['allocated_peak_bytes'],
                  reserved_peak_bytes=final['reserved_peak_bytes'], setup_ms=final['setup_ms'])
    hits, misses = settings['cache_hits'], settings['cache_misses']
    return dict(result, cache_hits=hits, cache_misses=misses, ready_hit_percent=100 * hits / (hits + misses))


def report(cfg):
    cohort = baseline.load_cohort(cfg)
    read = rebind(accepted, BASE=SimpleNamespace(ROOT=ROOT))
    native, proof, final = read(ARM, cohort)
    larger, old_proof, old_final = baseline._read_accepted(ARM, cohort)
    read_migration = rebind(accepted, BASE=SimpleNamespace(ROOT=hybrid.ROOT))
    migrated, migration_proof, migration_final = read_migration(harness.ARM, cohort)
    methods = dict(native256=summarize(native, proof, final),
                   native352=summarize(larger, old_proof, old_final),
                   migrated256=summarize(migrated, migration_proof, migration_final))
    comparisons = {key: dict(all=paired(native, rows), same_output=paired(native, rows, exact=True),
                            equal_outputs=sum(equal_output(a, b) for a, b in zip(native, rows, strict=True)))
                   for key, rows in (('native352', larger), ('migrated256', migrated))}

    folder = ROOT / 'report'
    folder.mkdir(exist_ok=True)
    csv_table(folder / 'by_request.csv', [dict(id=a['id'], category=a['category'], decode_steps=a['decode_steps'],
              native256_ms_per_token=decode(a), native352_ms_per_token=decode(b), migrated256_ms_per_token=decode(c),
              native256_request_ms=a['request_ms'], native352_request_ms=b['request_ms'],
              migrated256_request_ms=c['request_ms'], equal_native352=equal_output(a, b),
              equal_migrated256=equal_output(a, c)) for a, b, c in zip(native, larger, migrated, strict=True)])
    atomic_json(folder / 'metrics.json', dict(methods=methods, comparisons=comparisons))
    names = dict(native256='原生 FineMoE，256 槽', native352='原生 FineMoE，已有 352 槽',
                 migrated256='FineMoE＋残差动态预取，已有 256 槽')
    lines = ['# 原生 FineMoE 的 256 槽对照', '',
             'DeepSeek-V2-Lite BF16，13 GB 整卡显存采样上限和 11 GB 分配器上限。'
             '沿用同序 WildChat 80 题、原生激活图和作者调度，容量固定为 256 个全局槽。', '',
             '| 方法 | Decode ms/Token | 完整请求秒 | 显存采样峰值 GB |', '|---|---:|---:|---:|']
    for key, result in methods.items():
        lines.append(f"| {names[key]} | {result['decode_ms_per_token']:.3f} | {result['full_request_ms']/1e3:.3f} | "
                     f"{result['peak_bytes']/1e9:.3f} |")
    lines.append('')
    for key, difference in comparisons.items():
        mean, low, high = difference['all']['difference_and_ci95_ms']
        lines.append(f"相对{names[key]}，差值 {mean:+.3f} ms/Token，95% 配对区间 [{low:+.3f}, {high:+.3f}]，"
                     f"生成与停止一致 {difference['equal_outputs']}/80 题。")
        if 0 < difference['equal_outputs'] < len(cohort):
            mean, low, high = difference['same_output']['difference_and_ci95_ms']
            lines.append(f'输出一致子集的差值 {mean:+.3f} ms/Token，区间 [{low:+.3f}, {high:+.3f}]。')
    small, big = methods['native256'], methods['native352']
    lines += ['', f"原生引擎的需求就绪命中率从 {big['ready_hit_percent']:.2f}% 变为 {small['ready_hit_percent']:.2f}%。"
                 '该记录覆盖 prefill 与 decode 的专家访问，未就绪包含等待已有搬运的情况。', '',
              '两题短程生成核对通过。正式 80 题单轮计时，另两组沿用已完成的同序实验。']
    (folder / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in folder.iterdir()}


launch = rebind(harness.launch, UNIT=UNIT, ENTRY=ENTRY)
run = _derive(harness.run, (("policy='author_runtime_residual'", "policy='author_runtime_native256'"),),
              configuration=configuration, budget=budget, ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION,
              ARM=ARM, STAGE=STAGE, publish=publish, run_stage=run_stage, report=report, launch=launch)
status = rebind(harness.status, ROOT=ROOT)
main = rebind(harness.main, worker=worker, run_engine=run_engine, run=run, report=report,
              configuration=configuration, DIRECTORY=DIRECTORY, launch=launch, status=status, budget=budget)


if __name__ == '__main__':
    main()
