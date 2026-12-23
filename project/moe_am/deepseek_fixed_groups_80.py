"""Retest the approved DeepSeek groups with the frozen 428-slot FineMoE setup."""

from pathlib import Path
from shutil import copytree
from statistics import fmean
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import deepseek_fixed_groups as groups
from . import finemoe_prefill_overlap_80 as prior
from . import six_method_ttft_80 as timings
from .common import atomic_json, digest, read_json, sha_file
from .wildchat_predictor_accuracy import ROOT as ACCURACY_ROOT


ENTRY = 'moe_am.deepseek_fixed_groups_80'
UNIT = 'moe-deepseek-fixed-groups-428-80-v2'
ROOT = prior.ROOT.with_name('deepseek_fixed_groups_428_80_v2')
EXECUTION = prior.EXECUTION.with_name(ROOT.name)
ARM = 'combined'
REFERENCE = prior.ROOT / ARM
LABELS = {ARM: '我们的新八组'}
BASELINES = dict(finemoe='FineMoE', dali='DALI（原接入）', fate='Fate',
                 moe_infinity='MoE-Infinity', mixtral_offloading='Mixtral Offloading')
QUALITY_KEYS = dict(finemoe='finemoe', dali='dali', fate='fate', moe_infinity='infinity')
NATIVE_FIELDS = ('id', 'input_ids_sha256', 'generated_ids', 'stop_reason', 'decode_steps', 'native_ids_sha256')
rebind = prior.rebind
budget = rebind(prior.budget, ROOT=ROOT, EXECUTION=EXECUTION)
publish = rebind(prior.publish, ROOT=ROOT)
launch = rebind(prior.launch, UNIT=UNIT, ENTRY=ENTRY)
stage = _derive(timings.stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                ROOT=ROOT, EXECUTION=EXECUTION, budget=budget)
read_measurement = rebind(prior.read_measurement, ROOT=ROOT)


def configurations():
    seal = read_json(prior.ROOT / 'complete.json')
    if seal['passed'] is not True or seal['requests_per_method'] != 80:
        raise ValueError('The accepted prefill benchmark is required')
    timings.checked_outputs(prior.ROOT, seal['files'])
    old = read_json(REFERENCE / 'config.json')
    cohort = timings.baseline.load_cohort(old)
    _, proof = prior.checked_rows(ARM, old, cohort)
    if old['expert_slots'] != 428 or old['gpu_sample_bytes'] != 13_000_000_000:
        raise ValueError('Expected the same 428-slot, 13 GB setup')
    paths = (Path(__file__), Path(groups.__file__))
    cfg = dict(old, **groups.configuration(), reference_attempt=proof['attempt'],
               source_sha256={**old['source_sha256'], **{p.name: sha_file(p) for p in paths}})
    timings.sources_for(prior.base.REFERENCE, cfg)
    return {ARM: cfg}, cohort


def restore_binary(_author, destination):
    proof = read_json(REFERENCE / 'measurement.json')
    source = Path(proof['attempt']) / 'native'
    timings.checked_outputs(source, read_json(source / 'build.json')['files'])
    copytree(source, destination)
    binary, = destination.glob('_cache*.so')
    return binary


worker = rebind(prior.worker, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, publish=publish,
                native=SimpleNamespace(build=restore_binary))


def verify_native(row, phase, index, config):
    old = read_json(Path(config['reference_attempt']) / phase / f'{index:04d}.json')
    for key in ('native_ids', 'ranked_ids'):
        row[key + '_sha256'] = digest(row.pop(key))
    if any(row[key] != old[key] for key in NATIVE_FIELDS):
        raise ValueError(f'Generation or native routing changed at {phase}/{index}')
    row['native_reference_verified'] = True


engine = _derive(prior.engine, (
    ('        frozen.previous.verify_request(row, phase, index, config)',
     '        verify_native(row, phase, index, config)'),
    ('    with ExitStack() as stack:', '    with groups.installed(), ExitStack() as stack:'),
    ('            from .finemoe_residual_runtime import ResidualLayer, author',
     '            from . import finemoe_residual_runtime as residual\n'
     '            from .finemoe_residual_runtime import ResidualLayer, author\n'
     '            stack.enter_context(patch.object(residual, "SOURCE_LAYERS", groups.READBACK_LAYERS))'),
), groups=groups, verify_native=verify_native, budget=budget)


def checked_rows(arm, cfg, cohort):
    rows, proof = read_measurement(arm, cfg, cohort)
    folder = Path(proof['attempt'])
    reference = Path(cfg['reference_attempt'])
    phases = {'smoke': cfg['smoke_requests'], 'formal': len(cohort)}
    for phase, count in phases.items():
        for index in range(count):
            name = f'{index:04d}.json'
            row = rows[index] if phase == 'formal' else read_json(folder / phase / name)
            old = read_json(reference / phase / name)
            if not row['native_reference_verified'] or any(row[key] != old[key] for key in NATIVE_FIELDS):
                raise ValueError(f'Native readback failed at {phase}/{index}')
            if phase == 'smoke':
                prior.compare_prompt(row, old)
    final = read_json(folder / 'formal/complete.json')
    saved = final['settings']
    if (saved['capacity'] != cfg['expert_slots'] or saved['layer_slots'] != cfg['layer_slots']
            or saved['weight_bytes'] != cfg['expert_slot_bytes'] or saved['timing_nodes'] != cfg['timing_nodes']
            or saved['timing_probes'] or final['reserved_peak_bytes'] > cfg['allocator_bytes']):
        raise ValueError('The timed run changed its slot layout, scheduler or allocator budget')
    files = read_json(folder / 'native/build.json')['files']
    timings.checked_outputs(folder / 'native', files)
    if files != read_json(reference / 'native/build.json')['files']:
        raise ValueError('The cache binary differed from the sealed reference')
    return rows, proof


def quality(rows, first_layer=2):
    scores = []
    for row in rows:
        layers = [item for item in row['layers'] if not item['first'] and first_layer <= item['layer'] <= 26]
        if layers:
            scores.append(dict(recall=100 * fmean(item['hits'] / (6 * item['events']) for item in layers),
                               exact=100 * fmean(item['exact'] / item['events'] for item in layers),
                               coverage=100 * fmean(1 - item['missing'] / item['events'] for item in layers),
                               events=sum(item['events'] for item in layers)))
    return dict(requests=len(scores), events=sum(r['events'] for r in scores),
                **{key: fmean(r[key] for r in scores) for key in ('recall', 'exact', 'coverage')})


def timing(rows):
    decode = fmean(r['decode_ms'] / r['decode_steps'] for r in rows if r['decode_steps'])
    return dict(requests=len(rows), prefill_ms=fmean(r['prefill_ms'] for r in rows),
                decode_ms_per_token=decode, decode_tokens_per_second=1000 / decode,
                request_seconds=fmean(r['request_ms'] for r in rows) / 1000,
                ttft_ms=fmean(r['ttft_ms'] for r in rows))


def report(cfgs, cohort):
    rows, proof = checked_rows(ARM, cfgs[ARM], cohort)
    old, _ = prior.verified_rows(ARM, read_json(REFERENCE / 'config.json'), cohort)
    methods = {ARM: dict(label=LABELS[ARM], **timing(rows), quality=quality(rows),
                         peak_sample_bytes=proof['peak_sample_bytes'], source='this run')}
    acc = ACCURACY_ROOT / 'deepseek'
    receipt = read_json(acc / 'measurement.json')
    if not receipt['passed'] or receipt['binding'] != digest(read_json(acc / 'config.json')):
        raise ValueError('Expected the accepted DeepSeek prediction comparison')
    timings.checked_outputs(acc, receipt['files'])
    accuracy = [read_json(acc / path) for path in sorted(receipt['files'])]
    order = [r['id'] for r in cohort]
    accuracy_order = [r['id'] for r in accuracy]
    if len(accuracy_order) != len(order) or set(accuracy_order) != set(order):
        raise ValueError('The prediction comparison used a different 80-question cohort')
    for arm, label in BASELINES.items():
        directory = timings.ROOT / arm
        previous, saved = timings.read_measurement(arm, read_json(directory / 'config.json'), cohort)
        score = quality([r['scores'][QUALITY_KEYS[arm]] for r in accuracy]) if arm in QUALITY_KEYS else None
        methods[arm] = dict(label=label, **timing(previous), quality=score,
                            peak_sample_bytes=saved['peak_sample_bytes'], source=str(directory))

    out = ROOT / 'report'
    out.mkdir(exist_ok=True)
    original = dict(**timing(old), quality=quality(old))
    full = quality(rows, first_layer=1)
    atomic_json(out / 'metrics.json', dict(methods=methods, original_groups=original,
                ours_all_moe_layers=full, groups=groups.configuration(), paired_native_agreement=len(rows),
                baseline_accuracy_same_order=accuracy_order == order, baseline_accuracy_source=str(acc)))
    lines = [
        '# DeepSeek-V2-Lite · 新八组与五个基线', '',
        '同一批 WildChat 80 题、L20、13 GB 显存采样目标。新八组正式计时一轮，使用 428 个分层专家槽。'
        '五个基线的计时来自相同题面和请求顺序的已封存运行。', '',
        '| 方法 | Recall@6 | 完整 Top-6 命中率 | Prefill ms | Decode ms/Token | Decode Token/s | 完整请求秒 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for method in methods.values():
        score = method['quality']
        metrics = f"{score['recall']:.2f}% | {score['exact']:.2f}%" if score else '不适用 | 不适用'
        lines.append(f"| {method['label']} | {metrics} | {method['prefill_ms']:.3f} | "
                     f"{method['decode_ms_per_token']:.3f} | {method['decode_tokens_per_second']:.2f} | "
                     f"{method['request_seconds']:.3f} |")
    lines.extend(('',
        '准确率以物理第 2–26 层为共同范围，排除首个 Decode，按层和请求等权。'
        '基线准确率来自在真实 BF16 路由上单独评分的 Top-6 候选。'
        + ('准确率基线与计时使用相同请求顺序。' if accuracy_order == order else
           '准确率基线使用同一批题的另一种顺序。'),
        'Mixtral Offloading 使用原生路由后的按需加载。', '',
        f"新八组覆盖第 1–26 层时 Recall@6 为 {full['recall']:.2f}%，"
        f"完整命中率为 {full['exact']:.2f}%，有效请求 {full['requests']}/80。"
        '两条短测的 Prefill Gate 和 MoE 输出逐位一致，80 题生成、停止原因及原生路由与旧八组逐题一致。', '',
        f"旧八组历史计时为 {original['decode_ms_per_token']:.3f} ms/Token、"
        f"{original['request_seconds']:.3f} 秒/题。两版各计时一轮。", ''))
    (out / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    artifacts = [*out.iterdir(), ROOT / 'REPRODUCE.txt', ROOT / ARM / 'config.json',
                 ROOT / ARM / 'measurement.json', ROOT / 'owners' / f'ttft-{ARM}.json']
    return {str(p.relative_to(ROOT)): sha_file(p) for p in artifacts}


run = _derive(prior.run, (
    ('cfgs["control"])', 'cfgs[ARM])'),
    ('cfgs["control"]["source_sha256"]', 'cfgs[ARM]["source_sha256"]'),
), ROOT=ROOT, EXECUTION=EXECUTION, ARM=ARM, budget=budget, publish=publish, launch=launch,
    stage=stage, configurations=configurations, checked_rows=checked_rows, report=report)
main = rebind(prior.main, ROOT=ROOT, LABELS=LABELS, budget=budget, launch=launch, configurations=configurations,
              worker=worker, engine=engine, run=run)


if __name__ == '__main__':
    main()
