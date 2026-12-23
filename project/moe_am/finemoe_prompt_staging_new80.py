"""Replicate the frozen prefill staging comparison on a disjoint WildChat draw."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import finemoe_prompt_staging_80 as original
from . import paper_wildchat_data as paper
from .coarse_sources import word_5grams
from .common import atomic_json, digest, read_json, sha_file
from .finemoe_residual_copies import replace_once
from .wildchat_400_inputs import internal_identity_audit
from .wildchat_oneahead_data import identities, isolation, read_rows, validate_row


ENTRY = 'moe_am.finemoe_prompt_staging_new80'
UNIT = 'moe-finemoe-prompt-staging-new80-v1'
ROOT = original.ROOT.with_name('deepseek_finemoe_prompt_staging_428_new80_v1')
EXECUTION = original.EXECUTION.with_name(ROOT.name)
LABELS = {arm: original.LABELS[arm] for arm in ('control', 'direct', 'staged')}
SEED = 17
INPUT = ROOT / 'cohort.jsonl'
DRAW = ROOT / 'cohort_audit.json'
SOURCE = Path(__file__)
HASHED_FIELDS = ('native_ids', 'ranked_ids')
MATCH_FIELDS = ('id', 'category', 'input_ids_sha256', 'decode_steps', 'generated_ids', 'stop_reason',
                'native_ids_sha256', 'ranked_ids_sha256', 'recall', 'exact')

base, previous, rebind = original.base, original.previous, original.rebind
reference = original.reference
budget = rebind(original.budget, ROOT=ROOT, EXECUTION=EXECUTION)
publish = rebind(original.publish, ROOT=ROOT)
launch = rebind(original.launch, UNIT=UNIT, ENTRY=ENTRY)
stage = _derive(previous.stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                ROOT=ROOT, EXECUTION=EXECUTION, budget=budget)
read_measurement = rebind(original.read_measurement, ROOT=ROOT)


def near_duplicate(words, references):
    if not words:
        return False
    for other in references:
        if min(len(words), len(other)) * 10 >= max(len(words), len(other)) * 9:
            common = len(words & other)
            if 10 * common >= 9 * (len(words) + len(other) - common):
                return True
    return False


def draw_cohort(old):
    manifest_path = paper.ROOT / 'inputs/frozen_evaluation.json'
    manifest = read_json(manifest_path)
    main = manifest['streams']['main']
    main_path = Path(main['path'])
    if sha_file(main_path) != main['rows_sha256']:
        raise ValueError('The reviewed WildChat population has changed')
    population = read_rows(main_path)
    if Counter(r['category'] for r in population) != Counter({c: 200 for c in paper.CATEGORIES}):
        raise ValueError('The source must be the reviewed 1,600-request population')
    paths = paper.source_files()
    earlier = [paths[name] for name in ('master', 'old_validation', 'recent', 'extra')]
    exclude = [*old, *(row for path in earlier for row in read_rows(path))]
    used = identities(exclude)
    calibration_path = ROOT.parent / 'deepseek_paired_residual_speed_v1/config.json'
    calibration = read_json(calibration_path)
    calibrated = [row for label in ('development', 'confirmation') for row in calibration[label]]
    used['id'].update(row['id'] for row in calibrated)
    used['document_group'].update(row['document_group'] for row in calibrated)
    excluded_grams = [word_5grams(row['prompt']) for row in exclude]
    buckets = defaultdict(list)
    for row in population:
        if row['semantic_review_status'] == 'accepted_input_only_review' and not any(
                values & used[name] for name, values in identities([row]).items()):
            buckets[row['category'], row['length_bin']].append(row)
    # Follow the original category and input-length strata in the same positions.
    for bucket in buckets.values():
        bucket.sort(key=lambda row: (digest([SEED, 'prefill-staging-new80', row['id']]), row['id']), reverse=True)
    selected = []
    for previous_row in old:
        stratum = previous_row['category'], previous_row['length_bin']
        bucket = buckets[stratum]
        while bucket:
            row = bucket.pop()
            grams = word_5grams(row['prompt'])
            if not near_duplicate(grams, excluded_grams):
                validate_row(row)
                selected.append(row)
                excluded_grams.append(grams)
                break
        else:
            raise ValueError(f'Insufficient reviewed, isolated requests for {stratum}')
    proof = isolation(selected, exclude)
    internal_identity_audit([dict(cohort='prefill_staging_new80', row=row) for row in selected])
    meta = dict(seed=SEED, source={str(p): sha_file(p) for p in (manifest_path, main_path, *earlier, calibration_path)},
                population=len(population), requests=len(selected), isolation=proof, near_duplicate_jaccard=0.90,
                by_category=dict(Counter(row['category'] for row in selected)),
                old_order_sha256=digest([row['id'] for row in old]),
                order_sha256=digest([row['id'] for row in selected]),
                old_input_lengths=[len(row['input_ids']) for row in old],
                new_input_lengths=[len(row['input_ids']) for row in selected])
    return selected, meta


def native_bundle():
    proof = read_json(original.ROOT / 'staged/measurement.json')
    source = Path(proof['attempt']) / 'native'
    previous.checked_outputs(source, read_json(source / 'build.json')['files'])
    return source


def restore_native(_upstream, output):
    source = native_bundle()
    shutil.copytree(source, output)
    return next(output.glob('_cache*.so'))


def configurations():
    old_complete = original.ROOT / 'complete.json'
    previous.checked_outputs(original.ROOT, read_json(old_complete)['files'])
    frozen, old = original.configurations()
    cohort, audit = draw_cohort(old)
    budget(32 << 20)
    ROOT.mkdir(parents=True, exist_ok=True)
    body = ''.join(json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(',', ':')) + '\n'
                   for row in cohort)
    if INPUT.exists():
        if INPUT.read_text(encoding='utf-8') != body:
            raise ValueError('The new request cohort has already been frozen')
    else:
        with INPUT.open('x', encoding='utf-8') as stream:
            stream.write(body)
    if DRAW.exists():
        if read_json(DRAW) != audit:
            raise ValueError('The new cohort provenance changed')
    else:
        atomic_json(DRAW, audit)
    bindings = {str(path): sha_file(path) for path in (old_complete, INPUT, DRAW, native_bundle() / 'build.json')}
    cfgs = {}
    for arm in LABELS:
        settings = frozen[arm].copy()
        settings.pop('fine_reference_attempt')
        settings.update(input_path=str(INPUT), input_sha256=bindings[str(INPUT)],
                        request_ids=[row['id'] for row in cohort],
                        source_sha256={**settings['source_sha256'], SOURCE.name: sha_file(SOURCE)},
                        artifacts={**settings['artifacts'], **bindings})
        cfgs[arm] = settings
    if previous.baseline.load_cohort(cfgs['control']) != cohort:
        raise ValueError('The worker would use a different request order')
    return cfgs, cohort


def control_row(phase, index):
    proof = read_json(ROOT / 'control/measurement.json')
    return read_json(Path(proof['attempt']) / phase / f'{index:04d}.json')


def verify_request(row, phase, index, cfg):
    if row['id'] != cfg['request_ids'][index]:
        raise ValueError('Unexpected request in the fresh execution')
    for field in HASHED_FIELDS:
        row[field + '_sha256'] = digest(row.pop(field))
    if cfg['engine'] != 'control':
        verify_pair(row, control_row(phase, index))
    row['checked_against_new_control'] = cfg['engine'] != 'control'


def verify_pair(row, expected):
    if any(row[field] != expected[field] for field in MATCH_FIELDS):
        raise ValueError(f'The method changed generation, native routing or decode predictions for {row["id"]}')


def verify_rows(rows, arm, phase):
    for index, row in enumerate(rows):
        if row['checked_against_new_control'] is not (arm != 'control'):
            raise ValueError('The row has the wrong numerical verification receipt')
        if arm != 'control':
            verify_pair(row, control_row(phase, index))
        if row['decode_copy_bytes'] != 17_301_504 * (row['decode_demand_copies'] + row['decode_prefetch_copies']):
            raise ValueError('The decode copy counts do not match physical bytes')


verified_rows = _derive(original.verified_rows, (
    ('    source = Path(cfg["fine_reference_attempt"])\n    verify_rows(rows, source, "formal")',
     '    verify_rows(rows, arm, "formal")'),
    ('verify_rows(smoke, source, "smoke")', 'verify_rows(smoke, arm, "smoke")'),
), read_measurement=read_measurement, verify_rows=verify_rows)


def verify_smoke(row, arm, index):
    if row['checked_against_new_control'] is not (arm != 'control'):
        raise ValueError('Missing new-cohort smoke verification')
    verify_pair(row, control_row('smoke', index))


checked_rows = _derive(original.checked_rows, (
    ('        reference.baseline.compare_prompt(row, read_json(reference.smoke_reference() / name))',
     '        verify_smoke(row, arm, index)\n'
     '        reference.baseline.compare_prompt(row, control_row("smoke", index))'),
), ROOT=ROOT, verified_rows=verified_rows, control_row=control_row,
    verify_smoke=verify_smoke)


worker = rebind(original.worker, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, publish=publish,
                native=SimpleNamespace(build=restore_native))


engine = _derive(reference.engine, (
    ("prompt = arm == 'prompt'", "prompt = arm != 'control'\n"
     "    stage_buffers = native.STAGE_COUNT if arm == 'staged' else 0\n"
     "    if cfg['stage_buffers'] != stage_buffers or (arm == 'direct' and not args.smoke):\n"
     "        raise ValueError('Unexpected prompt staging or diagnostic scope')"),
    ('        frozen.previous.verify_request(row, phase, index, config)',
     '        verify_request(row, phase, index, config)'),
    ("expected = read_json(smoke_reference() / f'{index:04d}.json') if prompt else row",
     'expected = control_row(phase, index) if prompt else row'),
    ("                stack.enter_context(patch.object(timing, 'FineMoETimingNodes', runtime_types()))",
     "            runtime = runtime_types() if prompt else timing.FineMoETimingNodes\n"
     "            runtime = cache_runtime(runtime, stage_buffers, args.smoke)\n"
     "            stack.enter_context(patch.object(timing, 'FineMoETimingNodes', runtime))"),
), LABELS=LABELS, native=original.native, budget=budget, cache_runtime=original.cache_runtime,
    verify_request=verify_request, control_row=control_row)


report = _derive(original.report, (
    ("historical = read_json(reference.ROOT / 'report/metrics.json')",
     "historical = read_json(original.ROOT / 'report/metrics.json')"),
    ("artifacts = [ROOT / 'REPRODUCE.txt']", "artifacts = [ROOT / 'REPRODUCE.txt', INPUT, DRAW]"),
    ("# Prefill 残差预取 · 真实需求确认后入缓存", "# Prefill 残差预取 · 新 80 题复测"),
    ('正式对照使用同序 WildChat 80 题、428 个分层专家槽及 13 GB 显存采样目标。',
     '新 80 题从已审查的 WildChat 1,600 题中独立抽取。原 80 题与历史来源按身份及近重复排除。'
     '新旧各位置的类别与输入长度档一致。正式两组使用相同请求顺序、428 个分层槽和 13 GB 显存采样目标。'),
    ('    direct = [row for row in diagnostics',
     "    old_delta = historical['paired_changes']['ttft_ms']['per_request']\n"
     "    lines += ['', f'原 80 题的暂存组 TTFT 差值为 {old_delta:+.3f} ms。']\n"
     '    direct = [row for row in diagnostics'),
), ROOT=ROOT, checked_rows=checked_rows, original=original, INPUT=INPUT, DRAW=DRAW)


run = _derive(reference.run, (
    ('requests=80, smoke_requests=cfg["smoke_requests"]',
     'requests=cfg["formal_requests"], smoke_requests=cfg["smoke_requests"]'),
    ('requests=80, completed=80', 'requests=cfg["formal_requests"], completed=cfg["formal_requests"]'),
), ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish, launch=launch,
    stage=stage, configurations=configurations, checked_rows=checked_rows, report=report)
main = rebind(original.main, ROOT=ROOT, LABELS=LABELS, budget=budget, launch=launch,
              configurations=configurations, worker=worker, engine=engine, run=run)


if __name__ == '__main__':
    main()
