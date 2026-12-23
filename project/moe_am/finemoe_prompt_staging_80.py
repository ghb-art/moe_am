"""Diagnose early prompt evictions and test staged residual prefetching."""

from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import finemoe_prompt_predict_80 as reference
from . import finemoe_prompt_staging_native as native
from .common import atomic_json, digest, read_json, sha_file


ENTRY = 'moe_am.finemoe_prompt_staging_80'
UNIT = 'moe-finemoe-prompt-staging-428-80-v2'
ROOT = reference.ROOT.with_name('deepseek_finemoe_prompt_staging_428_80_v2')
EXECUTION = reference.EXECUTION.with_name(ROOT.name)
LABELS = {'direct': '预测直接入普通缓存', 'control': '真实路由搬运', 'staged': '预测先写临时缓冲'}
SOURCE = (Path(__file__).name, 'finemoe_prompt_staging_native.py')

base, previous, rebind = reference.base, reference.previous, reference.rebind
budget = rebind(reference.budget, ROOT=ROOT, EXECUTION=EXECUTION)
publish = rebind(reference.publish, ROOT=ROOT)
launch = rebind(reference.launch, UNIT=UNIT, ENTRY=ENTRY)
stage = _derive(previous.stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                ROOT=ROOT, EXECUTION=EXECUTION, budget=budget)
read_measurement = rebind(reference.read_measurement, ROOT=ROOT)
verified_rows = rebind(reference.verified_rows, read_measurement=read_measurement)


def configurations():
    seal = read_json(reference.ROOT / 'complete.json')
    if seal['passed'] is not True or seal['requests_per_method'] != 80:
        raise ValueError('The previous prompt experiment must be complete')
    previous.checked_outputs(reference.ROOT, seal['files'])
    original, cohort = reference.configurations()
    for arm, config in original.items():
        reference.checked_rows(arm, config, cohort)
    native.source_folder()
    hashes = {**original['prompt']['source_sha256'], **{name: sha_file(base.SOURCE / name) for name in SOURCE}}
    configs = {}
    for arm in LABELS:
        params = original['control' if arm == 'control' else 'prompt']
        configs[arm] = dict(params, engine=arm, prefill_mode=arm, source_sha256=hashes,
                            formal_requests=0 if arm == 'direct' else 80,
                            stage_buffers=native.STAGE_COUNT if arm == 'staged' else 0)
    previous.sources_for(base.REFERENCE, configs['control'])
    return configs, cohort


def worker(job):
    frozen = base.frozen_runner()
    support = SimpleNamespace(SOURCES=EXECUTION / 'source', ports=frozen.base.ports,
                              baseline=frozen.base.baseline)
    smoke_count = '        ("(\'smoke\', 2)", "(\'smoke\', cfg[\'smoke_requests\'])"),'
    supervisor = _derive(frozen.worker, ((smoke_count, smoke_count + '\n'
        '        ("(\'formal\', cfg[\'requests\'])", "(\'formal\', cfg[\'formal_requests\'])"),\n'
        '        ("completed=cfg[\'requests\']", "completed=cfg[\'formal_requests\'] or cfg[\'smoke_requests\']"),'),),
        ROOT=ROOT, ENTRY=ENTRY, publish=publish, base=support, native=native)
    supervisor(job)


def cache_runtime(cls, buffer_count, smoke):
    if not buffer_count and not smoke:
        return cls

    class PromptBufferRuntime(cls):
        def __init__(self, *args):
            try:
                super().__init__(*args)
                if buffer_count:
                    cache, torch = self.cache, self.torch
                    storage = torch.empty((buffer_count, cache.expert_bytes // 2),
                                          dtype=torch.bfloat16, device=cache.device)
                    self.counters.configure_prompt_stages(cache._native, storage[0].data_ptr(),
                                                          storage[1].data_ptr(), storage)
            except BaseException:
                if hasattr(self, 'hook'):
                    self.close()
                raise

        def begin_request(self, row):
            if buffer_count:
                self.stage_before = self.counters.prompt_stage_counts(self.cache._native)
            if smoke:
                self.counters.begin_prompt_trace(self.cache._native, self.iteration + 1)
            super().begin_request(row)

        def summarize(self, steps):
            row = super().summarize(steps)
            if buffer_count:
                current = self.counters.prompt_stage_counts(self.cache._native)
                used, ready = (b - a for a, b in zip(self.stage_before, current, strict=True))
                row['staging'] = dict(promoted=used, ready_at_promotion=ready,
                                      unused=row['prefill_prefetch_copies'] - used)
            if smoke:
                row['prompt_copy_trace'] = self.counters.end_prompt_trace(self.cache._native)
            return row

        def receipt(self):
            return dict(super().receipt(), staging_bytes=buffer_count * self.cache.expert_bytes)

    return PromptBufferRuntime


engine = _derive(reference.engine, (
    ("prompt = arm == 'prompt'", "prompt = arm != 'control'\n"
     "    stage_buffers = native.STAGE_COUNT if arm == 'staged' else 0\n"
     "    if cfg['stage_buffers'] != stage_buffers or (arm == 'direct' and not args.smoke):\n"
     "        raise ValueError('Unexpected prompt staging or diagnostic scope')"),
    ("expected = read_json(smoke_reference() / f'{index:04d}.json') if prompt else row",
     "expected = read_json(reference.smoke_reference() / f'{index:04d}.json')"),
    ("                stack.enter_context(patch.object(timing, 'FineMoETimingNodes', runtime_types()))",
     "            runtime = runtime_types() if prompt else timing.FineMoETimingNodes\n"
     "            runtime = cache_runtime(runtime, stage_buffers, args.smoke)\n"
     "            stack.enter_context(patch.object(timing, 'FineMoETimingNodes', runtime))"),
), LABELS=LABELS, native=native, reference=reference, budget=budget, cache_runtime=cache_runtime)


def copy_diagnosis(row, arm):
    """Follow which original resident was evicted and whether it was needed later."""
    demand, direct, staged, promoted = 0, 1, 2, 3
    counts = dict(demand=0, direct=0, staged=0, promoted=0, evictions_by_prefetch=0,
                  later_demand_for_victim=0, later_demand_for_prefetched=0)
    names = ('demand', 'direct', 'staged', 'promoted')
    evicted, predicted = set(), set()
    for kind, expert, victim in row['prompt_copy_trace']:
        if not (0 <= kind < len(names) and 0 <= expert < 26 * 64
                and (victim == -1 or (victim != expert and victim // 64 == expert // 64))):
            raise ValueError('Invalid native prefill copy record')
        counts[names[kind]] += 1
        if kind in (direct, staged):
            predicted.add(expert)
        if kind == direct and victim >= 0:
            evicted.add(victim)
            counts['evictions_by_prefetch'] += 1
        if kind == demand:
            counts['later_demand_for_victim'] += expert in evicted
            counts['later_demand_for_prefetched'] += expert in predicted
            evicted.discard(expert)
            predicted.discard(expert)
    if (counts['demand'] != row['prefill_demand_copies']
            or counts['direct'] + counts['staged'] != row.get('prefill_prefetch_copies', 0)
            or counts['promoted'] != row.get('staging', {}).get('promoted', 0)
            or (arm != 'direct' and counts['direct'])
            or (arm != 'staged' and counts['staged'])):
        raise ValueError('Native prompt diagnostics did not reconcile with physical copies')
    return counts


def check_staging(rows):
    totals = dict(promoted=0, ready_at_promotion=0, unused=0)
    for row in rows:
        counts = row['staging']
        if (not 0 <= counts['ready_at_promotion'] <= counts['promoted'] <= row['prompt_prediction']['started_selected']
                or counts['unused'] < 0
                or counts['promoted'] + counts['unused'] != row['prefill_prefetch_copies']):
            raise ValueError('Invalid staging copy lifecycle')
        for key in totals:
            totals[key] += counts[key]
    return totals


def checked_rows(arm, cfg, cohort):
    if cfg['formal_requests']:
        rows, proof = verified_rows(arm, cfg, cohort)
    else:
        rows = []
        directory = ROOT / arm
        proof_path = directory / 'measurement.json'
        proof = read_json(proof_path)
        owner = read_json(ROOT / 'owners' / f'ttft-{arm}.json')
        if (proof['binding'] != digest(cfg) or owner['sha256'] != sha_file(proof_path)
                or proof['passed'] is not True or proof['peak_sample_bytes'] > cfg['gpu_sample_bytes']):
            raise ValueError('Invalid prompt diagnostic receipt')
        previous.checked_outputs(directory, proof['files'])
        if (Path(proof['attempt']) / 'formal').exists():
            raise ValueError('The direct-admission arm is restricted to smoke')
    folder = Path(proof['attempt'])
    manifest = read_json(folder / 'native/build.json')['files']
    previous.checked_outputs(folder / 'native', manifest)
    for index in range(cfg['smoke_requests']):
        name = f'{index:04d}.json'
        row = read_json(folder / 'smoke' / name)
        reference.baseline.compare_prompt(row, read_json(reference.smoke_reference() / name))
        copy_diagnosis(row, arm)
    if arm == 'staged':
        complete = read_json(folder / 'formal/complete.json')
        if complete['settings']['staging_bytes'] != cfg['stage_buffers'] * cfg['expert_slot_bytes'] // cfg['expert_slots']:
            raise ValueError('The prompt staging storage differs from its declared size')
        check_staging(rows)
    return rows, proof


def report(cfgs, cohort):
    data, metrics, diagnostics, records = {}, {}, [], []
    out = ROOT / 'report'
    out.mkdir(exist_ok=True)
    artifacts = [ROOT / 'REPRODUCE.txt']
    manifests = []
    for arm, cfg in cfgs.items():
        rows, proof = checked_rows(arm, cfg, cohort)
        folder = Path(proof['attempt'])
        manifests.append(read_json(folder / 'native/build.json')['files'])
        artifacts.extend((ROOT / arm / 'config.json', ROOT / arm / 'measurement.json',
                          ROOT / 'owners' / f'ttft-{arm}.json', folder / 'native/build.json'))
        for index in range(cfg['smoke_requests']):
            path = folder / 'smoke' / f'{index:04d}.json'
            row = read_json(path)
            diagnostics.append(dict(method=arm, request_id=row['id'], **copy_diagnosis(row, arm)))
            artifacts.append(path)
        if not rows:
            continue
        data[arm] = rows
        scores = base.measurements(rows, proof['peak_sample_bytes'])
        scores.update(prefill_ms=previous.latency([row['prefill_ms'] for row in rows]),
                      prefill_prefetch_copies=fmean(row.get('prefill_prefetch_copies', 0) for row in rows))
        metrics[arm] = scores
        for row, item in zip(rows, cohort, strict=True):
            records.append(dict(method=arm, request_id=row['id'], input_tokens=len(item['input_ids']),
                                **{key: row[key] for key in ('ttft_ms', 'prefill_ms', 'tpot_ms', 'request_ms',
                                   'decode_ms', 'decode_steps', 'prefill_demand_copies')},
                                prefill_prefetch_copies=row.get('prefill_prefetch_copies', 0),
                                **row.get('staging', dict(promoted=0, ready_at_promotion=0, unused=0))))
    if any(manifest != manifests[0] for manifest in manifests[1:]):
        raise ValueError('The three policies used different native cache binaries')
    changes = base.compare(data['control'], data['staged'])
    counts = check_staging(data['staged'])
    prompt = reference.prompt_metrics(data['staged'])
    eligible = (changes['ttft_ms']['upper95'] < 0 and changes['tpot_ms']['upper95'] <= 0
                and metrics['staged']['tpot_ms']['p95'] <= metrics['control']['tpot_ms']['p95'])
    historical = read_json(reference.ROOT / 'report/metrics.json')
    atomic_json(out / 'metrics.json', dict(methods=metrics, paired_changes=changes, staging=counts,
                prompt=prompt, previous=historical, selected='staged' if eligible else 'control',
                bootstrap=dict(seed=17, resamples=2000, unit='paired request')))
    previous.csv_table(out / 'by_request.csv', records)
    previous.csv_table(out / 'smoke_copies.csv', diagnostics)
    lines = ['# Prefill 残差预取 · 真实需求确认后入缓存', '',
             '正式对照使用同序 WildChat 80 题、428 个分层专家槽及 13 GB 显存采样目标。'
             '预测仍使用已有残差检索、八组和四个采样位置。两个 BF16 临时缓冲共占 34,603,008 字节。'
             '预测先搬进临时缓冲。真实路由需要时，沿用常规槽的选槽规则，并从临时缓冲在 GPU 内复制。', '',
             '| 方法 | TTFT ms | Prefill ms | TPOT ms/Token | 请求秒 | Prefill 按需复制/题 | Prefill 预测复制/题 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for arm, result in metrics.items():
        lines.append(f"| {LABELS[arm]} | {result['ttft_ms']['mean']:.3f} | {result['prefill_ms']['mean']:.3f} |"
                     f" {result['tpot_ms']['mean']:.3f} | {result['request_ms']['mean']/1000:.3f} |"
                     f" {result['copies']['prefill_demand_copies']:.3f} | {result['prefill_prefetch_copies']:.3f} |")
    lines += ['', '| 相对同轮真实路由搬运 | 差值 | 配对 95% 区间 |', '|---|---:|---:|']
    for key, title in (('ttft_ms', 'TTFT ms'), ('tpot_ms', 'TPOT ms/Token'),
                       ('decode_ms_per_token', 'Decode 墙钟 ms/Token'), ('request_ms', '完整请求 ms')):
        values = changes[key]
        lines.append(f"| {title} | {values['per_request']:+.3f} | [{values['lower95']:+.3f}, {values['upper95']:+.3f}] |")
    direct = [row for row in diagnostics if row['method'] == 'direct']
    evicted = sum(row['evictions_by_prefetch'] for row in direct)
    reloaded = sum(row['later_demand_for_victim'] for row in direct)
    copied_again = sum(row['later_demand_for_prefetched'] for row in direct)
    lines += ['', f'两题诊断中，直接预取换出普通驻留专家 {evicted} 次，其中 {reloaded} 次换出的专家随后按需重载。'
              f'另有 {copied_again} 次按需复制指向已直接预取过的专家。两项可能涉及同一笔后续复制。', '',
              f"80 题暂存预取实际提交 {prompt['started']:,} 笔，真实需求确认并入槽 {counts['promoted']:,} 笔，"
              f"其中 {counts['ready_at_promotion']:,} 笔在入槽时已完成 H2D，{counts['unused']:,} 笔未转入普通槽。"
              '就绪时点为首次请求该权重或真实下一专家提前加载时。', '',
              '三组两题的 prefill Gate 和 MoE 输出逐位一致。正式两组的生成、停止原因、原生路由和 decode 预测排序逐题一致。'
              '每组正式计时一轮，区间按请求配对重采样。', '',
              '本轮通过 TTFT 和 TPOT 联合条件。' if eligible else '本轮采用真实路由搬运作为首选。', '']
    (out / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    return {str(path.relative_to(ROOT)): sha_file(path) for path in (*artifacts, *out.iterdir())}


run = _derive(reference.run, (
    ('requests=80, smoke_requests=cfg["smoke_requests"]', 'requests=cfg["formal_requests"], smoke_requests=cfg["smoke_requests"]'),
    ('requests=80, completed=80', 'requests=cfg["formal_requests"], completed=cfg["formal_requests"]'),
), ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish, launch=launch,
    stage=stage, configurations=configurations, checked_rows=checked_rows, report=report)
main = rebind(reference.main, ROOT=ROOT, LABELS=LABELS, budget=budget, launch=launch,
              configurations=configurations, worker=worker, engine=engine, run=run)


if __name__ == '__main__':
    main()
