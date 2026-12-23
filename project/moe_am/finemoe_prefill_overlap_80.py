"""Measure one-pass activation gather and shared-FFN overlap on WildChat 80."""

from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import finemoe_prefill_80 as base
from . import finemoe_prefill_overlap_native as native
from .common import atomic_json, read_json, sha_file
from .finemoe_prefill_overlap import audit_prefill, optimized_forward


ENTRY = 'moe_am.finemoe_prefill_overlap_80'
UNIT = 'moe-finemoe-prefill-overlap-428-80-v1'
ROOT = base.ROOT.with_name('deepseek_finemoe_prefill_overlap_428_80_v1')
EXECUTION = base.EXECUTION.with_name(ROOT.name)
PREFIX = 'grouped_next'
MODES = {'control': (False, False), 'gather': (True, False),
         'shared': (False, True), 'combined': (True, True)}
LABELS = {'control': '上一版分组＋提前搬运', 'gather': '每层一次整理输入',
          'shared': '共享 FFN 覆盖首笔搬运', 'combined': '两项同时启用'}
AUDIT_FIELDS = ('prefill_gate_sha256', 'prefill_moe_sha256')
sources = (Path(__file__).name, 'finemoe_prefill_overlap.py', 'finemoe_prefill_overlap_native.py')

previous, rebind = base.previous, base.previous.rebind
budget = rebind(base.budget, ROOT=ROOT, EXECUTION=EXECUTION)
publish = rebind(base.publish, ROOT=ROOT)
launch = rebind(base.launch, UNIT=UNIT, ENTRY=ENTRY)
stage = _derive(previous.stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                ROOT=ROOT, EXECUTION=EXECUTION, budget=budget)
read_measurement = rebind(base.read_measurement, ROOT=ROOT)
verified_rows = rebind(base.checked_rows, read_measurement=read_measurement)


def configurations():
    seal = read_json(base.ROOT / 'complete.json')
    if not seal['passed'] or seal['requests_per_method'] != 80:
        raise ValueError('The accepted prefill benchmark is required')
    previous.checked_outputs(base.ROOT, seal['files'])
    original = read_json(base.ROOT / PREFIX / 'config.json')
    cohort = previous.baseline.load_cohort(original)
    base.checked_rows(PREFIX, original, cohort)
    native.frozen_native()
    hashes = {**original['source_sha256'], **{name: sha_file(base.SOURCE / name) for name in sources}}
    cfgs = {arm: dict(original, engine=arm, prefill_mode=arm, batch_gather=gather, overlap_shared=shared,
                      source_sha256=hashes, smoke_requests=2)
            for arm, (gather, shared) in MODES.items()}
    previous.sources_for(base.REFERENCE, cfgs['control'])
    return cfgs, cohort


def worker(job):
    frozen = base.frozen_runner()
    support = SimpleNamespace(SOURCES=EXECUTION / 'source', ports=frozen.base.ports,
                              baseline=frozen.base.baseline)
    rebind(frozen.worker, ROOT=ROOT, ENTRY=ENTRY, publish=publish,
           base=support, native=native)(job)


def smoke_reference():
    proof = read_json(ROOT / 'control' / 'measurement.json')
    return Path(proof['attempt']) / 'smoke'


def compare_prompt(row, expected):
    for key in AUDIT_FIELDS:
        if len(row[key]) != 26 or row[key] != expected[key]:
            raise ValueError(f'Prompt {key} changed for {row["id"]}')


def engine(args):
    cfg = read_json(args.config)
    arm = cfg['engine']
    if cfg['prefill_mode'] != arm or (cfg['batch_gather'], cfg['overlap_shared']) != MODES[arm]:
        raise ValueError('The engine does not match its prefill policy')
    previous.checked_outputs(base.SOURCE, {name: value for name, value in cfg['source_sha256'].items()
                                           if name != base.FROZEN_RUNNER})
    frozen = base.frozen_runner()
    direct = frozen.previous.reference.direct
    measure = previous.timed_measure(direct.run_engine.__globals__['measure'])
    if args.smoke:
        measure = audit_prefill(measure)

    def verify(row, phase, index, config):
        frozen.previous.verify_request(row, phase, index, config)
        if phase == 'smoke':
            expected = row if arm == 'control' else read_json(smoke_reference() / f'{index:04d}.json')
            compare_prompt(row, expected)

    with ExitStack() as stack:
        def install(path):
            extension = frozen.previous.native.install(path)
            from .finemoe_residual_runtime import ResidualLayer, author

            forward = optimized_forward(author.DeepSeekMoE.forward, author.torch, extension,
                                        gather=cfg['batch_gather'], overlap=cfg['overlap_shared'])
            stack.enter_context(patch.object(ResidualLayer, 'forward', forward))
            return extension

        run = rebind(frozen.run_engine, ARMS={arm: frozen.MASK}, budget=budget,
                     native=SimpleNamespace(install=install), verify_request=verify)
        stack.enter_context(previous.hf_endpoints())
        stack.enter_context(patch.object(direct, 'run_engine', rebind(direct.run_engine, measure=measure)))
        run(args)


def checked_rows(arm, cfg, cohort):
    rows, proof = verified_rows(arm, cfg, cohort)
    folder = Path(proof['attempt'])
    reference = smoke_reference()
    for i in range(cfg['smoke_requests']):
        path = f'{i:04d}.json'
        compare_prompt(read_json(folder / 'smoke' / path), read_json(reference / path))
    manifest = read_json(folder / 'native/build.json')['files']
    previous.checked_outputs(folder / 'native', manifest)
    expected = read_json(reference.parent / 'native/build.json')['files']
    if manifest != expected:
        raise ValueError('The policies used different native cache binaries')
    return rows, proof


def report(cfgs, cohort):
    data, metrics, records, paths = {}, {}, [], [ROOT / 'REPRODUCE.txt']
    for arm, cfg in cfgs.items():
        rows, proof = checked_rows(arm, cfg, cohort)
        data[arm] = rows
        metrics[arm] = base.measurements(rows, proof['peak_sample_bytes'])
        paths.extend(ROOT / arm / name for name in ('config.json', 'measurement.json'))
        paths.append(ROOT / 'owners' / f'ttft-{arm}.json')
        for row, prompt in zip(rows, cohort, strict=True):
            records.append(dict(method=arm, request_id=row['id'], input_tokens=len(prompt['input_ids']),
                                **{key: row[key] for key in ('ttft_ms', 'tpot_ms', 'decode_ms', 'decode_steps',
                                   'request_ms', 'prefill_demand_copies', 'decode_demand_copies', 'decode_prefetch_copies')}))
    changes = {arm: base.compare(data['control'], rows) for arm, rows in data.items() if arm != 'control'}
    eligible = [arm for arm, change in changes.items() if change['ttft_ms']['upper95'] < 0
                and all(change[key]['upper95'] <= 0 for key in ('tpot_ms', 'decode_ms_per_token'))
                and metrics[arm]['tpot_ms']['p95'] <= metrics['control']['tpot_ms']['p95']]
    selected = min(eligible, key=lambda arm: metrics[arm]['ttft_ms']['mean'], default=None)
    out = ROOT / 'report'
    out.mkdir(exist_ok=True)
    atomic_json(out / 'metrics.json', dict(methods=metrics, paired_changes=changes, selected=selected,
                bootstrap=dict(seed=17, resamples=2000, unit='request')))
    previous.csv_table(out / 'by_request.csv', records)
    lines = ['# DeepSeek-V2-Lite · 428 槽 prefill 输入整理与共享 FFN', '',
             '同序 WildChat 80 题共四组。13 GB 显存采样目标。对照是上一版真实路由分组加提前搬运下一个专家。'
             '新策略保持原生 Gate、专家与 Token 顺序、BF16 累加和单 Token 解码。', '',
             '| 方法 | TTFT 均值 / P95 ms | TPOT 均值 / P95 ms | Decode ms/Token | 请求秒 | Prefill 复制/题 |',
             '|---|---:|---:|---:|---:|---:|']
    for arm, scores in metrics.items():
        ttft, tpot = scores['ttft_ms'], scores['tpot_ms']
        lines.append(f"| {LABELS[arm]} | {ttft['mean']:.3f} / {ttft['p95']:.3f} |"
                     f" {tpot['mean']:.3f} / {tpot['p95']:.3f} | {scores['decode_ms_per_token']['mean']:.3f} |"
                     f" {scores['request_ms']['mean'] / 1000:.3f} | {scores['copies']['prefill_demand_copies']:.1f} |")
    lines += ['', '| 相对对照 | TTFT 差值与 95% 区间 ms | TPOT 差值与 95% 区间 ms/Token |', '|---|---:|---:|']
    for arm, change in changes.items():
        values = [f"{change[key]['per_request']:+.3f} [{change[key]['lower95']:+.3f}, {change[key]['upper95']:+.3f}]"
                  for key in ('ttft_ms', 'tpot_ms')]
        lines.append(f"| {LABELS[arm]} | {' | '.join(values)} |")
    lines += ['', '两题 smoke 的各 MoE 层 prefill 输出和 Gate ID 逐位一致。80 题生成 Token、停止原因、原生路由和'
                  '预测排序全部一致。每组计时一轮，区间采用 2,000 次请求级配对重采样。', '',
              f'首选候选为{LABELS[selected]}。' if selected else '三项试验均未达到同时改善 TTFT 和保持 decode 表现的条件。', '']
    (out / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    return {str(path.relative_to(ROOT)): sha_file(path) for path in (*paths, *out.iterdir())}


run = rebind(base.run, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish, launch=launch,
             stage=stage, configurations=configurations, checked_rows=checked_rows, report=report)
main = rebind(base.main, ROOT=ROOT, LABELS=LABELS, budget=budget, launch=launch, configurations=configurations,
              worker=worker, engine=engine, run=run)


if __name__ == '__main__':
    main()
