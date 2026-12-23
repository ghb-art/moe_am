"""Compare residual prefill speculation with the measured FineMoE prefill path."""

from contextlib import ExitStack
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import finemoe_prefill_overlap_80 as baseline
from . import finemoe_prompt_predict_native as native
from .common import atomic_json, read_json, sha_file
from .finemoe_prefill_overlap import audit_prefill, optimized_forward
from .finemoe_prompt_predict import SAMPLE_TOKENS, prompt_forward, runtime_types


ENTRY = 'moe_am.finemoe_prompt_predict_80'
UNIT = 'moe-finemoe-prompt-predict-428-80-v1'
ROOT = baseline.ROOT.with_name('deepseek_finemoe_prompt_predict_428_80_v1')
EXECUTION = baseline.EXECUTION.with_name(ROOT.name)
LABELS = {'control': '真实路由搬运', 'prompt': '加入 prefill 残差预测预取'}
SOURCES = (Path(__file__).name, 'finemoe_prompt_predict.py', 'finemoe_prompt_predict_native.py')

base, previous, rebind = baseline.base, baseline.previous, baseline.rebind
budget = rebind(baseline.budget, ROOT=ROOT, EXECUTION=EXECUTION)
publish = rebind(baseline.publish, ROOT=ROOT)
launch = rebind(baseline.launch, UNIT=UNIT, ENTRY=ENTRY)
stage = _derive(previous.stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                ROOT=ROOT, EXECUTION=EXECUTION, budget=budget)
read_measurement = rebind(baseline.read_measurement, ROOT=ROOT)
verified_rows = rebind(baseline.verified_rows, read_measurement=read_measurement)
smoke_reference = rebind(baseline.smoke_reference, ROOT=ROOT)
checked_rows = rebind(baseline.checked_rows, ROOT=ROOT, verified_rows=verified_rows, smoke_reference=smoke_reference)


def configurations():
    seal = read_json(baseline.ROOT / 'complete.json')
    if not seal['passed'] or seal['requests_per_method'] != 80:
        raise ValueError('Expected the completed prefill overlap benchmark')
    previous.checked_outputs(baseline.ROOT, seal['files'])
    original = read_json(baseline.ROOT / 'combined' / 'config.json')
    cohort = previous.baseline.load_cohort(original)
    baseline.checked_rows('combined', original, cohort)
    hashes = {**original['source_sha256'], **{name: sha_file(base.SOURCE / name) for name in SOURCES}}
    cfgs = {arm: dict(original, engine=arm, prefill_mode=arm, source_sha256=hashes,
                      prompt_samples=SAMPLE_TOKENS if arm == 'prompt' else 0,
                      prompt_copies_per_layer=1 if arm == 'prompt' else 0) for arm in LABELS}
    previous.sources_for(base.REFERENCE, cfgs['control'])
    return cfgs, cohort


def worker(job):
    frozen = base.frozen_runner()
    support = SimpleNamespace(SOURCES=EXECUTION / 'source', ports=frozen.base.ports,
                              baseline=frozen.base.baseline)
    rebind(frozen.worker, ROOT=ROOT, ENTRY=ENTRY, publish=publish,
           base=support, native=native)(job)


def engine(args):
    cfg = read_json(args.config)
    arm = cfg['engine']
    prompt = arm == 'prompt'
    if (arm not in LABELS or cfg['prefill_mode'] != arm or not cfg['batch_gather'] or not cfg['overlap_shared']
            or cfg['prompt_samples'] != (SAMPLE_TOKENS if prompt else 0)
            or cfg['prompt_copies_per_layer'] != int(prompt)):
        raise ValueError('The runtime does not match the frozen experiment')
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
            expected = read_json(smoke_reference() / f'{index:04d}.json') if prompt else row
            baseline.compare_prompt(row, expected)

    with ExitStack() as stack:
        def install(path):
            extension = frozen.previous.native.install(path)
            from .finemoe_residual_runtime import FineMoEResidual, ResidualLayer, author
            from . import finemoe_timing_nodes_runtime as timing

            if prompt:
                summarize = _derive(FineMoEResidual.summarize, (
                    ('if prefill[1] or min(*prefill, *decode) < 0:', 'if min(*prefill, *decode) < 0:'),
                    ('prefill_demand_copies=prefill[0], decode_demand_copies',
                     'prefill_demand_copies=prefill[0], prefill_prefetch_copies=prefill[1], decode_demand_copies'),
                ))
                stack.enter_context(patch.object(FineMoEResidual, 'summarize', summarize))
                stack.enter_context(patch.object(timing, 'FineMoETimingNodes', runtime_types()))
            forward = prompt_forward if prompt else optimized_forward
            stack.enter_context(patch.object(ResidualLayer, 'forward', forward(
                author.DeepSeekMoE.forward, author.torch, extension, gather=True, overlap=True)))
            return extension

        run = rebind(frozen.run_engine, ARMS={arm: frozen.MASK}, budget=budget,
                     native=SimpleNamespace(install=install), verify_request=verify)
        stack.enter_context(previous.hf_endpoints())
        stack.enter_context(patch.object(direct, 'run_engine', rebind(direct.run_engine, measure=measure)))
        run(args)


def prompt_metrics(rows):
    reports = [row['prompt_prediction'] for row in rows]
    keys = ('packets', 'scored_groups', 'expired_before_input', 'expired_after_input', 'input_bytes', 'input_ns',
            'compute_ns', 'queued', 'started', 'started_selected', 'predicted_events', 'sampled_events', 'hits', 'exact')
    counts = {key: sum(item.get(key, 0) for item in reports) for key in keys}
    for row, item in zip(rows, reports, strict=True):
        if (item['packets'] != 8 or item['started'] != row['prefill_prefetch_copies']
                or not 0 <= item['started_selected'] <= item['started'] <= item.get('queued', 0) <= 26
                or not 0 <= item['hits'] <= 6 * item['predicted_events'] <= 6 * item['sampled_events']):
            raise ValueError('Invalid prefill prediction coverage or copy accounting')
    counts['recall_at_6'] = counts['hits'] / (6 * counts['sampled_events'])
    counts['recall_at_6_when_predicted'] = (counts['hits'] / (6 * counts['predicted_events'])
                                           if counts['predicted_events'] else None)
    return counts


def report(cfgs, cohort):
    data, metrics, records = {}, {}, []
    for arm, cfg in cfgs.items():
        rows, proof = checked_rows(arm, cfg, cohort)
        data[arm] = rows
        scores = base.measurements(rows, proof['peak_sample_bytes'])
        scores['prefill_ms'] = previous.latency([row['prefill_ms'] for row in rows])
        scores['copies']['prefill_prefetch_copies'] = fmean(row.get('prefill_prefetch_copies', 0) for row in rows)
        metrics[arm] = scores
        for row in rows:
            prompt = row.get('prompt_prediction', {})
            records.append(dict(method=arm, request_id=row['id'], **{key: row[key] for key in
                ('ttft_ms', 'prefill_ms', 'tpot_ms', 'request_ms', 'decode_ms', 'decode_steps', 'prefill_demand_copies')},
                prefill_prefetch_copies=row.get('prefill_prefetch_copies', 0),
                started_selected=prompt.get('started_selected', 0), sampled_events=prompt.get('sampled_events', 0),
                prediction_events=prompt.get('predicted_events', 0), hits=prompt.get('hits', 0)))
    counts = prompt_metrics(data['prompt'])
    changes = base.compare(data['control'], data['prompt'])
    use_prompt = (changes['ttft_ms']['upper95'] < 0 and changes['tpot_ms']['upper95'] <= 0
                  and metrics['prompt']['tpot_ms']['p95'] <= metrics['control']['tpot_ms']['p95'])
    out = ROOT / 'report'
    out.mkdir(exist_ok=True)
    atomic_json(out / 'metrics.json', dict(methods=metrics, prompt=counts, paired_changes=changes,
                eligible=use_prompt, bootstrap=dict(seed=17, resamples=2000, unit='request')))
    previous.csv_table(out / 'by_request.csv', records)
    lines = ['# DeepSeek-V2-Lite · Prefill 残差预测预取', '',
             '同序 WildChat 80 题，13 GB 显存采样目标，428 个分层槽。两组共享已验证的 prefill 整理与共享 FFN 实现。'
             '预测组沿用 decode 的八组残差、历史检索和 Gate 分数。每组使用最多四个输入位置，每目标层最多预取一个缺失专家。', '',
             '| 方法 | TTFT 均值 / P95 ms | Prefill ms | TPOT 均值 / P95 ms | 完整请求秒 | Prefill 按需 / 预测复制每题 |',
             '|---|---:|---:|---:|---:|---:|']
    for arm, scores in metrics.items():
        first, decode, copies = scores['ttft_ms'], scores['tpot_ms'], scores['copies']
        lines.append(f"| {LABELS[arm]} | {first['mean']:.3f} / {first['p95']:.3f} |"
                     f" {scores['prefill_ms']['mean']:.3f} | {decode['mean']:.3f} / {decode['p95']:.3f} |"
                     f" {scores['request_ms']['mean']/1000:.3f} | {copies['prefill_demand_copies']:.2f} /"
                     f" {copies['prefill_prefetch_copies']:.2f} |")
    lines += ['', '| 指标 | 相对对照差值 | 配对 95% 区间 |', '|---|---:|---:|']
    for key, label in (('ttft_ms', 'TTFT ms'), ('tpot_ms', 'TPOT ms/Token'), ('request_ms', '请求 ms')):
        delta = changes[key]
        lines.append(f"| {label} | {delta['per_request']:+.3f} | [{delta['lower95']:+.3f}, {delta['upper95']:+.3f}] |")
    lines += ['', f"预测覆盖 {counts['predicted_events']:,}/{counts['sampled_events']:,} 个采样位置×层。"
                  f"提交了 {counts['started']:,} 笔专家复制，其中 {counts['started_selected']:,} 笔对应真实所需专家。"
                  '提交与之后的真实需求匹配，完成时点单独计量才可用于就绪率。', '',
              '两题 smoke 的 prefill Gate 和 MoE 输出逐位一致。完整 80 题的生成、停止原因、真实路由和 decode 预测排序逐题一致。',
              '每组一轮，区间为按请求配对重采样。', '',
              ('本轮达到 TTFT 与 TPOT 联合条件。' if use_prompt else '本轮同时改善 TTFT 和保持 TPOT 的条件尚未成立。'), '']
    (out / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    paths = [ROOT / 'REPRODUCE.txt', *out.iterdir()]
    for arm in cfgs:
        paths.extend((ROOT / arm / 'config.json', ROOT / arm / 'measurement.json', ROOT / 'owners' / f'ttft-{arm}.json'))
    return {str(path.relative_to(ROOT)): sha_file(path) for path in paths}


run = rebind(baseline.run, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish, launch=launch,
             stage=stage, configurations=configurations, checked_rows=checked_rows, report=report)
main = rebind(baseline.main, ROOT=ROOT, LABELS=LABELS, budget=budget, launch=launch, configurations=configurations,
              worker=worker, engine=engine, run=run)


if __name__ == '__main__':
    main()
