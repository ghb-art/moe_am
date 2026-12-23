"""Queue the WildChat predictor-only comparison after all Qwen timing runs close."""

from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path
from statistics import fmean
import csv
from hashlib import sha256
import os
import shlex
import subprocess
import sys
from time import sleep
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import qwen36_wildchat_24g as qwen, qwen36_wildchat_campaign as current
from .cache_followup_queue import checked_outputs, service_state, stage_attempt
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .grouped_budget_compare import interval
from .paper_wildchat_supervisor import budget as stream_budget
from .wildchat_predictor_probe import PREDICTORS, PredictorProbe


ENTRY = 'moe_am.wildchat_predictor_accuracy'
UNIT = 'moe-wildchat-predictor-accuracy-cross-model'
ROOT = qwen.ROOT.with_name('deepseek_qwen_wildchat_predictor_accuracy_v1')
EXECUTION = qwen.EXECUTION.with_name(ROOT.name)
DEEP = qwen.ROOT.with_name('deepseek_six_method_ttft_80_v2') / 'demand_gate'
FAMILIES = {'deepseek': ('DeepSeek-V2-Lite', 6, 26), 'qwen': ('Qwen3.6-35B-A3B', 8, 39)}
METHODS = dict(ours='残差预测', finemoe='FineMoE', dali='DALI', fate='Fate',
               infinity='MoE-Infinity', mixtral='Mixtral Offloading')


def budget(additional=0):
    usage = stream_budget(additional, root=ROOT, execution=EXECUTION)
    if usage['new_bytes'] + additional > 64 << 20:
        raise RuntimeError('The predictor comparison would exceed 64 MiB')


def publish(phase, **details):
    atomic_json(ROOT / 'status.json', dict(phase=phase, at=now(), **details))


def references(family):
    from .qwen36_wildchat_report import load

    ids = [r['id'] for r in qwen.requests()]
    if family == 'qwen':
        accepted = load('ours', ids)
        if accepted is None:
            raise ValueError('Expected the accepted Qwen residual predictions')
        actual = accepted[0]
    else:
        proof = read_json(DEEP / 'measurement.json')
        if proof['passed'] is not True or proof['binding'] != digest(read_json(DEEP / 'config.json')):
            raise ValueError('Expected the accepted DeepSeek residual predictions')
        checked_outputs(DEEP, proof['files'])
        folder = Path(proof['attempt']) / 'formal'
        actual = [read_json(folder / f'{i:04d}.json') for i in range(len(ids))]
    if len(actual) != len(ids) or {row['id'] for row in actual} != set(ids):
        raise ValueError('The native reference used a different WildChat cohort')
    return {row['id']: row for row in actual}


def configuration(family):
    from .qwen36_finemoe_cache import AUTHOR
    from .qwen36_wildchat_infinity import REVIEW, STORE

    engine = DEEP / 'config.json' if family == 'deepseek' else qwen.ROOT / 'ours/config.json'
    measurement = engine.with_name('measurement.json' if family == 'deepseek' else 'timing.json')
    paths = (Path(__file__), Path(sys.modules[PredictorProbe.__module__].__file__), engine, measurement,
             AUTHOR / 'finemoe/memory/expert_map.py', REVIEW / 'moe_infinity/memory/expert_predictor.py',
             REVIEW / 'moe_infinity/memory/expert_tracer.py', STORE / 'moe_store/parsing/hf_config.py')
    return dict(family=family, cohort_sha256=qwen.DATA_SHA, engine_config=str(engine),
                max_new_tokens=65, common_first_layer=2, files={str(p): sha_file(p) for p in paths})


def verify_truth(family, probe, result, reference):
    ids = [[step[layer] for layer in probe.layers] for step in probe.truth]
    if family == 'deepseek':
        captured = digest(ids)
        actual, original = digest(result['native_ids']), reference['native_ids_sha256']
        same_input = result['input_ids_sha256'] == reference['input_ids_sha256']
    else:
        captured = sha256(probe.torch.tensor(ids, dtype=probe.torch.int64).numpy().tobytes()).hexdigest()
        actual, original = result['native_sha256'], reference['native_sha256']
        same_input = result['input_ids'] == reference['input_ids']
    if not same_input or captured != actual:
        raise ValueError(f'{family} input identity or captured routes differ at {result["id"]}')
    return dict(generation_equal=all(result[k] == reference[k] for k in ('generated_ids', 'stop_reason')),
                routing_equal=actual == original)


def deepseek_worker(cfg, attempt, lease, measure):
    from . import finemoe_residual_80 as residual, finemoe_timing_nodes_80 as timing
    from .native_baselines_80 import load_cohort

    base = timing.reference
    frozen = read_json(cfg['engine_config'])
    original = Path(read_json(DEEP / 'measurement.json')['attempt']) / 'native'
    build = read_json(original / 'build.json')
    checked_outputs(original, build['files'])
    binary, = (original / file for file in build['files'] if file.endswith('.so'))
    sys.path.insert(0, frozen['author_path'])
    os.environ['FINEMOE_RESIDUAL_NATIVE'] = str(binary)
    by_id = {row['id']: row for row in load_cohort(frozen)}
    rows = [by_id[item['id']] for item in qwen.requests()]

    def observed(engine, row, maximum):
        def generate():
            result = residual.measure(engine, row, maximum)
            result.update(engine.summarize(result['decode_steps']))
            return result

        return measure(engine.model, row, generate)

    def compact(row, _phase, _index, _cfg):
        for key in ('native_ids', 'ranked_ids'):
            row[key + '_sha256'] = digest(row.pop(key))

    reference = SimpleNamespace(LAYER_SLOTS=base.LAYER_SLOTS, validate_policy=base.validate_policy,
                 direct=SimpleNamespace(run_engine=rebind(base.direct.run_engine, measure=observed,
                                        baseline=SimpleNamespace(load_cohort=lambda _config: rows))))
    engine = rebind(timing.run_engine, reference=reference, ARMS={frozen['engine']: frozen['timing_nodes']},
                    budget=budget, verify_request=compact)
    engine(SimpleNamespace(config=Path(cfg['engine_config']), output=attempt / 'native',
                          lease=lease, model=Path(frozen['model_path']), smoke=False))
    return len(rows)


def qwen_worker(cfg, attempt, sampler, measure):
    import torch
    from .token_endpoint_timing import hf_endpoints

    _, _, history = qwen.prior.inputs()
    model, modules, tokenizer, _ = qwen.prior.runtime.load_model(qwen.spec.MODEL_PATH, sampler)
    with torch.inference_mode(), hf_endpoints(), ExitStack() as stack:
        engine, scorer, bank, _ = qwen.build_engine(model, modules, 'ours', attempt, sampler, history)
        stack.callback(engine.close)
        rows = qwen.requests()
        for row in rows:
            sampler()
            measure(model, row, lambda *args: qwen.measure(*args)[0],
                    model, tokenizer, engine, scorer, bank, row, sampler, cfg['max_new_tokens'], history=history)
    return len(rows)


def worker(path):
    from .cache_transfer_probe import enforce_device_limit, nvml_snapshot
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .local_single_thread_worker import configure_environment
    from .paper1600_cleanup import close_resources

    configure_environment({'threads': 1})
    import torch

    torch.set_num_threads(1)
    job = read_json(path)
    family = job['arm']
    folder = ROOT / family
    cfg = configuration(family)
    if cfg != read_json(folder / 'config.json') or job['binding'] != digest(cfg):
        raise ValueError('The predictor sources or cohort changed after scheduling')
    lease = job['lease_path']
    check_lease(lease)
    old = references(family)
    attempt = folder / 'attempts' / job['attempt_nonce']
    attempt.mkdir(parents=True)
    enforce = enforce_device_limit if family == 'deepseek' else qwen.prior.enforce
    sampler = SampledMemoryGuard(nvml_snapshot, enforce, lease, fault_path=attempt / 'memory_fault.json').start()
    stack, files, probe = ExitStack(), {}, None

    def measure(model, row, run, *args, history=()):
        nonlocal probe
        if probe is None:
            probe = PredictorProbe(model, family, history)
            stack.callback(probe.close)
        sampler()
        probe.begin()
        actual = run(*args)
        agreement = verify_truth(family, probe, actual, old[row['id']])
        scores = probe.finish(actual['decode_steps'])
        scores['ours'] = {key: actual[key] for key in ('recall', 'layers')}
        output = attempt / f'{len(files) + 1:03d}.json'
        budget(128 << 10)
        atomic_json(output, dict(id=row['id'], category=row['category'], steps=actual['decode_steps'],
                                scores=scores, **agreement))
        files[str(output.relative_to(folder))] = sha_file(output)
        publish('scoring', model=family, requests=len(files), total=80)
        return actual

    try:
        with stack:
            count = (deepseek_worker(cfg, attempt, lease, measure) if family == 'deepseek'
                     else qwen_worker(cfg, attempt, sampler, measure))
        if count != 80 or len(files) != count:
            raise ValueError('The accuracy request stream is incomplete')
    finally:
        close_resources(None, sampler, sys.exception(), close_slots=None)
    check_lease(lease)
    proof = dict(**{k: job[k] for k in ('stage', 'arm', 'policy', 'round', 'binding')},
                 passed=True, requests=count, files=files, peak_sample_bytes=sampler.max_device_used_bytes)
    atomic_json(folder / 'measurement.json', proof)
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
                stage=job['hint_stage'], resources_closed=True, completed=count, at=now()))


def per_request(score, last_layer, width):
    layers = [item for item in score['layers'] if not item['first'] and 2 <= item['layer'] <= last_layer]
    if not layers:
        return None
    return dict(recall=100*fmean(l['hits'] / (width*l['events']) for l in layers),
                exact=100*fmean(l['exact'] / l['events'] for l in layers),
                coverage=100*fmean(1 - l['missing'] / l['events'] for l in layers),
                events=sum(l['events'] for l in layers))


def report():
    budget(1 << 20)
    tables, details, paired, reference = {}, [], {}, {}
    ids = [row['id'] for row in qwen.requests()]
    for family, (_, width, last_layer) in FAMILIES.items():
        folder = ROOT / family
        proof = read_json(folder / 'measurement.json')
        checked_outputs(folder, proof['files'])
        rows = [read_json(folder / path) for path in sorted(proof['files'])]
        if proof['passed'] is not True or [row['id'] for row in rows] != ids:
            raise ValueError('Expected the same 80 prompts for both accuracy runs')
        reference[family] = {key: sum(row[key] for row in rows) for key in ('generation_equal', 'routing_equal')}
        tables[family] = {}
        for method in (*PREDICTORS, 'ours'):
            results = []
            for row in rows:
                if (m := per_request(row['scores'][method], last_layer, width)) is not None:
                    results.append(m)
                    details.append(dict(model=family, method=method, id=row['id'], category=row['category'], **m))
            tables[family][method] = dict(requests=len(results), events=sum(r['events'] for r in results),
                                          **{k: fmean(r[k] for r in results) for k in ('recall', 'exact', 'coverage')})
    for method in (*PREDICTORS, 'ours'):
        ds = {r['id']: r['recall'] for r in details if r['model'] == 'deepseek' and r['method'] == method}
        diffs = [(r['category'], r['recall'] - ds[r['id']]) for r in details
                 if r['model'] == 'qwen' and r['method'] == method and r['id'] in ds]
        paired[method] = dict(requests=len(diffs), delta95=interval(diffs))
    atomic_json(ROOT / 'metrics.json', dict(models=tables, paired=paired, reference_agreement=reference))
    with (ROOT / 'by_request.csv').open('w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)

    def format_score(family, method):
        values = tables[family][method]
        return ' | '.join(f'{values[key]:.2f}%' for key in ('recall', 'exact', 'coverage'))

    lines = ['# WildChat 80 跨模型专家预测准确率', '',
             '| 方法 | DeepSeek Recall@6 | 完整 Top-6 | 预测覆盖 | Qwen Recall@8 | 完整 Top-8 | 预测覆盖 | Qwen − DeepSeek（百分点） |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for method, name in METHODS.items():
        values = '— | — | — | — | — | —' if method == 'mixtral' else (
            format_score('deepseek', method) + ' | ' + format_score('qwen', method))
        delta = '—' if method == 'mixtral' else f'{paired[method]["delta95"][0]:+.2f}'
        lines.append(f'| {name} | {values} | {delta} |')
    lines += ['', '同一批 80 条提示均按此前 Qwen 计时的顺序运行。DeepSeek 使用物理层 2–26，Qwen 使用物理层 2–39。'
                 '主集排除首个 decode，每题先对层等权，再对请求等权。缺少预测的位置按空集合计入。', '',
              '预测统一对照本次各模型的真实 BF16 路由。FineMoE 保留语义查询和三层轨迹预测，'
              'DALI 使用各自冻结的层间校准，Fate 使用源 Norm 和目标 Gate，MoE-Infinity 取 EAM 下一层排名。'
              '这里只评分候选，统一取模型原生 Top-k。实际搬运数量、量化生成、调度和就绪率在系统报告中分别记录。'
              'Mixtral Offloading 走原生路由后的按需缓存，对应的预测准确率不适用。', '',
              '逐请求结果、有效事件与 2,000 次分层配对重采样区间见 CSV 和 metrics.json。'
              '两个模型的专家规模和 Top-k 不同，模型间差值应结合各自的预测与路由任务解读。']
    lines += ['', '与先前计时运行逐题对照的生成和真实路由一致数', '']
    for family, (name, _, _) in FAMILIES.items():
        a = reference[family]
        lines.append(f'- {name} 生成 {a["generation_equal"]}/80，路由 {a["routing_equal"]}/80。')
    (ROOT / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run_stage(family):
    from . import gamma_async_guard
    from .qwen36_wildchat_infinity import REVIEW

    folder = ROOT / family
    folder.mkdir(exist_ok=True)
    cfg = configuration(family)
    path = folder / 'config.json'
    if path.exists() and read_json(path) != cfg:
        raise ValueError('The frozen accuracy configuration changed')
    atomic_json(path, cfg)
    edits = [("'moe_am.cache_followup_live'", repr(ENTRY))]
    if family == 'qwen':
        edits.append(('from .paper1600_run_control import MODEL_PATH', 'from .qwen36_spec import MODEL_PATH'))
    stage = _derive(stage_attempt, tuple(edits), ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)
    original = gamma_async_guard.build_gpu_command

    def mount(monitor, argv, **options):
        monitor.extra_mounts.append((str(REVIEW), str(REVIEW), True))
        return original(monitor, argv, **options)

    tag = f'wildchat-accuracy-{family}'
    publish('waiting_for_gpu', model=family)
    with patch.object(gamma_async_guard, 'build_gpu_command', mount):
        stage(tag, folder / 'measurement.json', None, gpu=True,
              job=dict(stage=tag, arm=family, policy='accuracy', round=0, binding=digest(cfg)))


def run():
    from .paper1600_run_control import require_controller_limits
    from .qwen36_wildchat_report import load

    require_controller_limits()
    budget(12 << 20)
    ROOT.mkdir(exist_ok=True)
    EXECUTION.mkdir(exist_ok=True)
    publish('waiting_for_qwen_timing', prerequisite=str(qwen.ROOT / 'campaign_status.json'))
    try:
        while service_state(current.UNIT)['ActiveState'] in ('active', 'activating', 'deactivating'):
            sleep(30)
        status = read_json(qwen.ROOT / 'campaign_status.json')
        ids = [row['id'] for row in qwen.requests()]
        if status['state'] != 'complete' or any(load(method, ids) is None for method in qwen.METHODS):
            raise ValueError('All six Qwen results must be accepted and released before this follow-up')
        for family in FAMILIES:
            run_stage(family)
        report()
        publish('complete', report=str(ROOT / 'summary.md'))
    except BaseException as error:
        publish('interrupted', error=repr(error))
        raise


def launch():
    argv = current.launch()
    command = [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == current.ENTRY else arg for arg in argv]
    ROOT.mkdir(exist_ok=True)
    (ROOT / 'REPRODUCE.txt').write_text(shlex.join(command) + '\n', encoding='utf-8')
    subprocess.run(command, check=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('launch', 'run', 'worker', 'status'))
    cli.add_argument('--job', type=Path)
    args = cli.parse_args()
    if args.action == 'worker':
        worker(args.job)
    elif args.action == 'run':
        run()
    elif args.action == 'launch':
        launch()
    else:
        print(read_json(ROOT / 'status.json'))


if __name__ == '__main__':
    main()
