"""Retest only ReTrace on the frozen DeepSeek and Qwen WildChat streams."""

from argparse import ArgumentParser
import fcntl
from pathlib import Path
from shutil import copyfile, disk_usage
import shlex
from statistics import fmean
import subprocess
from time import sleep
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import dali_release_repair as dali, retrace_alpha1_1600 as alpha
from . import paper_wildchat_supervisor as storage
from . import retrace_wildchat_bank as history
from . import wildchat1600_queue as queue, wildchat1600_runtime as live
from .cache_followup_queue import service_state
from .common import atomic_json, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .retrace_hyperparams import freeze


ENTRY = 'moe_am.retrace_unified_1600'
UNIT = 'moe-retrace-unified-wildchat1600-20261213-v1'
ROOT = alpha.ROOT.with_name('deepseek_qwen36_retrace_unified1600_v1')
EXECUTION = alpha.EXECUTION.with_name(ROOT.name)
HISTORY = ROOT / 'history/qwen'
REFERENCES = {family: alpha.ROOT / family / path.name for family, path in alpha.REFERENCES.items()}
SOURCES = sorted(set((*alpha.SOURCES, Path(__file__), *(Path(__file__).with_name(name) for name in (
    'retrace_unified_prefetch.py', 'retrace_unified_history.py', 'retrace_unified_contracts.py', 'retrace_wildchat_bank.py',
    'finemoe_probability_runtime.py', 'finemoe_rank6_native.py', 'finemoe_probability_native.py',
    'finemoe_timing_nodes_runtime.py', 'qwen36_finemoe_cache.py', 'qwen36_baseline_repairs.py',
)))), key=lambda p: p.name)
launch = rebind(queue.launch, ENTRY=ENTRY, UNIT=UNIT)
progress = rebind(queue.progress, ROOT=ROOT)
accepted_reference = rebind(alpha.accepted_reference, REFERENCES=REFERENCES)


def budget(additional=0):
    usage = storage.budget(additional, root=ROOT, execution=EXECUTION)
    if usage['new_bytes'] + additional > alpha.OUTPUT_LIMIT:
        raise RuntimeError('The unified ReTrace run would exceed 128 MiB')
    return usage


def workspace():
    return patch.multiple(queue, ENTRY=ENTRY, ROOT=ROOT, EXECUTION=EXECUTION,
                          budget=budget, progress=progress)


def configuration(family, rows, stream, plan=None):
    from . import qwen36_finemoe_cache as qwen_cache
    from . import shifted_rank6_score_13g_80 as rank6
    from .finemoe_residual_copies import CACHE_FILES

    accepted_reference(family, rows)
    cfg = alpha.case_config(family, rows, stream)
    reference = REFERENCES[family]
    keys = ('config.json', 'measurement.json', 'smoke.json') if family == 'deepseek' else (
        'config.json', 'measurement.json')
    files = {str(reference / name): sha_file(reference / name) for name in keys}
    files.update({str(qwen_cache.AUTHOR / 'finemoe/csrc' / name):
                  sha_file(qwen_cache.AUTHOR / 'finemoe/csrc' / name) for name in CACHE_FILES})
    policy = dict(rank6.POLICY)
    if family == 'deepseek':
        policy.update(cfg['rank6_score'], boundary_layers=list(rank6.LAYERS),
                      fallback_skip_layers=sorted(rank6.STATIC_TOP5))
    else:
        # Scale both time constants with payload size, preserving their ratio.
        deep = read_json(REFERENCES['deepseek'] / 'config.json')
        ratio = qwen_cache.EXPERT_BYTES / (deep['expert_slot_bytes'] // deep['expert_slots'])
        policy.update(copy_ns=round(policy['copy_ns'] * ratio),
                      threshold_ns=round(policy['threshold_ns'] * ratio),
                      boundary_layers=[group[-2] for group in cfg['groups'] if len(group) > 1],
                      fallback_skip_layers=[])
    if plan is None:
        _, plan = history.inputs(rows)
    files.update({plan['inputs']: plan['input_sha256'], plan['deepseek_selection']: plan['selection_sha256']})
    if family == 'qwen':
        cfg.update(history_ids=plan['request_ids'], history_sha256=digest(plan))
    return dict(cfg, disk_reserve_bytes=storage.FREE_RESERVE, rank6_score=policy, shared_history_plan_sha256=digest(plan),
                expert_slots=cfg.get('expert_slots', qwen_cache.SLOTS),
                representation='CPU PyTorch FP32 keys and correction vectors',
                matcher='exact Top-1 torch.mv; stable request and step ties',
                prefetch_priority='probability / remaining physical layers',
                reference_files={**cfg['reference_files'], **files},
                queue_sources={path.name: sha_file(path) for path in SOURCES})


def check_receipt_space(config):
    if config['disk_reserve_bytes'] != storage.FREE_RESERVE:
        raise ValueError('The saved disk reserve differs from this run')
    if disk_usage(ROOT.parent).free < storage.FREE_RESERVE + (1 << 20):
        raise RuntimeError('20 GiB free disk reserve would be violated')


class DeepRequests(alpha.DeepRequests):
    save = rebind(alpha.DeepRequests.save, check_receipt_space=check_receipt_space)

    def reference(self, index):
        return read_json(REFERENCES['deepseek'] / 'requests' / f'{index:04d}.json')


class QwenRequests(alpha.QwenRequests):
    def check(self, values):
        alpha.verify_native(values, read_json(REFERENCES['qwen'] / 'requests' / f'{self.index:04d}.json'))
        check_receipt_space(self.cfg)

    save = _derive(live.Requests.save, ((
        '    if disk_usage(queue.ROOT.parent).free < (20 << 30) + (1 << 20):\n'
        "        raise RuntimeError('20 GiB free disk reserve would be violated')",
        '    values.update({name: item[name] for name in (\n'
        "        'prefill_demand_copies', 'prefill_prefetch_copies', 'decode_demand_copies',\n"
        "        'decode_prefetch_copies', 'ttft_ms', 'tpot_ms', 'tail_ms', 'admission')})\n"
        '    self.check(values)',
    ),))


def deep_adapter(lifetime):
    from . import deepseek_shifted_groups as shifted, finemoe_residual_copies as native
    from . import residual_history_early_runtime as early
    from . import retrace_unified_prefetch as transfer
    from .retrace_unified_history import deep_predictor

    original_install, original_capture = native.install, shifted.capture_type

    def install(path):
        extension = original_install(path)
        transfer.install_deep(lifetime)
        return extension

    def capture(base):
        result = original_capture(base)
        request = result.request_type
        request.project_delta = _derive(request.project_delta, ((
            'destination[layer - 1] = delta.reshape(-1).numpy()',
            'destination[layer - 1].copy_(delta.reshape(-1))',
        ),))
        return result

    allocate = _derive(early.EarlyHistoryRequest.__init__, (
        ('super().__init__(*args, **kwargs)', 'MixedLiveRequest.__init__(self, *args, **kwargs)'),
        ('    import numpy as np\n', ''),
        ('np.empty((current.shape[0], current.shape[2]), dtype=current.dtype)',
         'current.new_empty((current.shape[0], current.shape[2]))'),
    ))
    commit = _derive(early.EarlyHistoryRequest.commit_prepared, ((
        "req.state.fine_delta[:, committed['slot']] = self.delta",
        "req.state.fine_delta[:, committed['slot']].copy_(self.delta)",
    ),))
    lifetime.enter_context(patch.object(native, 'install', install))
    lifetime.enter_context(patch.multiple(shifted, capture_type=capture,
                                          predictor_for=lambda ref: deep_predictor(ref, shifted.PLAN.anchors)))
    lifetime.enter_context(patch.multiple(early.EarlyHistoryRequest, __init__=allocate, commit_prepared=commit))
    smoke = rebind(alpha.deep_smoke, REFERENCE=REFERENCES['deepseek'])
    return rebind(alpha.deep.runtime.run_engine, smoke=smoke)


def deep_engine(run, lifetime):
    deep_adapter(lifetime)(run, lifetime, budget)


def qwen_smoke(run, model, tokenizer, backend, scorer, bank, guard, measure):
    from types import SimpleNamespace

    from . import qwen36_group_live as grouped
    from .wildchat_predictor_accuracy import per_request

    class ReplayPrediction(grouped.GROUPED.prediction):
        forecast = rebind(grouped.GROUPED.prediction.forecast, SCALE=1.)

    from .qwen36_grouped_cpu import FineHistory

    class ReferenceHistory(FineHistory):
        __init__ = rebind(FineHistory.__init__, GROUPS=grouped.GROUPS, TARGETS=tuple(range(grouped.LAYERS)))

    reference = ReferenceHistory(scorer, ((bank.coarse_keys, bank.coarse_delta), bank.coarse_ids))
    layout = SimpleNamespace(prediction=ReplayPrediction, sources=grouped.GROUPED.sources)
    records = []
    backend.learn_admission = False
    for index, row in enumerate(run.rows[:2]):
        guard()
        item, _ = measure(model, tokenizer, backend, scorer, bank, row, guard, run.cfg['max_new_tokens'])
        actual = dict(item, model_input_sha256=digest(item['input_ids']))
        expected = read_json(REFERENCES['qwen'] / 'requests' / f'{index:04d}.json')
        alpha.verify_native(actual, expected)
        quality = per_request(item, run.cfg['last_layer'], run.cfg['top_k'])
        replay = grouped.replay_accuracy(backend, row, scorer, reference, layout=layout)
        if item['prediction_sha256'] != replay['prediction_sha256']:
            raise ValueError("Qwen's shared lookup differs from serial replay on the new WildChat bank")
        records.append(dict(id=item['id'], native_sha256=item['native_sha256'],
                            decode_steps=item['decode_steps'], quality=quality, admission=item['admission']))
    atomic_json(run.attempt / 'smoke.json', records)
    backend.cache.clear()
    bank.clock.clear()
    bank.group.clear()
    bank.coordinates[:] = [None] * len(bank.coordinates)
    backend.learn_admission = True


def qwen_adapter(run, lifetime):
    from . import qwen36_group_live as grouped, qwen36_wildchat_retest as recent
    from . import retrace_unified_prefetch as transfer
    from .qwen36_prefill_opt import prompt
    from .retrace_unified_history import QwenHistory

    class Prediction(grouped.LivePrediction):
        forecast = _derive(grouped.replay.Prediction.forecast, (
            ('scores = scores + SCALE * delta[where]', 'scores = scores + delta[where]'),
            ('return list(zip(layers, ranked, [coordinate] * len(layers), strict=True))',
             'weights = scores.softmax(-1, dtype=self.scorer.torch.float32).tolist()\n'
             '    return list(zip(layers, ranked, [coordinate] * len(layers), weights, strict=True))'),
        ), GROUPS=grouped.GROUPS, SOURCES=grouped.GROUPED.sources)

    forward = _derive(grouped.native.GraphEngine._forward, (
        ('                self.actor.release(self.step, layer)',
         '                self.actor.observe(self.step, layer)\n'
         '                self.actor.release(self.step, layer)'),
        ('routed, shared_output = route_prompt(flat, selected, weights, self.cache, layer, TOP_K,\n'
         '            partial(shared, block), gather=True,\n'
         "            first_expert=partial(first_prompt_expert, self.torch, self.native) if self.mode == 'ours' else None)",
         'routed, shared_output = ordered_prompt(flat, selected, weights, self.cache, layer, TOP_K,\n'
         '            partial(shared, block), self.native)'),
    ), ordered_prompt=prompt.route_prompt)

    def graph(model, modules, cache, extension, method):
        actor = transfer.qwen_actor(grouped, extension, run.cfg['rank6_score'],
                                    {int(k): v for k, v in run.cfg['prefetch_caps'].items()})

        class Graph(grouped.Graph):
            begin = rebind(grouped.Graph.begin, Prediction=Prediction, ResidualActor=actor)
            _forward = forward
            learn_admission = True

            def end(self):
                worker = super().end()
                if worker is not None and self.learn_admission:
                    worker.learn(self.routes)
                self.admission_stats = dict(worker.counts) if worker is not None else {}
                return worker

        return Graph(model, modules, cache, extension, method)

    # Keep the prefill graph and cache constructor, switching the dispatch
    # class only for this method's worker process.
    build_engine = _derive(recent.build_engine, ((
        '        from .qwen36_prefill_opt import prompt_forward\n\n'
        '        class RoutedGraph(grouped.Graph):\n'
        '            _forward = prompt_forward\n\n'
        '        engine = RoutedGraph(model, modules, cache_instance, extension, method)',
        '        engine = graph(model, modules, cache_instance, extension, method)',
    ),), graph=graph)

    def measure(model, tokenizer, engine, scorer, bank, row, guard, maximum):
        item, actual = original_measure(model, tokenizer, engine, scorer, bank, row, guard, maximum)
        return dict(item, admission={str(k): v for k, v in engine.admission_stats.items()}), actual

    def build_banks(model, modules, folder, guard):
        scorer = grouped.GROUPED.scorer(modules, epsilon=model.config.text_config.rms_norm_eps)
        return scorer, QwenHistory(scorer, history.load_bank(folder, guard)), None, None

    original_measure = recent.measure
    lifetime.enter_context(patch.object(recent, 'build_engine', build_engine))
    lifetime.enter_context(patch.object(recent, 'build_banks', build_banks))
    lifetime.enter_context(patch.object(recent, 'measure', measure))
    lifetime.enter_context(patch.object(recent.repairs, 'build_finemoe', transfer.build_qwen))
    return _derive(live.qwen_engine, ((
        '    _, _, history = original.prior.inputs()',
        "    history = run.cfg['history_bank']",
    ), (
        '    for row in run.pending:',
        "    queue.progress(run.family, run.method, 'smoke', completed=run.index, total=queue.COUNT)\n"
        '    qwen_smoke(run, model, tokenizer, backend, scorer, bank, guard, measure)\n'
        "    queue.progress(run.family, run.method, 'measuring', completed=run.index, total=queue.COUNT)\n"
        '    for row in run.pending:',
    ),), qwen_smoke=qwen_smoke)


def qwen_engine(run, lifetime):
    qwen_adapter(run, lifetime)(run, lifetime)


def execute(action, path):
    job = read_json(path)
    with workspace():
        if job['method'] == 'history':
            rows, plan = history.inputs(queue.cohort()[0])
            with history.workspace(HISTORY, rows, plan):
                getattr(history, action)(path)
            return
        requests = {'deepseek': DeepRequests, 'qwen': QwenRequests}[job['family']]
        rebind(getattr(live, action), Requests=requests, deep_engine=deep_engine, qwen_engine=qwen_engine)(path)


def stage(family, cfg, folder):
    from .retrace_hyperparams import recover_completed

    method = cfg['method']
    label = f'w1600-{family}-{method}'
    runner = _derive(queue.stage_attempt, (
        ("'moe_am.cache_followup_live'", repr(ENTRY)),
        ('from .paper1600_run_control import MODEL_PATH', 'MODEL_PATH = model_path'),
        ("if done['passed'] is not True or not usable(path,gpu):",
         "if not usable(path,gpu) or (done['passed'] is not True and not recover(path,job,proof)):"),
        ("                raise RuntimeError(f'{label}: scientific result saved but platform revoked before clean exit; inspect {path}')",
         '                return accept(path)'),
    ), ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, model_path=Path(cfg['model_directory']),
        publish=lambda phase, **details: progress(family, method, phase, **details),
        recover=rebind(recover_completed, TIMING_REQUESTS=cfg['requests']))
    job = dict(stage=label, arm=label, policy='timing', round=0, family=family,
               method=method, binding=digest(cfg))
    progress(family, method, 'waiting_for_gpu', total=cfg['requests'])
    runner(label, folder / 'measurement.json', None, gpu=True, job=job)


def report(rows):
    from .paper1600_report import paired_system

    results = {}
    lines = ['# ReTrace 双模型统一实现复测', '',
             '各模型使用固定顺序的 1,600 道 WildChat 请求。两次运行均直接加入历史评分修正，'
             '各自沿用原生 Gate、分组、粗库 384、LRU 细库 64 与显存布局。', '',
             '两模型的粗库以同一批独立 WildChat 请求为来源。DeepSeek 复用原代表轨迹，Qwen 从真实生成中抽取记录。'
             'Qwen 与原 α=1 的差值同时包含粗库来源和统一实现的影响。', '',
             '| 模型 | 设置 | 题数 | Recall@K | 完整 Top-K 命中率 | Prefill ms | Decode ms/Token | 完整请求秒 |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for family, reference in REFERENCES.items():
        with workspace():
            actual = queue.accepted(family, reference.name, rows)
        if actual is None:
            continue
        previous = accepted_reference(family, rows)
        label, _, _, top_k, _ = queue.MODELS[family]
        left, right = [], []
        for old, new in zip(previous[0], actual[0], strict=True):
            alpha.verify_native(new, old)
            for target, row in ((left, old), (right, new)):
                quality = alpha.quality(family, row)
                target.append(dict(row, request_id=row['id'], recall=quality.get('recall'), exact=quality.get('exact')))
        changes = {metric: paired_system(left, right, metric, block_size=40) for metric in (
            'recall', 'exact', 'prefill_ms', 'decode_ms_per_token', 'request_ms')}
        old, new = alpha.metrics(family, *previous), alpha.metrics(family, *actual)
        new.update({field: fmean(r[field] for r in actual[0]) for field in
                    ('decode_demand_copies', 'decode_prefetch_copies')})
        results[family] = dict(alpha1=old, unified=new, paired_delta=changes)
        for method, m in (('原实现 α=1', old), ('统一实现 α=1', new)):
            lines.append(f"| {label} | {method} | {m['requests']} | {m['recall']:.2f}% @{top_k} | "
                         f"{m['exact']:.2f}% | {m['prefill_ms']:.3f} | {m['decode_ms_per_token']:.3f} | "
                         f"{m['request_ms']/1000:.3f} |")
    lines += ['', 'DeepSeek 统计物理层 1–26，Qwen 沿用物理层 2–39 的主要准确率口径。'
              '主统计排除首个 decode。差值区间采用类内连续 40 题、2,000 次配对块重采样。', '',
              '| 模型 | Recall 差值及 95% 区间（百分点） | Decode 差值及 95% 区间（ms/Token） |',
              '|---|---:|---:|']
    for family, result in results.items():
        recall, decode = (result['paired_delta'][name] for name in ('recall', 'decode_ms_per_token'))
        lines.append(f"| {queue.MODELS[family][0]} | {recall['difference']:+.3f} "
                     f"[{recall['ci_low']:+.3f}, {recall['ci_high']:+.3f}] | {decode['difference']:+.3f} "
                     f"[{decode['ci_low']:+.3f}, {decode['ci_high']:+.3f}] |")
    out = ROOT / 'report'
    atomic_json(out / 'metrics.json', dict(models=results, at=now()))
    path = out / 'summary.tmp'
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    path.replace(out / 'summary.md')
    return results


def run():
    queue.require_controller_limits()
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seal = ROOT / 'complete.json'
        if seal.exists():
            queue.checked_outputs(ROOT, read_json(seal)['files'])
            return
        budget(96 << 20)
        rows, stream = queue.cohort()
        build_rows, plan = history.inputs(rows)
        configs = {family: configuration(family, rows, stream, plan) for family in REFERENCES}
        construction = dict(configs['qwen'], method='history', requests=len(build_rows),
                            request_ids=plan['request_ids'], input_sha256=digest(plan))
        freeze(ROOT / 'history/plan.json', plan)
        freeze(HISTORY / 'config.json', construction)
        freeze(ROOT / 'schedule.json', dict(input_sha256=stream['rows_sha256'], requests_per_model=queue.COUNT,
            stages=[dict(family='qwen', method='history', requests=len(build_rows), binding=digest(construction)),
                    *(dict(family=f, method=c['method'], requests=queue.COUNT) for f, c in configs.items())]))
        snapshot = EXECUTION / 'source'
        snapshot.mkdir(exist_ok=True)
        for source in SOURCES:
            if not (target := snapshot / source.name).exists():
                copyfile(source, target)
        queue.checked_outputs(snapshot, configs['deepseek']['queue_sources'])
        (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
        cpu_stage = rebind(queue.stage_attempt, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget,
                           publish=lambda phase, **details: progress(None, None, phase, **details))
        progress(None, None, 'cpu_contracts', total=2*queue.COUNT)
        cpu_stage('unified-retrace-cpu', ROOT / 'contracts.json', ['python3', '-B', '-m', ENTRY, 'contracts'])
        progress(None, None, 'waiting_for_dali', upstream_unit=dali.UNIT, total=2*queue.COUNT)
        while service_state(dali.UNIT)['ActiveState'] not in ('inactive', 'failed'):
            sleep(30)
        if (dali.EXECUTION / 'gpu_inflight_or_unknown.json').exists():
            raise RuntimeError('The preceding DALI worker has no confirmed GPU release')
        with workspace(), history.workspace(HISTORY, build_rows, plan):
            if queue.accepted('qwen', 'history', build_rows) is None:
                stage('qwen', construction, HISTORY)
            if queue.accepted('qwen', 'history', build_rows) is None:
                raise ValueError('The shared Qwen WildChat bank requires a completed and released worker')
        bound = {str(HISTORY / name): sha_file(HISTORY / name) for name in ('bank.json', 'bank.safetensors')}
        qwen = configs['qwen']
        qwen.update(history_bank=str(HISTORY), history_sha256=bound[str(HISTORY / 'bank.json')],
                    reference_files={**qwen['reference_files'], **bound})
        for family, cfg in configs.items():
            with workspace():
                method = cfg['method']
                folder = ROOT / family / method
                freeze(folder / 'config.json', cfg)
                if queue.accepted(family, method, rows) is None:
                    stage(family, cfg, folder)
                if queue.accepted(family, method, rows) is None:
                    raise ValueError(f'Missing the completed {family} measurement')
            results = report(rows)
        if set(results) != set(REFERENCES):
            raise ValueError('Both model reports are required')
        files = ['schedule.json', 'REPRODUCE.txt', 'contracts.json', 'report/metrics.json', 'report/summary.md',
                 'history/plan.json', 'history/qwen/config.json', 'history/qwen/measurement.json',
                 'history/qwen/bank.json', 'history/qwen/bank.safetensors', 'owners/w1600-qwen-history.json']
        for family, cfg in configs.items():
            method = cfg['method']
            files.extend((f'{family}/{method}/config.json', f'{family}/{method}/measurement.json',
                          f'owners/w1600-{family}-{method}.json'))
        atomic_json(seal, dict(passed=True, requests=2*queue.COUNT, at=now(), storage=budget(),
                               files={name: sha_file(ROOT / name) for name in files}))
        progress(None, None, 'complete', completed=2*queue.COUNT)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'contracts', 'launch', 'run', 'worker', 'engine', 'status', 'report'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action == 'run':
        try:
            run()
        except Exception as error:
            progress(None, None, 'interrupted', error=repr(error))
            raise
    elif args.action in ('worker', 'engine'):
        execute(args.action, args.job)
    elif args.action == 'contracts':
        from .retrace_unified_contracts import verify

        atomic_json(ROOT / 'contracts.json', verify(EXECUTION))
    elif args.action == 'audit':
        rows, stream = queue.cohort()
        for family in REFERENCES:
            cfg = configuration(family, rows, stream)
            queue.checked_outputs(Path('/'), {path.lstrip('/'): sha for path, sha in cfg['reference_files'].items()})
            print(family, cfg['requests'], cfg['expert_slots'], cfg['gpu_sample_bytes'], cfg['rank6_score'], digest(cfg))
        print(budget(32 << 20))
    elif args.action == 'report':
        report(queue.cohort()[0])
    else:
        print(dict(state=read_json(ROOT / 'status.json') if (ROOT / 'status.json').is_file() else None,
                   qwen_history=sum(1 for _ in (HISTORY / 'requests').glob('*.json')),
                   completed={family: sum(1 for _ in (ROOT / family / path.name / 'requests').glob('*.json'))
                              for family, path in REFERENCES.items()}))


if __name__ == '__main__':
    main()
