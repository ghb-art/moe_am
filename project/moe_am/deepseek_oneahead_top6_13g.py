"""Time the original per-layer dual-key Top-6 forecaster in the 13 GB layout."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import json
from pathlib import Path
import shlex
import shutil
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_grouped_13g as baseline
from . import deepseek_fine_keys_13g as recent
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import atomic_json, digest, read_json, sha_file


ROOT = baseline.ROOT.with_name('deepseek_oneahead_top6_13g_v3')
EXECUTION = baseline.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.deepseek_oneahead_top6_13g'
UNIT = 'moe-deepseek-oneahead-top6-13g-20261128-v3'
METHODS = ('demand', 'oneahead')
ORDERS = (METHODS, METHODS[::-1])
CAPS = [6] * len(baseline.TARGETS)
LABELS = dict(demand='按需 LRU', oneahead='提前一层 Top-6')
comparison = baseline.comparison
budget = _derive(baseline.accepted.previous.existing.balance.previous.previous.budget, (),
                 ROOT=ROOT, EXECUTION=EXECUTION)
publish = _derive(baseline.accepted.previous.existing.balance.old_publish, (), ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration():
    from .cache_followup_queue import ROOT as followup_root

    old = read_json(recent.ROOT/'config.json')
    seal = read_json(recent.ROOT/'complete.json')
    proof = read_json(recent.ROOT/'measurement.json')
    owner = read_json(recent.ROOT/'owners/fine-keys-13g.json')
    if (not seal['passed'] or not proof['passed'] or proof['binding'] != digest(old)
            or seal['config_sha256'] != sha_file(recent.ROOT/'config.json')
            or seal['measurement_sha256'] != owner['sha256']
            or owner['sha256'] != sha_file(recent.ROOT/'measurement.json')
            or not usable(Path(owner['attempt']), True)):
        raise ValueError('The 13 GB comparison receipt differs')
    checked_outputs(recent.ROOT, seal['files'])
    checked_outputs(recent.ROOT, proof['files'])
    history = read_json(followup_root/'config.json')
    bank = Path(history['bank_root'])
    if ((history['coarse'], history['fine'], history['attention_percent']) != (384, 64, 40)
            or sha_file(bank/'complete.json') != history['binding']['upstream_sha256']
            or sha_file(bank/'weight_choice.json') != history['binding']['weight_sha256']):
        raise ValueError('The original WildChat dual-key history changed')
    names = ('deepseek_grouped_13g.py', 'cache_followup_history.py', 'cache_followup_live.py',
             'paper1600_local.py', 'wildchat_ready_schedule.py', 'wildchat_system_live.py',
             'residual_prefetch_fill_policy.py')
    paths = (Path(__file__), *(Path(__file__).with_name(name) for name in names))
    config = {k: old[k] for k in ('model', 'model_revision', 'top_k', 'gpu_sample_bytes', 'allocator_bytes',
              'expert_slots', 'expert_payload_bytes', 'ids', 'full_ids', 'smoke_ids', 'native_sha256')}
    return dict(config, methods=list(METHODS), orders=list(map(list, ORDERS)), prefetch_caps=CAPS,
                groups=[[layer] for layer in baseline.TARGETS], lead=1, max_speculative_inflight=1,
                sources={**old['sources'], **{p.name: sha_file(p) for p in paths}},
                history=dict(kind='dual_branch', coarse=384, fine=64, weight=[40, 60], bank_root=str(bank),
                             binding=history['binding']),
                reference_13g_sha256=owner['sha256'],
                report_notes=[
                    '使用分组前的 CPU 双键检索。真实 a/m 按 40:60 选择同一历史行，合成 BF16 残差后执行 gamma-only Gate。',
                    '每个目标层 2–26 在上一层 attention 后各预测一次，按 Top-6 分数降序尝试预取。第 1 层按需。',
                    '采用相同的 256 槽分层 LRU、单 H2D 流和单预取在途。流内专家缓存与 LRU64 细库跨请求复用。',
                ])


@contextmanager
def dual_history(cfg, guard, torch):
    from paper80_optimization import core
    from paper80_v2 import matcher
    from . import cache_followup_history, paper1600_sealed_bank, wildchat_ready_cpu
    from .cpu_native_core import numpy_blas_provider
    from .history_bitwidth_native import load

    history = cfg['history']
    root = Path(history['bank_root'])
    if sha_file(root/'complete.json') != history['binding']['upstream_sha256']:
        raise ValueError('The CPU bank changed after admission')
    with (core.installed(), matcher.installed(), torch.inference_mode(),
          cache_followup_history.installed(root, history['coarse'], history['fine'], history['weight'][0], guard),
          paper1600_sealed_bank.load_banks(guard=guard, budget=budget) as (banks, _, _, _, _)):
        arrays, coordinates, audit = banks['candidate']
        bindings = dict(model_revision=cfg['model_revision'], coarse_sha256=audit['selection_sha256'])
        yield dict(arrays=arrays, coordinates=coordinates, matcher=load(), provider=numpy_blas_provider(),
                   scored=wildchat_ready_cpu.load(), bindings=bindings)


def measure_oneahead(ctx, components, record, metadata, *, maximum, runner):
    from paper80_v2 import batch, resident
    from paper80_single_inflight import policy as single
    from . import cache_followup_live, cpu_background_runtime, paper1600_prefill
    from . import prefetch_cache_fast, prefetch_hotpath, prefetch_native_h2d
    from . import prefetch_transfer_finish, residual_group_sweep_ours_runtime as grouped
    from . import residual_prefetch_fill_policy, warm_block_native_ids, wildchat_ready_schedule
    from .cpu_shared_completion import installed as shared
    from .layer_ahead_13g import execution
    from .wildchat_system_live import _prediction_scopes

    guard, layout, memory, cap, move, compute, h2d, residual = components
    observed = []

    def submit(arbiter, data, ids):
        order = wildchat_ready_schedule.schedule_order(data, ids, enabled=True)
        grouped.submit(arbiter, dict(data, prefetch_ids=order), order)

    with ExitStack() as stack:
        native = stack.enter_context(warm_block_native_ids.dispatch(reuse=True))
        stack.enter_context(execution('l1', ctx.torch))
        stack.enter_context(shared())
        stack.enter_context(paper1600_prefill.installed())
        stack.enter_context(prefetch_native_h2d.installed(ctx, module=h2d))
        stack.enter_context(prefetch_transfer_finish.installed(True))
        stack.enter_context(prefetch_cache_fast.installed(True))
        stack.enter_context(prefetch_hotpath.installed(True))
        stack.enter_context(batch.installed())
        stack.enter_context(single.installed(observed))
        _prediction_scopes(stack, ctx, residual)
        stack.enter_context(wildchat_ready_schedule.installed(
            enabled=True, score_order=True, gate_budget=False, copy_cap=2))
        stack.enter_context(residual_prefetch_fill_policy.installed())
        stack.enter_context(patch.object(cpu_background_runtime.BackgroundArbiter, 'submit', submit))
        stack.enter_context(native.install_capture())
        stack.enter_context(compute.installed(audit=False))
        stack.enter_context(resident.installed())
        result = cache_followup_live.local_request(
            ctx, layout, memory, cap, move, guard, record, metadata, maximum, runner)
        compute.validate(result['decode_steps'])
    if observed != [int(any(event['new_prefetch_copies_started'] for event in result['gate_events']))]:
        raise ValueError('Observed prefetch concurrency differs from the one-copy policy')
    result['native_actual_ids'] = record['expert_ids'][:result['decode_steps']].tolist()
    return result


def summarize(row, result, method):
    from .cache_followup_live import _checked_predictions

    if method == 'demand':
        return baseline.summarize(row, result, method)
    item = summarize_oneahead(row, result, method)
    item['match_sha256'] = _checked_predictions(result, True)
    item['forecast_count'] = len(result['prediction_events'])
    return item


def test_runtime_contracts():
    import unittest

    suite = unittest.defaultTestLoader.loadTestsFromNames(('paper80_v2.test_matcher',
        'paper80_v2.test_resident', 'paper80_v2.test_batch', 'paper80_single_inflight.test_policy'))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not result.wasSuccessful() or result.skipped:
        raise ValueError('The existing one-layer runtime contracts failed')


summarize_oneahead = _derive(baseline.summarize, (
    ("    accepted.check_offers(result['gate_events'], accepted.CAPS['tail5'])",
     "    accepted.check_offers(result['gate_events'], CAPS)"),
), CAPS=CAPS)


worker = _derive(baseline.worker, (
    ("    from .paper1600_fate import ScoredFateGate",
     "    from paper80_v2.resident import _runner\n    from .prefetch_residual_native import load as load_residual"),
    ("    _apply_precision(torch)", "    _apply_precision(torch)\n    test_runtime_contracts()"),
    ("    build = model_builder()\n"
     "    loader = mixed.make_loader({'fixed': accepted.BankLayout([8]*len(TARGETS))})\n"
     "    with (layout_scope(), cache_binding(),\n"
     "          loader(cfg['predictor'], Path(MODEL_PATH), guard, budget, rows, ('fixed',), check_rank=True) as banks):",
     "    with layout_scope(), cache_binding(), dual_history(cfg, guard, torch) as bank:\n"
     "        build = model_builder()"),
    ("model_job, sampler, arm='demand', records=records, metadata={rid: metadata[rid] for rid in records})",
     "model_job, sampler, arm='local', records=records, metadata={rid: metadata[rid] for rid in records}, **bank)"),
    ("            ctx.fate_gate = ScoredFateGate({l: ctx.modules[l][2].gate.weight.detach().to('cpu', torch.float32)\n"
     "                                           for l in range(1, 27)})\n", ""),
    ("            components = sampler, layout, memory, cap, move, compute, prefetch_native_h2d.load(), original.request_runner()\n"
     "            buffers, capture = accepted.previous.existing.mixed_capture(accepted.previous.BASE)\n"
     "            pool = buffers(torch, False)\n"
     "            ctx.prediction_stream = pool.stream",
     "            history_size = len(ctx.cpu_history.coordinates), ctx.cpu_history.state.capacity\n"
     "            if history_size != (384, 64):\n"
     "                raise ValueError(f'Wrong WildChat history size {history_size}')\n"
     "            components = sampler, layout, memory, cap, move, compute, prefetch_native_h2d.load(), load_residual()\n"
     "            runner = _runner()\n"
     "            setup.update(resident_layers=[], predictor_history=[384, 64], prediction_lead=1,\n"
     "                         prediction_targets=list(TARGETS), prefetch_top_k=6)"),
    ("                predictor = prepared = None\n"
     "                if method == 'ours':\n"
     "                    predictor = original.fresh(banks['fixed'])\n"
     "                    predictor.plan = accepted.RequestLayout(cfg['prefetch_caps'])\n"
     "                elif method != 'demand':\n"
     "                    prepared = paper_baselines_live.prepare(ctx, method)\n"
     "                    if prepared.targets != TARGETS:\n"
     "                        raise ValueError('The baseline target layers differ from the common grid')",
     "                if method == 'oneahead':\n                    ctx.cpu_history.reset_stream()"),
    ("                    elif method == 'ours':\n"
     "                        result = accepted.measure(ctx, components, records[rid], metadata[rid], maximum=maximum,\n"
     "                                                  buffers=(pool, capture), predictor=predictor, smoke=smoke, diagnose=False)\n"
     "                    else:\n"
     "                        result = measure_baseline(ctx, components, records[rid], metadata[rid], method, prepared,\n"
     "                                                  maximum=maximum)\n"
     "                    item = summarize(all_rows[rid], result, method, predictor)\n"
     "                    if method == 'ours':\n"
     "                        parent = accepted.ROOT/('smoke' if smoke else 'timing80')/'tail5'/f'{i:03d}.json'\n"
     "                        old = read_json(parent)\n"
     "                        comparison.verify_native(item, old)\n"
     "                        if (item['forecast_sha256'] != old['forecast_sha256']\n"
     "                                or item['history_sha256'] != old['history']['fine_sha256']\n"
     "                                or smoke and item['match_sha256'] != old['match_sha256']):\n"
     "                            raise ValueError(f'Accepted forecasts changed under 13 GB for {rid}')",
     "                    else:\n"
     "                        result = measure_oneahead(ctx, components, records[rid], metadata[rid],\n"
     "                                                  maximum=maximum, runner=runner)\n"
     "                    item = summarize(all_rows[rid], result, method)\n"
     "                    if not smoke:\n"
     "                        old = read_json(recent.ROOT/phase/'demand'/f'{i:03d}.json')\n"
     "                        comparison.verify_native(item, old)"),
), ROOT=ROOT, budget=budget, METHODS=METHODS, ORDERS=ORDERS, recent=recent,
   dual_history=dual_history, measure_oneahead=measure_oneahead, summarize=summarize,
   test_runtime_contracts=test_runtime_contracts)


write_report = _derive(comparison.report, (
    ("control != 'ours'", "control != 'oneahead'"),
    ("averaged['ours', rid][field] -", "averaged['oneahead', rid][field] -"),
    ("if averaged['ours', rid]", "if averaged['oneahead', rid]"),
    ("ours_minus=effects", "oneahead_minus=effects"),
    ("Fate、DALI 同用本机缓存和执行引擎，采用 BF16 预测核心适配。", ""),
    ("本方法相对 {LABELS[control]}", "提前一层 Top-6 相对 {LABELS[control]}"),
), LABELS=LABELS)


def report(cfg):
    proof = read_json(ROOT/'measurement.json')
    if proof['counts'] != {'smoke': 2*len(cfg['smoke_ids']),
                           **{f'timing/{i}': 2*len(cfg['ids']) for i in range(len(ORDERS))}}:
        raise ValueError('Missing paired request observations')
    for i in range(len(cfg['ids'])):
        old, new = (read_json(ROOT/f'timing/{r}/oneahead/{i:03d}.json') for r in range(len(ORDERS)))
        if any(old[x] != new[x] for x in ('forecast_sha256', 'match_sha256', 'layers', 'forecast_count')):
            raise ValueError(f'Prediction stream changed between rounds for {old["id"]}')
    return write_report(ROOT, cfg)


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == baseline.ENTRY else arg
            for arg in baseline.launch()]


def run():
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    (EXECUTION/'source').mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = ROOT/'complete.json'
        if done.exists():
            checked_outputs(ROOT, read_json(done)['files'])
            return
        cfg = configuration()
        path = ROOT/'config.json'
        if path.exists() and read_json(path) != cfg:
            raise ValueError('Frozen single-layer configuration changed')
        budget(8 << 20)
        atomic_json(path, cfg)
        shutil.copyfile(__file__, EXECUTION/'source'/Path(__file__).name)
        (ROOT/'REPRODUCE.txt').write_text(shlex.join(launch())+'\n', encoding='utf8')
        try:
            publish('waiting_for_idle_gpu')
            job = dict(stage='timing', arm='oneahead_top6_13g', policy='lru', round=0, binding=digest(cfg))
            run_stage('oneahead-top6-13g', ROOT/'measurement.json', None, gpu=True, job=job)
            files = report(cfg)
            checked_outputs(ROOT, files)
            atomic_json(done, dict(passed=True, files=files, measurement_sha256=sha_file(ROOT/'measurement.json')))
            publish('complete', report=str(ROOT/'report/summary.md'))
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('audit', 'run', 'worker', 'status'))
    cli.add_argument('--job', type=Path)
    args = cli.parse_args()
    if args.action == 'audit':
        print(json.dumps(configuration(), ensure_ascii=False, indent=2))
    elif args.action == 'run':
        run()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            if (ROOT/name).is_file():
                print((ROOT/name).read_text())
