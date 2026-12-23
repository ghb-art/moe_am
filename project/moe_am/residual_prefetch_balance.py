"""Measure the net decode cost of 6544 prediction and expert prefetch."""

import argparse
import ast
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from statistics import fmean
import sys
from time import monotonic

from paper80_v2.resident import _derive

from . import residual_group_sweep_ours as previous
from . import residual_prefetch_balance_runtime as runtime
from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .residual_anchor_bench import publish as old_publish
from .residual_anchor_report import paired


ROOT = previous.ROOT.with_name('deepseek_residual_prefetch_balance_v3')
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.residual_prefetch_balance'
UNIT = 'moe-residual-prefetch-balance-20261127-v3'
CPU_REFERENCE = ROOT.with_name('deepseek_residual_prefetch_balance_v1')
METHODS = ('demand', 'full', 'prediction_only', 'reuse', 'budget', 'combined')
ORDERS = (METHODS, METHODS[::-1])
DIAGNOSTIC = ('demand', 'full', 'combined')
REUSES = ('reuse', 'combined')
SOURCES = (Path(__file__), Path(runtime.__file__))
IDENTITY = ('id', 'decode_steps', 'generated_ids', 'stop_reason', 'native_sha256')
TIMES = ('request_ms', 'decode_ms_per_token', 'prefill_ms', 'tail_ms')
COUNTS = ('decode_demand_copies', 'decode_prefetch_copies', 'layer1_demand_copies')
LABELS = dict(demand='按需 LRU', full='原 6544', prediction_only='6544 只预测',
              reuse='仅复用投影', budget='仅限制复制窗口', combined='两项合用')
publish = _derive(old_publish, (), ROOT=ROOT)
budget = _derive(previous.previous.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)


def configuration():
    parent = read_json(previous.ROOT/'config.json')
    seal = read_json(previous.ROOT/'complete.json')
    checked_outputs(previous.ROOT, seal['files'])
    checked_outputs(previous.ROOT, read_json(previous.ROOT/'measurement.json')['files'])
    if (seal['passed'] is not True or parent != previous.configuration()
            or len(previous.cell(parent, 'timing', '6544')) != 8):
        raise ValueError('The sealed eight-request reference changed')
    return dict(parent, order=[list(order) for order in ORDERS], timing_rounds=len(ORDERS),
                smoke_requests=2, diagnostic_requests=2, diagnostic=list(DIAGNOSTIC),
                input_experiment=str(previous.ROOT), input_config_sha256=sha_file(previous.ROOT/'config.json'),
                input_seal_sha256=sha_file(previous.ROOT/'complete.json'),
                cpu_replay_sha256=sha_file(CPU_REFERENCE/'cpu_contract.json'),
                admission=dict(previous_tokens=runtime.WINDOW_HISTORY,
                               previous_copy_samples=runtime.COPY_HISTORY,
                               copy_margin=runtime.COPY_MARGIN, unknown_window_cap=runtime.BOOTSTRAP_CAP),
                sources={**parent['sources'], **{p.name: sha_file(p) for p in SOURCES}})


def summarize(row, result, method):
    from .residual_group_sweep_core import PLANS
    from .residual_group_sweep_ours_runtime import summarize as forecast_summary

    copies = [item for item in result['transfers'] if item['phase'] == 'decode']
    if method == 'demand':
        if result['gate_events'] or result['prediction_events'] or any(item['kind'] != 'demand' for item in copies):
            raise ValueError('LRU cannot execute the predictor or issue speculative copies')
        item = dict(id=row['id'], category=row['category'], decode_steps=result['decode_steps'],
                    generated_ids=result['generated_token_ids'], native_sha256=result['native_expert_sha256'],
                    stop_reason=result['stop_reason'], request_ms=result['request_ms'],
                    decode_ms_per_token=result['decode_ms']/result['decode_steps'],
                    prefill_ms=result['prefill_ms'], tail_ms=result['tail_drain_ms'], decode_prefetch_copies=0,
                    decode_demand_copies=len(copies),
                    layer1_demand_copies=sum(x['layer'] == 1 for x in copies),
                    cpu_memory=result['_paper_cpu_memory'], gpu_peak_reserved=result['gpu_peak_reserved_bytes'])
    else:
        item = forecast_summary(PLANS['6544'], row, result)
        events = result['gate_events']
        item['forecast_sha256'] = digest([r['ranked_prediction_ids'] for r in events])
        actions = Counter(action for event in events for action in event['actions'].values())
        item['prefetch_actions'] = dict(actions)
        if method == 'prediction_only' and (item['decode_prefetch_copies'] or
                actions != {'prediction_only': sum(len(event['prefetch_ids']) for event in events)}):
            raise ValueError('The predictor-only arm scheduled expert prefetch')
        if result['_matches']:
            item['source_match_sha256'] = digest(result['_matches'])
        if (method in REUSES) != bool(item['queue']['reused_projections']):
            raise ValueError('Source projection reuse did not execute as configured')
    item['demand_sequence_sha256'] = digest([(r['step'], r['layer'], r['expert'])
                                             for r in copies if r['kind'] == 'demand'])
    return item


def validate_pair(current, reference, *, forecasts):
    fields = (*IDENTITY, 'forecast_sha256') if forecasts else IDENTITY
    if any(current[k] != reference[k] for k in fields):
        raise ValueError(f'Route, generation or prediction identity differs for {current["id"]}')


def cpu_contract(lease):
    import numpy as np
    import torch
    from .coarse1000_layer1_eval_worker import embedding_table
    from .history_bank_capacity import cohorts
    from .paired_residual_replay import audit_trace
    from .paper1600_run_control import MODEL_PATH
    from .residual_anchor_replay import branch_fields
    from .residual_group_sweep_core import load_predictors
    from .residual_group_sweep_ours_runtime import LocalRequest, fresh
    from .residual_increment_replay import request_input

    def guard():
        check_lease(lease)

    cfg = read_json(ROOT/'config.json')
    if torch.__version__ != '2.11.0+cu130' or torch.cuda.is_initialized():
        raise ValueError('CPU verification must use the fixed image with CUDA hidden')
    torch.set_num_threads(1)
    rows = cohorts()['development'][:2]
    model = Path(MODEL_PATH)
    model_sha = sha_file(model/'.moe_am_verified.json')
    checks = []
    with torch.inference_mode(), embedding_table(model, model_sha, guard=guard) as (embedding, _):
        with load_predictors(cfg['predictor'], model, guard, budget, rows, ('6544',)) as predictors:
            base = predictors['6544']
            old, new = fresh(base), fresh(base)
            for row in rows:
                guard()
                trace, supplement = request_input('development', row, embedding, guard)
                audit_trace(row, trace, supplement)
                a = LocalRequest(old, row, lambda *_: None, audit=True)
                b = runtime.ReusingRequest(new, row, lambda *_: None, audit=True)
                inputs = branch_fields(trace, supplement)
                for t, values in enumerate(inputs):
                    for req in (a, b):
                        for anchor in req.plan.anchors:
                            source = req.plan.source(anchor)
                            req.consume(t, anchor, trace['router_residual'][t, source-1])
                        req.consume(t, None, values)
                    if (tuple(old.state._lru) != tuple(new.state._lru)
                            or not np.array_equal(old.state._published, new.state._published)):
                        raise ValueError('Online history publication or LRU order changed')
                    active = list(old.state._lru)
                    if not np.array_equal(old.state.fine_delta[:, active].view(np.uint32),
                                          new.state.fine_delta[:, active].view(np.uint32)):
                        raise ValueError('Stored per-layer FP32 deltas changed')
                a.close()
                b.close()
                if a.matches != b.matches or a.forecasts != b.forecasts or a.offers != b.offers:
                    raise ValueError('Projection reuse changed a history match, score or expert prediction')
                checks.append(dict(id=row['id'], events=len(a.forecasts), reuses=b.reused_projections,
                                   match_sha256=digest(a.matches), forecast_sha256=digest(a.forecasts)))
    if torch.cuda.is_initialized() or any(not c['reuses'] for c in checks):
        raise ValueError('Projection reuse verification did not run in the intended environment')
    atomic_json(ROOT/'cpu_contract.json', dict(passed=True, binding=digest(cfg), rows=checks,
                cuda_initialized=False))


def verify_cpu(cfg):
    from .cache_followup_queue import usable

    receipt = CPU_REFERENCE/'cpu_contract.json'
    original = read_json(CPU_REFERENCE/'config.json')
    proof = read_json(receipt)
    authority = read_json(CPU_REFERENCE/'cpu_owner.json')
    if (proof['passed'] is not True or proof['binding'] != digest(original) or proof['cuda_initialized']
            or len(proof['rows']) != 2 or authority['sha256'] != cfg['cpu_replay_sha256']
            or not usable(Path(authority['attempt']), False)):
        raise ValueError('The CPU projection-equivalence receipt is incomplete')
    if any(original[k] != cfg[k] for k in ('predictor', 'model_revision', 'input_sha256', 'plan', 'anchor_sources')):
        raise ValueError('The validated CPU workload changed')
    source_dir = EXECUTION.with_name(CPU_REFERENCE.name)/'source'
    checked_outputs(source_dir, {p.name: original['sources'][p.name] for p in SOURCES})

    def declarations(path):
        return [(getattr(node, 'name', None), ast.dump(node)) for node in ast.parse(path.read_text()).body]

    gpu_probes = {'native_states', 'diagnosis', 'finish_diagnosis'}
    source = Path(runtime.__file__)
    proof_source = source_dir/source.name
    if ([tree for name, tree in declarations(source) if name not in gpu_probes]
            != [tree for name, tree in declarations(proof_source) if name not in gpu_probes]
            or dict(declarations(Path(__file__)))['cpu_contract']
            != dict(declarations(source_dir/Path(__file__).name))['cpu_contract']):
        raise ValueError('Cannot reuse a CPU proof after changing the verified computation')
    atomic_json(ROOT/'cpu_replay_reference.json', dict(receipt=str(receipt), **authority,
        events=sum(row['events'] for row in proof['rows']), reused_projections=sum(row['reuses'] for row in proof['rows'])))


def worker(path):
    from .local_single_thread_worker import configure_environment

    configure_environment({'threads': 1})
    import torch
    from . import cache_transfer_probe as probe, paper1600_model, paper1600_system_worker as system
    from . import prefetch_p75_cache, prefetch_native_h2d, residual_group_sweep_ours_runtime as live
    from .cache_ablation_gpu import _apply_precision
    from .cache_followup_live import original_inputs
    from .collector import json_native_info
    from .cpu_shared_completion import installed as shared
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .layer_ahead_13g import execution
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .paper1600_cleanup import close_resources
    from .paper1600_run_control import MODEL_PATH
    from .residual_group_sweep_core import load_predictors
    from .shared_during_copy import cache_binding, SharedDuringCopies
    from .wildchat_oneahead_metadata import canonicalize_setup_keys

    cfg, job = read_json(ROOT/'config.json'), read_json(path)
    if (job['binding'] != digest(cfg) or torch.__version__ != '2.11.0+cu130'
            or any(sha_file(Path(__file__).with_name(name)) != h for name, h in cfg['sources'].items())):
        raise ValueError('The admitted software or source manifest differs')
    lease = job['lease_path']

    def guard():
        check_lease(lease)

    guard()
    torch.set_num_threads(1)
    _apply_precision(torch)
    model_job, (rows, metadata, refroot, _) = original_inputs(
        'local', 'residual_balance_'+job['attempt_nonce'][:12], lease)
    if [row['id'] for row in rows] != cfg['full_ids']:
        raise ValueError('Wrong fixed WildChat requests')
    chosen = rows[:cfg['timing_requests']]
    records = [system._reference_for(row, metadata[row['id']], refroot, 'demand', torch)[0] for row in chosen]
    parent = read_json(previous.ROOT/'config.json')
    reference = previous.cell(parent, 'timing', '6544')
    started, files = monotonic(), {}
    with ExitStack() as scopes:
        scopes.enter_context(prefetch_p75_cache.memory_target())
        scopes.enter_context(live.layout_scope())
        scopes.enter_context(cache_binding())
        models = scopes.enter_context(load_predictors(
            cfg['predictor'], Path(MODEL_PATH), guard, budget, rows, ('6544',)))
        predictor = models['6544']
        history_seconds = monotonic()-started
        sampler = SampledMemoryGuard(probe.nvml_snapshot, probe.enforce_device_limit, lease,
            interval=.5, stale_after=3., fault_path=ROOT/'memory_fault.json').start()
        ctx = None
        try:
            with execution('l1', torch), shared():
                ctx, layout, plan, cap, move, _, _, setup = paper1600_model.build(
                    model_job, sampler, arm='demand', records={r['id']: r for r in chosen},
                    metadata={r['id']: metadata[r['id']] for r in chosen})
            if (plan.cache_payload_bytes != cfg['expert_quota_bytes']
                    or cap.total_process_target_bytes != cfg['gpu_sample_bytes']
                    or cap.allocator_limit_bytes != cfg['allocator_bytes']
                    or ctx.expert_slot_engine.slot_count != cfg['expert_slots']
                    or setup['allocation']['resident_layers'] or ctx.resident_initialization['experts']):
                raise ValueError('Model placement differs from the ordinary 895-slot LRU')
            compute = SharedDuringCopies(torch, ctx.model, ctx.modules, ctx.model_stream)
            components = sampler, layout, plan, cap, move, compute, prefetch_native_h2d.load(), live.request_runner()
            setup.update(engine=cfg['engine'], layer_slots=cfg['expert_slot_counts'],
                         setup_seconds=monotonic()-started, history_seconds=history_seconds,
                         predictor_history=[384, 64], torch_threads=torch.get_num_threads())

            def save(path, value, space=1 << 16):
                budget(space)
                atomic_json(path, value)
                files[str(path.relative_to(ROOT))] = sha_file(path)

            save(ROOT/'attempts'/job['attempt_nonce']/'setup.json', json_native_info(canonicalize_setup_keys(setup)))
            buffers, capture = live.capture_types(predictor.plan)
            _, reused_capture = runtime.reusing_capture(predictor.plan)
            pool = buffers(torch, False)
            ctx.prediction_stream = pool.stream

            def stream(phase, method, count):
                short = phase in ('smoke', 'diagnosis')
                is_probe = phase == 'diagnosis'
                is_smoke = phase == 'smoke'
                # Each arm starts cold and keeps both cache states across its requests.
                ctx.expert_slot_engine.reset_stream()
                active = live.fresh(predictor) if method != 'demand' else None
                delivery = reused_capture if method in REUSES else capture
                output = []
                for i, row in enumerate(chosen[:count]):
                    guard()
                    atomic_json(ROOT/'progress.json', dict(phase=phase, method=method, completed=i,
                                                          total=count, updated=now()))
                    data = metadata[row['id']]
                    maximum = 9 if short else 65
                    if method == 'demand':
                        result = runtime.measure_demand(ctx, components, records[i], data,
                                                        maximum=maximum, probes=is_probe)
                        result['_paper_cpu_memory'] = system._cpu_memory()
                    else:
                        with runtime.scheduling(method):
                            result = runtime.measure_forecast(ctx, components, records[i], data,
                                records[i]['expert_ids'], maximum=maximum, buffers=(pool, delivery),
                                predictor=active, smoke=is_smoke, method=method, probes=is_probe)
                    item = summarize(row, result, method)
                    if not short:
                        validate_pair(item, reference[i], forecasts=method != 'demand')
                    if i == 0 and not any(r['phase'] == 'prefill' and r['layer'] == 1 for r in result['transfers']):
                        raise ValueError('The first request did not start with the cold layer-one cache')
                    if is_probe:
                        item['diagnosis'] = result['_diagnosis']
                    save(ROOT/phase/method/f'{i:03d}.json', item, (1 << 20) if is_probe else (1 << 16))
                    output.append(item)
                    print(f'{phase} {method} {i+1}/{count}', flush=True)
                return output

            def match(phase, methods, count):
                receipt = ROOT/phase/'complete.json'
                if receipt.is_file():
                    state = read_json(receipt)
                    if (state['binding'] != digest(cfg) or state['passed'] is not True
                            or state['requests'] != count*len(methods)):
                        raise ValueError(f'Invalid completed phase {phase}')
                    checked_outputs(ROOT, state['files'])
                    files.update(state['files'])
                    files[str(receipt.relative_to(ROOT))] = sha_file(receipt)
                    return
                results = {m: stream(phase, m, count) for m in methods}
                base = results['full']
                for method, actual in results.items():
                    for row, ref in zip(actual, base, strict=True):
                        validate_pair(row, ref, forecasts=method != 'demand')
                        if phase == 'smoke' and method != 'demand':
                            if row['source_match_sha256'] != ref['source_match_sha256']:
                                raise ValueError('Selected source row or score changed in smoke')
                if 'prediction_only' in results:
                    for pred, lru in zip(results['prediction_only'], results['demand'], strict=True):
                        if pred['demand_sequence_sha256'] != lru['demand_sequence_sha256']:
                            raise ValueError('Prediction-only changed the physical LRU decode copy sequence')
                covered = {path: check for path, check in files.items() if path.startswith(phase+'/')}
                save(receipt, dict(passed=True, binding=digest(cfg), requests=count*len(methods), files=covered))

            match('smoke', METHODS, cfg['smoke_requests'])
            match('diagnosis', DIAGNOSTIC, cfg['diagnostic_requests'])
            for j, methods in enumerate(ORDERS):
                match(f'timing{j}', methods, cfg['timing_requests'])
            peak = sampler.max_device_used_bytes
        finally:
            close_resources(ctx, sampler, sys.exception(), close_slots=close_persistent_slots)
    guard()
    identity = {k: job[k] for k in ('stage', 'arm', 'policy', 'round', 'binding')}
    count = len(METHODS)*len(ORDERS)*len(chosen)
    atomic_json(ROOT/'measurement.json', dict(**identity, passed=True, files=files, requests=count,
        seconds=monotonic()-started, peak_sample_bytes=peak))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
        stage=job['hint_stage'], resources_closed=True, completed=count, at=now()))


def diagnosis_summary(rows):
    totals = Counter()
    for request in rows:
        data = request['diagnosis']
        native = {(r['step'], r['layer']): r for r in data['native']}
        totals.update(steps=request['decode_steps'], weight_wait_ns=data['all_layers_weight_wait_ns'],
                      demand_behind=len(data['demand_submitted_behind_prefetch']))
        for event in native.values():
            states = event['states']
            totals.update(native_total=len(states), native_ready=sum(s == 'ready' for s in states.values()),
                          all_ready=int(all(s == 'ready' for s in states.values())), native_events=1,
                          native_missing=sum(s == 'missing' for s in states.values()),
                          native_inflight=sum(s == 'inflight' for s in states.values()))
        for copy in data['copies']:
            event = native[copy['step'], copy['layer']]
            selected = str(copy['expert']) in event['states']
            totals.update(physical=1, physical_ready=int(copy['ready']),
                          selected_physical=int(selected), selected_ready=int(selected and copy['ready']))
            totals[f'copy_{copy["reason"]}'] += 1
    return dict(totals, explicit_weight_wait_ms_per_token=totals['weight_wait_ns']/totals['steps']/1e6,
                native_ready_percent=100*totals['native_ready']/totals['native_total'])


def report(cfg):
    proof = read_json(ROOT/'measurement.json')
    checked_outputs(ROOT, proof['files'])
    req_count = cfg['timing_requests']
    if not proof['passed'] or proof['requests'] != req_count*len(METHODS)*len(ORDERS):
        raise ValueError('The formal timing grid is incomplete')
    trial_rows, predictions = [], []
    fields = TIMES + COUNTS + ('head_ms_per_token', 'commit_ms_per_token', 'reused_per_token')
    averages = {}
    for method in METHODS:
        requests = []
        for i in range(req_count):
            rounds = []
            for j in range(len(ORDERS)):
                row = read_json(ROOT/f'timing{j}'/method/f'{i:03d}.json')
                steps = row['decode_steps']
                queue = row.get('queue', {})
                detail = dict(method=method, id=row['id'], round=j+1, steps=steps,
                              **{k: row[k] for k in TIMES + COUNTS},
                              head_ms_per_token=queue.get('anchor_core_ns', 0)/steps/1e6,
                              commit_ms_per_token=queue.get('history_commit_ns', 0)/steps/1e6,
                              reused_per_token=queue.get('reused_projections', 0)/steps)
                trial_rows.append(detail)
                rounds.append(detail)
                if 'quality' in row:
                    predictions.extend(dict(method=method, id=row['id'], round=j+1, **a) for a in row['quality'])
            requests.append({k: fmean(r[k] for r in rounds) for k in fields})
        averages[method] = requests
    means = {m: {field: fmean(r[field] for r in rows) for field in fields} for m, rows in averages.items()}
    comparisons = {}
    for a, b in (('prediction_only', 'demand'), ('full', 'prediction_only'), ('full', 'demand'),
                 ('reuse', 'full'), ('budget', 'full'), ('combined', 'full'), ('combined', 'demand')):
        comparisons[f'{a}-{b}'] = {field: paired([('knowledge', x[field]-y[field])
            for x, y in zip(averages[a], averages[b], strict=True)], stratified=False)
            for field in ('decode_ms_per_token', 'request_ms')}
    diagnostics = {m: diagnosis_summary([read_json(ROOT/'diagnosis'/m/f'{i:03d}.json')
                   for i in range(cfg['diagnostic_requests'])]) for m in DIAGNOSTIC}
    directory = ROOT/'report'
    directory.mkdir(exist_ok=True)
    write_csv(directory/'timing_by_request.csv', trial_rows)
    write_csv(directory/'quality_by_request_layer.csv', predictions)
    atomic_json(directory/'metrics.json', dict(means=means, paired=comparisons, diagnosis=diagnostics,
                gpu_sample_peak_bytes=proof['peak_sample_bytes'], experiment_seconds=proof['seconds']))
    lines = ['# 6544 预测和预取的净开销对照', '',
             '自研引擎、24 GB 采样目标、895 槽分层 LRU。相同 8 道 WildChat 题，每方案两轮反向执行。',
             '每轮从空缓存开始，轮内跨请求保留专家缓存和细库。真实路由与生成逐请求通过同一参考校验。', '',
             '| 方案 | Decode ms/Token | 请求 ms | 按需／预取复制每题 | 后台细库提交 ms/Token | 每 Token 复用投影 |',
             '|---|---:|---:|---:|---:|---:|']
    for method, values in means.items():
        lines.append(f"| {LABELS[method]} | {values['decode_ms_per_token']:.3f} | {values['request_ms']:.2f} | "
                     f"{values['decode_demand_copies']:.1f}／{values['decode_prefetch_copies']:.1f} | "
                     f"{values['commit_ms_per_token']:.3f} | {values['reused_per_token']:.2f} |")
    lines += ['', '| 配对差值 | Decode ms/Token [95% 区间] |', '|---|---:|']
    for key, values in comparisons.items():
        a, b = key.split('-')
        s = values['decode_ms_per_token']
        lines.append(f"| {LABELS[a]} 减 {LABELS[b]} | {s['difference']:+.3f} [{s['low']:+.3f}, {s['high']:+.3f}] |")
    lines += ['', '## 独立权重就绪诊断', '',
              '两个固定请求各前 8 步。CPU 取得真实 ID 后首次获取前观察有效槽与复制完成事件。',
              '模型流显式等待由已有 CUDA 事件边界解析。按需提交时前序预取未完成是顺序计数。', '',
              '| 方案 | 真实专家就绪 | 已完成且仍驻留／物理预取 | 其中被真实 Gate 选中且就绪 | 显式等待 ms/Token | 前序预取未完时提交的按需复制 |',
              '|---|---:|---:|---:|---:|---:|']
    for method, s in diagnostics.items():
        lines.append(f"| {LABELS[method]} | {s['native_ready_percent']:.2f}% | "
                     f"{s.get('physical_ready', 0)}/{s.get('physical', 0)} | {s.get('selected_ready', 0)} | "
                     f"{s['explicit_weight_wait_ms_per_token']:.3f} | {s.get('demand_behind', 0)} |")
    lines += ['', '区间为 2,000 次整题配对重采样，先在题内平均两轮。',
              '完成窗使用前 3 个 Token 的同层最小 CPU 窗口，复制耗时采用近 8 笔已完成预取的最大值乘 1.25，另计尚未完成的已知需求。',
              '无可靠历史时每目标最多试发一笔。CPU 进度估计提供保守筛选，权重就绪由独立诊断确认。']
    (directory/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in directory.iterdir() if p.is_file()}


control = _derive(previous.control, (
    ("arm='ours_residual_group_sweep'", "arm='residual_prefetch_balance'"),
    ("attempt('ours_residual_group_sweep',", "attempt('residual_prefetch_balance',"),
    ("            publish('waiting_for_idle_gpu')", "            verify_cpu(cfg)\n            publish('waiting_for_idle_gpu')"),
), ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, UNIT=UNIT, SOURCES=SOURCES,
   configuration=configuration, report=report, budget=budget, publish=publish, verify_cpu=verify_cpu)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'cpu', 'worker', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        control()
    elif args.action == 'cpu':
        cpu_contract(args.job)
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            path = ROOT/name
            if path.is_file():
                print(path.read_text())
