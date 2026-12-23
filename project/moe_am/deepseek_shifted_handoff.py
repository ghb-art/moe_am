"""Run the default residual handoff at 24 GB/80 and 13 GB/1,600."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
from functools import lru_cache, partial
from pathlib import Path
import shlex
import shutil
import sys
import tempfile
from time import monotonic
from types import SimpleNamespace
from statistics import fmean
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_shifted_selective_80 as prior
from . import paper1600_stream as stream
from . import shifted_handoff_checkpoint as checkpoint
from .cache_followup_live import original_inputs, write_csv
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .grouped_budget_compare import forecast_quality, verify_native
from .paper1600_run_control import ROOT as PAPER_ROOT
from .paper_wildchat_supervisor import budget as stream_budget


ROOT = prior.ROOT.with_name('deepseek_shifted_handoff_v2')
EXECUTION = prior.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.deepseek_shifted_handoff'
UNIT = 'moe-deepseek-shifted-handoff-20261129-v2'
DEFAULT_PREFETCH = 'readback_handoff'
METHODS = ('demand', DEFAULT_PREFETCH)
CASES = ('24g_80', '13g_1600')
SLOT_BYTES = 17_301_504
SOURCES = (*prior.SOURCES, Path(checkpoint.__file__), Path(__file__))
budget = partial(stream_budget, root=ROOT, execution=EXECUTION)
publish = prior.frozen.rebind(prior.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)
main_inputs = _derive(original_inputs, (("scope='repeat80'", "scope='main'"),))


def configuration():
    from .layer_lru_13g_cache import LAYER_SLOT_COUNTS
    from .paired67_cache import COUNTS
    cfg, accepted_sha = prior.frozen.accepted(prior.ROOT, prior.STAGE)
    checked_outputs(Path(__file__).parent, cfg['sources'])
    review = read_json(PAPER_ROOT/'inputs/frozen_evaluation.json')
    cases = {}
    for name, scope, counts, gpu, allocator in (
        ('24g_80', 'repeat80', COUNTS, 24_000_000_000, 22_000_000_000),
        ('13g_1600', 'main', LAYER_SLOT_COUNTS, 13_000_000_000, 11_000_000_000),
    ):
        manifest = review['streams'][scope]
        path = Path(manifest['path'])
        if sha_file(path) != manifest['rows_sha256']:
            raise ValueError(f'Frozen input changed for {scope}')
        from .paper1600_system_worker import _read_rows
        rows = _read_rows(path)
        ids = [row['id'] for row in rows] if scope == 'main' else cfg['ids']
        expected = 1600 if scope == 'main' else 80
        if (len(ids) != expected or len(set(ids)) != expected or set(ids) != {r['id'] for r in rows}
                or sorted(Counter(row['category'] for row in rows).values()) != [expected//8]*8):
            raise ValueError(f'Unexpected workload for {scope}')
        smoke_ids = cfg['smoke_ids']
        refroot = PAPER_ROOT/'accuracy'/scope
        reference = read_json(refroot/'complete.json')
        if reference['passed'] is not True or reference['request_count'] != expected:
            raise ValueError(f'Incomplete native route reference for {scope}')
        if scope == 'main':
            from .paper1600_reference import request_folder
            zero_decode = [row['id'] for i, row in enumerate(rows)
                           if len(read_json(request_folder(refroot, row['id'], i, expected)
                                            /'metadata.json')['generated_token_ids']) == 1]
            smoke_ids = [*smoke_ids, *[rid for rid in zero_decode if rid not in smoke_ids]]
        if not set(smoke_ids) <= set(ids):
            raise ValueError(f'Smoke requests are outside {scope}')
        cases[name] = dict(scope=scope, ids=ids, smoke_ids=smoke_ids,
                           rows_sha256=manifest['rows_sha256'],
                           reference_sha256=sha_file(refroot/'complete.json'),
                           layer_slots={str(k): v for k, v in counts.items()}, expert_slots=sum(counts.values()),
                           gpu_sample_bytes=gpu, allocator_bytes=allocator)
    return dict(default_prefetch=DEFAULT_PREFETCH, methods=list(METHODS), order=list(CASES),
                previous_measurement_sha256=accepted_sha, cases=cases, predictor=cfg['predictor'],
                model_revision=cfg['model_revision'], shifted_groups=cfg['shifted_groups'],
                shifted_caps=cfg['shifted_caps'], block_size=stream.BLOCK_SIZE,
                sources={**cfg['sources'], **{p.name: sha_file(p) for p in SOURCES}})


@lru_cache(maxsize=1)
def zero_safe_runner_factory():
    from .paper1600_live import decode_ms, prefill_ms
    from .residual_group_sweep_ours_runtime import request_runner

    clocks = (
        ("'decode_ms':(model_done-start_decode)/1e6", "'decode_ms':decode_ms(model_done,start_decode)"),
        ("'prefill_ms':(start_decode-observer.prefill_start_ns)/1e6",
         "'prefill_ms':prefill_ms(model_done,start_decode,observer.prefill_start_ns)"),
    )
    return _derive(request_runner, (
        ("        ('            for layer in range(1,27):stack.callback', "
         "'            for layer in range(2,27):stack.callback'),\n", ''),
        ("        ('expected_predictions=steps*26', 'expected_predictions=steps*25'),\n", ''),
        ('    ), capture_for_request=capture_for_request)',
         f'        {clocks[0]!r},\n        {clocks[1]!r},\n'
         '    ), capture_for_request=capture_for_request, decode_ms=decode_ms, prefill_ms=prefill_ms)'),
    ), decode_ms=decode_ms, prefill_ms=prefill_ms)


def summarize(row, result, method):
    steps = result['decode_steps']
    copies = Counter(r['kind'] for r in result['transfers'] if r['phase'] == 'decode')
    item = dict(id=row['id'], request_id=row['id'], method=method, category=row['category'],
                decode_steps=steps, generated_ids=result['generated_token_ids'],
                stop_reason=result['stop_reason'], native_sha256=result['native_expert_sha256'],
                decode_ms=result['decode_ms'], decode_ms_per_token=result['decode_ms']/steps if steps else None,
                request_ms=result['request_ms'], prefill_ms=result['prefill_ms'], tail_ms=result['tail_drain_ms'],
                decode_demand_copies=copies['demand'], decode_prefetch_copies=copies['prefetch'],
                gpu_peak_reserved_bytes=result['gpu_peak_reserved_bytes'])
    events = result['gate_events']
    if method == 'demand':
        if events or copies['prefetch']:
            raise ValueError('Demand LRU emitted a forecast or speculative copy')
        return item
    layout = prior.trial.shifted.PLAN
    forecasts = {}
    for event in events:
        layer = event['target']
        ids = tuple(event['ranked_prediction_ids'])
        allowed = ids[:layout.width(layer)]
        if tuple(event['prefetch_ids']) != allowed or set(event.get('started_generations', ())) - set(allowed):
            raise ValueError('An expert copy escaped the fixed predicted prefix')
        forecasts[event['step'], layer] = ids
    native = [dict(zip(prior.trial.shifted.TARGETS, row, strict=True)) for row in result['native_actual_ids']]
    history = result['_early_history']
    payload = result['queue']['input_d2h_bytes']
    if len(forecasts) != 26*steps or history['steps_committed'] != steps or payload != steps*62*4096:
        raise ValueError('Incomplete one-time decode prediction, history, or unpacked readback')
    item.update(forecast_quality(forecasts, native, prior.trial.shifted.TARGETS, 6),
                forecast_order_sha256=digest([(t, layer, ids) for (t, layer), ids in forecasts.items()]),
                history_sha256=history['fine_sha256'], input_d2h_bytes=payload)
    return item


def worker(job_path):
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads': 1})
    import torch

    from . import cache_transfer_probe, paper1600_model, paper1600_system_worker, prefetch_p75_cache
    from . import prefetch_native_h2d, residual_group_sweep_ours_runtime as live
    from .cache_ablation_gpu import _apply_precision
    from .collector import json_native_info
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .layer_ahead_13g import execution
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .paper1600_cleanup import close_resources
    from .paper1600_run_control import MODEL_PATH
    from .residual_history_early import fine_digest
    from .shared_during_copy import SharedDuringCopies, cache_binding

    job, cfg = read_json(job_path), read_json(ROOT/'config.json')
    case_name, method = job['trial'], job['arm']
    case = cfg['cases'][case_name]
    if (job['binding'] != digest(cfg) or method not in METHODS or cfg['default_prefetch'] != DEFAULT_PREFETCH
            or torch.__version__ != '2.11.0+cu130'):
        raise ValueError('The admitted runtime or strategy differs')
    checked_outputs(Path(__file__).parent, cfg['sources'])
    folder = ROOT/case_name/method
    lease = job['lease_path']
    guard = partial(check_lease, lease)
    torch.set_num_threads(1)
    _apply_precision(torch)
    is_24g = case_name == '24g_80'
    input_loader = original_inputs if is_24g else main_inputs
    model_job, (rows, metadata, refroot, _) = input_loader('demand', 'shifted_'+job['attempt_nonce'][:12], lease)
    if (sha_file(model_job['rows_path']) != case['rows_sha256']
            or sha_file(refroot/'complete.json') != case['reference_sha256']):
        raise ValueError('Native reference or workload changed')
    by_id = {row['id']: row for row in rows}
    chosen = [by_id[rid] for rid in case['ids']]
    row_index = {rid: i for i, rid in enumerate(case['ids'])}
    slot_counts = {int(k): v for k, v in case['layer_slots'].items()}
    refill = checkpoint.ordinary_restore(slot_counts)
    if is_24g:
        model_builder = _derive(paper1600_model.build, (('resident_layers=[1]', 'resident_layers=[]'),))
        layout_scope = live.layout_scope
    else:
        model_builder = prior.trial.base.model_builder()
        layout_scope = prior.trial.base.layout_scope
    common_decode = _derive(SharedDuringCopies._decode, (
        ('keys=tuple((layer,e) for e in sorted(cpu_ids));', 'keys=view.order;'),
    ))
    touched = monotonic()
    files = {}
    folder.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        if is_24g:
            stack.enter_context(prefetch_p75_cache.memory_target())
        stack.enter_context(layout_scope())
        stack.enter_context(cache_binding())
        stack.enter_context(patch.object(prior.trial.shifted, 'runner_factory', zero_safe_runner_factory()))
        banks = None
        if method == DEFAULT_PREFETCH:
            load = prior.trial.shifted.loader(prior.trial.base.accepted.RequestLayout(cfg['shifted_caps'][1:]))
            banks = stack.enter_context(load(cfg['predictor'], Path(MODEL_PATH), guard, budget,
                                             rows, ('shifted',), check_rank=True))
        sampler = SampledMemoryGuard(cache_transfer_probe.nvml_snapshot, cache_transfer_probe.enforce_device_limit,
                                     lease, interval=.5, stale_after=3., fault_path=folder/'memory_fault.json').start()
        ctx = None
        try:
            with execution('l1', torch):
                ctx, layout, plan, cap, move, _, _, setup = model_builder(
                    model_job, sampler, arm='demand', records=by_id, metadata=metadata)
            engine = ctx.expert_slot_engine
            if (cap.total_process_target_bytes != case['gpu_sample_bytes']
                    or cap.allocator_limit_bytes != case['allocator_bytes']
                    or engine.slot_count != case['expert_slots'] or engine.payload_bytes != engine.slot_count*SLOT_BYTES
                    or setup['allocation']['resident_layers'] or ctx.resident_initialization['experts']):
                raise ValueError('The real expert arena or memory plan differs')
            compute = SharedDuringCopies(torch, ctx.model, ctx.modules, ctx.model_stream)
            components = sampler, layout, plan, cap, move, compute, prefetch_native_h2d.load(), live.request_runner()
            buffers = None
            if banks is not None:
                buffer_type, capture = prior.trial.base.accepted.previous.existing.mixed_capture(
                    prior.trial.shifted.PLAN)
                pool = buffer_type(torch, False)
                ctx.prediction_stream = pool.stream
                buffers = pool, capture
            setup_path = folder/'attempts'/job['attempt_nonce']/'setup.json'
            atomic_json(setup_path, json_native_info(setup))
            files[str(setup_path.relative_to(folder))] = sha_file(setup_path)

            def fresh():
                engine.reset_stream()
                if banks is None:
                    return None, None
                predictor = prior.trial.shifted.predictor_for(banks['shifted'])
                predictor.state.bindings.update(model_revision=cfg['model_revision'],
                    source_revision=job['binding'], coarse_sha256=digest(cfg['predictor']))
                return predictor, SimpleNamespace(state=predictor.state, _request=None, completed_requests={})

            def measure(row, predictor, *, smoke=False):
                rid = row['id']
                record = paper1600_system_worker._reference_for(row, metadata[rid], refroot, 'demand', torch)[0]
                maximum = 9 if smoke else 65
                with patch.object(SharedDuringCopies, '_decode', common_decode):
                    if method == 'demand':
                        result = prior.trial._DEMAND(ctx, components, record, metadata[rid], maximum=maximum)
                    else:
                        result = prior.measure_delivery(method, ctx, components, record, metadata[rid],
                                                        maximum=maximum, buffers=buffers,
                                                        predictor=predictor, smoke=smoke)
                item = summarize(row, result, method)
                if is_24g and not smoke:
                    index = row_index[rid]
                    if method == DEFAULT_PREFETCH:
                        previous = read_json(prior.ROOT/'timing/0'/method/f'{index:03d}.json')
                        fields = ('forecast_order_sha256', 'history_sha256', 'layers', 'input_d2h_bytes')
                        if any(item[name] != previous[name] for name in fields):
                            raise ValueError(f'24 GB changed residual prediction or history at {rid}')
                    else:
                        previous = read_json(prior.frozen.ROOT/'timing/0/demand'/f'{index:03d}.json')
                    verify_native(item, previous)
                return item

            smoke_receipt = folder/'smoke/complete.json'
            if not smoke_receipt.exists():
                smoke_files = {}
                predictor, history = fresh()
                for i, rid in enumerate(case['smoke_ids']):
                    guard()
                    item = measure(by_id[rid], predictor, smoke=True)
                    if history is not None:
                        history.completed_requests[rid] = item['decode_steps']
                    path = folder/'smoke'/f'{i:03d}.json'
                    atomic_json(path, item)
                    smoke_files[str(path.relative_to(folder))] = sha_file(path)
                # Exercise one real refill on both layouts before relying on it.
                expected = digest(engine.snapshot_metadata())
                fine = None if history is None else fine_digest(history.state)
                end = len(case['smoke_ids'])
                with tempfile.TemporaryDirectory(prefix='refill-smoke-', dir=EXECUTION) as tmp:
                    checkpoint.save(tmp, engine, history, end=end, total=end, identity=job['binding'], budget=budget)
                    _, recovered = fresh()
                    copied = checkpoint.restore(tmp, engine, recovered, end=end, identity=job['binding'],
                                                refill=refill, observe=guard)
                    if digest(engine.snapshot_metadata()) != expected or (recovered is not None and
                            fine_digest(recovered.state) != fine):
                        raise ValueError('Smoke checkpoint did not restore exact cache and projected fine data')
                atomic_json(smoke_receipt, dict(binding=job['binding'], files=smoke_files,
                                               restored=copied, requests=end))
            smoke = read_json(smoke_receipt)
            if smoke['binding'] != job['binding'] or smoke['requests'] != len(case['smoke_ids']):
                raise ValueError('Smoke ownership or coverage differs')
            checked_outputs(folder, smoke['files'])
            files.update(smoke['files'])
            files['smoke/complete.json'] = sha_file(smoke_receipt)

            predictor, history = fresh()
            stream_arm = 'local' if history is not None else 'demand'
            binding = dict(config=job['binding'], trial=case_name, method=method)
            identity = stream._identity(stream_arm, chosen, binding)

            def run_one(row, _index):
                item = measure(row, predictor)
                if history is not None:
                    history.completed_requests[row['id']] = item['decode_steps']
                return item

            def write_item(block, index, _row, item):
                name = f'{index:04d}.json'
                atomic_json(block/name, item)
                return [name]

            def progress(state):
                atomic_json(folder/'progress.json', dict(state, method=method, trial=case_name, at=now()))
                if state['completed'] % 20 == 0:
                    print(case_name, method, state['completed'], '/', len(chosen), flush=True)

            body = stream.run(folder/'requests', chosen, arm=stream_arm, binding=binding, run_one=run_one,
                write_result=write_item,
                save_checkpoint=lambda p, end: checkpoint.save(p, engine, history, end=end, total=len(chosen),
                                                                identity=identity, budget=budget),
                restore_checkpoint=lambda p, end: checkpoint.restore(p, engine, history, end=end,
                     identity=identity, refill=refill, observe=guard),
                guard=lambda: (guard(), sampler()), budget=budget, progress=progress)
            progress(dict(completed=len(chosen), total=len(chosen), sealed=len(chosen),
                          elapsed_seconds=body['this_run_wall_seconds'], estimated_remaining_seconds=0))
            for start in range(0, len(chosen), stream.BLOCK_SIZE):
                path = stream._block_path(folder/'requests', start, len(chosen))/'commit.json'
                files[str(path.relative_to(folder))] = sha_file(path)
            peak = sampler.max_device_used_bytes
        finally:
            close_resources(ctx, sampler, sys.exception(), close_slots=close_persistent_slots)
    guard()
    metadata = {k: job[k] for k in ('stage', 'arm', 'policy', 'round', 'binding')}
    atomic_json(folder/'measurement.json', dict(**metadata, passed=True, files=files, stream=body,
                requests=len(chosen), peak_sample_bytes=peak, wall_seconds=monotonic()-touched))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
        stage=job['hint_stage'], resources_closed=True, completed=len(chosen), at=now()))


def compiled_rows(case_name, case, method):
    folder = ROOT/case_name/method
    measurement = read_json(folder/'measurement.json')
    if not measurement['passed'] or measurement['requests'] != len(case['ids']):
        raise ValueError('The method stream is incomplete')
    checked_outputs(folder, measurement['files'])
    rows = []
    for start in range(0, len(case['ids']), stream.BLOCK_SIZE):
        path = stream._block_path(folder/'requests', start, len(case['ids']))
        expected = case['ids'][start:start+stream.BLOCK_SIZE]
        block = read_json(path/'commit.json')
        if expected != block['request_ids'] or len(block['files']) != len(expected):
            raise ValueError('Wrong frozen block order or coverage')
        checked_outputs(path, block['files'])
        for index, rid in enumerate(expected, start=start):
            item = read_json(path/f'{index:04d}.json')
            if item['id'] != rid or item['method'] != method:
                raise ValueError('A saved result differs from its request coordinate')
            rows.append(item)
    return rows, measurement


def report(case_name, case):
    from .paper1600_report import paired_system

    demand, local = [compiled_rows(case_name, case, method) for method in METHODS]
    for a, b in zip(demand[0], local[0], strict=True):
        verify_native(a, b)
    if any(receipt['peak_sample_bytes'] > case['gpu_sample_bytes'] for _, receipt in (demand, local)):
        raise ValueError('Sampled memory exceeded the trial budget')
    metrics = ('decode_ms_per_token', 'request_ms', 'decode_demand_copies', 'decode_prefetch_copies')
    means, rows = {}, []
    for method, (items, receipt) in zip(METHODS, (demand, local), strict=True):
        means[method] = {k: fmean(row[k] for row in items if row[k] is not None) for k in metrics}
        means[method]['gpu_sample_peak_bytes'] = receipt['peak_sample_bytes']
        means[method]['decode_steps'] = sum(row['decode_steps'] for row in items)
        for item in items:
            rows.append({k: item[k] for k in ('id', 'method', 'category', 'decode_steps', *metrics)})
    size = 40 if len(case['ids']) > 80 else 1
    intervals = {k: paired_system(demand[0], local[0], k, block_size=size)
                 for k in ('decode_ms_per_token', 'request_ms')}
    recall = fmean(row['recall'] for row in local[0] if row['recall'] is not None)
    exact = fmean(row['exact'] for row in local[0] if row['exact'] is not None)
    folder = ROOT/case_name/'report'
    folder.mkdir(exist_ok=True)
    write_csv(folder/'timing_by_request.csv', rows)
    atomic_json(folder/'summary.json', dict(means=means, paired=intervals, requests=len(case['ids']),
                recall_at_6=recall, exact_top6=exact, block_bootstrap_size=size))
    text = [f'# {case_name} 按需 LRU 和仅延后交接',
            '',
            f"同一顺序的 {len(case['ids'])} 题，每组各一轮。两组共享 {case['expert_slots']} 槽分层布局。"
            '原生路由、生成 Token 与停止原因均逐题核对。每组开头清空逻辑缓存，组内跨请求复用。'
            '正式计时关闭逐层探针，初始化、落盘和恢复耗时在独立收据中。',
            '',
            '| 方法 | Decode ms/Token | 请求毫秒 | 按需复制/题 | 预取复制/题 |',
            '|---|---:|---:|---:|---:|']
    for method, label in zip(METHODS, ('按需 LRU', '新八组，仅延后交接'), strict=True):
        avg = means[method]
        text.append(f"| {label} | {avg['decode_ms_per_token']:.3f} | {avg['request_ms']:.2f} | "
                    f"{avg['decode_demand_copies']:.1f} | {avg['decode_prefetch_copies']:.1f} |")
    d = intervals['decode_ms_per_token']
    text += ['', f"预取减按需 LRU 的 decode 差值为 {d['difference']:+.3f} ms/Token，"
             f"95% 配对区间 [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]。"
             f"预取 Recall@6 为 {recall:.3f}%，Top-6 完整命中率为 {exact:.3f}%。"]
    text += ['', f"共有 {sum(r['decode_steps'] == 0 for r in demand[0])} 题在 prefill 后自然停止，"
                 '完整请求时延纳入这些题。Decode 统计使用实际存在 decode 步的请求。']
    (folder/'summary.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in folder.iterdir()}


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == prior.ENTRY else arg
            for arg in prior.launch()]


def run():
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    EXECUTION.mkdir(exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = configuration()
        path = ROOT/'config.json'
        if path.exists() and read_json(path) != cfg:
            raise ValueError('Campaign configuration changed')
        complete = ROOT/'complete.json'
        if complete.is_file():
            checked_outputs(ROOT, read_json(complete)['files'])
            return
        budget(128 << 20)
        atomic_json(path, cfg)
        snapshot = EXECUTION/'source'
        snapshot.mkdir(exist_ok=True)
        for source in SOURCES:
            shutil.copyfile(source, snapshot/source.name)
        (ROOT/'REPRODUCE.txt').write_text(shlex.join(launch())+'\n', encoding='utf-8')
        files = {}
        try:
            for name in CASES:
                for method in METHODS:
                    label = name.replace('_', '-')+'-'+method.replace('_', '-')
                    publish('waiting_for_idle_gpu', trial=name, method=method)
                    proof = ROOT/name/method/'measurement.json'
                    job = dict(stage=label, arm=method, policy='lru', round=0, trial=name, binding=digest(cfg))
                    run_stage(label, proof, None, gpu=True, job=job)
                    files[str(proof.relative_to(ROOT))] = sha_file(proof)
                files.update(report(name, cfg['cases'][name]))
                publish('trial_complete', trial=name, report=str(ROOT/name/'report/summary.md'))
            checked_outputs(ROOT, files)
            atomic_json(complete, dict(passed=True, config_sha256=sha_file(path), files=files))
            publish('complete')
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        run()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for p in (ROOT/'status.json', *sorted(ROOT.glob('*/*/progress.json'))):
            if p.is_file():
                print(p.read_text())
