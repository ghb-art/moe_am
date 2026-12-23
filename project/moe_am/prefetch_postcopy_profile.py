"""Bounded, diagnostic-only 203 profile of demand LRU, original Event and postcopy Event.

This module never launches a worker, freezes configuration or builds code.
The controller supplies actual CPU-profiler coverage evidence. All captured
requests retain default automatic GC and the same native model/copy path.
"""
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
import csv
import gc
import threading
import time

from .common import atomic_json, read_json, sha_file
from .prefetch_hot_cache_profile import (ACTIVE, RID, WindowCounter, action_at,
    annotation_reason, filter_device_annotations, interval_union, summarize_events)
from .prefetch_fused_grid_profile import NumericProfile, patched

ROOT = Path('/opt/moe/data/results/deepseek_postcopy_profile_v1')
EX = Path('/opt/moe/data/execution/deepseek_postcopy_profile_v1')
TRACE_LIMIT = 12 << 20
METHODS = (dict(name='demand', lead=0, k=0, candidate=False),
           dict(name='one_event', lead=1, k=4, candidate=True),
           dict(name='postcopy_event', lead=1, k=4, candidate=True))


def require(ok, why):
    if not ok:
        raise ValueError(why)


def request_plan(plan, items):
    require(len(items) == 1 and items[0]['id'] == RID, 'Only the original fixed request203 is permitted')
    require(tuple(plan['methods']) == METHODS and plan['depth'] == 1 and plan['rounds'] == 1
        and plan['profile'] and not any(plan.get(k, False) for k in ('smokes', 'warmups', 'diagnose')),
        'Three same-layout diagnostic requests only')
    return [dict(kind='profile', item=items[0], method=dict(method), maximum=65, audit=False, repeat=0)
            for method in METHODS]


def profiler_kwargs(torch, contract):
    """Only use a flag proven on an already-existing worker in this image."""
    require(contract['passed'] and contract['cuda_initialized'] is False
        and contract['torch'] == torch.__version__, 'Actual installed CPU profiler contract required')
    cases = contract['cases']
    require(cases['default']['passed'] and all(case['worker_started_before_WAIT']
        for case in cases.values() if case.get('passed')),
        'CPU contract must create every successful probe worker before WAIT')
    supported = contract['all_threads_supported']
    require(type(supported) is bool, 'Profiler support is an observed boolean')
    if not supported:
        require(not contract['experimental_config_kwargs'], 'Unsupported worker profiling cannot silently enable a flag')
        return {}
    require(contract['worker_ATen_recorded'] and contract['worker_marker_recorded'] and contract['worker_capture_supported']
        and contract['cases']['profile_all_threads']['worker_started_before_WAIT']
        and contract['experimental_config_kwargs'] == {'profile_all_threads': True},
        'All-thread option needs actual existing-worker marker and ATen coverage')
    constructor = (torch.profiler._ExperimentalConfig if contract['option']['namespace'] == 'torch.profiler._ExperimentalConfig'
                   else torch._C._profiler._ExperimentalConfig)
    return dict(experimental_config=constructor(**contract['experimental_config_kwargs']))


def worker_coverage(summary, numeric, contract, *, predictor=True):
    """Real logical-window scalar rows do not imply Kineto worker visibility."""
    math_rows = [r for r in numeric if r['operation'].startswith('worker_math_')]
    if not predictor:
        require(not math_rows, 'Demand LRU unexpectedly executed CPU predictions')
        return dict(applicable=False, worker_operator_metrics_measured=None, worker_ATen_calls=None,
            worker_ATen_inclusive_ms=None, actual_scalar_worker_logical_window_predictions=0,
            reason='Demand LRU has no prediction worker; worker operator metrics are not applicable.',
            additive_cost_claim=False)
    require(len(math_rows) == 200 and {(r['step'], r['layer']) for r in math_rows} ==
        {(t, l) for t in ACTIVE for l in range(2, 27)}, 'Actual CPU math did not cover the 200 selected events')
    markers = [r for r in summary['CPU_operator_by_thread']
               if r['operator'].startswith('postcopy_profile.worker_math_')]
    threads = {r['thread'] for r in markers}
    atens = [r for r in summary['CPU_operator_by_thread']
             if r['thread'] in threads and r['operator'].startswith('aten::')]
    observed = bool(markers and atens)
    return dict(applicable=True, all_threads_contract_supported=contract['all_threads_supported'],
        actual_worker_marker_recorded=bool(markers), actual_worker_ATen_recorded=bool(atens),
        worker_operator_metrics_measured=observed,
        recorded_worker_math_marker_calls=sum(r['calls'] for r in markers),
        recorded_worker_metrics_scope='Only actual recorded marker/ATen intervals, possibly a subset of the 200 logical-window predictions',
        worker_ATen_calls=sum(r['calls'] for r in atens) if observed else None,
        worker_ATen_inclusive_ms=sum(r['inclusive_ms'] for r in atens) if observed else None,
        actual_marker_Kineto_threads=sorted(threads),
        actual_scalar_worker_OS_threads=sorted({r['native_thread'] for r in math_rows}),
        actual_scalar_worker_logical_window_predictions=200,
        reason=None if observed else 'Existing CPU worker operators were not visible in this actual Kineto window; scalar perf_counter intervals remain separate evidence.',
        additive_cost_claim=False)


def os_thread_mapping(summary):
    """Bind Kineto IDs only through actual OS-TID-bearing annotations."""
    mapping = {}
    for row in summary['CPU_operator_by_thread']:
        name = row['operator']
        if not name.startswith('postcopy_profile.') or '.os_tid=' not in name:
            continue
        native = int(name.rsplit('.os_tid=', 1)[1])
        logical = row['thread']
        require(logical not in mapping or mapping[logical] == native,
                'One actual Kineto thread marker mapped to different OS threads')
        mapping[logical] = native
    return [dict(kineto_logical_thread=k, native_OS_thread=v) for k, v in sorted(mapping.items())]


class ThreadRows(NumericProfile):
    def append(self, row):
        row = dict(row, native_thread=threading.get_native_id(), thread_name=threading.current_thread().name)
        super().append(row)


def _write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def profile_scope(ctx, method, *, contract, experiment):
    import torch
    from .cpu_background_profile_recovery import write_trace
    from . import prefetch_direct_inputs as direct
    from .cpu_first_complete import FirstCompleteRequest
    from .cpu_postcopy_complete import PostcopyRequest
    from .local_single_packet import PacketActor
    from .local_prefetch_13g_runtime_v2 import EngineBridgeSink
    from .prefetch_fused_observer import FusedNativeGateCapture
    from .gamma_async_trial import NativeGateCapture
    require(method in METHODS and not ctx.active and not ctx.background_pool.active and gc.isenabled(),
        'Install same-layout diagnostic between drained default-GC requests')
    experiment.budget(TRACE_LIMIT + (3 << 20))
    folder = experiment.ROOT/'capture'/method['name']
    folder.mkdir(parents=True, exist_ok=True)
    counter, numeric, exports, result = WindowCounter(), ThreadRows(capacity=12000), [], {}
    annotations, gc_rows = [], []
    gc_overflow = [False]
    gc_context = ['request_setup_model_or_tail']
    gc_before = (gc.isenabled(), gc.get_threshold())
    main = dict(python_thread=threading.get_ident(), native_thread=threading.get_native_id(),
                thread_name=threading.current_thread().name)
    annotation_contract = contract['annotation_contract']
    require(annotation_contract['passed'] and annotation_contract['cuda_initialized'] is False,
            'Actual annotation API contract required')

    def ready(profiler):
        require(not exports, 'Expected exactly one fixed Kineto shard')
        kineto = profiler.profiler.kineto_results
        require(kineto is not None, 'Installed profiler did not expose original Kineto intervals')
        events = kineto.events()
        gc_context[0] = 'diagnostic_Kineto_export'
        filtered, excluded = filter_device_annotations(events, annotation_contract)
        export = write_trace(filtered, folder/'trace.json.gz', limit=TRACE_LIMIT)
        export.update(excluded_device_annotation_counts=excluded, original_events=len(events),
            exported_input_events=len(filtered),
            CPU_detail='Compact Chrome export retains native runtime intervals. CPU custom markers/ATen are separately aggregated by thread; scalar CPU/GC timeline is a separate clock, not inserted into Kineto.',
            GPU_categories='Actual kernels/copies are independently classified below; exporter legacy gpu_kernel category is not a compute classification.')
        summary = summarize_events(events, annotation_contract)
        require(summary['passed'], 'No actual GPU activities captured')
        atomic_json(folder/'events_summary.json', summary)
        _write_csv(folder/'CPU_operator_by_thread.csv', summary['CPU_operator_by_thread'])
        exports.append(dict(export=export, summary=summary, summary_sha256=sha_file(folder/'events_summary.json')))
        gc_context[0] = 'request_setup_model_or_tail'

    profile = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        schedule=torch.profiler.schedule(wait=48, warmup=1, active=8, repeat=1), on_trace_ready=ready,
        record_shapes=False, profile_memory=False, with_stack=False, **profiler_kwargs(torch, contract))

    def before(module, args, kwargs):
        ids = kwargs.get('input_ids', args[0] if args else None)
        require(ids is not None, 'Expected original text-only native input')
        step = counter.before(int(ids.shape[-1]))
        if step in ACTIVE:
            # Same names as the retained summary classifier; these are user
            # annotations and can never count as GPU compute.
            marker = torch.profiler.record_function('hot_cache.model_decode_'+str(step))
            marker.__enter__()
            annotations.append(marker)

    def after(module, args, kwargs, output):
        if annotations:
            annotations.pop().__exit__(None, None, None)
        counter.after()
        profile.step()

    def gc_callback(phase, info):
        if len(gc_rows) >= 1024:
            gc_overflow[0] = True
            return
        gc_rows.append(dict(phase=phase, generation=info['generation'],
            collected=info.get('collected'), uncollectable=info.get('uncollectable'),
            at_ns=time.perf_counter_ns(), python_thread=threading.get_ident(),
            native_thread=threading.get_native_id(), model_step_at_callback=counter.step,
            diagnostic_context=gc_context[0]))

    def measured(function, label, coordinates):
        call = numeric.wrap(label, function, coordinates=lambda args, kwargs: coordinates(args, kwargs))
        def wrapped(*args, **kwargs):
            fields = coordinates(args, kwargs)
            if fields['step'] not in ACTIVE:
                return function(*args, **kwargs)
            with torch.profiler.record_function('postcopy_profile.'+label+'.os_tid='+str(threading.get_native_id())):
                return call(*args, **kwargs)
        return wrapped

    def prepare(function):
        wrapped = measured(function, 'worker_input_D2H_prepare',
            lambda args, kwargs: dict(step=args[1].step, layer=args[1].layer))
        def call(pool, packet, *args, **kwargs):
            active = packet.step in ACTIVE and packet.kind != 'begin'
            before = (pool.copy_submit_ns, pool.wait_ns) if active else None
            value = wrapped(pool, packet, *args, **kwargs)
            if active:
                numeric.duration('worker_native_D2H_submit_duration', pool.copy_submit_ns-before[0],
                                 step=packet.step, layer=packet.layer)
                numeric.duration('worker_native_D2H_completion_wait_duration', pool.wait_ns-before[1],
                                 step=packet.step, layer=packet.layer)
            return value
        return call

    def gate_factory(function, label):
        def factory(owner, layer):
            hook = function(owner, layer)
            wrapped = measured(hook, label, lambda args, kwargs: dict(step=owner._step(), layer=layer))
            return wrapped
        return factory

    require(gc_before[0], 'Default GC must remain enabled')
    gc.callbacks.append(gc_callback)
    try:
        with ExitStack() as stack:
            stack.enter_context(patched(PacketActor, 'submit', measured(PacketActor.submit,
                'main_producer_packet_publish', lambda args, kwargs: dict(step=args[1].step, layer=args[1].layer))))
            stack.enter_context(patched(direct, 'prepare', prepare(direct.prepare)))
            stack.enter_context(patched(EngineBridgeSink, '__call__', measured(EngineBridgeSink.__call__,
                'prediction_CPU_ID_sink', lambda args, kwargs: dict(step=args[1]['decode_step'], layer=args[1]['target_layer']))))
            for owner, name, label in ((FirstCompleteRequest, 'first', 'worker_math_first_complete_entry'),
                    (PostcopyRequest, 'postcopy_predict', 'worker_math_postcopy_entry'),
                    (FirstCompleteRequest, 'finish_token', 'worker_real_history_commit_first_complete'),
                    (PostcopyRequest, 'finish_token', 'worker_real_history_commit_postcopy')):
                stack.enter_context(patched(owner, name, measured(getattr(owner, name), label,
                    lambda args, kwargs: dict(step=args[0].step, layer=args[1] if len(args)>1 else 27))))
            capture = FusedNativeGateCapture if method['lead'] else NativeGateCapture
            stack.enter_context(patched(capture, '_pre', gate_factory(capture._pre, 'main_native_gate_pre')))
            stack.enter_context(patched(capture, '_post', gate_factory(capture._post, 'main_native_ids_ready')))
            handles = [ctx.model.register_forward_pre_hook(before, with_kwargs=True),
                       ctx.model.register_forward_hook(after, with_kwargs=True)]
            for handle in handles:
                stack.callback(handle.remove)
            with profile:
                yield result
        if gc_callback in gc.callbacks:
            gc.callbacks.remove(gc_callback)
        counter.finish()
        require(len(exports) == 1 and not gc_overflow[0], 'Incomplete profiler shard or GC timeline capacity')
        require((gc.isenabled(), gc.get_threshold()) == gc_before, 'Diagnostic changed original automatic-GC policy')
        covered = worker_coverage(exports[0]['summary'], numeric.rows, contract, predictor=bool(method['lead']))
        mapped = os_thread_mapping(exports[0]['summary'])
        require(any(r['kineto_logical_thread'] == exports[0]['summary']['main_model_thread']
                    and r['native_OS_thread'] == main['native_thread'] for r in mapped),
                'Actual model-thread OS marker was not captured')
        atomic_json(folder/'CPU_timeline.json', dict(clock='CPU perf_counter_ns only; no cross-clock subtraction',
            main_thread=main, operations=numeric.rows, GC_events=gc_rows, GC_state_unchanged=True))
        _write_csv(folder/'CPU_operations.csv', numeric.summary())
        result.update(passed=True, diagnostic_only=True, formal_performance=False,
            capture_decode_steps=list(counter.captured), actual_decode_steps=counter.calls-1,
            profiler_steps=counter.profiler_steps, main_thread=main, actual_thread_mapping=mapped, worker_coverage=covered,
            numeric_summary=numeric.summary(), numeric_rows=len(numeric.rows), gc_events=len(gc_rows),
            export=dict(export=exports[0]['export'], summary_sha256=exports[0]['summary_sha256']),
            annotation_API_contract=annotation_contract,
            clocks='Kineto and perf_counter_ns retained separately; no inferred clock offset or GIL ownership.',
            GIL_contention_directly_measured=False,
            interpretation='The profiled request is diagnostic. Nested/inclusive CPU intervals and native submit/wait overlap; no sum is a causal end-to-end overhead. Logical worker steps may complete outside the GPU capture window and are explicitly reported.')
    finally:
        if gc_callback in gc.callbacks:
            gc.callbacks.remove(gc_callback)
        while annotations:
            annotations.pop().__exit__(None, None, None)


def measure(lease, experiment, contract):
    """Three original203 full64D diagnostic requests; controller owns launch."""
    from . import prefetch_fused_grid as old, prefetch_fused_grid_gpu as runner
    from . import prefetch_postcopy_gpu as live
    from .prefetch_stable_runtime import Bindings
    from .cpu_first_complete import load as one_load
    from .cpu_postcopy_complete import load as post_load
    from .cpu_projection_compact import load as compact_load
    from .cpu_finite_commit import load as finite_load
    from .prefetch_input_event import load as event_load
    from .prefetch_postcopy_live import prepare, run as request_run
    from .prefetch_lossless_log import decode
    from .prefetch_fused_grid_report import validate_request
    from .prefetch_postcopy_report import input_proof, postcopy_proof
    from .prefetch_multihop_report import _truth, quantile
    cfg = experiment.config()
    require(gc.isenabled() and cfg['methods'] == list(METHODS), 'Same demand LRU and two default-GC D1 predictors required')
    manifest = read_json(cfg['input_manifest'])
    require(sha_file(cfg['input_manifest']) == cfg['input_sha256'] and manifest['request_ids'] == [RID]
        and [r['id'] for r in manifest['requests']] == [RID], 'Fixed203 source identities changed')
    modules = dict(one=one_load(experiment.CPU_ONE_EX/'native'), post=post_load(experiment.CPU_POST_EX/'native'),
        compact=compact_load(), finite=finite_load(experiment.STABLE_EX/'cpu_finite/native'),
        event=event_load(experiment.EVENT_BUILD))
    prepared = prepare()
    cpu = read_json(experiment.CPU_POST/'complete.json')
    require(sha_file(experiment.CPU_POST/'complete.json') == cfg['CPU_post_complete_sha256'],
            'Sealed postcopy CPU numerical evidence changed')
    current, bindings = {}, Bindings()
    path_before, memory_before = runner.result_path, runner.cpu_memory_after_request
    validate_before = runner.validate_saved

    def path(root, phase, row):
        current.clear()
        current.update(row)
        return path_before(root, phase, row)

    def memory():
        value = memory_before()
        value['gc_policy'] = dict(name='original_auto_all', automatic_gc_enabled=gc.isenabled(),
            threshold=list(gc.get_threshold()), forced_collection_per_request=False,
            natural_gc_cost_included_in_wall=True, natural_gc_time_ms=None)
        return value

    def scopes(ctx, lead, audit_record):
        require(not current['audit'] and audit_record is None, 'Profile must never install future source truth probes')
        return live.prediction_scope(ctx, lead, None, method=current['method'], audit=False,
            modules=modules, cpu=cpu, prepared=prepared, experiment=experiment)

    def fused(ctx, *args, **kwargs):
        return request_run(ctx, *args, postcopy=live.is_post(current['method']), prepared=prepared, **kwargs)

    def validate(raw, *args, **kwargs):
        return validate_before(decode(raw), *args, **kwargs)

    for name, value in (('ROOT', experiment.ROOT), ('EX', experiment.EX), ('MODEL', experiment.MODEL),
            ('CONFIRMATION', Path(cfg['input_manifest'])), ('CONFIRMATION_SHA256', cfg['input_sha256']),
            ('config', experiment.config), ('budget', experiment.budget), ('save', experiment.save),
            ('prediction_reference', experiment.prediction_reference)):
        bindings.set(old, name, value)
    plan = dict(depth=1, methods=list(METHODS), rounds=1, smokes=False, warmups=False, profile=True, diagnose=False)
    try:
        execute = live.adapted_runner(FRESH_IDS=(RID,), request_plan=request_plan, result_path=path,
            cpu_memory_after_request=memory, validate_saved=validate, fused_run=fused)
        result = execute('profile', lease, plan=plan, optimization_scopes=scopes,
            profile_scopes=lambda ctx, method: profile_scope(ctx, method, contract=contract, experiment=experiment))
        require(result['requests'] == 3 and result['formal_requests'] == 0, 'Profile scope expanded into formal timing')
        truth = _truth(manifest['requests'][0], {})
        reference = experiment.prediction_reference(1, RID)
        events, prefills, all_checks = [], [], 0
        for output in result['outputs']:
            from .prefetch_multihop_report import _zipped
            raw = decode(_zipped(output['path'], {}))
            method = next(m for m in METHODS if m['name'] == raw['method'])
            require(sha_file(output['path']) == output['sha256'] and raw['decode_steps'] == 64
                and raw['profiling']['capture_decode_steps'] == list(ACTIVE)
                and not raw['performance_comparison'], 'Full64D diagnostic output/capture changed')
            checks = validate_request(raw, steps=64, method=method, depth=1, reference=reference if method['lead'] else {}, truth=truth, audit=False)
            all_checks += checks
            if method['lead']:
                input_proof(raw)
                events.append(raw['candidate_optimization']['input_event'])
            else:
                require(raw['candidate_optimization'] is None and not raw['prediction_events'] and raw['queue'] is None,
                        'Prediction/maintenance work leaked into demand LRU')
            prefills.append([(r['layer'], r['expert']) for r in raw['transfers'] if r['phase'] == 'prefill'])
            if method['name'] == 'postcopy_event':
                postcopy_proof(raw, steps=64, audit=False)
            predictions = [r for r in raw['prediction_events'] if r['step'] in ACTIVE]
            copies = [r for r in raw['transfers'] if r['phase'] == 'decode' and r['step'] in ACTIVE]
            ready = [(r['cpu_result_ready_ns']-r['enqueued_ns'])/1e6 for r in predictions]
            queue = [r['queue_wait_ns']/1e6 for r in predictions]
            window = dict(passed=True, diagnostic_only=True, formal_performance=False, decode_steps=list(ACTIVE),
                reference_forecasts_checked=checks, prediction_events=len(predictions),
                CPU_ID_ready_mean_ms=sum(ready)/len(ready) if ready else None, CPU_ID_ready_p95_ms=quantile(ready,.95),
                CPU_queue_mean_ms=sum(queue)/len(queue) if queue else None, physical_copy_counts=dict(Counter(r['kind'] for r in copies)),
                physical_expert_bytes=len(copies)*17301504, actual_native_expert_SHA=raw['native_expert_sha256'],
                generation_and_stop_verified=True, full_request_queue_counters=raw['queue'],
                note='Copy/prediction counts use logical48..55. Full-request cumulative counters are not treated as eight-step values; profiled wall times are never formal latency.')
            atomic_json(experiment.ROOT/'capture'/method['name']/'request_window.json', window)
        require(len(events) == 2 and len({e['actual_completion_handle'] for e in events}) == 1
            and sum(e['initialization_this_scope'] for e in events) == 1
            and events[0]['initialization_this_scope'] and len(prefills) == 3
            and all(p == prefills[0] for p in prefills) and all_checks == 3200,
            'Predictor diagnostics must reuse one original Event and identical logical-cold prefill sequence')
        result.update(reference_forecasts_checked=3200, diagnostic_only=True, formal_performance=False, request_id=RID,
            exact_old_reference_checked=True, CPU_ID_consumer=True, automatic_followup=False)
        return result
    finally:
        bindings.close()
