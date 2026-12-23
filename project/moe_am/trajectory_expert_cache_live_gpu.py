"""Real demand-only small trial worker for the trajectory-cache adapter.

Importing this module does not initialize CUDA or start a model. The parent
controller must admit a GPU container, hand it an active lease, and supply
SHA-verified, independently held-out requests. Existing frozen runtime is
borrowed via reversible contexts, never edited.
"""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import gzip
import json
import random
import time

from .common import atomic_json, check_lease, now, read_json, sha_file

ARMS = ('lru', 'recent', 'online_transition', 'trained_transition')


def schedule(rows, rounds=3):
    """The same deterministic requests; rotate all arms by request and round."""
    if len(rows) != 5 or len({row['id'] for row in rows}) != 5 or rounds != 3:
        raise ValueError('The trial requires five unique requests and three rounds')
    order = list(ARMS)
    random.Random(17).shuffle(order)
    result = []
    for rnd in range(rounds):
        for position, row in enumerate(rows):
            shift = (rnd + position) % len(order)
            for arm in order[shift:] + order[:shift]:
                result.append((rnd, row['id'], arm))
    return result


def _cache_from_model(model):
    context = vars(model).get('_gamma_13g_lru_context')
    if context is None or not context.entered:
        raise RuntimeError('Native demand-cache owner is not active')
    return context.cache


def _observer(ctx, state, completion):
    from .history_live_b import PureDecodeObserver
    class Observer(PureDecodeObserver):
        def pre(self, module, args, kwargs):
            super().pre(module, args, kwargs)
            if self.phase == 'decode':
                state.begin_decode(self.calls - 2)

        def post(self, module, args, kwargs, output):
            result = super().post(module, args, kwargs, output)
            if self.phase == 'decode':
                state.finish_decode(completion)
            return result
    return Observer(ctx.model, ctx.lease_path)


def run_one(ctx, layout, plan, cap, move, guard, prior, row, *, arm,
            expected, maximum=65, audit=False):
    """Run one native request; every method has the same sync checkpoints."""
    import torch
    from .adapters import input_device, reset_request_state
    from .collector import generation_config
    from .gamma_13g_dispatch_v2 import LruDispatchHooks
    from .gamma_async_trial import NativeGateCapture
    from .local_cross_layer_request import _stop_reason
    from .local_prefetch_13g_runtime_v2 import install_persistent_lru
    from .shared_during_copy import SharedDuringCopies
    from .trajectory_expert_cache_live import LivePolicy, CudaForwardCompletion, installed

    if arm not in ARMS or not 2 <= maximum <= 65:
        raise ValueError('Unknown real demand-only trial configuration')
    rid = row['id']
    # Evaluator-only expected IDs are prepared before the timed request. The
    # actual request begins before all per-request policy/event construction.
    started = time.perf_counter_ns()
    state = LivePolicy(prior, rid, row['document_group'], mode=arm)
    M, C = ctx.model_stream, ctx.copy_stream
    completion = CudaForwardCompletion(torch, M)
    observer = _observer(ctx, state, completion)
    engine = SharedDuringCopies(torch, ctx.model, ctx.modules, M)
    ctx.claim(); cache_state = None
    request_setup_ms = (time.perf_counter_ns() - started)/1e6
    try:
        check_lease(ctx.lease_path); guard(); ctx.sink.reset(rid)
        ids = ctx.tokenizer.encode(row['prompt'], add_special_tokens=True, truncation=False)
        if ids != row['input_ids']:
            raise ValueError('Sealed WildChat prompt re-encoding differs')
        inputs = torch.tensor([ids], dtype=torch.long, device=input_device(ctx.model))
        reset_request_state(ctx.model); torch.manual_seed(17)
        state.begin_prefill()
        with torch.inference_mode(), ExitStack() as stack:
            stack.enter_context(engine.installed(audit=audit))
            stack.enter_context(observer)
            native_audit = None
            if audit:
                from .wildchat_oneahead_collect import load_gzip
                from .wildchat_system_live import request_record, _new_native_audit
                arrays = load_gzip(row['trace_path'], sha256=row['trace_sha256'])
                record = request_record(row, arrays, audit=True)
                native_audit = stack.enter_context(_new_native_audit()(ctx, observer, record))
            native = stack.enter_context(NativeGateCapture(torch, ctx.model, ctx.modules, observer,
                                                          ctx.native_ids, M))
            stack.enter_context(LruDispatchHooks(ctx.model, ctx.dispatch_proof, observer, 'Pure'))
            cache_state = stack.enter_context(install_persistent_lru(ctx, layout, plan, cap, move, guard,
                                                                    mode='demand', request_id=rid))
            stack.enter_context(installed(state, lambda: _cache_from_model(ctx.model)))
            output = ctx.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                        generation_config=generation_config(ctx.model, maximum))
            generated = output.sequences[0, len(ids):].detach().cpu().tolist()
            M.synchronize(); model_done = time.perf_counter_ns()
            ctx.tokenizer.decode(generated, skip_special_tokens=True); text_ready = time.perf_counter_ns()
            steps = len(generated) - 1
            if state.completed != steps:
                raise RuntimeError('Each real decode requires one completed-token checkpoint')
            state.close_request()
            C.synchronize(); ctx.release()
            demands = list(ctx.sink.arbiter.demand_events)
            gates = ctx.sink.release(expected_predictions=0)
            stack.close(); completed = time.perf_counter_ns()
            native_sha = native.validate(expected, steps)
            if audit and native_audit.counts != {'a':26*steps,'ffn':25*steps,'dense0':steps,'z':26*steps}:
                raise ValueError('Native BF16 branch/residual smoke coverage incomplete')
            stop = _stop_reason(generated, ctx.model.generation_config.eos_token_id, maximum)
            if (generated != row['generated_token_ids'][:maximum] or
                    (maximum == 65 and stop != row['stop_reason'])):
                raise ValueError('Real generated IDs or natural stopping reason changed')
            native_overlap = engine.validate(steps)
            if audit and native_overlap['bitwise_shared_checks'] != native_overlap['shared_results_consumed']:
                raise ValueError('Shared branch native BF16 audit was incomplete')
            begin = observer.decode_start_ns
            if begin is None or steps < 1:
                raise ValueError('Selected trial needs at least one real decode')
            transfers = cache_state['transfer_records']
            if any(x.get('kind') == 'prefetch' for x in transfers):
                raise RuntimeError('Demand-only experiment unexpectedly submitted prefetch')
            from .gamma_async_trial import _rss
            import resource
            rss, pss = _rss()
            return dict(request_id=rid, document_group=row['document_group'], category=row['category'],
                method=arm, decode_steps=steps, generated_token_ids=generated, stop_reason=stop,
                native_expert_sha256=native_sha, native_generation_equal=True,
                native_gate_equal=True, native_shared_bitwise_checked=bool(audit),
                native_branch_checks=None if native_audit is None else dict(native_audit.counts),
                shared_overlap=native_overlap, cache_stats=cache_state['cache_stats'],
                transfers=transfers, demand_events=demands, gate_events=gates,
                request_setup_ms=request_setup_ms,
                request_ms=(completed-started)/1e6, decode_ms=(model_done-begin)/1e6,
                prefill_ms=(begin-observer.prefill_start_ns)/1e6,
                text_ready_ms=(text_ready-started)/1e6, tail_ms=(completed-text_ready)/1e6,
                completion_sync_ns=state.sync_ns, online_history_update_ns=state.history_ns,
                victim_selection_calls=state.selection_count, synchronized_complete_tokens=state.completed,
                completion_scope='One event recorded on actual model stream and synchronously waited per real decode; included in decode and request times in all arms.',
                cuda_allocated_bytes=torch.cuda.memory_allocated(), cuda_reserved_bytes=torch.cuda.memory_reserved(),
                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(), cpu_rss_bytes=rss,
                cpu_pss_bytes=pss, cpu_process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    except BaseException as error:
        # A failed worker must exit. Drain before retiring the active request;
        # preserve the first error even when cleanup itself is uncertain.
        try:
            for stream in (ctx.model_stream, ctx.copy_stream, ctx.prediction_stream):
                stream.synchronize()
            if ctx.active:
                ctx.release()
            request = None if cache_state is None else cache_state.get('_request')
            if request is not None and not request.retired:
                request.abort()
        except BaseException as cleanup:
            error.add_note('Failed-request drain/release is unconfirmed; discard worker: '+repr(cleanup))
        raise
    finally:
        if ctx.active:
            ctx.release()


def _save_once(path, result, identity):
    """Atomic complete-request publication; never accept a partial gzip."""
    import os
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.partial')
    if path.exists() or temporary.exists():
        raise FileExistsError('Refusing to overwrite a trial or stale partial')
    with temporary.open('xb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as zipped:
            zipped.write(json.dumps(result, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode())
        raw.flush(); os.fsync(raw.fileno())
    os.link(temporary, path); temporary.unlink()
    atomic_json(path.with_suffix(path.suffix+'.complete.json'), dict(
        passed=True, identity=identity, sha256=sha_file(path), request_id=result['request_id'],
        method=result['method'], round=result.get('round'), decode_steps=result['decode_steps']))


def _already_done(path, identity, row, arm, *, rnd=None):
    receipt = path.with_suffix(path.suffix+'.complete.json')
    if not path.exists() and not receipt.exists():
        return False
    if not path.is_file() or not receipt.is_file():
        raise RuntimeError('Incomplete trial evidence; preserve and diagnose before resuming')
    info = read_json(receipt)
    if (info.get('passed') is not True or info.get('identity') != identity or
            info.get('sha256') != sha_file(path) or info.get('request_id') != row['id'] or
            info.get('method') != arm or info.get('round') != rnd):
        raise RuntimeError('Committed trial receipt or identity changed')
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        saved = json.load(f)
    if (saved.get('request_id') != row['id'] or saved.get('document_group') != row['document_group'] or
            saved.get('method') != arm or saved.get('round') != rnd or
            saved.get('native_generation_equal') is not True or saved.get('native_gate_equal') is not True):
        raise RuntimeError('Committed trial payload does not match its bound request')
    return True


def measure(lease, root, rows, prior, budget, identity):
    """One isolated, admitted GPU worker; never called by an import."""
    import torch
    from .cache_ablation_gpu import _apply_precision
    from .cpu_background_model import build
    from .cpu_shared_completion import installed as shared
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .cache_transfer_probe import enforce_device_limit
    from .layer_ahead_13g import execution
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .rolling_shared_observation import gpu_snapshot
    from .shared_during_copy import cache_binding

    root = Path(root); _apply_precision(torch)
    samples = DeviceSamples(lambda: gpu_snapshot(lease), maximum=500000)
    guard = SampledMemoryGuard(samples, enforce_device_limit, lease,
                               fault_path=root/'memory_fault.json').start()
    ctx = None; failure = None
    with cache_binding():
        try:
            check_lease(lease); budget(4 << 20)
            started = time.perf_counter()
            with execution('demand', torch), shared():
                ctx, layout, plan, cap, move, records, prepared, setup = build(
                    dict(model_path='/opt/moe/project/models/DeepSeek-V2-Lite-604d5664',
                         mode='demand', lease_path=lease), guard)
            del records, prepared
            setup['model_and_engine_setup_s'] = time.perf_counter() - started
            setup['common_completion_sync_per_decode'] = True
            by_id = {row['id']: row for row in rows}
            reference_start = time.perf_counter()
            expected_by_id = {row['id']:torch.tensor(row['native_expert_ids'],dtype=torch.int64).reshape(-1,26,6)
                              for row in rows}
            setup['evaluator_truth_preparation_s'] = time.perf_counter() - reference_start
            setup['request_wall_starts_before_policy_event_and_observer_creation'] = True
            atomic_json(root/'setup.json', setup)
            # Smoke and warmup are separately marked and never counted formal.
            for row in rows[:2]:
                for arm in ARMS:
                    path = root/'smoke'/f'{row["id"].split(":")[-1]}_{arm}.json.gz'
                    if _already_done(path, identity, row, arm):
                        continue
                    with execution('demand', torch), shared():
                        result = run_one(ctx, layout, plan, cap, move, guard, prior, row,
                                         arm=arm, expected=expected_by_id[row['id']], maximum=9, audit=True)
                    _save_once(path, result, identity)
            for arm in ARMS:
                path = root/'warmup'/f'{arm}.json.gz'
                if not _already_done(path, identity, rows[0], arm):
                    with execution('demand', torch), shared():
                        result = run_one(ctx, layout, plan, cap, move, guard, prior, rows[0],
                                         arm=arm, expected=expected_by_id[rows[0]['id']], maximum=9)
                    _save_once(path, result, identity)
            trials = schedule(rows)
            for index, (rnd, rid, arm) in enumerate(trials):
                check_lease(lease); guard(); budget(2 << 20)
                path = root/'trials'/f'{rnd}_{rid.split(":")[-1]}_{arm}.json.gz'
                if _already_done(path, identity, by_id[rid], arm, rnd=rnd):
                    continue
                torch.cuda.reset_peak_memory_stats()
                with execution('demand', torch), shared():
                    result = run_one(ctx, layout, plan, cap, move, guard, prior, by_id[rid],
                                     arm=arm, expected=expected_by_id[rid])
                result.update(round=rnd, order=index)
                _save_once(path, result, identity)
                atomic_json(root/'progress.json', dict(phase='measure', completed=index+1,
                                                       total=len(trials), at=now()))
            return dict(passed=True, trials=len(trials), methods=list(ARMS))
        except BaseException as error:
            failure = error
            raise
        finally:
            try:
                if ctx is not None:
                    close_persistent_slots(ctx)
            except BaseException as cleanup:
                if failure is None:
                    raise
                failure.add_note('Persistent-slot cleanup failed; worker must exit: '+repr(cleanup))
            finally:
                try:
                    guard.stop()
                    atomic_json(root/'memory.json', dict(sampled_peak=guard.max_device_used_bytes,
                                                         samples=samples.samples))
                except BaseException as cleanup:
                    if failure is None:
                        raise
                    failure.add_note('Memory monitor cleanup failed: '+repr(cleanup))
