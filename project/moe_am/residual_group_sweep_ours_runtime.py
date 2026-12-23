"""Deliver the four frozen residual plans through the project's LRU engine."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from copy import copy
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2 import batch
from paper80_v2.resident import _derive

from . import infinity6544_capture, paired67_cache, paper1600_cache
from .local_single_async import SingleDecodeObserver
from .persistent_expert_slots import PersistentExpertSlots
from .residual_group_sweep_core import Request
from .residual_group_sweep_live import types_for


COUNTS = paired67_cache.COUNTS
SLOTS = sum(COUNTS.values())


restore = _derive(paper1600_cache._restore_metadata, (
    ('if current != {(1, expert) for expert in range(64)}:',
     'if current:'),
    ("        if index < 64:\n"
     "            if key != (1, index) or generation != 1:\n"
     "                raise RuntimeError('First-layer resident mapping changed')\n"
     "        else:\n"
     "            if slot.key is not None or slot.pins or slot.transfer or slot.fences:\n"
     "                raise RuntimeError('Nonresident slot is not fresh')\n"
     "            if key is not None and not any(other is slot for other in cache._layer_slots[key[0]]):\n"
     "                raise RuntimeError('Warm mapping escaped its layer partition')\n"
     "            slot.key, slot.generation = key, generation\n"
     "            if key is not None:\n"
     "                cache._by_key[key] = slot",
     "        if slot.key is not None or slot.pins or slot.transfer or slot.fences:\n"
     "            raise RuntimeError('Ordinary slot is not fresh')\n"
     "        if key is not None and index not in LAYER_INDICES[key[0]]:\n"
     "            raise RuntimeError('Warm mapping escaped its layer partition')\n"
     "        slot.key, slot.generation = key, generation\n"
     "        if key is not None:\n"
     "            cache._by_key[key] = slot"),
    ('    cache.verify_resident()\n', ''),
), LAYER_INDICES={
    layer: range(sum(COUNTS[k] for k in range(1, layer)), sum(COUNTS[k] for k in range(1, layer + 1)))
    for layer in COUNTS
})


class WarmOrdinarySlots(paper1600_cache.WarmPersistentExpertSlots):
    def begin_request(self, request_id):
        request = PersistentExpertSlots.begin_request(self, request_id)
        try:
            if self._warm_snapshot is not None:
                restore(request.cache, self._warm_snapshot)
        except BaseException:
            self._poisoned = True
            raise
        return request


def _check_layout(cache, depth):
    if depth != 0 or {layer: len(slots) for layer, slots in cache._layer_slots.items()} != COUNTS:
        raise ValueError('Expected all 26 ordinary layer partitions')


@contextmanager
def layout_scope():
    from . import cpu_fast_runtime as fast, cpu_pooled_fences as pooled
    from . import gamma_13g_experiment_v2 as gamma, layer_lru_13g_cache as layer
    from . import local_prefetch_13g_runtime_v2 as runtime
    from .prefetch_fused_grid_cache import _checked_context
    from functools import partial

    prepare = _derive(paper1600_cache.prepare, (
        ('    seed = clone(old.resident_seed_class, _depth=lambda n: DEPTH if n == DEPTH else _bad_depth(),\n'
         '                 slots=slots)(DEPTH)\n', ''),
        ('return dict(allocator=allocator, seed=seed, initialize=initialize, request=request)',
         'return dict(allocator=allocator, initialize=initialize, request=request)'),
    ), slot_counts=paired67_cache.slot_counts, slots=lambda depth: sum(paired67_cache.slot_counts(depth).values()),
        validate_plan=lambda plan, depth: depth == 0 and paper1600_cache.validate_plan(plan),
        WarmPersistentExpertSlots=WarmOrdinarySlots, _warm_validate_request=_check_layout)
    prepared = prepare()
    with (patch.multiple(gamma, memory_plan=paper1600_cache.memory_plan, validate_plan=paper1600_cache.validate_plan),
          patch.object(fast, 'checked_context', partial(_checked_context, SLOTS)),
          patch.multiple(runtime, initialize_persistent_slots=partial(prepared['initialize'], 0, prepared['allocator']),
                         install_persistent_lru=partial(prepared['request'], 0)),
          patch.multiple(layer, allocate_expert_cache=prepared['allocator'], SLOT_COUNT=SLOTS, LAYER_SLOT_COUNTS=COUNTS),
          patch.object(pooled, 'MAX_SLOTS', SLOTS)):
        yield


submit = _derive(batch._submit, (
    ('    order = _order(metadata, ids)', "    order, offered = tuple(ids), metadata['prefetch_ids']"),
    ('schedule_ids=order, prefetch_top_k=6', 'schedule_ids=order, prefetch_ids=offered, prefetch_top_k=len(offered)'),
    ('    if layer == 1:', '    if not offered:'),
    ("dict.fromkeys(order, 'late_prediction')", "dict.fromkeys(offered, 'late_prediction')"),
    ('        self.pending.add(Batch(key, record))',
     '        candidate = Batch(key, record)\n'
     '        candidate.experts = offered\n'
     '        candidate.protected = tuple((layer, expert) for expert in offered)\n'
     '        self.pending.add(candidate)'),
))


class Publication:
    def __init__(self, sink, rid, plan):
        self.sink, self.rid, self.plan = sink, rid, plan

    def publish(self, step, target, ranked, offered):
        metadata = dict(request_id=self.rid, decode_step=step, target_layer=target, prefetch_ids=offered)
        if not ranked:
            if offered:
                raise ValueError('A missing forecast cannot offer any experts')
            self.sink.arbiter.submit(metadata, ())
            return
        if len(offered) != self.plan.width(target) or offered[:6] != ranked[:len(offered)]:
            raise ValueError('Prefetch ranks escaped their planned prefix')
        self.sink(metadata, ranked)


class Observer(SingleDecodeObserver):
    def _submit(self, kind, **kw):
        # Only the root hook below calls this. Actual branch work is published
        # by the one residual capture shared with the previous engine trial.
        pass

    def __enter__(self):
        self.handles = [
            self.model.register_forward_pre_hook(self._pre, with_kwargs=True),
            self.model.register_forward_hook(self._observe_prefill_end, with_kwargs=True),
        ]
        return self

    def _observe_prefill_end(self, module, args, kwargs, output):
        if self.phase == 'prefill':
            self.prefill_end_event = self._marker()


class LocalRequest(Request):
    _publish = _derive(Request._publish, (
        ('self.publish(step, target, offered)', 'self.publish(step, target, ranked, offered)'),
    ))


def capture_types(plan):
    buffers_type, source, _, _ = types_for(plan)
    messages = len(plan.inputs) + 1

    class Capture(source):
        __init__ = _derive(infinity6544_capture.Capture.__init__, (
            ('self.request = Request(predictor, row, transport.publish, smoke)',
             'self.request = LocalRequest(predictor, row, transport.publish, smoke)'),
            ('Queue(maxsize=64 * 8 + 1)', 'Queue(maxsize=64 * messages + 1)'),
            ("name='infinity-6544-cpu'", "name='local-residual-predictor'"),
        ), LocalRequest=LocalRequest, messages=messages)

        _before_norm = _derive(source._before_norm, (
            ('            self.transfer.pass_gate(step, layer)\n', ''),
        ))
        closed = False

        def finish(self, steps=None):
            if not self.closed and self.worker.ident is not None:
                try:
                    super().finish(steps, verify=steps is not None)
                finally:
                    self.closed = not self.worker.is_alive()
            if steps is not None:
                return dict(input_d2h_bytes=self.d2h_bytes,
                            publish_ns=self.publish_ns, input_wait_ns=self.queue_ns,
                            anchor_queries=len(self.request.anchor_core_ns),
                            anchor_core_ns=sum(self.request.anchor_core_ns),
                            history_commit_ns=self.request.commit_ns,
                            bf16_residual_checks=self.request.residual_checks)

    return buffers_type, Capture


def fresh(predictor):
    result = copy(predictor)
    state = predictor.state
    result.state = type(state)(state.variant, (state.coarse, state.coarse_coordinates), state.dots,
                               coarse_delta=state.coarse_delta, token_projector=None, observe=False)
    return result


def capture_for_request(ctx, record, guard):
    pool, capture_type, predictor, smoke = ctx._residual_sweep
    observer = Observer(ctx.model, ctx.spec, ctx.modules, None, target_layers=range(2, 27),
                        lease_path=ctx.lease_path)
    actor = capture_type(ctx.model, observer, pool, predictor, record,
                         Publication(ctx.sink, record['id'], predictor.plan), guard, smoke)
    observer.actor = actor
    actor.start()
    return actor, observer


def request_runner():
    from .first_layer_prefetch_live import run

    return _derive(run, (
        ('        ctx.arena.begin_request(rid);ctx.background_pool.begin_request()\n'
         '        request=ctx.cpu_history.for_request(record)\n'
         '        predictor=CpuSinkRequest(request,ctx.sink,rid,audit_callback=compare if audit else None)\n'
         '        actor=BackgroundActor(predictor,ctx.background_pool,lease_path=ctx.lease_path)\n'
         '        ctx.last_gpu_actor=actor\n'
         '        observer=PublishObserver(ctx.model,ctx.spec,ctx.modules,actor,target_layers=tuple(range(1,27)),\n'
         '                                 lease_path=ctx.lease_path,arena=ctx.arena,pool=ctx.background_pool)',
         '        actor,observer=capture_for_request(ctx,record,guard)\n'
         '        ctx.last_gpu_actor=actor'),
        ('            for layer in range(1,27):stack.callback', '            for layer in range(2,27):stack.callback'),
        ('            stack.enter_context(observer)\n', '            stack.enter_context(observer)\n            actor.install(stack)\n'),
        ('            steps=len(generated)-1;rows,queue=actor.finish();C.synchronize()\n'
         '            ctx.background_pool.end_request(actor)\n'
         '            ctx.arena.end_request(steps,actor=actor,consumer_streams=[C])\n'
         '            request.end_request();ctx.release();arb=ctx.sink.arbiter',
         '            steps=len(generated)-1;queue=actor.finish(steps);C.synchronize()\n'
         '            ctx.release();arb=ctx.sink.arbiter'),
        ('expected_predictions=steps*26', 'expected_predictions=steps*25'),
        ("'prediction_events':rows,", "'prediction_events':[],"),
    ), capture_for_request=capture_for_request)


def measure_request(ctx, components, row, metadata, truth, *, maximum, buffers, predictor, smoke):
    from paper80_single_inflight import policy as single
    from . import cpu_background_runtime, paper1600_prefill, paper1600_system_worker
    from . import prefetch_cache_fast, prefetch_full_policy, prefetch_hotpath, prefetch_native_h2d
    from . import prefetch_serial_prefill, prefetch_transfer_finish, warm_block_native_ids, wildchat_ready_schedule
    from .cpu_shared_completion import installed as shared
    from .layer_ahead_13g import execution

    guard, layout, memory, cap, move, compute, h2d, runner = components
    observed = []
    with ExitStack() as scopes:
        scopes.enter_context(patch.object(ctx, '_residual_sweep', (*buffers, predictor, smoke), create=True))
        ids = scopes.enter_context(warm_block_native_ids.dispatch(reuse=True))
        scopes.enter_context(execution('l1', ctx.torch))
        scopes.enter_context(shared())
        scopes.enter_context(paper1600_prefill.installed())
        scopes.enter_context(prefetch_native_h2d.installed(ctx, module=h2d))
        scopes.enter_context(prefetch_transfer_finish.installed(True))
        scopes.enter_context(prefetch_cache_fast.installed(True))
        scopes.enter_context(prefetch_hotpath.installed(True))
        scopes.enter_context(prefetch_serial_prefill.installed(True))
        scopes.enter_context(batch.installed())
        scopes.enter_context(single.installed(observed))
        scopes.enter_context(prefetch_full_policy.installed(k=6, pipeline=True, score_order=False))
        scopes.enter_context(wildchat_ready_schedule.installed(
            enabled=True, score_order=True, gate_budget=False, copy_cap=2))
        scopes.enter_context(patch.object(cpu_background_runtime.BackgroundArbiter, 'submit', submit))
        scopes.enter_context(ids.install_capture())
        scopes.enter_context(compute.installed(audit=False))
        result = runner(ctx, layout, memory, cap, move, guard, row, metadata,
                        mode='background', maximum=maximum)
        result['shared_copy'] = compute.validate(result['decode_steps'])
        result['_paper_cpu_memory'] = paper1600_system_worker._cpu_memory()
    if observed != [int(any(e['new_prefetch_copies_started'] for e in result['gate_events']))]:
        raise RuntimeError('The one-copy pipeline did not reconcile')
    result['native_actual_ids'] = truth[:result['decode_steps']].tolist()
    return result


def summarize(plan, row, result):
    steps = result['decode_steps']
    truth = result['native_actual_ids']
    events, sent, layers = result['gate_events'], Counter(), {}
    if [(e['step'], e['target']) for e in events] != [(s, l) for s in range(steps) for l in range(2, 27)]:
        raise ValueError('Incomplete live forecast grid')
    for e in events:
        t, layer = e['step'], e['target']
        candidates = e['prefetch_ids']
        top6 = e['ranked_prediction_ids']
        native = set(truth[t][layer - 1])
        hits = len(native.intersection(top6))
        offered_hits = len(native.intersection(candidates))
        started = e.get('started_generations', {})
        if (len(top6) not in (0, 6) or len(candidates) != (plan.width(layer) if top6 else 0)
                or set(started) - set(candidates) or len(started) != e['new_prefetch_copies_started']):
            raise ValueError('Live forecast width or transfer provenance differs')
        sent.update((layer, expert) for expert in started)
        totals = layers.setdefault((int(t == 0), layer), Counter())
        totals.update(events=1, hits=hits, exact=int(hits == 6), offer_hits=offered_hits,
                      offer_all=int(offered_hits == 6), id_late=int(e['deadline_passed']),
                      missing=int(not top6))
    decode_copies = [r for r in result['transfers'] if r['phase'] == 'decode']
    demand = sum(r['kind'] == 'demand' for r in decode_copies)
    prefetch = Counter((r['layer'], r['expert']) for r in decode_copies if r['kind'] == 'prefetch')
    if prefetch != sent or demand + sum(prefetch.values()) != len(decode_copies):
        raise ValueError('Physical expert copies disagree with the scheduler')
    return dict(id=row['id'], category=row['category'], decode_steps=steps,
        generated_ids=result['generated_token_ids'], native_sha256=result['native_expert_sha256'],
        stop_reason=result['stop_reason'], request_ms=result['request_ms'],
        decode_ms_per_token=result['decode_ms']/steps, prefill_ms=result['prefill_ms'],
        tail_ms=result['tail_drain_ms'], decode_demand_copies=demand, decode_prefetch_copies=sum(prefetch.values()),
        layer1_demand_copies=sum(r['layer'] == 1 and r['kind'] == 'demand' for r in decode_copies),
        quality=[dict(first=first, layer=l, **stats) for (first, l), stats in sorted(layers.items())],
        queue=result['queue'], cpu_memory=result['_paper_cpu_memory'], gpu_peak_reserved=result['gpu_peak_reserved_bytes'])
