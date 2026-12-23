"""Expose the verified 26-layer coarse1000/LRU64 predictor to the live actor."""
from contextlib import contextmanager
import inspect
import textwrap
import threading
import time

from .common import check_lease
from .coarse1000_layer1_eval import Predictor26, Request26, TARGETS


class ScoredPredictor26(Predictor26):
    """Add same-TopK scores without altering the existing 26-layer route."""
    def __init__(self, state, gate, module, provider, scored_module):
        from .wildchat_ready_cpu import _ScoredMatcher
        super().__init__(state, gate, module, provider)
        self._scored = _ScoredMatcher(self.native, gate, scored_module, TARGETS)
        self.native = self._scored

    def predict(self, *args, **kwargs):
        from .wildchat_ready_cpu import scheduling_order
        self._scored.last_scores = None
        before = self._scored.route_calls
        try:
            value = super().predict(*args, **kwargs)
            if self._scored.route_calls != before + 1 or self._scored.last_scores is None:
                raise RuntimeError('Expected scores from exactly one native route')
            scores = self._scored.last_scores.tolist()
            return dict(value, legal_publish_cutoff=self.state.sequence, prediction_scores=scores,
                        schedule_ids=scheduling_order(value['ids'], scores),
                        schedule_score_source='same_native_unsorted_topk_values')
        finally:
            self._scored.last_scores = None


class DirectFirstArenaView:
    """Allow 53 incremental native references plus three first-layer inputs."""
    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        return getattr(self.original, name)

    def snapshot(self, step, tensor):
        a = self.original
        if (threading.get_ident() != a.owner or a.poisoned or a.request_id is None
                or type(step) is not int or not 0 <= step < a.max_steps):
            raise RuntimeError('Invalid native-source owner/request')
        if tuple(tensor.shape) != (1, 1, 2048):
            a.poisoned = True
            raise ValueError('Expected one native BF16 vector shape')
        if a.counts[step] >= 56:
            a.poisoned = True
            raise RuntimeError('Extended native-source capacity exhausted')
        key = id(tensor)
        a._live[key] = a._live.get(key, 0) + 1
        a.counts[step] += 1
        a.peak_retained_bytes = max(a.peak_retained_bytes, len(a._live) * 4096)
        return tensor, 4096

    def end_request(self, steps, *, actor, consumer_streams):
        a = self.original
        a._owner()
        if (a.request_id is None or type(steps) is not int or not 0 <= steps <= a.max_steps
                or a.counts[:steps] != [56] * steps or any(a.counts[steps:]) or a._live
                or not actor.closed or actor.worker.is_alive() or actor.error is not None
                or not consumer_streams or any(s.device != a.stream.device or not s.query()
                                               for s in consumer_streams)):
            a.poisoned = True
            raise RuntimeError('Extended native inputs have not fully drained')
        a.request_id = a.counts = None


class DirectFirstInputs:
    """Three independent borrowed e/a0/z0 tensors; no packed GPU assumption."""
    def __init__(self, pool, arena):
        from .first_layer_prefetch_runtime import FirstInputs
        self._base = FirstInputs(pool)
        self.arena = arena

    def __getattr__(self, name):
        return getattr(self._base, name)

    def begin(self):
        return self._base.begin()

    def publish(self, step, e, a, z):
        return self._base.publish(step, e, a, z)

    def prepare(self, packet):
        base, torch = self._base, self._base.pool.torch
        if not base.active or packet is not base.packets[packet.step] or packet.generation != base.pool.generation:
            raise RuntimeError('Stale first-layer input generation')
        sources = packet.m, packet.a, packet.z
        if any(x.device.type != 'cuda' or x.dtype != torch.bfloat16 or x.numel() != 2048
               or not x.is_contiguous() or x.is_neg() or x.is_conj()
               or x.storage_offset() != 0 or x.untyped_storage().nbytes() != 4096
               for x in sources):
            raise ValueError('Invalid first-layer GPU vector')
        started = time.perf_counter_ns()
        with torch.cuda.stream(base.pool.stream):
            base.pool.stream.wait_event(packet.ready)
            for i, source in enumerate(sources):
                base.storage[packet.step, i].copy_(source.reshape(-1), non_blocking=True)
            base.copied[packet.step].record(base.pool.stream)
        base.submit_ns += time.perf_counter_ns() - started
        started = time.perf_counter_ns()
        base.copied[packet.step].synchronize()
        base.wait_ns += time.perf_counter_ns() - started
        self.arena.release_sources(sources)
        for i, name in enumerate(('m', 'a', 'z')):
            object.__setattr__(packet, name, base.storage[packet.step, i])

    def finish(self):
        return self._base.finish()


class StreamHistory26:
    """One fixed coarse bank and a causal LRU64 shared by a request stream."""
    layers, lead = TARGETS, 1

    def __init__(self, arrays, coordinates, context, *, lease=None, scored_module=None, bindings=None):
        if len(coordinates) != 1000:
            raise ValueError('Expected the frozen 1000-row coarse bank')
        self.arrays, self.coordinates, self.context = arrays, tuple(coordinates), context
        self.gate, self.module, self.provider = context
        self.scored_module = scored_module
        self.bindings = dict(bindings or {})
        self.lease = lease
        self.coarse_ids = frozenset(str(c['request_id']) for c in coordinates)
        self._request = None
        self.reset_stream()

    def reset_stream(self):
        from coarse1000_lru64_v1.policy import make_state
        if self._request is not None and not self._request.closed:
            raise RuntimeError('Cannot reset an active LRU64 request')
        self.state = make_state(self.arrays, self.coordinates, 'lru64', bindings=self.bindings)
        if self.scored_module is None:
            self.predictor = Predictor26(self.state, self.gate, self.module, self.provider)
        else:
            self.predictor = ScoredPredictor26(self.state, self.gate, self.module,
                                              self.provider, self.scored_module)
        self._request = None
        self.completed_requests = {}

    def for_request(self, record, *, audit=False):
        check_lease(self.lease)
        if self._request is not None and not self._request.closed:
            raise RuntimeError('Prior LRU64 request has not retired')
        rid = record['id']
        if rid in self.completed_requests or rid in self.coarse_ids:
            raise ValueError('Evaluation request is repeated or already in the fixed coarse bank')
        self._request = Request26(self.state, self.predictor, record,
                                  guard=lambda: check_lease(self.lease))
        audit_record = getattr(self, '_audit_record', None)
        if audit_record is not None:
            from types import SimpleNamespace
            if audit_record.get('id') != rid or 'router_residual' not in audit_record:
                raise ValueError('Incremental residual audit needs this request\'s real states')
            # The unchanged IncrementalActor smoke assertion reads these two
            # fields; prediction never reads the stored target state.
            self._request.bank = SimpleNamespace(records={rid: audit_record})
            self._request.ref = {'id': rid}
        return self._request

    def retire_request(self, record, count):
        if self._request is None or not self._request.closed:
            raise RuntimeError('Finish the predictor before recording retirement')
        if record['id'] != self._request.id:
            raise ValueError('Retired request ID differs')
        if type(count) is not int or not 0 <= count <= 64:
            raise ValueError('Invalid true decode count')
        self.completed_requests[record['id']] = count


def _extended_run_packets(first):
    """Keep original queue logic, preserving already computed matching metadata."""
    original = textwrap.dedent(inspect.getsource(first.run_packets))
    before = "fallback_reason=value.get('fallback_reason')))"
    after = ("fallback_reason=value.get('fallback_reason'), candidate_source=value.get('source'), "
             "candidate_publish_seq=value.get('publish_seq'), legal_publish_cutoff=value.get('legal_publish_cutoff'), "
             "score=value.get('score')))" )
    if original.count(before) != 1:
        raise RuntimeError('Packet metadata capture source changed')
    changed = original.replace(before, after, 1)
    if changed.replace(after, before, 1) != original:
        raise RuntimeError('Packet adapter changed prediction logic')
    namespace = dict(first.run_packets.__globals__)
    exec(compile(changed, __file__ + '<packet-metadata>', 'exec'), namespace)
    return namespace['run_packets']


def _adapt_first_layer_scope():
    """Reuse original source without inserting the old separate first-layer bank."""
    from . import first_layer_prefetch_runtime as first
    raw = textwrap.dedent(inspect.getsource(first.installed.__wrapped__))
    raw = raw.replace('@contextmanager\n', '', 1)
    original = '    ctx.cpu_history = CombinedHistory(old_history, ctx.first_history)'
    replacement = '    ctx.cpu_history = old_history'
    if raw.count(original) != 1:
        raise RuntimeError('First-layer live scope changed; audit the new source')
    legacy_import = '    from .first_layer_prefetch_core import CombinedHistory\n'
    if raw.count(legacy_import) != 1:
        raise RuntimeError('First-layer legacy import changed')
    raw = raw.replace(legacy_import, '', 1)
    namespace = dict(first.installed.__wrapped__.__globals__, FirstArenaView=DirectFirstArenaView,
                     run_packets=_extended_run_packets(first))
    exec(compile(raw.replace(original, replacement, 1), __file__ + '<first-layer>', 'exec'), namespace)
    return contextmanager(namespace['installed'])


@contextmanager
def installed(ctx):
    """Attach original e/a0 observation to an already 26-layer history.

    Install after the existing incremental/direct-input scopes. The three
    first-layer inputs are independently copied through the same pinned pool;
    ordinary later layers retain the existing incremental residual actor.
    """
    if not isinstance(ctx.cpu_history, StreamHistory26):
        raise TypeError('Expected the selected fixed coarse/LRU64 history')
    from .prefetch_direct_inputs import BorrowedArena
    if not isinstance(ctx.arena, BorrowedArena) or ctx.active or ctx.arena.request_id is not None:
        raise RuntimeError('Install only on an idle direct-input native arena')
    previous = getattr(ctx, 'first_inputs', None)
    borrowed = ctx.arena
    previous_bound = borrowed.maximum_retained_bytes
    borrowed.maximum_retained_bytes = borrowed.max_steps * 56 * 4096
    try:
        first = getattr(ctx, '_paper1600_first_inputs', None)
        if first is None:
            first = DirectFirstInputs(ctx.background_pool, borrowed)
            ctx._paper1600_first_inputs = first
        elif first.active or first.pool is not ctx.background_pool:
            raise RuntimeError('Cannot reuse active or foreign first-layer pinned inputs')
        else:
            first.arena = borrowed
        ctx.first_inputs = first
        with _adapt_first_layer_scope()(ctx):
            yield
    finally:
        borrowed.maximum_retained_bytes = previous_bound
        if previous is None:
            if hasattr(ctx, 'first_inputs'):
                del ctx.first_inputs
        else:
            ctx.first_inputs = previous
