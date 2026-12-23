"""Common expert-weight lifetime and Fate ARC over the existing fenced arena."""
from contextlib import contextmanager
import inspect
from textwrap import dedent
from unittest.mock import patch

from . import paper1600_cache as original
from .cache_ablation_policy import NoCrossTokenReuse, cache_class as one_shot
from .fate_paper_policy import ARC


class ArcState:
    """One policy per warm stream. Physical ownership stays with the arena."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.layers = {layer: ARC(capacity) for layer, capacity in original.COUNTS.items()
                       if layer != 1}
        self.first_access = set()
        self.evictions = 0

    def snapshot(self):
        return dict(layers={str(layer): dict(p=arc.p, **{q: list(getattr(arc, q))
                    for q in ('t1', 't2', 'b1', 'b2')})
                    for layer, arc in self.layers.items()},
                    first_access=sorted(self.first_access), evictions=self.evictions)

    def restore(self, value):
        self.reset()
        if set(value['layers']) != {str(layer) for layer in self.layers}:
            raise ValueError('Wrong ARC checkpoint layer coverage')
        for layer, arc in self.layers.items():
            row = value['layers'][str(layer)]
            arc.p = float(row['p'])
            seen = set()
            for q in ('t1', 't2', 'b1', 'b2'):
                keys = [tuple(key) for key in row[q]]
                if any(len(key) != 2 or key[0] != layer or not 0 <= key[1] < 64
                       for key in keys) or len(keys) != len(set(keys)) or seen.intersection(keys):
                    raise ValueError('Invalid ARC queue identities')
                getattr(arc, q).update(dict.fromkeys(keys))
                seen.update(keys)
            if not 0 <= arc.p <= arc.c or len(arc.t1)+len(arc.t2) > arc.c or len(seen) > 2*arc.c:
                raise ValueError('ARC checkpoint exceeds capacity')
        self.first_access = {tuple(key) for key in value['first_access']}
        if any(key[0] not in self.layers or key not in self.layers[key[0]].t1
               and key not in self.layers[key[0]].t2 for key in self.first_access):
            raise ValueError('ARC checkpoint has an absent pending access')
        self.evictions = int(value['evictions'])
        if self.evictions < 0:
            raise ValueError('Invalid ARC eviction count')


def _arc_class(base, state):
    class SharedARC(base):
        def __init__(self, *args, **kwargs):
            self._arc_incoming = None
            super().__init__(*args, **kwargs)

        def _reserve_locked(self, key, protected, speculative):
            self._arc_incoming = key
            try:
                return super()._reserve_locked(key, protected, speculative)
            finally:
                self._arc_incoming = None

        def _layer_best_victims(self, layer, protected, busy):
            arc = state.layers.get(layer)
            if arc is None:
                return super()._layer_best_victims(layer, protected, busy)
            allowed = [s for s in self._layer_slots[layer]
                       if not s.pins and id(s) not in busy and s.key not in protected]
            empty = [slot for slot in allowed if slot.key is None]
            eligible = {slot.key: slot for slot in allowed if slot.key is not None}
            ordered = empty+[eligible[key] for key in arc.order(self._arc_incoming) if key in eligible]
            if len(ordered) != len(allowed):
                raise RuntimeError('ARC and physical cache mapping diverged')
            return next((slot for slot in ordered if self._ready_slot(slot)), None), (
                ordered[0] if ordered else None)

        def _touch(self, slot):
            super()._touch(slot)
            key = slot.key
            arc = state.layers.get(key[0]) if key is not None else None
            if arc is None:
                return
            if key not in arc.t1 and key not in arc.t2:
                evicted = [resident for resident in (*arc.t1, *arc.t2)
                           if resident not in self._by_key]
                if len(evicted) > 1:
                    raise RuntimeError('Multiple physical victims during one ARC admission')
                victim = evicted[0] if evicted else None
                if victim is not None:
                    state.first_access.discard(victim)
                    state.evictions += 1
                arc.replace(key, victim)
                state.first_access.add(key)
            elif key in state.first_access:
                state.first_access.remove(key)
                (arc.t1 if key in arc.t1 else arc.t2).move_to_end(key)
            else:
                arc.hit(key)

        @contextmanager
        def _selection(self, key):
            # The plain owner selects outside the concurrent reservation API.
            self._arc_incoming = key
            try:
                with super()._selection(key):
                    yield
            finally:
                self._arc_incoming = None

    return SharedARC


def _cold_geometry(prepared):
    from .prefetch_fused_grid_cache import _initialize
    code = dedent(inspect.getsource(_initialize))
    before = 'for layer in range(1,depth+1):'
    if code.count(before) != 1:
        raise RuntimeError('Expert initialization source changed')
    code = code.replace(before, 'for layer in ():', 1)
    code = code.replace('experts=64*depth,bytes=64*depth*SLOT_BYTES',
                        'experts=0,bytes=0')
    code = code.replace('resident_layers=list(range(1,depth+1))', 'resident_layers=[]')
    namespace = dict(prepared['initialize'].__globals__,
                     PersistentExpertSlots=original.PersistentExpertSlots)
    exec(compile(code, __file__+'<no-resident-allocation>', 'exec'), namespace)

    class EmptyPrefix:
        resident_depth = 0

        def verify_resident(self):
            if type(self).resident_depth != 0:
                raise RuntimeError('Unexpected permanently resident layer')

    return dict(prepared, initialize=namespace['_initialize'], seed=EmptyPrefix)


def _one_shot_layer_class(base):
    """Use the fenced retirement protocol over the already partitioned slots."""
    expire = NoCrossTokenReuse._ablation_expire_locked
    code = dedent(inspect.getsource(expire))
    before = 'for slot in self._slots:'
    if code.count(before) != 1:
        raise RuntimeError('Layer retirement source changed')
    namespace = dict(expire.__globals__)
    exec(compile(code.replace(before, 'for slot in (self._slots if layer is None else self._layer_slots[layer]):'),
                 __file__+'<layer-lifetime>', 'exec'), namespace)
    return type('LayerOneShot'+base.__name__, (one_shot(base),),
                {'_ablation_expire_locked': namespace[expire.__name__]})


@contextmanager
def installed(mode, arc_state=None):
    from . import layer_lru_13g_cache as layer
    if mode not in ('none', 'arc', 'lru') or (mode == 'arc') != (arc_state is not None):
        raise ValueError('Invalid shared cache choice')
    if mode == 'lru':
        yield
        return
    prepare = original.prepare
    source = layer.cache_class

    def select(base, policy='layer'):
        scoped = source(base, policy)
        return _one_shot_layer_class(scoped) if mode == 'none' else _arc_class(scoped, arc_state)

    with patch.object(layer, 'cache_class', select), patch.object(
            original, 'prepare', (lambda: _cold_geometry(prepare())) if mode == 'none' else prepare):
        yield


@contextmanager
def decode_boundaries(ctx, *, expire):
    """Count native decode and retire before the next prediction can see the layer."""
    calls = 0
    layer_calls = 0
    cache = None

    def root(_module, _args, _kwargs):
        nonlocal calls, cache
        calls += 1
        if calls == 1:
            return
        current = vars(ctx.model)['_gamma_13g_lru_context'].cache
        if cache is not None and current is not cache:
            raise RuntimeError('Cache changed inside a request')
        cache = current
        if expire:
            cache.begin_decode(calls-2)

    def finish(layer):
        def post(_module, _args, _output):
            nonlocal layer_calls
            if calls < 2:
                return
            if layer != 1+layer_calls % 26 or calls-2 != layer_calls//26:
                raise RuntimeError('Native layer order changed')
            if expire:
                cache.finish_decode_layer(layer, calls-2)
            layer_calls += 1
        return post

    handles = [ctx.model.register_forward_pre_hook(root, with_kwargs=True, prepend=True)]
    try:
        for layer in range(1, 27):
            handles.append(ctx.modules[layer][2].register_forward_hook(finish(layer)))
        def verify(steps):
            if calls != steps+1 or layer_calls != steps*26:
                raise RuntimeError('Incomplete native forward coverage')
            if not expire or not steps:
                return {}
            evidence = cache.ablation_audit()
            if (evidence['logical_resident_count'] or evidence['pending_reservation_count']
                    or evidence['live_lease_count'] or evidence['deferred_retirement_count']
                    or evidence['invalidations']['ablation_decode_invalidations'] < 156*steps):
                raise RuntimeError('An expert mapping survived beyond its uses')
            return evidence['invalidations']
        yield verify
    finally:
        for handle in reversed(handles):
            handle.remove()
