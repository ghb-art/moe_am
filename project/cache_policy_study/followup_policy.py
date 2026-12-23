"""Per-layer expert replacement. Updates use only observed native decode selections."""
from collections import OrderedDict, deque
from contextlib import contextmanager, nullcontext
from unittest.mock import patch


NAMES = ('lru', 'recent16', 'decay8', 'slru')
LAYOUT = (0, 64) + (34,) * 6 + (33,) * 19


class Policy:
    """One instance per warm request stream, with no model, CUDA object or weight references."""
    def __init__(self, name):
        if name not in NAMES:
            raise ValueError(f'Unknown replacement policy: {name}')
        self.name = name
        self.total_updates = 0
        self.victim_calls = 0
        self.counts = [[0] * 64 for _ in LAYOUT] if name in ('recent16','decay8') else []
        self.rings = [deque() for _ in LAYOUT] if name == 'recent16' else []
        self.seen = [[-1]*cap for cap in LAYOUT] if name == 'slru' else []
        self.protected = [OrderedDict() for _ in LAYOUT] if name == 'slru' else []

    def update(self, layer, actual, refs=(), slots=()):
        """Commit real selections once per completed decode; layer order is always 2..26."""
        if self.name == 'recent16':
            ring, counts = self.rings[layer], self.counts[layer]
            if len(ring) == 16:
                for e in ring.popleft():
                    counts[e] -= 1
            ring.append(tuple(actual))
            for e in actual:
                counts[e] += 1
        elif self.name == 'decay8':
            counts = self.counts[layer]
            # Q8 fixed point. Every 8 prior complete steps age by a factor of 2.
            # Scale avoids rounding every infrequent expert immediately to zero.
            if self.total_updates >= 25*8 and self.total_updates//25 % 8 == 0:
                counts[:] = [n >> 1 for n in counts]
            for e in actual:
                counts[e] += 256
        elif self.name == 'slru':
            seen, protected = self.seen[layer], self.protected[layer]
            for index, generation in refs:  # sorted native expert acquisition order
                if seen[index] == generation:
                    protected[index] = generation
                    protected.move_to_end(index)
                else:
                    seen[index] = generation
                    protected.pop(index, None)
            limit = LAYOUT[layer]//2
            if len(protected) > limit:
                for index, generation in tuple(protected.items()):
                    if slots[index].generation != generation:
                        del protected[index]
                while len(protected) > limit:
                    protected.popitem(last=False)
        self.total_updates += 1

    def victims(self, cache, layer, protected, busy):
        """Native ready-first handoff, lease and pending-transfer protections stay in force."""
        self.victim_calls += 1
        slots = cache._layer_slots[layer]
        counts = self.counts[layer] if self.counts else None
        protected_segment = self.protected[layer] if self.protected else None
        ready = fallback = ready_rank = fallback_rank = None
        for index, slot in enumerate(slots):
            key = slot.key
            if key is not None and key[0] != layer:
                raise RuntimeError('Expert escaped its physical layer')
            if slot.pins or id(slot) in busy or key in protected:
                continue
            if key is None or self.name == 'lru':
                score = 0
            elif counts is not None:
                score = counts[key[1]]
            else:
                score = protected_segment.get(index) == slot.generation
            rank = (key is not None, score, slot.touched)
            if fallback_rank is None or rank < fallback_rank:
                fallback, fallback_rank = slot, rank
            if (ready_rank is None or rank < ready_rank) and cache._ready_slot(slot):
                ready, ready_rank = slot, rank
                if key is None and not slot.touched:
                    break
        return ready, fallback

    def snapshot(self):
        return {'name':self.name, 'updates':self.total_updates, 'victims':self.victim_calls,
                'counts':[c[:] for c in self.counts], 'rings':[list(q) for q in self.rings],
                'seen':[a[:] for a in self.seen],
                'protected':[list(o.items()) for o in self.protected]}

    @classmethod
    def restore(cls, snapshot):
        s = cls(snapshot['name'])
        s.total_updates = int(snapshot['updates'])
        s.victim_calls = int(snapshot['victims'])
        if s.total_updates < 0 or s.total_updates % 25 or s.victim_calls < 0:
            raise ValueError('Incomplete token policy checkpoint')
        for key in ('counts','rings','seen','protected'):
            if len(snapshot[key]) != len(getattr(s,key)):
                raise ValueError('Mismatched policy checkpoint')
        if s.counts:
            if any(len(c)!=64 or any(type(n) is not int or n < 0 for n in c) for c in snapshot['counts']):
                raise ValueError('Invalid checkpoint counts')
            s.counts = [c[:] for c in snapshot['counts']]
        if s.rings:
            s.rings = [deque(tuple(group) for group in q) for q in snapshot['rings']]
            if any(len(q)>16 for q in s.rings):
                raise ValueError('Invalid checkpoint window')
        if s.seen:
            if any(len(a)!=cap for a,cap in zip(snapshot['seen'],LAYOUT,strict=True)):
                raise ValueError('Wrong generation checkpoint size')
            s.seen = [a[:] for a in snapshot['seen']]
            s.protected = [OrderedDict(items) for items in snapshot['protected']]
        return s


@contextmanager
def installed(ctx, state):
    """Install inside SharedDuringCopies, once per request. The Policy spans the whole stream."""
    if state.name == 'lru':
        yield state
        return
    from moe_am import cpu_pooled_runner as runner
    from moe_am.layer_lru_13g_cache import LayerScopedLRU
    from moe_am.local_prefetch_13g_runtime import _step
    original_victims = LayerScopedLRU._layer_best_victims
    original_decode = runner.decode_experts_forward
    current, positions, pending = None, {}, []
    expected_step = 0
    active = False

    def victims(cache, layer, protected, busy):
        if not active or cache is not current or layer == 1 or state.name == 'lru':
            return original_victims(cache, layer, protected, busy)
        return state.victims(cache, layer, protected, busy)

    def decode(experts, layer, hidden, ids, weights, view, cpu_ids, **kwargs):
        nonlocal current, expected_step, active
        if layer == 1:
            request = ctx.sink._bound()
            step = _step(request.observer)
            if step is None:
                return original_decode(experts,layer,hidden,ids,weights,view,cpu_ids,**kwargs)
            if pending or step != expected_step or view.cache is not request.cache:
                raise RuntimeError('Wrong request owner or unfinished decoding step')
            if current is None:
                current = view.cache
                if (tuple(current._layer_slot_counts.get(l,0) for l in range(27))!=LAYOUT
                        or not isinstance(current,LayerScopedLRU)):
                    raise RuntimeError('Expected the live resident-first-layer 895-slot layout')
                if state.name != 'lru' and type(current)._layer_best_victims is not victims:
                    raise RuntimeError('Concrete cache bypasses the selected replacement policy')
                if state.name == 'slru':
                    positions.update({id(s):i for group in current._layer_slots.values()
                                      for i,s in enumerate(group)})
            elif current is not view.cache:
                raise RuntimeError('Cache owner changed within a request')
            active = True
        value = original_decode(experts,layer,hidden,ids,weights,view,cpu_ids,**kwargs)
        if active and layer >= 2:
            if len(pending)+2!=layer or view.cache is not current or len(cpu_ids)!=6:
                raise RuntimeError('Native decode did not deliver sequential six-expert layer demands')
            # The original grouped runner still protects this native batch until we return.
            actual = tuple(cpu_ids)
            lock = getattr(current,'_metadata_lock',None)
            if state.name == 'slru':
                with lock if lock is not None else nullcontext():
                    references = []
                    for e in sorted(actual):
                        slot = current._by_key[(layer,e)]
                        references.append((positions[id(slot)],slot.generation))
            else:
                references = ()
            pending.append((actual,references))
            if layer==26:
                # CPU Top-6 for every layer has arrived; no extra CUDA sync or copy.
                with lock if lock is not None else nullcontext():
                    for l,(route,refs) in enumerate(pending,2):
                        state.update(l,route,refs,current._layer_slots[l])
                pending.clear()
                expected_step += 1
        return value

    # LRU uses its unmodified native victim routine, including fallback handling.
    with patch.object(LayerScopedLRU,'_layer_best_victims',victims), patch.object(runner,'decode_experts_forward',decode):
        yield state
    if pending:
        raise RuntimeError('Incomplete native decode before request retirement')
