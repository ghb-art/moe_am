"""CPU-only, causal physical-layer-distance replacement prototype.

This is a lower bound on the next *opportunity* to use an expert, not a
prediction that it will be selected.  No future Gate IDs are consulted.
Prefetch E0 precedes the current layer's Gate; after Gate, the full current
Top-6 is protected and the next opportunity for other current-layer experts is
in the next token.  Transport and prediction are idealised as instantaneous.
This is a separately defined cyclic opportunity heuristic, not an
implementation or reproduction of SpecMD. It may discard frequently used
experts just after their layer and incur repeated reloads in later tokens.
"""
from collections import Counter, OrderedDict, defaultdict

from .cache_replacement_exploration_v1 import DemandLRU, SegmentedLRU, prefetch_batch
from .cache_first_ranked_simulator_v3 import rank_missing
from .cache_trace_analysis import K, NATIVE_LAYERS
from .cache_policy_simulator import split_ids

CAPACITY = 320
POLICIES = tuple(f'{cache}_{mode}' for cache in ('lru', 'segmented192', 'distance_lru')
                 for mode in ('demand', 'first1'))


def frozen_split(ids):
    """Use the existing seed-17 split; prior exploration makes it non-blind."""
    if len(ids) != 50 or len(set(ids)) != 50:
        raise ValueError('exactly the original 50 unique requests are required')
    split = split_ids(ids)
    if Counter(split.values()) != {'exploration': 25, 'confirmation': 25}:
        raise RuntimeError('unexpected split membership')
    return split


class LayerDistanceLRU:
    """Evict furthest next layer opportunity; least recently used within layer.

    Layer distance is cyclic across the 26 physical MoE layers. At E0 layer i
    is still eligible for imminent use; at demand, its six real IDs are
    pinned, and the cursor advances to i+1. This scans at most 26 ordered
    layer buckets, not the complete cache.  Newly loaded entries are MRU;
    prefetch does not refresh entries already resident.
    """
    def __init__(self, capacity, layer_count=26):
        if type(capacity) is not int or capacity < K or type(layer_count) is not int or layer_count < 2:
            raise ValueError('invalid capacity or layer count')
        self.capacity = capacity
        self.layer_count = layer_count
        self.buckets = {layer: OrderedDict() for layer in range(1, layer_count + 1)}
        self.size = 0
        self.cursor = None

    def resident(self):
        return frozenset(key for bucket in self.buckets.values() for key in bucket)

    def phase(self, layer, *, gate_known):
        if type(layer) is not int or not 1 <= layer <= self.layer_count or type(gate_known) is not bool:
            raise ValueError('invalid physical layer or phase')
        self.cursor = layer % self.layer_count + 1 if gate_known else layer

    def _admit(self, key, pinned):
        if self.cursor is None or key in self.resident() or key[0] not in self.buckets:
            raise ValueError('missing phase, duplicate key or invalid layer')
        evicted = []
        if self.size == self.capacity:
            for distance in range(self.layer_count - 1, -1, -1):
                layer = (self.cursor - 1 + distance) % self.layer_count + 1
                bucket = self.buckets[layer]
                victim = next((item for item in bucket if item not in pinned), None)
                if victim is not None:
                    del bucket[victim]
                    self.size -= 1
                    evicted.append(victim)
                    break
            else:
                raise RuntimeError('all resident experts are pinned')
        self.buckets[key[0]][key] = None
        self.size += 1
        return evicted

    def demand(self, keys):
        if len(keys) != K:
            raise ValueError('native Top-6 must be unique')
        before = self.resident()
        hits = keys & before
        # Same deterministic ordering as the frozen CPU replacement reference.
        for key in sorted(hits):
            self.buckets[key[0]].move_to_end(key)
        for key in sorted(keys - before):
            self._admit(key, keys)
        if not keys <= self.resident() or self.size > self.capacity:
            raise RuntimeError('native demand pin or capacity violated')
        return len(hits), len(keys - before)


def run_request(rid, steps, fields, events, policy, *, capacity=CAPACITY):
    """Run one cold-cache decode trace; no prediction accesses future truth."""
    if policy not in POLICIES or type(steps) is not int or steps < 1:
        raise ValueError('unknown fixed policy or empty request')
    name, mode = policy.rsplit('_', 1)
    cache = (DemandLRU(capacity) if name == 'lru' else
             SegmentedLRU(capacity, 192) if name == 'segmented192' else
             LayerDistanceLRU(capacity))
    frequency = defaultdict(Counter)
    per_layer = defaultdict(Counter)
    for step in range(steps):
        completed, fresh = {}, {}
        for layer in NATIVE_LAYERS:
            if isinstance(cache, LayerDistanceLRU):
                cache.phase(layer, gate_known=False)
            target = layer + 1
            evicted = frozenset()
            if target in NATIVE_LAYERS:
                truth, pred, fallback = events[(step, target)]
                predicted = frozenset((target, x) for x in pred)
                if len(predicted) != K or any(type(x) is not int or not 0 <= x < 64 for x in pred):
                    raise ValueError('predicted Top-6 must be unique')
                before = cache.resident()
                order = rank_missing(predicted, before, target, frequency[target], 1) if mode == 'first1' else ()
                if order:
                    _, admitted, evicted = prefetch_batch(cache, order)
                else:
                    admitted = frozenset()
                # From here the evaluator may use target truth for counters only.
                target_truth = frozenset((target, x) for x in truth)
                c = per_layer[target]
                chosen = frozenset(order)
                correct_missing = (predicted & target_truth) - before
                c['prediction_triggers'] += 1
                c['prediction_fallbacks'] += int(fallback is not None)
                c['prediction_correct'] += len(predicted & target_truth)
                c['predicted_already_resident'] += len(predicted & before)
                c['filter_selected'] += len(chosen)
                c['filter_omitted'] += len(predicted - chosen)
                c['filter_omitted_correct_missing'] += len(correct_missing - chosen)
                c['selected_correct_missing'] += len(correct_missing & chosen)
                c['prefetch_loads'] += len(admitted)
                c['wrong_target_prefetch_loads'] += len(admitted - target_truth)
                c['prefetch_evictions'] += len(evicted)
                fresh[target] = admitted
            offset = (step * 26 + layer - 1) * K
            native = frozenset((layer, x) for x in fields['expert_ids'][offset:offset + K])
            if len(native) != K or any(type(x) is not int or not 0 <= x < 64 for _, x in native):
                raise ValueError('native Top-6 must be unique')
            if target in NATIVE_LAYERS:
                per_layer[target]['trigger_evicted_current_demand'] += len(evicted & native)
            if layer > 1:
                truth, pred, _ = events[(step, layer)]
                if native != frozenset((layer, x) for x in truth):
                    raise ValueError('prediction and native trace disagree')
                resident = cache.resident()
                need = fresh.get(layer, frozenset()) & native
                c = per_layer[layer]
                c['correct_prefetch_survived_to_demand'] += len(need & resident)
                c['correct_prefetch_lost_before_demand'] += len(need - resident)
                c['correct_pred_resident_at_demand'] += len(frozenset((layer, x) for x in pred) & native & resident)
            if isinstance(cache, LayerDistanceLRU):
                cache.phase(layer, gate_known=True)
            hits, misses = cache.demand(native)
            c = per_layer[layer]
            c['demand_experts'] += K
            c['demand_hits'] += hits
            c['demand_misses'] += misses
            c['demand_loads'] += misses
            completed[layer] = native
        for layer, native in completed.items():
            frequency[layer].update(x for _, x in native)
    total = Counter()
    for layer in NATIVE_LAYERS:
        c = per_layer[layer]
        if c['demand_hits'] + c['demand_misses'] != c['demand_experts']:
            raise RuntimeError('demand conservation failed')
        total.update(c)
    return total, per_layer
