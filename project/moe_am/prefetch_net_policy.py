"""Explicit optional layer selection and diagnostic delivery, no CUDA on import.

Disabled layers still produce their native query keys for the unchanged FIFO
truth record. They do not search, construct a prediction, route, or prefetch.
The empty ID list is an explicit skipped event, never a fabricated expert ID.
"""
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import threading
import time

TARGETS = tuple(range(2, 27))


def choose_layers(root, count=8):
    """Engineering calibration from OLD demand data; no new sample labels."""
    from collections import defaultdict
    from .common import sha_file
    source = Path('/opt/moe/data/results/deepseek_fifo_capacity_v1/gpu/request')
    total, steps, inputs = defaultdict(float), defaultdict(int), {}
    for path in sorted(source.glob('round*/demand/*/events.json.gz')):
        inputs[str(path)] = sha_file(path)
        with gzip.open(path, 'rt') as stream:
            data = json.load(stream)
        by_step = defaultdict(set)
        for row in data['demand_events']:
            if row['phase'] != 'decode' or row['layer'] not in TARGETS:
                continue
            layer = row['layer']; by_step[layer].add(row['step'])
            total[layer] += row['state_before_acquire'] == 'missing'
        for layer, values in by_step.items(): steps[layer] += len(values)
    if set(steps) != set(TARGETS) or not 0 < count <= len(TARGETS):
        raise ValueError('Old layer calibration is incomplete')
    ranks = sorted(TARGETS, key=lambda layer: (-total[layer] / steps[layer], layer))
    return {'active_layers': sorted(ranks[:count]), 'count': count,
        'rule': 'Fixed top8 by OLD LRU missing accesses per decode Token; ties physical layer; no new labels or timing used',
        'rates': {str(k): total[k] / steps[k] for k in TARGETS}, 'inputs': inputs,
        'scope': 'A pilot system policy, not an equivalence optimization or an optimized layer count'}


@contextmanager
def predictor_scope(enabled=TARGETS, oracle=None):
    """Keep original numeric predictor; optionally skip or use explicit oracle."""
    from . import fifo_capacity_core as core
    from .fine_sim_lru_replay import CausalLocalPredictor
    active = frozenset(enabled)
    if not active.issubset(TARGETS): raise ValueError('Invalid target layer selection')
    if oracle is not None and active != frozenset(TARGETS):
        raise ValueError('Oracle diagnostic requires the full target range')
    old = core._predictor

    class Predictor(CausalLocalPredictor):
        def predict(self, target, z, query_a, query_m, *, request_id, group, step, cutoff):
            if target in active and oracle is None:
                return super().predict(target, z, query_a, query_m,
                    request_id=request_id, group=group, step=step, cutoff=cutoff)
            # Required for full legal truth-history records even at a skipped
            # target. This cost is deliberately retained in pilot timings.
            features = self.native.match(target, query_a, query_m, 0)
            ids = [] if oracle is None else list(oracle[str(request_id), step, target])
            return {'ids': ids, 'state': None, 'candidate': None, 'source': None,
                'publish_seq': None, 'candidate_row': None, 'candidate_generation': None,
                'score': None, 'raw_candidates': 0, 'valid_candidates': 0,
                'fallback_reason': 'policy_disabled' if oracle is None else 'diagnostic_oracle',
                'query_keys': features.keys}

    core._predictor = lambda state, context: Predictor(state, *context)
    try: yield
    finally: core._predictor = old


@contextmanager
def delivery_scope(ctx, *, enabled=TARGETS, shadow=False):
    """Retain bounded CPU sink/storage and request accounting for skipped IDs."""
    from . import cpu_background_runtime as background
    from .gamma_async_trial import CpuIdSink
    active = frozenset(enabled)
    original_inner = ctx.sink.inner
    submit_class = background.BackgroundArbiter
    original_submit = submit_class.submit
    own_submit = 'submit' in vars(submit_class)

    class Sink(CpuIdSink):
        def __call__(self, metadata, ids):
            if not isinstance(ids, (list, tuple)):
                raise ValueError('Only explicit CPU IDs or an empty list can be delivered')
            if ids:
                return super().__call__(metadata, ids)
            step, layer = metadata.get('decode_step'), metadata.get('target_layer')
            if (metadata.get('request_id') != self.request_id or type(step) is not int
                    or not 0 <= step < 64 or layer not in TARGETS or layer in active):
                raise ValueError('Illegal skipped target delivery')
            index = step * 25 + layer - 2
            if self.seen[index]: raise ValueError('Duplicate skipped target')
            for i in range(6): self.values[index * 6 + i] = -1
            self.seen[index] = 1; self.count += 1

        def get(self, step, layer):
            result = super().get(step, layer)
            return [] if result[0] == -1 else result

    def submit(self, metadata, ids):
        if (not isinstance(ids, (list, tuple)) or
                (ids and (len(ids)!=6 or len(set(ids))!=6 or
                          any(type(e) is not int or not 0<=e<64 for e in ids)))):
            raise ValueError('Invalid shadow/skipped expert IDs')
        if ids and not shadow:
            return original_submit(self, metadata, ids)
        step, target = metadata.get('decode_step'), metadata.get('target_layer')
        if (metadata.get('request_id') != self.request_id or type(step) is not int
                or not 0 <= step < self.max_steps or target not in self.targets
                or (not ids and target in active)):
            raise ValueError('Illegal skipped/shadow prefetch event')
        key = step, target
        with self.condition:
            if self.closed or key in self.events: raise RuntimeError('Duplicate policy delivery')
            if self.error is not None: raise RuntimeError('Prefetch worker failed') from self.error
            self.events[key] = {'request_id': self.request_id, 'step': step, 'target': target,
                'predicted_ids': tuple(ids), 'cpu_ready_ns': time.perf_counter_ns(),
                'owner_ingest_ns': None, 'deadline_passed': key in self.closed_gates or self.stopping,
                'actions': {e: 'shadow_no_transfer' for e in ids}, 'states_at_owner_ingest': {},
                'policy_skipped': not ids, 'shadow': shadow}
            self.condition.notify()

    # Use the SAME persistent CPU sink buffers. Do not create another result
    # array or queue; the subtype only changes explicit empty-result handling.
    old_class = original_inner.__class__
    original_inner.__class__ = Sink
    submit_class.submit = submit
    try: yield
    finally:
        if own_submit:submit_class.submit = original_submit
        else:delattr(submit_class,'submit')
        original_inner.__class__ = old_class

