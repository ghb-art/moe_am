"""Causal, per-layer expert-weight cache replay; no model, CUDA or prefetch.

Rows contain actual, already recorded native routing, not predictor labels.
At the native gate the current Top-6 is known and protected as one batch.
The current Top-6 may be the query for a next-token reuse estimate, but only
statistics from *completed earlier tokens* may train that estimate.
The independent-training prior is constructed only from finished documents;
its request and document groups are excluded from replay.  One token is a
mapping {physical_layer: six unique routed expert IDs}.  The default cache is
the deployed 256-slot partition (1..22: 10 each, 23..26: 9 each).

This is a logical cold-decode counterfactual; modeled loads are NOT measured
CUDA copies, readiness, bandwidth, latency, prefill or cross-request effects.
"""
from __future__ import annotations

from array import array
from collections import Counter, deque
from dataclasses import dataclass
import time
from typing import Mapping, Sequence

N_EXPERTS = 64
TOP_K = 6
DEFAULT_CAPACITIES = {layer: (10 if layer <= 22 else 9) for layer in range(1, 27)}
POLICIES = ('lru', 'recent', 'online_transition', 'trained_transition')


def _validate_capacities(capacities):
    if not isinstance(capacities, Mapping) or not capacities:
        raise ValueError('Expected physical layer capacities')
    if any(type(l) is not int or l < 1 or type(n) is not int or n < TOP_K
           for l, n in capacities.items()):
        raise ValueError('Each physical MoE layer needs at least six slots')
    return dict(sorted(capacities.items()))


def _identity(row):
    if not isinstance(row, Mapping):
        raise ValueError('Expected a request mapping')
    values = tuple(row.get(k) for k in ('request_id', 'document_group', 'category'))
    if any(not isinstance(x, str) or not x for x in values):
        raise ValueError('Each request needs an ID, document group and category')
    return values


def _steps(row, capacities):
    _identity(row)
    steps = row.get('steps')
    if not isinstance(steps, (tuple, list)):
        raise ValueError('Expected a complete sequence of actual decode steps')
    result = []
    layers = set(capacities)
    for step in steps:
        if not isinstance(step, Mapping) or set(step) != layers:
            raise ValueError('A decode step must have exactly the requested physical layers')
        actual = {}
        for layer in capacities:
            ids = step[layer]
            if (not isinstance(ids, (tuple, list)) or len(ids) != TOP_K
                    or any(type(x) is not int or not 0 <= x < N_EXPERTS for x in ids)
                    or len(set(ids)) != TOP_K):
                raise ValueError('Native routing must be six unique physical expert IDs')
            actual[layer] = frozenset(ids)
        result.append(actual)
    return result


class _Transitions:
    """Bounded 64x64 counts per layer; rows represent previous-token experts."""

    def __init__(self, layers):
        self.counts = {l: array('I', [0]) * (N_EXPERTS * N_EXPERTS) for l in layers}
        self.denominators = {l: array('I', [0]) * N_EXPERTS for l in layers}

    def add(self, layer, previous, current):
        counts, totals = self.counts[layer], self.denominators[layer]
        for src in previous:
            if totals[src] == 0xffffffff:
                raise OverflowError('Transition denominator exhausted')
            totals[src] += 1
            for dst in current:
                index = src * N_EXPERTS + dst
                if counts[index] == 0xffffffff:
                    raise OverflowError('Transition count exhausted')
                counts[index] += 1

    def scores(self, layer, previous):
        if previous is None:
            return None
        counts, totals = self.counts[layer], self.denominators[layer]
        sources = [src for src in sorted(previous) if totals[src]]
        if not sources:
            return None
        # Mean P(expert in next Top-6 | each previously active expert).
        return tuple(sum(counts[src * N_EXPERTS + dst] / totals[src]
                         for src in sources) / len(sources) for dst in range(N_EXPERTS))

    @property
    def storage_bytes(self):
        return sum(v.buffer_info()[1] * v.itemsize for v in self.counts.values()) + sum(
            v.buffer_info()[1] * v.itemsize for v in self.denominators.values())


@dataclass(frozen=True)
class TrainingPrior:
    """Count table built only from fully observed independent training docs."""
    table: _Transitions
    request_ids: frozenset[str]
    document_groups: frozenset[str]
    requests: int
    tokens: int
    pairs: int
    layers: tuple[int, ...]


def fit_training_prior(rows, *, capacities=DEFAULT_CAPACITIES):
    capacities = _validate_capacities(capacities)
    table = _Transitions(capacities)
    ids, groups = set(), set()
    tokens = pairs = 0
    for row in rows:
        rid, group, _ = _identity(row)
        if rid in ids or group in groups:
            raise ValueError('Training requests and document groups must be unique')
        ids.add(rid); groups.add(group)
        history = _steps(row, capacities)
        tokens += len(history); pairs += max(0, len(history) - 1)
        for previous, current in zip(history, history[1:]):
            for layer in capacities:
                table.add(layer, previous[layer], current[layer])
    if not ids:
        raise ValueError('Training prior cannot be empty')
    return TrainingPrior(table, frozenset(ids), frozenset(groups), len(ids), tokens,
                         pairs, tuple(capacities))


class _Policy:
    def __init__(self, kind, capacities, *, prior=None, recent_window=8):
        if kind not in POLICIES:
            raise ValueError('Unknown policy')
        if type(recent_window) is not int or recent_window < 1:
            raise ValueError('Recent window must be a positive integer')
        if kind == 'trained_transition' and (prior is None or prior.layers != tuple(capacities)):
            raise ValueError('Independent training prior is required for trained_transition')
        self.kind, self.prior = kind, prior
        self.previous = None
        self.recent = {l: deque(maxlen=recent_window) for l in capacities} if kind == 'recent' else {}
        self.online = _Transitions(capacities) if kind in ('online_transition', 'trained_transition') else None
        self._score_cache = {}

    def victim(self, layer, residents, current_batch, *, capture_evidence=False):
        # Current native Top-6 may protect itself after Gate, but never affects
        # history scores. All other policy inputs are from completed tokens.
        candidates = [e for e in residents if e not in current_batch]
        if not candidates:
            raise RuntimeError('No unprotected expert slot')
        previous = None if self.previous is None else self.previous[layer]
        context = current_batch
        cached = self._score_cache.get(layer)
        if cached is not None:
            if cached[0] != context:
                raise RuntimeError('A layer cannot change its native batch within one token')
            _, scores, source, support = cached
        else:
            scores = None
            source = 'fallback_lru'
            support = 0
            if self.kind == 'recent' and self.recent[layer]:
                counts = Counter(e for step in self.recent[layer] for e in step)
                scores = tuple(counts[e] for e in range(N_EXPERTS))
                source, support = 'recent', len(self.recent[layer])
            elif self.kind in ('online_transition', 'trained_transition'):
                online = self.online.scores(layer, context)
                trained = self.prior.table.scores(layer, context) if self.kind == 'trained_transition' else None
                if online is not None and trained is not None:
                    scores = tuple((a + b) * .5 for a, b in zip(online, trained))
                    source = 'blended'
                else:
                    scores = online if online is not None else trained
                    source = 'online' if online is not None else ('trained' if trained is not None else source)
                if scores is not None:
                    support = sum(self.online.denominators[layer][x] for x in context)
                    if trained is not None:
                        support += sum(self.prior.table.denominators[layer][x] for x in context)
            self._score_cache[layer] = (context, scores, source, support)
        # Scores rank only candidates that are already resident. Demand is never
        # suppressed. Equal scores use original recency, then physical ID.
        if scores is None:
            chosen = min(candidates, key=lambda e: (residents[e], e))
        else:
            chosen = min(candidates, key=lambda e: (scores[e], residents[e], e))
        evidence = {'source': source, 'support': support}
        if capture_evidence:
            evidence.update(conditioning_experts=sorted(context) if self.kind in ('online_transition', 'trained_transition') else [],
                last_completed_experts=sorted(previous) if previous is not None else [],
                resident_candidates=[{'expert': e, 'last_access': residents[e],
                    'score': None if scores is None else scores[e]} for e in sorted(candidates)])
        return chosen, evidence

    def finish_token(self, actual):
        durations = {}
        for layer, current in actual.items():
            start = time.perf_counter_ns()
            if self.online is not None and self.previous is not None:
                self.online.add(layer, self.previous[layer], current)
            if self.kind == 'recent':
                self.recent[layer].append(current)
            durations[layer] = time.perf_counter_ns() - start
        if self.kind != 'lru':
            self.previous = actual
        self._score_cache.clear()
        return durations


def _metrics():
    return {'tokens': 0, 'expert_requests': 0, 'hits': 0, 'misses': 0,
            'modeled_demand_loads': 0, 'evictions': 0, 'all_six_ready': 0,
            'victim_lru_fallbacks': 0, 'victim_recent_decisions': 0,
            'victim_online_decisions': 0, 'victim_trained_decisions': 0,
            'victim_blended_decisions': 0, 'victim_evidence_support': 0,
            'victim_management_ns': 0, 'history_update_ns': 0}


def _evaluate_one(row, kind, capacities, prior, recent_window, audit_sink):
    rid, group, category = _identity(row)
    if prior is not None and (rid in prior.request_ids or group in prior.document_groups):
        raise ValueError('Evaluation request or document group overlaps training')
    actual = _steps(row, capacities)
    policy = _Policy(kind, capacities, prior=prior, recent_window=recent_window)
    caches = {layer: {} for layer in capacities}
    clocks = {layer: 0 for layer in capacities}
    metrics = {scope: {layer: _metrics() for layer in capacities} for scope in ('all', 'main', 'first_decode')}
    for step, native in enumerate(actual):
        scope = 'first_decode' if step == 0 else 'main'
        for layer, current in native.items():
            entries = caches[layer]
            snapshot = set(entries)
            hits, misses = len(current & snapshot), len(current - snapshot)
            evictions = 0
            decisions = []
            # IDs are canonical simulation ordering, not model expert launch order.
            for expert in sorted(current):
                if expert not in entries:
                    if len(entries) == capacities[layer]:
                        started = time.perf_counter_ns()
                        victim, evidence = policy.victim(layer, entries, current,
                                                         capture_evidence=audit_sink is not None)
                        duration = time.perf_counter_ns() - started
                        decisions.append((evidence['source'], evidence['support'], duration))
                        if audit_sink is not None:
                            audit_sink({'request_id': rid, 'document_group': group, 'policy': kind,
                                'decode_step': step, 'layer': layer, 'current_batch': sorted(current),
                                'incoming_expert': expert, 'victim': victim, **evidence})
                        del entries[victim]; evictions += 1
                    entries[expert] = 0
                clocks[layer] += 1
                entries[expert] = clocks[layer]
            if len(entries) > capacities[layer] or not current.issubset(entries):
                raise RuntimeError('Capacity or complete native batch protection failed')
            for target in ('all', scope):
                m = metrics[target][layer]
                m['tokens'] += 1; m['expert_requests'] += TOP_K
                m['hits'] += hits; m['misses'] += misses; m['modeled_demand_loads'] += misses
                m['evictions'] += evictions; m['all_six_ready'] += int(misses == 0)
                for source, support, duration in decisions:
                    label = 'victim_lru_fallbacks' if source == 'fallback_lru' else 'victim_'+source+'_decisions'
                    m[label] += 1; m['victim_evidence_support'] += support
                    m['victim_management_ns'] += duration
        # Publication occurs once, after the full token and all physical layers.
        durations = policy.finish_token(native)
        for layer, duration in durations.items():
            for target in ('all', scope):
                metrics[target][layer]['history_update_ns'] += duration
    layers = []
    for scope, by_layer in metrics.items():
        for layer, m in by_layer.items():
            if m['hits'] + m['misses'] != m['expert_requests']:
                raise RuntimeError('Demand accounting does not reconcile')
            layers.append({'request_id': rid, 'document_group': group, 'category': category,
                           'policy': kind, 'scope': scope, 'layer': layer,
                           'capacity': capacities[layer], **m,
                           'hit_rate': m['hits'] / m['expert_requests'] if m['expert_requests'] else None,
                           'all_six_ready_rate': m['all_six_ready'] / m['tokens'] if m['tokens'] else None})
    requests = []
    for scope in metrics:
        selected = [r for r in layers if r['scope'] == scope]
        totals = {k: sum(r[k] for r in selected) for k in _metrics()}
        requests.append({'request_id': rid, 'document_group': group, 'category': category,
                         'policy': kind, 'scope': scope, 'decode_steps': len(actual),
                         'physical_layers': len(capacities), **totals,
                         'hit_rate': totals['hits'] / totals['expert_requests'] if totals['expert_requests'] else None,
                         'all_six_ready_rate': totals['all_six_ready'] / totals['tokens'] if totals['tokens'] else None})
    return requests, layers


def replay(rows: Sequence[Mapping], *, prior: TrainingPrior, capacities=DEFAULT_CAPACITIES,
           policies=POLICIES, recent_window=8, audit_sink=None):
    """Return per-request and per-layer counts; no hidden test-set training.

    Each strategy starts from the same empty per-layer caches on each request.
    Training documents are explicit and disjoint from *all* evaluated rows.
    """
    capacities = _validate_capacities(capacities)
    if not isinstance(prior, TrainingPrior) or prior.layers != tuple(capacities):
        raise ValueError('Explicit matching independent training prior required')
    if not policies or len(set(policies)) != len(policies) or any(p not in POLICIES for p in policies):
        raise ValueError('Expected unique known policies')
    if audit_sink is not None and not callable(audit_sink):
        raise ValueError('The optional audit sink must be callable')
    rows = list(rows)
    ids, groups = set(), set()
    for row in rows:
        rid, group, _ = _identity(row)
        if rid in ids or group in groups:
            raise ValueError('Evaluation requests and document groups must be unique')
        if rid in prior.request_ids or group in prior.document_groups:
            raise ValueError('Evaluation data overlap the independent training prior')
        ids.add(rid); groups.add(group)
        _steps(row, capacities)
    requests, layers = [], []
    for row in rows:
        for kind in policies:
            req, lay = _evaluate_one(row, kind, capacities, prior, recent_window, audit_sink)
            requests.extend(req); layers.extend(lay)
    return {'schema': 'trajectory-expert-cache-sim-v1',
            'assumptions': {'cold_each_request': True, 'native_top6_atomic_protection': True,
                            'prefetch': False, 'physical_copy_or_time_measured': False,
                            'prior_includes_evaluation': False,
                            'online_history': 'completed prior token only; current native batch is known at Gate and used only as conditional query',
                            'native_expert_order': 'ascending expert ID simulation convention',
                            'management_time': 'instrumented Python simulation wall time; not production latency',
                            'dense_layer_zero_excluded': True, 'prefill_excluded': True},
            'capacities': capacities, 'capacity_total': sum(capacities.values()),
            'training': {'requests': prior.requests, 'tokens': prior.tokens, 'transition_pairs': prior.pairs,
                         'unique_groups': len(prior.document_groups), 'table_bytes': prior.table.storage_bytes},
            'request_rows': requests, 'layer_rows': layers}
