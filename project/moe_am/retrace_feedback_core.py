"""Causal three-neighbor estimates for the existing residual score path."""

from dataclasses import dataclass
from math import exp, isfinite
from time import perf_counter_ns


NEIGHBORS = 3
MEMORY = .70
TEMPERATURE = .10


class FeedbackWeights:
    def __init__(self, similarities):
        if not 1 <= len(similarities) <= NEIGHBORS or not all(map(isfinite, similarities)):
            raise ValueError('Expected one to three finite historical similarities')
        # Route overlap and similarity evidence have the same [0, 1] range.
        self.scores = [min(1., max(0., (value + 1.) / 2.)) for value in similarities]

    def weights(self):
        maximum = max(self.scores)
        relative = [exp((score - maximum) / TEMPERATURE) for score in self.scores]
        total = sum(relative)
        return [value / total for value in relative]

    def observe(self, predicted, actual):
        actual = set(actual)
        if len(actual) != 6 or len(predicted) != len(self.scores):
            raise ValueError('Feedback requires the observed native Top-6')
        self.scores = [
            MEMORY * previous + (1. - MEMORY) * (len(actual.intersection(ids)) / 6.)
            for previous, ids in zip(self.scores, predicted, strict=True)
        ]


def track_neighbors(state, source, scores, legal):
    """Select only from the finite scores already computed by the old matcher."""
    import numpy as np
    from .fine_sim_lru_state import coordinate_key

    rows = np.flatnonzero(legal)
    if len(rows) > NEIGHBORS:
        values = scores[rows]
        threshold = np.partition(values, len(values) - NEIGHBORS)[-NEIGHBORS]
        rows = rows[values >= threshold]
    candidates = [(float(scores[row]), source, int(row), state._row_coordinate(source, row))
                  for row in rows]
    state.feedback_candidates.extend(sorted(
        candidates, key=lambda row: (-row[0], coordinate_key(row[3]), row[1], row[2])
    )[:NEIGHBORS])


def choose_neighbors(state, winner):
    from .fine_sim_lru_state import coordinate_key

    ordered = sorted(state.feedback_candidates,
                     key=lambda row: (-row[0], coordinate_key(row[3]), row[1], row[2]))
    distinct = {}
    for row in ordered:
        distinct.setdefault(coordinate_key(row[3]), row)
    values = list(distinct.values())[:NEIGHBORS]
    if not values or values[0][1:3] != (winner['source'], winner['row']):
        raise ValueError('The shortlist changed the frozen nearest neighbor')
    return values


@dataclass
class GroupForecast:
    step: int
    remaining: tuple
    weights: FeedbackWeights
    scale: float
    bases: dict
    deltas: dict

    def correction(self, target):
        values = self.deltas[target]
        return values.new_tensor(self.weights.weights()) @ values

    def candidate_sets(self, target):
        logits = self.bases[target].reshape(1, 64).add(self.deltas[target], alpha=self.scale)
        return logits.softmax(-1).topk(6, dim=-1, sorted=False).indices.tolist()

    def reveal(self, step, layer):
        if self.step != step or not self.remaining or layer != self.remaining[0]:
            raise ValueError('A true route escaped its Token or its prediction group')
        self.remaining = self.remaining[1:]


def initial_group(request, head, incremental):
    """Keep the group-head route and reuse its shortlist at every follower."""
    from .wildchat_ready_cpu import scheduling_order

    req = request.request
    state, predictor = req.state, req.predictor
    state.feedback_candidates = []
    started = perf_counter_ns()
    first = request._evaluate(head)
    winner = state.selected
    state.selected = None
    request.anchor_core_ns.append(perf_counter_ns() - started)
    request._publish(head, first['schedule_ids'], first['extra_ids'],
                     zip(first['ids'], first['prediction_scores'], strict=True))
    targets = request.plan.targets(head)
    failed = first['fallback_reason'] is not None or first['projected_fallback']
    scale = first['scale']
    group = None
    if not failed and scale and len(targets) > 1:
        candidates = choose_neighbors(state, winner)
        if len(candidates) > 1:
            def payload(layer):
                return request.engine.torch.stack([
                    state.contribution(layer, dict(source=source, row=row))
                    for _, source, row, _ in candidates
                ])

            bases = {}
            deltas = {layer: payload(layer) for layer in (targets if incremental else targets[1:])}
            if incremental:
                bases[head] = predictor.source_projections.get(head)
                if bases[head] is None:
                    bases[head] = predictor.source_projection(head, request.z)
            group = GroupForecast(req.step, targets, FeedbackWeights([row[0] for row in candidates]),
                                  scale, bases, deltas)
    for target in targets[1:]:
        ranked, extra, packet = (), (), ()
        if not failed:
            base = predictor.source_projection(target, request.z)
            if group is not None:
                group.bases[target] = base
                delta = group.correction(target)
            else:
                delta = state.contribution(target, winner) if scale else base
            ids, values, extra = predictor.rank(target, base, delta, scale)
            if ids is not None:
                ids, values = ids.tolist(), values.tolist()
                ranked, packet = scheduling_order(ids, values), zip(ids, values, strict=True)
        request._publish(target, ranked, extra, packet)
    request.feedback_group = group if incremental else None
    state.feedback_candidates = None


def estimated_net_ns(probability, remaining, copy_ns, reload_probability):
    """Expected reduction in wait, including the missed-prefetch tail and eviction."""
    remaining = max(0., remaining)
    return (probability * min(remaining, copy_ns)
            - reload_probability * copy_ns
            - (1. - probability) * max(0., copy_ns - remaining))
