"""Publish eight ranked experts while preserving the native six-expert forecast."""

from contextlib import contextmanager
from math import isfinite
from unittest.mock import patch


class LayerScores:
    """One grouped request has a single CPU producer that ranks, then publishes."""

    def __init__(self, publication):
        self.publication = publication
        self.last_target = None
        self.probabilities = None

    def rank(self, target, base, delta, scale):
        import numpy as np
        import torch

        logits = torch.add(base, delta, alpha=scale) if scale else base
        self.last_target = target
        self.probabilities = None
        if not np.isfinite(logits.numpy()).all():
            return None, None, ()
        probabilities = logits.softmax(-1, dtype=torch.float32)
        self.probabilities = probabilities.reshape(64).tolist()
        # Keep the exact ATen six-way selection and its tie behavior, including
        # the boundary ties that an eight-way topk can resolve differently.
        values, ids = probabilities.topk(6, dim=-1, largest=True, sorted=False)
        return ids.reshape(6), values.reshape(6), ()

    def candidates(self, target, ranked):
        if not ranked:
            return (), ()
        if target != self.last_target or self.probabilities is None or len(ranked) != 6:
            raise ValueError('Missing original router weights for the published forecast')
        values = self.probabilities
        scores = tuple(values[expert] for expert in ranked)
        for expert in ranked:
            values[expert] = -1.0
        extra_ids, extra_scores = [], []
        for _ in range(2):
            score = max(values)
            expert = values.index(score)  # Lowest remaining ID breaks a tie.
            extra_ids.append(expert)
            extra_scores.append(score)
            values[expert] = -1.0
        return tuple(ranked) + tuple(extra_ids), scores + tuple(extra_scores)

    def publish(self, step, target, ranked, original_offered):
        ids, scores = self.candidates(target, ranked)
        self.last_target = self.probabilities = None
        pub = self.publication
        metadata = dict(request_id=pub.rid, decode_step=step, target_layer=target, prefetch_ids=ids)
        arbiter = pub.sink.arbiter
        # submit enqueues the batch and wakes the consumer under the same RLock.
        # A scanner can therefore never see candidates without their scores.
        with arbiter.condition:
            if ranked:
                pub.sink(metadata, ranked)
            else:
                arbiter.submit(metadata, ())
            event = arbiter.events[step, target]
            if tuple(event['prefetch_ids']) != ids:
                raise ValueError('Another policy changed the wide candidate list')
            event['prefetch_scores'] = scores


@contextmanager
def installed():
    from .grouped_fine_history import GroupHeadRequest

    original_init = GroupHeadRequest.__init__
    original_evaluate = GroupHeadRequest.evaluate

    def initialize(request, predictor, row, publish, audit=False):
        scores = LayerScores(publish.__self__)
        original_init(request, predictor, row, scores.publish, audit)
        # ProjectionReuseRequest creates a request-local predictor before this point.
        request.request.predictor.rank = scores.rank
        request.wide_scores = scores

    def evaluate(request, target):
        result = original_evaluate(request, target)
        if result['projected_fallback']:
            # The original native fallback returns its final BF16 state. base()
            # applies the same BF16 gamma and FP32 Gate projection as that route.
            logits = request.request.predictor.projections[target].base(result['state'])
            ids, values, _ = request.wide_scores.rank(target, logits, logits, 0.)
            if ids.tolist() != result['ids'] or values.tolist() != result['prediction_scores']:
                raise ValueError('The expanded fallback differs from the native BF16 route')
        return result

    with (patch.object(GroupHeadRequest, '__init__', initialize),
          patch.object(GroupHeadRequest, 'evaluate', evaluate)):
        yield


def checked_candidates(event, ranked):
    ids, scores = tuple(event['prefetch_ids']), tuple(event['prefetch_scores'])
    if (len(ids) != (8 if ranked else 0) or ids[:6] != ranked
            or len(scores) != len(ids) or len(set(ids)) != len(ids)
            or any(type(expert) is not int or not 0 <= expert < 64 for expert in ids)
            or any(not isfinite(score) or not 0.0 <= score <= 1.0 for score in scores)
            or any(a < b for a, b in zip(scores, scores[1:]))):
        raise ValueError('Candidate list or router weights disagree with the six-expert forecast')
    return ids


def summarize(row, result, method):
    from .deepseek_shifted_handoff import summarize as original
    from paper80_v2.resident import _derive

    checked = _derive(original, (('allowed = ids[:layout.width(layer)]',
                                  'allowed = checked_candidates(event, ids)'),),
                      checked_candidates=checked_candidates)
    return checked(row, result, method)
