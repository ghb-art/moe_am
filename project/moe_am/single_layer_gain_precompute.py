"""Prepare time-independent Top8 scores on the existing prediction worker."""

from bisect import bisect_right
from contextlib import contextmanager
from statistics import median
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import single_layer_gain_policy as base
from . import single_layer_gain_schedule_factors as factors
from . import single_layer_gain_wide as wide
from .single_layer_gain_majority import expiry_ns


class PreparedGain(factors.NoExtraDrain):
    def __init__(self, calibration):
        super().__init__(calibration)
        # The success threshold depends only on the frozen calibrated
        # probability. This table is built before timing the model.
        self.thresholds = tuple(
            tuple(tuple((p, expiry_ns(0, p)) for p in rank) for rank in layer)
            for layer in calibration.table
        )

    def score_candidates(self, layer, ids, scores):
        by_rank = self.thresholds[layer - 1]
        edges = self.calibration.edges
        ranked = [
            (expert, by_rank[rank][bisect_right(edges, score)])
            for rank, (expert, score) in enumerate(zip(ids, scores, strict=True))
        ]
        ranked.sort(key=lambda candidate: candidate[1][0], reverse=True)
        return tuple((expert, threshold) for expert, (_, threshold) in ranked)

    def prepare(self, arbiter, target, states):
        row = target.record
        step, layer = target.key
        samples = []
        for prior in range(max(0, step - 3), step):
            key = prior, layer
            cutoff, previous = self.native_ready.get(key), arbiter.events.get(key)
            if cutoff is not None and previous and previous['ranked_prediction_ids']:
                samples.append(cutoff - previous['cpu_ready_ns'])
        window = median(samples) if samples else self.calibration.window_ns(layer)
        deadline = row['cpu_ready_ns'] + window
        expires = {
            expert: deadline + threshold
            for expert, threshold in row['gain_candidate_plan']
            if states[expert] == 'missing'
        }
        row['gain_candidate_expiries'] = expires
        target.experts = tuple(expires)
        self.counts['precomputed_layers'] += 1

    run_queue = factors.process(((
        '        tail = demand_tail(arbiter.cache)\n'
        '        if tail is not None:\n'
        "            self.counts['demand_completion_waits'] += 1\n"
        '            arbiter._wait_copy_completion(tail)\n'
        '            continue\n', '',
    ), (
        "            probability = row['gain_probabilities'][expert]\n"
        '            now = perf_counter_ns()\n'
        "            if gain_ns(probability, row['gain_deadline_ns'] - now) <= 0:",
        "            expiry = row['gain_candidate_expiries'][expert]\n"
        '            now = perf_counter_ns()\n'
        '            if now >= expiry:',
    ), (
        "expiry_ns(row['gain_deadline_ns'], probability)",
        'expiry',
    )))


@contextmanager
def prepared_publication(model):
    publish = _derive(wide.LayerScores.publish, ((
        '    self.last_target = self.probabilities = None',
        '    plan = score_candidates(target, ids, scores)\n'
        '    self.last_target = self.probabilities = None',
    ), (
        "        event['prefetch_scores'] = scores",
        "        event['prefetch_scores'] = scores\n"
        "        event['gain_candidate_plan'] = plan",
    )), score_candidates=model.score_candidates)
    with patch.object(wide.LayerScores, 'publish', publish):
        yield


measure_precomputed = _derive(base.measure_case, ((
    'wide.installed()):',
    'wide.installed(), prepared_publication(model)):',
),), LayerGain=PreparedGain, prepared_publication=prepared_publication,
    submit_reserved=factors.no_extra_submit)


def measure_case(method, ctx, components, record, metadata, *, buffers, predictor, smoke):
    args = (ctx, components, record, metadata)
    kwargs = dict(buffers=buffers, predictor=predictor, smoke=smoke)
    if method == 'no_extra_drain':
        return factors.measure_case(method, *args, **kwargs)
    if method != 'precompute':
        raise ValueError(f'Unknown precompute method {method}')
    item = measure_precomputed(*args, **kwargs)
    item['method'] = method
    if item['decode_prefetch_copies'] and (
        not item['scheduling'].get('physical_guard_seen')
        or not item['scheduling'].get('precomputed_layers')
    ):
        raise ValueError('The precomputed candidates were not exercised by the copy worker')
    return item
