"""Prefetch with the existing FineMoE scheduler and exact CPU Gate scores."""

from unittest.mock import patch

from . import shifted_probability_eviction_80 as reference
from .finemoe_rank6_runtime import FineMoERankSix, RankSixScheduler, copy_window
from .finemoe_residual_runtime import FineMoEResidual
from .layer_lru_13g_cache import LAYER_SLOT_COUNTS


class ProbabilityScheduler(RankSixScheduler):
    def __init__(self, cache, options, policy, native):
        self.forecast_scores = {}
        super().__init__(cache, options, policy, native)

    def begin_request(self, first_decode):
        super().begin_request(first_decode)
        self.forecast_scores.clear()

    def offer(self, iteration, layer, experts, packet):
        top_scores, payload, mask = packet
        if experts:
            self.forecast_scores[layer] = (iteration, payload, mask)
        return super().offer(iteration, layer, experts, top_scores)

    def _process(self, forecast):
        iteration, layer, experts, probabilities = forecast
        with self._cv:
            if iteration == self._iteration and layer > self._layer:
                self.observe_residency(iteration, layer, experts)
                for expert in experts:
                    self._pending[layer, expert] = (iteration, probabilities[expert])

    def submit_candidate(self, iteration, key):
        layer, expert = key
        row = self.events.get((iteration - self.first_decode, layer + 1))
        scored_sixth = row is not None and expert == row["ranked_prediction_ids"][5]
        rule = None
        if scored_sixth:
            if "admission" not in row:
                window, fallback = copy_window(self.model, self, row)
                probability = self.model.probability(layer + 1, expert) if fallback < 0 else 0.
                row["admission"] = (window, probability, fallback)
            window, probability, fallback = row["admission"]
            rule = (row["cpu_ready_ns"], window, probability, self.model.policy["copy_ns"],
                    self.model.policy["threshold_ns"], fallback)
        with self._cv:
            if iteration != self._iteration or layer <= self._layer:
                return True
            epoch, payload, mask = self.forecast_scores[layer]
            if epoch != iteration:
                raise RuntimeError("The eviction scores escaped their forecast iteration")
        outcome = self.native.prefetch_probability(
            self.cache._native, self.cache._indices[key], payload, mask, rule)
        if scored_sixth and outcome in (2, 3):
            decision = "score" if fallback < 0 else "fallback"
            row["rank6_decision"] = decision + ("_allow" if outcome == 2 else "_skip")
            row["started"] = outcome == 2
        return outcome != 0


class FineMoEProbability(FineMoERankSix):
    def __init__(self, model, config, predictor, counters, guard, smoke, lifetime):
        native = reference.load_native()
        self.pending_scores = None

        def rank(target, base, delta, scale):
            if predictor.plan.width(target) > 6:
                raise ValueError("The migrated predictor requires its existing Top-6")
            ids, scores, payload = native.rank_with_probabilities(base, delta, scale)
            self.pending_scores = (target, payload) if ids is not None else None
            return ids, scores, ()

        lifetime.enter_context(patch.object(predictor, "rank", rank))
        super().__init__(model, config, predictor, counters, guard, smoke, lifetime)

    def _initialize(self, model, config):
        def scheduler(cache, options):
            return ProbabilityScheduler(cache, options, config["rank6_score"], self.counters)

        initialize = reference.rebind(FineMoEResidual._initialize, ResidualScheduler=scheduler)
        initialize(self, model, config)

    def begin_request(self, row):
        self.start_evictions = self.counters.probability_evictions(self.cache._native)
        super().begin_request(row)

    def publish(self, step, target, ranked, offered, scores):
        payload = b""
        if self.pending_scores is not None:
            layer, payload = self.pending_scores
            if layer != target or len(payload) != 64 * 4 or len(ranked) != 6:
                raise ValueError("Probability payload differs from its target forecast")
        self.pending_scores = None
        mask = sum(1 << expert for expert in ranked)
        super().publish(step, target, ranked, offered, (scores, payload, mask))

    def summarize(self, steps):
        result = super().summarize(steps)
        count = self.counters.probability_evictions(self.cache._native) - self.start_evictions
        if self.pending_scores is not None or not 0 <= count <= result["decode_prefetch_copies"]:
            raise ValueError("Incomplete probability-based cache accounting")
        result["probability_evictions"] = count
        return result

    def receipt(self):
        return dict(super().receipt(), layer_slots=LAYER_SLOT_COUNTS,
                    probability_eviction="FP32 lowest first, exact ties use LRU")
