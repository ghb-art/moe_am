"""Keep FineMoE prediction and transfer scheduling fixed in the eviction test."""

from paper80_v2.resident import _derive

from . import finemoe_probability_runtime as direct
from .finemoe_eviction_history_native import COUNTERS


class EvictionHistoryScheduler(direct.ProbabilityScheduler):
    submit_candidate = _derive(direct.ProbabilityScheduler.submit_candidate, (
        ("self.cache._native, self.cache._indices[key], payload, mask, rule)",
         "self.cache._native, self.cache._indices[key], payload, mask, rule,\n"
         "    self.decode_offset + iteration - self.first_decode)"),
    ))


class FineMoEEvictionHistory(direct.FineMoEProbability):
    def __init__(self, model, config, predictor, counters, guard, smoke, lifetime):
        super().__init__(model, config, predictor, counters, guard, smoke, lifetime)
        self.use_eviction_history = config["use_eviction_history"]
        self.previous_counts = counters.history_counts(self.cache._native)
        if any(any(layer) for layer in self.previous_counts):
            raise ValueError("Graph preparation wrote decode eviction history")

    def _initialize(self, model, config):
        def scheduler(cache, options):
            return EvictionHistoryScheduler(cache, options, config["rank6_score"], self.counters)

        initialize = direct.reference.rebind(direct.FineMoEResidual._initialize, ResidualScheduler=scheduler)
        initialize(self, model, config)

    def begin_request(self, row):
        self.predictor.decode_offset = self.previous_counts[0][0]
        self.counters.begin_eviction_request(self.cache._native, self.use_eviction_history,
                                             len(row["input_ids"]) == 1)
        super().begin_request(row)

    def summarize(self, steps):
        result = super().summarize(steps)
        counts = self.counters.history_counts(self.cache._native)
        layers = []
        for before, after in zip(self.previous_counts, counts, strict=True):
            values = tuple(b - a for a, b in zip(before, after, strict=True))
            gates, evictions, selected, missing, reloaded, late = values
            if (gates != steps or not 0 <= reloaded <= missing <= selected <= evictions - late
                    or not 0 <= late <= evictions or selected > gates * 6):
                raise ValueError("Native eviction counters disagree with the decode trace")
            layers.append(dict(zip(COUNTERS, values, strict=True)))
        if sum(row["prefetch_evictions"] for row in layers) != result["probability_evictions"]:
            raise ValueError("Native eviction counters disagree with the copy count")
        if sum(row["evicted_and_demand_reloaded"] for row in layers) > result["decode_demand_copies"]:
            raise ValueError("Eviction-induced reloads exceed actual demand copies")
        self.previous_counts = counts
        result["eviction_by_layer"] = layers
        return result

    def receipt(self):
        rule = "FP32 probability plus a recent-use bonus" if self.use_eviction_history else "FP32 probability"
        return dict(super().receipt(), probability_eviction=f"{rule}, exact ties use LRU",
                    use_eviction_history=self.use_eviction_history)
