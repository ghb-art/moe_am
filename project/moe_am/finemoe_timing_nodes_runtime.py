"""Connect the independent timing modes to the existing FineMoE adapter."""

from paper80_v2.resident import _derive

from .finemoe_probability_runtime import FineMoEProbability, ProbabilityScheduler
from .finemoe_timing_nodes_native import COUNTERS, GATE_CUTOFF


class TimingScheduler(ProbabilityScheduler):
    submit_candidate = _derive(ProbabilityScheduler.submit_candidate, (
        ("payload, mask, rule)", "payload, mask, rule, iteration)"),
    ))


class GateCutoffScheduler(TimingScheduler):
    def advance(self, iteration, layer):
        self.native.mark_gate(self.cache._native, iteration, layer)
        super().advance(iteration, layer)


class FineMoETimingNodes(FineMoEProbability):
    _initialize = _derive(FineMoEProbability._initialize, (
        ('        return ProbabilityScheduler(cache, options, config["rank6_score"], self.counters)',
         '        self.timing_nodes = config["timing_nodes"]\n'
         '        self.counters.set_timing_nodes(cache._native, self.timing_nodes)\n'
         '        cls = GateCutoffScheduler if self.timing_nodes & GATE_CUTOFF else TimingScheduler\n'
         '        return cls(cache, options, config["rank6_score"], self.counters)'),
    ), TimingScheduler=TimingScheduler, GateCutoffScheduler=GateCutoffScheduler, GATE_CUTOFF=GATE_CUTOFF)

    def begin_request(self, row):
        self.start_timing_counts = self.counters.timing_counts(self.cache._native)
        super().begin_request(row)

    def summarize(self, steps):
        result = super().summarize(steps)
        counts = self.counters.timing_counts(self.cache._native)
        result["timing_counts"] = {
            key: after - before
            for key, before, after in zip(COUNTERS, self.start_timing_counts, counts, strict=True)
        }
        return result

    def receipt(self):
        return dict(super().receipt(), timing_nodes=self.timing_nodes, timing_probes=False)
