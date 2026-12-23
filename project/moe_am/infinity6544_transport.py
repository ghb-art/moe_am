"""Connect prefetch forecasts to MoE-Infinity's native queue and real experts."""
from collections import Counter
from statistics import fmean
from threading import Lock
from time import perf_counter_ns, sleep

from .official_infinity_worker import PAYLOAD
from .warm_block_handoff import CAPS


class Transport:
    def __init__(self, model, dispatcher, prefetcher, handle, native, checkpoint_ids):
        self.handle = handle
        self.native = native
        self.lock = Lock()
        self.frontier = (-1, -1)
        self.queued_layers = set()
        self.accepted = 0
        self.offered = 0
        self.late = 0
        self.budget_rejected = 0
        self.already_resident = 0
        self.issue_ns = 0
        self.tensor_ids = {}
        mapping = prefetcher.expert_tensor_map
        physical = {int(block.mlp.layer_id): index for index, block in enumerate(model.model.layers)
                    if hasattr(block.mlp, 'expert_executor') and hasattr(block.mlp, 'layer_id')}
        if set(physical.values()) != set(range(1, 27)) or not hasattr(dispatcher, 'dispatch_local'):
            raise ValueError('Expected MoE-Infinity’s DeepSeek expert dispatcher')
        # The checkpoint tensor map uses physical layer numbers. The
        # routed dispatcher can separately number the same blocks 0..25.
        for layer in range(2, 27):
            tensors = []
            for expert in range(64):
                selected = int(mapping[layer, expert])
                path = f'model.layers.{layer}.mlp.experts.{expert}'
                weights = {checkpoint_ids[f'{path}.{name}_proj.weight'] for name in ('gate', 'up', 'down')}
                if selected not in weights:
                    raise ValueError('Prefetch tensor does not belong to the named physical expert')
                tensors.append(selected)
            self.tensor_ids[layer] = tuple(tensors)
        if len({x for ids in self.tensor_ids.values() for x in ids}) != 25 * 64:
            raise ValueError('Native prefetch tensor mapping overlaps expert slots')
        self.max_bytes = sum(CAPS) * PAYLOAD

    def pass_gate(self, step, layer):
        with self.lock:
            if (step, layer) <= self.frontier:
                raise ValueError('MoE-Infinity Gate frontier moved backward')
            self.frontier = step, layer
            if (step, layer) in self.queued_layers:
                self.handle.cancel_prefetch_generation(step + 1, layer, [])
                self.queued_layers.remove((step, layer))

    def publish(self, step, layer, ranked):
        count = CAPS[(layer - 2) % len(CAPS)]
        ranked = ranked[:count]
        if not ranked:
            return
        start = perf_counter_ns()
        with self.lock:
            self.offered += len(ranked)
            if (step, layer) <= self.frontier:
                self.late += len(ranked)
                self.issue_ns += perf_counter_ns() - start
                return
            ids = [self.tensor_ids[layer][e] for e in ranked]
            result = self.handle.schedule_prefetch_tensors(ids, 1, step + 1, layer, self.max_bytes)
            accepted = len(result.accepted_tensor_ids)
            rejected = result.rejected_bytes // PAYLOAD
            if (result.accepted_bytes != accepted * PAYLOAD or result.rejected_bytes != rejected * PAYLOAD
                    or accepted + rejected > len(ranked) or not 0 <= result.inflight_bytes <= self.max_bytes):
                raise ValueError('Native prefetch admission differs from exact expert payload/capacity')
            self.accepted += accepted
            self.budget_rejected += rejected
            self.already_resident += len(ranked) - accepted - rejected
            if accepted:
                self.queued_layers.add((step, layer))
        self.issue_ns += perf_counter_ns() - start

    def finish(self, guard):
        from time import monotonic

        self.native.set_6544_demand_active(False)
        with self.lock:
            for step, layer in sorted(self.queued_layers):
                self.handle.cancel_prefetch_generation(step + 1, layer, [])
            self.queued_layers.clear()
        deadline = monotonic() + 15
        while self.handle.get_inflight_prefetch_bytes():
            guard()
            if monotonic() >= deadline:
                raise TimeoutError('Native scheduled prefetch did not drain')
            sleep(.001)
        samples = self.handle.drain_prefetch_samples()
        outcomes = Counter(sample.outcome for sample in samples)
        copied = [sample for sample in samples if sample.outcome == 'copied']
        if (len(samples) != self.accepted or outcomes.get('error', 0)
                or any(sample.bytes != (PAYLOAD if sample.outcome == 'copied' else 0) for sample in samples)):
            raise ValueError(f'Native prefetch lifecycle discrepancy, admitted={self.accepted}, terminal={outcomes}')
        return dict(
            offered=self.offered, late=self.late, admitted=self.accepted,
            budget_rejected=self.budget_rejected, already_resident=self.already_resident,
            outcome_counts=dict(outcomes), copies=len(copied),
            copy_bytes=sum(sample.bytes for sample in copied),
            copy_wall_ms=sum(sample.transfer_ns for sample in copied) / 1e6,
            successful_queue_mean_ms=fmean(s.queue_wait_ns for s in copied) / 1e6 if copied else None,
            submit_wall_ms=self.issue_ns / 1e6,
        )
