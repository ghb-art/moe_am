"""DALI algorithms 1 and 2 on the uploaded DeepSeek expert backend."""

from collections import Counter
from contextlib import contextmanager
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

from .common import atomic_json


def greedy_assignment(workloads, cpu_seconds, gpu_seconds, transfer_seconds, ready):
    """Assign each real expert once using the paper's cumulative costs."""
    costs = [
        (expert, cpu_seconds[count],
         max(gpu_seconds[count], 0 if expert in ready else transfer_seconds))
        for expert, count in workloads.items()
    ]
    cpu, gpu = [], []
    cpu_total = gpu_total = 0.0
    for expert, cpu_cost, gpu_cost in sorted(costs, key=lambda row: (-abs(row[1] - row[2]), row[0])):
        if gpu_total + gpu_cost <= cpu_total + cpu_cost:
            gpu.append(expert)
            gpu_total += gpu_cost
        else:
            cpu.append(expert)
            cpu_total += cpu_cost
    return tuple(sorted(cpu)), tuple(sorted(gpu))


def cache_replacements(resident, workloads, limit):
    incoming = sorted((e for e in workloads if e not in resident),
                      key=lambda e: (-workloads[e], e))[:limit]
    outgoing = sorted(resident, key=lambda e: (workloads.get(e, 0), e))[:len(incoming)]
    return tuple(zip(outgoing, incoming, strict=True))


def projections(bank, expert):
    return bank.gate_projs[expert], bank.up_projs[expert], bank.down_projs[expert]


def expert_forward(bank, expert, hidden):
    gate, up, down = projections(bank, expert)
    return down.forward(bank.act_fn(gate.forward(hidden)) * up.forward(hidden))


def submit_cpu(bank, hidden, ids, weights):
    import torch

    inputs = hidden.contiguous().cpu()
    weights = weights.to(torch.float32).cpu().contiguous()
    output = torch.empty_like(inputs, pin_memory=True)
    bank.cpu_infer.submit(bank.moe.forward(
        ids.shape[0], ids.shape[1], ids.data_ptr(), weights.data_ptr(), inputs.data_ptr(), output.data_ptr()))
    # Retain the raw-pointer owners until CPUInfer reports completion.
    return inputs, ids, weights, output


def profile_decode(bank, width, output):
    """Profile one-token CPU math, cached GPU execution and a cold weight copy."""
    import torch

    generator = torch.Generator(device="cuda").manual_seed(17)
    hidden = torch.randn((1, width), device="cuda", dtype=torch.bfloat16, generator=generator)
    host = hidden.cpu()
    ids = torch.zeros((1, 1), dtype=torch.long)
    weights = torch.ones((1, 1), dtype=torch.float32)
    result = torch.empty_like(host)
    parts = projections(bank, 0)
    device = torch.cuda.current_stream()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def gpu_sample(function):
        start.record(device)
        value = function()
        end.record(device)
        end.synchronize()
        return start.elapsed_time(end) / 1000, value

    cpu, gpu, transfer = [], [], []
    for proj in parts:
        proj.cache_expert()
    for index in range(13):
        started = perf_counter_ns()
        bank.cpu_infer.submit(bank.moe.forward(
            1, 1, ids.data_ptr(), weights.data_ptr(), host.data_ptr(), result.data_ptr()))
        bank.cpu_infer.sync()
        elapsed = (perf_counter_ns() - started) / 1e9
        gpu_elapsed, actual = gpu_sample(lambda: expert_forward(bank, 0, hidden))
        if not bool(torch.isfinite(result).all()) or not bool(torch.isfinite(actual).all()):
            raise ValueError("Non-finite DALI expert calibration")
        if index:
            cpu.append(elapsed)
            gpu.append(gpu_elapsed)
    for proj in parts:
        proj.evict_cache()

    def copy():
        for proj in parts:
            proj.prefetch_data()

    for index in range(13):
        elapsed, _ = gpu_sample(copy)
        for proj in parts:
            proj.prefetch_reset()
        if index:
            transfer.append(elapsed)
    values = dict(cpu_seconds=median(cpu), gpu_seconds=median(gpu), transfer_seconds=median(transfer))
    atomic_json(output / "decode-costs.json", dict(**values, cpu_samples=cpu, gpu_samples=gpu,
                                                 transfer_samples=transfer))
    return (0.0, values["cpu_seconds"]), (0.0, values["gpu_seconds"]), values["transfer_seconds"]


class DaliDecode:
    """Reuse the real Gate, CPUInfer and Marlin experts for single-token decode."""

    def __init__(self, model, chat, output):
        import torch
        from expert_cpugpu import KExpertsCPUGPU

        self.torch = torch
        self.model = model
        self.expert_class = KExpertsCPUGPU
        self.original_forward = KExpertsCPUGPU.forward
        self.banks = tuple(layer.mlp.experts.generate_experts for layer in model.model.layers[1:])
        self.cache = chat.cache_manager
        self.prefetcher = chat.prefetcher
        self.copy_stream = self.prefetcher.prefetch_stream
        self.prediction_stream = torch.cuda.Stream()
        self.zero_index = torch.zeros(1, dtype=torch.long, device="cuda")
        self.cpu_cost, self.gpu_cost, self.transfer_cost = profile_decode(
            self.banks[9], model.config.hidden_size, output)

    @contextmanager
    def request(self, verify):
        self.calls = self.step = self.layer = 0
        self.stats = Counter()
        self.prefetched = {}
        self.verify = verify
        hook = self.model.register_forward_pre_hook(self.before_model)
        try:
            runtime = self

            def forward(bank, hidden, ids, weights):
                if runtime.calls == 1:
                    return runtime.original_forward(bank, hidden, ids, weights)
                return runtime.forward(bank, hidden, ids, weights)

            with patch.object(self.expert_class, "forward", forward):
                yield
            if self.layer or self.prefetched or self.step != self.calls - 1:
                raise ValueError("Incomplete DALI token, layer or prefetch lifetime")
            if self.stats["cpu_experts"] + self.stats["gpu_experts"] != self.step * len(self.banks) * 6:
                raise ValueError("DALI changed the true number of selected experts")
            if verify and self.stats["serial_checks"] != self.step * len(self.banks):
                raise ValueError("Incomplete DALI serial reference verification")
        finally:
            hook.remove()

    def before_model(self, _model, _args):
        self.calls += 1
        if self.calls == 2:
            if self.prefetcher.pending_prefetch or self.prefetcher.current_layer or self.cache.layer_id:
                raise ValueError("DALI prefill left unfinished layer state")
            self.resident = [set(row) for row in self.cache.exp_on_gpu.tolist()]
            self.cache_events = [{} for _ in self.banks]
            self.workloads = [Counter() for _ in self.banks]

    def copy(self, bank, expert):
        with self.torch.cuda.stream(self.copy_stream):
            for proj in projections(bank, expert):
                proj.prefetch_data()
            return self.copy_stream.record_event()

    def wait(self, bank, expert, event, *, cached=False):
        if event is None:
            return
        stream = self.torch.cuda.current_stream()
        stream.wait_event(event)
        for proj in projections(bank, expert):
            weights = (proj.marlin_q_w_cache, proj.marlin_s_cache) if cached else (
                proj.marlin_q_w_gpu, proj.marlin_s_gpu)
            for weight in weights:
                weight.record_stream(stream)

    def predict(self, hidden):
        if self.layer + 1 == len(self.banks):
            return None
        self.prediction_stream.wait_stream(self.torch.cuda.current_stream())
        with self.torch.cuda.stream(self.prediction_stream):
            hidden.record_stream(self.prediction_stream)
            features = hidden + self.prefetcher.res_mat_list[self.layer]
            ids, weights, _ = self.prefetcher.gate_list[self.layer + 1](features.unsqueeze(1))
            # Each of the six predicted experts serves one token at batch 1.
            rank = weights[0].argsort(descending=True, stable=True)[:self.prefetcher.topk]
            return ids[0].index_select(0, rank)

    def prefetch(self, forecast):
        if forecast is not None:
            target = self.layer + 1
            with self.torch.cuda.stream(self.prediction_stream):
                candidates = forecast.tolist()
            for expert in candidates:
                if expert not in self.resident[target]:
                    self.prefetched[expert] = self.copy(self.banks[target], expert)
                    self.stats["prefetch_copies"] += 1

    def update_cache(self, bank, experts):
        counts = self.workloads[self.layer]
        counts.update(experts)
        if (self.step + 1) % self.cache.w_size:
            return
        resident, events = self.resident[self.layer], self.cache_events[self.layer]
        with self.torch.cuda.stream(self.copy_stream):
            for victim, expert in cache_replacements(resident, counts, self.cache.update_size):
                for proj in projections(bank, victim):
                    proj.evict_cache()
                for proj in projections(bank, expert):
                    proj.cache_expert()
                resident.remove(victim)
                resident.add(expert)
                events.pop(victim, None)
                events[expert] = self.copy_stream.record_event()
                self.stats["cache_copies"] += 1
        counts.clear()

    def gpu_forward(self, bank, hidden, weights, ranks, gpu, copies):
        result = self.torch.zeros_like(hidden)
        resident, events = self.resident[self.layer], self.cache_events[self.layer]
        for expert in gpu:
            if expert in resident:
                self.wait(bank, expert, events.get(expert), cached=True)
            else:
                self.wait(bank, expert, copies.get(expert))
            index = ranks[expert]
            value = expert_forward(bank, expert, hidden) * weights[:, index:index + 1]
            result.index_add_(0, self.zero_index, value)
        return result

    def forward(self, bank, hidden, ids, weights):
        torch = self.torch
        if bank is not self.banks[self.layer] or hidden.shape[0] != 1 or ids.shape != (1, 6):
            raise ValueError("DALI expects the original layer order and one true Top-6")
        experts = ids[0].tolist()
        if len(set(experts)) != 6 or any(not 0 <= expert < bank.expert_num for expert in experts):
            raise ValueError("Invalid native DALI expert IDs")
        ranks = {expert: index for index, expert in enumerate(experts)}
        weights = weights.to(hidden.dtype)
        resident, events = self.resident[self.layer], self.cache_events[self.layer]
        previous, self.prefetched = self.prefetched, {}
        ready = {expert for expert in experts
                 if expert in resident and (expert not in events or events[expert].query())}
        ready.update(expert for expert in experts if expert in previous and previous[expert].query())
        cpu, gpu = greedy_assignment(dict.fromkeys(experts, 1), self.cpu_cost,
                                     self.gpu_cost, self.transfer_cost, ready)
        copies = {}
        self.stats["cpu_experts"] += len(cpu)
        self.stats["gpu_experts"] += len(gpu)
        for expert in gpu:
            if expert in resident:
                self.stats["gpu_cache_hits"] += 1
            elif expert in previous:
                copies[expert] = previous[expert]
                self.stats["prefetch_used"] += 1
                self.stats["prefetch_ready"] += expert in ready
            else:
                copies[expert] = self.copy(bank, expert)
                self.stats["demand_copies"] += 1
        self.stats["prefetch_unused"] += sum(expert not in copies for expert in previous)

        job = None
        if cpu:
            cpu_ids = torch.tensor([[expert if expert in cpu else 2048 for expert in experts]], dtype=torch.long)
            job = submit_cpu(bank, hidden, cpu_ids, weights)
        try:
            forecast = self.predict(hidden)
            result = self.gpu_forward(bank, hidden, weights, ranks, gpu, copies)
            self.prefetch(forecast)
        finally:
            if job is not None:
                bank.cpu_infer.sync()
        if job is not None:
            result += job[-1].to(hidden.device, non_blocking=True)

        for expert in previous:
            if expert not in copies:
                for proj in projections(bank, expert):
                    proj.prefetch_reset()
        if self.verify:
            cpu_value = bank.forward_cpu(hidden, cpu_ids, weights) if cpu else None
            serial = self.gpu_forward(bank, hidden, weights, ranks, gpu, {})
            if cpu_value is not None:
                serial += cpu_value
            if not torch.equal(result, serial):
                raise ValueError(f"DALI overlapped output differs from serial for layer {self.layer + 1}")
            self.stats["serial_checks"] += 1

        self.update_cache(bank, experts)
        self.layer += 1
        if self.layer == len(self.banks):
            self.layer = 0
            self.step += 1
        return result
