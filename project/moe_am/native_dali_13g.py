"""Independent DALI reconstruction for DeepSeek-V2-Lite, paper algorithms 1–2."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

from . import native_author_workload as workload
from .common import read_json, sha_file


WINDOW = 4
SWAPS = 8
PREFETCH = 4


def assign(counts, resident, costs, transfer_ns):
    """Algorithm 1, splitting distinct active experts between CPU and GPU."""
    tasks = []
    for expert, tokens in counts.items():
        bucket = min(512, 1 << (tokens - 1).bit_length())
        cpu, gpu = costs[bucket]
        gpu += 0 if expert in resident else transfer_ns
        tasks.append((-abs(gpu - cpu), expert, cpu, gpu))
    cpu_work, gpu_work = [], []
    cpu_total = gpu_total = 0
    for _, expert, cpu, gpu in sorted(tasks):
        if gpu_total + gpu <= cpu_total + cpu:
            gpu_total += gpu
            gpu_work.append(expert)
        else:
            cpu_total += cpu
            cpu_work.append(expert)
    return cpu_work, gpu_work


def replacements(resident, scores):
    """Algorithm 2 with a stable expert-ID tie break for batch size one."""
    entering = sorted((e for e, n in scores.items() if e not in resident and n),
                      key=lambda e: (-scores[e], e))
    leaving = sorted(resident, key=lambda e: (scores[e], e))
    return [(source, target) for source, target in zip(leaving[:SWAPS], entering[:SWAPS])
            if scores[target] > scores[source]]


def calibrated_residual(config):
    receipt_path, = map(Path, config['artifacts'])
    receipt = read_json(receipt_path)
    if not receipt['passed']:
        raise ValueError('DALI residual calibration was not sealed')
    root = receipt_path.parent.parent
    total = torch.zeros((26, 2048), dtype=torch.float64)
    tokens = 0
    ids = set()
    evaluate = {row['id'] for row in workload.inputs(config)}
    files = dict(receipt['outputs'])
    for name in sorted(files):
        if not name.endswith('/sum.safetensors'):
            continue
        path = root / name
        source = read_json(path.with_name('complete.json'))
        if (source['request_id'] in evaluate or source['request_id'] in ids or
                sha_file(path) != files[name] or source['sum_sha256'] != files[name]):
            raise ValueError('DALI residual calibration identity or isolation failed')
        total += load_file(path)['sum']
        tokens += source['count']
        ids.add(source['request_id'])
    if len(ids) != 50 or tokens != 3150 or not total.isfinite().all():
        raise ValueError('Expected the sealed 50-request raw Gate-input sums')
    return (total[1:] - total[:-1]).div_(tokens).float(), tokens


def ffn(hidden, weights):
    gate, up = F.linear(hidden, weights[0]).chunk(2, -1)
    return F.linear(F.silu(gate) * up, weights[1])


def profile(weights):
    """Measure DALI's three machine-dependent terms before request timing."""
    gpu_weights = tuple(w.to('cuda:0') for w in weights)
    result = {}
    for n in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
        cpu = torch.zeros((n, weights[0].shape[-1]), dtype=torch.bfloat16)
        gpu = cpu.to('cuda:0')
        ffn(cpu, weights)
        ffn(gpu, gpu_weights)
        torch.cuda.synchronize()
        cpu_times, gpu_times = [], []
        for _ in range(5):
            start = perf_counter_ns()
            ffn(cpu, weights)
            cpu_times.append(perf_counter_ns() - start)
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            ffn(gpu, gpu_weights)
            end.record()
            end.synchronize()
            gpu_times.append(begin.elapsed_time(end) * 1e6)
        result[n] = (median(cpu_times), median(gpu_times))
    transfers = []
    for _ in range(9):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        for target, source in zip(gpu_weights, weights, strict=True):
            target.copy_(source, non_blocking=True)
        end.record()
        end.synchronize()
        transfers.append(begin.elapsed_time(end) * 1e6)
    return result, median(transfers)


class DALILayer(nn.Module):
    def __init__(self, original, index, engine):
        super().__init__()
        self.index, self.engine = index, engine
        self.gate, self.shared = original.gate, original.shared_experts
        self.host = tuple((gate.detach().pin_memory(), down.detach().pin_memory()) for gate, down in
                          zip(original.experts.gate_up_proj, original.experts.down_proj, strict=True))
        self.cache, self.prefetched = {}, {}
        self.scores = Counter()
        self.cache_event = None
        self.steps = 0

    def copy(self, expert):
        return tuple(w.to('cuda:0', non_blocking=True) for w in self.host[expert])

    def prefetch(self, experts):
        with torch.cuda.stream(self.engine.copy_stream):
            for expert in experts:
                if expert in self.cache:
                    continue
                weights = self.copy(expert)
                event = torch.cuda.Event()
                event.record()
                self.prefetched[expert] = (weights, event)

    def maybe_replace(self, counts):
        self.scores.update(counts)
        self.steps += 1
        if self.steps % WINDOW:
            return
        pairs = replacements(self.cache, self.scores)
        self.scores.clear()
        if pairs:
            stream = torch.cuda.current_stream()
            with torch.cuda.stream(self.engine.copy_stream):
                self.engine.copy_stream.wait_stream(stream)
                for removed, added in pairs:
                    weights = self.cache.pop(removed)
                    for dest, src in zip(weights, self.host[added], strict=True):
                        dest.copy_(src, non_blocking=True)
                    self.cache[added] = weights
                self.cache_event = torch.cuda.Event()
                self.cache_event.record()
            self.engine.swaps += len(pairs)

    def forward(self, hidden):
        _, coefficients, picked = self.gate(hidden)
        b, n, h = hidden.shape
        flat = hidden.reshape(-1, h)
        choices = picked.reshape(-1).tolist()
        top_k = self.engine.model.config.num_experts_per_tok
        occurrence = {}
        for rank, expert in enumerate(choices):
            occurrence.setdefault(expert, []).append(rank)
        counts = Counter({expert: len(ranks) for expert, ranks in occurrence.items()})
        cpu, gpu = assign(counts, self.cache.keys() | self.prefetched.keys(),
                          self.engine.costs, self.engine.transfer_ns)
        self.engine.cpu_experts += len(cpu)
        if not self.engine.prefill and self.index < 25:
            next_layer = self.engine.layers[self.index + 1]
            delta = self.engine.delta[self.index].to(hidden.dtype)
            _, values, candidates = next_layer.gate(hidden + delta)
            ranked = candidates.gather(-1, values.argsort(dim=-1, descending=True))[0]
            next_layer.prefetch(ranked[:PREFETCH].tolist())
        matches = {e: torch.tensor(positions, device=flat.device) for e, positions in occurrence.items()}

        def cpu_work(inputs):
            with torch.no_grad():
                return {e: ffn(inputs[[r // top_k for r in occurrence[e]]], self.host[e]) for e in cpu}

        future = self.engine.pool.submit(cpu_work, flat.cpu()) if cpu else None
        stream = torch.cuda.current_stream()
        if self.cache_event is not None:
            stream.wait_event(self.cache_event)
            self.cache_event = None
        outputs = {}
        for e in gpu:
            if e in self.cache:
                weights = self.cache[e]
            elif e in self.prefetched:
                weights, event = self.prefetched[e]
                stream.wait_event(event)
            else:
                with torch.cuda.stream(self.engine.copy_stream):
                    weights = self.copy(e)
                stream.wait_stream(self.engine.copy_stream)
            for weight in weights:
                weight.record_stream(stream)
            outputs[e] = ffn(flat.index_select(0, matches[e] // top_k), weights)
        shared = self.shared(flat)
        if future is not None:
            outputs.update({e: x.to(device=flat.device) for e, x in future.result().items()})
        routed = torch.zeros_like(flat)
        for e, value in sorted(outputs.items()):
            index = matches[e]
            weighted = value * coefficients.flatten().index_select(0, index).unsqueeze(1)
            routed.index_add_(0, index // top_k, weighted.to(flat.dtype))
        self.prefetched.clear()
        if not self.engine.prefill:
            self.maybe_replace(counts)
        return (routed + shared).view(b, n, h)


class DeepSeekDALI:
    def __init__(self, model, config):
        self.model = model
        self.delta, self.calibration_tokens = calibrated_residual(config)
        self.layers = []
        self.cpu_experts = self.swaps = 0
        for index, layer in enumerate(model.model.layers[1:]):
            layer.mlp = DALILayer(layer.mlp, index, self)
            self.layers.append(layer.mlp)
        model.to('cuda:0').eval()
        self.delta = self.delta.to('cuda:0')
        self.copy_stream = torch.cuda.Stream()
        expert = self.layers[0].host[0]
        size = sum(w.numel() * w.element_size() for w in expert)
        usable = config['allocator_bytes'] - torch.cuda.memory_reserved() - 2_000_000_000
        self.slots = min(32, usable // (size * 26))
        if self.slots < SWAPS:
            raise ValueError('DALI cache cannot fit eight replacements per layer under 13 GB')
        for layer in self.layers:
            layer.cache = {e: layer.copy(e) for e in range(self.slots)}
        torch.cuda.synchronize()
        torch.set_num_threads(3)
        self.costs, self.transfer_ns = profile(expert)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='dali-experts')
        self.hook = model.get_input_embeddings().register_forward_hook(self.start_iteration)

    def start_iteration(self, _module, _args, _result):
        self.prefill, self.first = self.first, False

    def begin_request(self):
        self.first = True

    def end_request(self):
        for layer in self.layers:
            layer.prefetched.clear()

    def receipt(self):
        if not self.swaps:
            raise ValueError('DALI workload replacement did not run')
        return dict(cache_slots_per_layer=self.slots, window=WINDOW, replacements_per_window=SWAPS,
                    prefetch_limit=PREFETCH, calibration_tokens=self.calibration_tokens,
                    resident_cpu_experts=self.cpu_experts, cache_swaps=self.swaps,
                    costs_ns=self.costs, transfer_ns=self.transfer_ns,
                    cpu_backend='PyTorch BF16 CPU', gpu_backend='PyTorch BF16 CUDA')

    def close(self):
        self.hook.remove()
        self.pool.shutdown(wait=True)
        torch.cuda.synchronize()


if __name__ == '__main__':
    workload.run(workload.parser(__doc__).parse_args(), DeepSeekDALI)
