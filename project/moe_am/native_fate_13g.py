"""Fate's released ARC, quantizer and expert computation on the DeepSeek-V2 MLA stack."""

import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from threading import Event
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from transformers.activations import ACT2FN

from expert_ARC_cache import ARC_Cache
from quantizer import dequantize, quantize

from . import native_author_workload as workload


PREFILL_INT2_RATIO = 0.3  # Fate's published configuration default


def expert_class(author_path):
    # Import the expert class without initializing Fate's original MHA model.
    path = Path(author_path) / 'models/DeepSeekMoE/modeling_deepseek.py'
    tree = ast.parse(path.read_text())
    expert, = (node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == 'DeepseekMLP')
    scope = dict(nn=nn, torch=torch, ACT2FN=ACT2FN, F=F, dequantize=dequantize)
    exec(compile(ast.Module(body=[expert], type_ignores=[]), str(path), 'exec'), scope)
    return scope['DeepseekMLP']


def decode_candidates(probabilities, limit):
    scores = probabilities.flatten().float()
    above = scores > torch.quantile(scores, .75)
    keys = scores.argsort(descending=True, stable=True)
    return keys[above[keys]][:limit].tolist()


def layer_slots(slots):
    slots = min(26 * 64, slots)
    if slots < 3 * 64 + 23 * 6:
        raise ValueError('Fate shallow-resident layout and six-deep-slot minimum do not fit')
    deep, extra = divmod(slots - 3 * 64, 23)
    return [64] * 3 + [deep + (i < extra) for i in range(23)]


class FateLayer(nn.Module):
    def __init__(self, original, physical, engine, runtime_options, vendor):
        super().__init__()
        self.engine, self.physical = engine, physical
        self.gate, self.shared = original.gate, original.shared_experts
        self.host = []
        self.route = vendor(runtime_options, physical, False, engine.copy_stream)
        for gate_up, down in zip(original.experts.gate_up_proj, original.experts.down_proj, strict=True):
            gate, up = gate_up.detach().chunk(2, dim=0)
            self.host.append({bits: tuple(self.route.pin_weights(quantize(w.detach(), bits))
                                         for w in (gate, up, down)) for bits in (2, 4)})
        self.cpu_gate = self.gate.weight.detach().contiguous()
        self.cache = {}
        self.pending = None

    def copy(self, expert, bits):
        return tuple(self.route.load_from_cpu(tensor) for tensor in self.host[expert][bits])

    def initialize(self, slots):
        self.arc = ARC_Cache(slots)
        self.cache = {i: self.copy(i, 4) for i in range(slots)}

    def compute(self, hidden, packed):
        self.route.gate, self.route.up, self.route.down = packed
        stream = torch.cuda.current_stream()
        for item in packed:
            item['W_q'].record_stream(stream)
            item['scale_zero'].record_stream(stream)
        try:
            self.route.dequan_experts()
            return self.route(hidden)
        finally:
            self.route.clear()

    def forecast(self, hidden, prefill):
        if self.arc.max_size == 64:
            return
        stream = torch.cuda.current_stream()
        dest = torch.empty_like(hidden, device='cpu', pin_memory=True)
        ready = torch.cuda.Event()
        with torch.cuda.stream(self.engine.input_stream):
            self.engine.input_stream.wait_stream(stream)
            dest.copy_(hidden, non_blocking=True)
            hidden.record_stream(self.engine.input_stream)
            ready.record()
        obsolete = Event()
        resident = set(self.cache)

        def predict_and_transfer():
            if obsolete.is_set():
                return {}, None
            ready.synchronize()
            with torch.no_grad():
                scores = F.linear(dest, self.cpu_gate).softmax(-1)
                if prefill:
                    counts = Counter(scores.topk(6, dim=-1).indices.flatten().tolist())
                    order = sorted(counts, key=lambda e: (-counts[e], e))
                    low_precision, used = set(), 0
                    for expert in reversed(order):
                        if used + counts[expert] > sum(counts.values()) * PREFILL_INT2_RATIO:
                            break
                        low_precision.add(expert)
                        used += counts[expert]
                else:
                    order = decode_candidates(scores, self.engine.limit)
                    low_precision = set()
                staged = {}
                with torch.cuda.stream(self.engine.copy_stream):
                    for expert in order:
                        if obsolete.is_set():
                            break
                        if expert not in resident:
                            bits = 2 if expert in low_precision else 4
                            staged[expert] = (bits, self.copy(expert, bits))
                    if not staged:
                        return {}, None
                    event = torch.cuda.Event()
                    event.record()
                return staged, event

        future = self.engine.pool.submit(predict_and_transfer)
        self.pending = future, obsolete

    def arrivals(self):
        if self.pending is None:
            return {}
        future, obsolete = self.pending
        self.pending = None
        if not future.done():
            obsolete.set()
            if not future.cancel():
                self.engine.retired.add(future)
            return {}
        staged, event = future.result()
        if event is not None:
            torch.cuda.current_stream().wait_event(event)
        self.engine.prefetch_copies += len(staged)
        return staged

    def forward(self, hidden):
        next_layer = self.engine.layers[self.physical] if self.physical < 26 else None
        if next_layer is not None:
            next_layer.forecast(hidden, self.engine.prefill)
        _, scores, picked = self.gate(hidden)
        flat = hidden.reshape(-1, hidden.shape[-1])
        ids = picked.flatten().tolist()
        staged = self.arrivals()
        counts = Counter(ids)
        selected = list(dict.fromkeys(ids))
        previous = self.cache
        self.arc.update_list(selected)
        resident = set(self.arc.T1) | set(self.arc.T2)
        self.cache = {e: weights for e, weights in previous.items() if e in resident}
        # Already transferred experts execute first, followed by true misses in workload order.
        ranked = sorted(selected, key=lambda e: (e not in staged and e not in previous, -counts[e], e))
        routed = torch.zeros_like(flat)
        top_k = picked.shape[-1]
        for expert in ranked:
            packed = previous.get(expert)
            bits = 4
            if packed is None:
                if expert in staged:
                    bits, packed = staged[expert]
                else:
                    bits = 2 if self.engine.prefill else 4
                    packed = self.copy(expert, bits)
            location = (picked.flatten() == expert).nonzero(as_tuple=True)[0]
            tokens = location // top_k
            result = self.compute(flat.index_select(0, tokens), packed)
            weight = scores.flatten().index_select(0, location).unsqueeze(1)
            routed.index_add_(0, tokens, (result * weight).to(flat.dtype))
            if expert in resident:
                self.cache[expert] = packed if bits == 4 else self.copy(expert, 4)
        return (routed + self.shared(flat)).view_as(hidden)


def profile(model, layer):
    x = torch.zeros((1, 1, model.config.hidden_size), dtype=torch.bfloat16, device='cuda:0')
    position = torch.zeros((1, 1), dtype=torch.long, device='cuda:0')
    rotary = model.model.rotary_emb(x, position)
    attention = model.model.layers[layer.physical].self_attn
    packed = layer.cache[0]

    def elapsed(op):
        results = []
        op()
        for _ in range(9):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            op()
            end.record()
            end.synchronize()
            results.append(start.elapsed_time(end))
        return median(results)

    values = dict(expert_ms=elapsed(lambda: layer.compute(x[0], packed)),
                  attention_ms=elapsed(lambda: attention(x, position_embeddings=rotary, attention_mask=None)),
                  gate_ms=elapsed(lambda: layer.gate(x)),
                  copy_ms=elapsed(lambda: layer.copy(0, 4)))
    values['budget_ms'] = 6 * values['expert_ms'] + values['attention_ms'] + values['gate_ms']
    return min(16, int(values['budget_ms'] / values['copy_ms'])), values


class DeepSeekFate:
    @torch.no_grad()
    def __init__(self, model, config):
        self.model = model
        self.copy_stream, self.input_stream = torch.cuda.Stream(), torch.cuda.Stream()
        options = SimpleNamespace(device='cuda:0', quan_map=[0] + [4] * 26,
                                  hidden_act=model.config.hidden_act)
        self.layers = []
        self.prefetch_copies = 0
        vendor = expert_class(config['author_path'])
        for index, block in enumerate(model.model.layers[1:], 1):
            block.mlp = FateLayer(block.mlp, index, self, options, vendor)
            self.layers.append(block.mlp)
        model.to('cuda:0').eval()
        example = self.layers[0].host[0][4]
        expert_bytes = sum(part[key].numel() * part[key].element_size()
                           for part in example for key in ('W_q', 'scale_zero'))
        available = config['allocator_bytes'] - torch.cuda.memory_reserved() - 1_750_000_000
        self.slots = layer_slots(available // expert_bytes)
        for layer, slots in zip(self.layers, self.slots, strict=True):
            layer.initialize(slots)
        self.limit, self.profile = profile(model, self.layers[3])
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='fate-gate')
        self.hooks = (model.get_input_embeddings().register_forward_hook(self.iteration),
                      model.model.layers[0].post_attention_layernorm.register_forward_hook(self.first_forecast))

    def iteration(self, _module, _args, _output):
        self.prefill, self.first = self.first, False
        for future in tuple(self.retired):
            if future.done():
                self.retired.remove(future)
                future.result()

    def first_forecast(self, _module, _args, hidden):
        self.layers[0].forecast(hidden, self.prefill)

    def begin_request(self):
        self.first = True
        self.retired = set()

    def end_request(self):
        for layer in self.layers:
            if layer.pending is not None:
                future, expired = layer.pending
                expired.set()
                if not future.cancel():
                    self.retired.add(future)
            layer.pending = None
        for future in self.retired:
            future.result()
        self.retired.clear()
        torch.cuda.synchronize()

    def receipt(self):
        return dict(cache_slots=self.slots, decode_limit=self.limit, profile=self.profile,
                    prefetched_weights_consumed_by_layer=self.prefetch_copies,
                    cache_expert_bits=4, prefill_low_workload_bits=2,
                    prefill_int2_ratio=PREFILL_INT2_RATIO, percentile=.75)

    def close(self):
        self.pool.shutdown(wait=True)
        for hook in self.hooks:
            hook.remove()


if __name__ == '__main__':
    workload.run(workload.parser(__doc__).parse_args(), DeepSeekFate)
