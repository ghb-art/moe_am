"""Model-independent execution of Fate's released per-layer routing and cache code."""

from collections import Counter
from functools import partial
from types import MethodType, SimpleNamespace

from .aligned_fate_vendor import offload_slots


def widths(layers, experts, quantized_slots, first_bf16=False):
    """Allocate the first four routed layers then floor-divide, as in memory_cost.py."""
    if layers <= 4 or experts < 1 or quantized_slots < 0:
        raise ValueError('Invalid expert layout')
    # Qwen layer 0 is already charged to fixed GPU storage.
    slots = min(layers * experts, quantized_slots + int(first_bf16) * experts)
    return offload_slots('qwen' if first_bf16 else 'deepseek', layers, experts, slots)


def ordered_expert(base, torch, counters):
    """Fence each transfer at dequantization, retaining the author's post-compute reload."""
    class Expert(base):
        ready = None

        def load_weights(self, is_now=False, nbit=None):
            super().load_weights(is_now=is_now, nbit=nbit)
            bits = self.quan_bit if nbit is None else nbit
            counters[f'copies_int{bits}'] += 1
            if not is_now and self.prefetch_stream is not None:
                self.ready = self.prefetch_stream.record_event()

        def dequan_experts(self):
            if self.ready is not None:
                stream = torch.cuda.current_stream()
                stream.wait_event(self.ready)
                for part in (self.gate, self.up, self.down):
                    part['W_q'].record_stream(stream)
                    part['scale_zero'].record_stream(stream)
                self.ready = None
            super().dequan_experts()

        def clear(self):
            self.ready = None
            super().clear()

    return Expert


def pack_experts(layer_idx, master, cfg, vendor, expert_type, stream):
    experts = []
    for index, (gate_up, down) in enumerate(zip(master.gate_up_proj, master.down_proj, strict=True)):
        expert = expert_type(cfg, layer_idx, False, stream)
        expert.idx = index
        gate, up = gate_up.detach().chunk(2, dim=0)
        if expert.quan_bit == 0:
            # The public Qwen MLP special-cases physical layer 0.
            expert.gate, expert.up, expert.down = gate, up, down.detach()
        else:
            for name, tensor in (('gate_cpu', gate), ('up_cpu', up), ('down_cpu', down.detach())):
                setattr(expert, name, {bits: expert.pin_weights(vendor.quantize(tensor, bits))
                                       for bits in (2, 4)})
        experts.append(expert)
    if len(experts) != cfg.num_experts:
        raise ValueError('Fate expert count differs from the checkpoint')
    return experts


class Layer:
    """Bridge the target model's native gate and shared paths to one Fate MoE block."""
    def __init__(self, torch, cfg, index, mlp, experts, vendor, counters):
        self.config, self.layer_idx, self.experts = cfg, index, experts
        self.top_k = self.num_experts_per_tok = cfg.num_experts_per_tok
        self.num_experts = cfg.num_experts
        self.gate = mlp.gate
        self.vendor, self.counters = vendor, counters
        self.load_weights = MethodType(vendor.load_weights, self)
        self.post_comp = MethodType(vendor.post_comp, self)
        self.next_layer = None
        self.prediction = None
        self.target = SimpleNamespace(mlp=self)
        if cfg.family == 'deepseek':
            self.shared_experts = mlp.shared_experts
            # MoEGate.forward(pred=True) reads these fields from the target layer.
            self.weight = self.gate.weight
            self.predictor = SimpleNamespace(config=cfg, next_gate_cpu=partial(vendor.predict, self))
        else:
            self.shared_expert = mlp.shared_expert
            self.shared_expert_gate = mlp.shared_expert_gate
            self.predictor = SimpleNamespace(
                config=cfg, mlp=SimpleNamespace(top_k=self.top_k),
                next_gate_cpu=partial(torch.nn.functional.linear, weight=self.gate.weight))
            self.predictor.predict = MethodType(vendor.predict, self.predictor)

    def populate(self, width):
        self.num_in_mem = width
        self.arc_cache = self.vendor.ARC_Cache(width)
        for expert in self.experts[:width]:
            if expert.quan_bit:
                expert.load_weights(is_now=True)

    def forecast(self, hidden):
        if self.num_in_mem == self.num_experts:
            return
        if self.prediction is not None:
            raise RuntimeError('Duplicate prediction for a Fate layer')
        self.prediction = self.vendor.forecast(self.predictor, hidden, self.target)
        self.counters['forecast_calls'] += 1
        self.counters['candidate_ids'] += len(self.prediction)

    def __call__(self, hidden_states):
        if hidden_states.ndim != 3 or hidden_states.shape[0] != 1:
            raise ValueError('Fate requires a single sequence [1, length, hidden]')
        if self.next_layer is not None:
            self.next_layer.forecast(hidden_states)
        predicted, self.prediction = self.prediction, None
        if self.num_in_mem < self.num_experts and predicted is None:
            raise RuntimeError('Missing previous-layer Fate prediction')
        return self.vendor.route(self, hidden_states, predicted)


def install(torch, vendor, cfg, blocks, masters, guard):
    """Install only on the worker's private model, retaining native attention and gates."""
    counters = Counter()
    stream = torch.cuda.Stream()
    expert = ordered_expert(vendor.expert, torch, counters)
    layers = {}
    for index, block in blocks.items():
        guard()
        packed = pack_experts(index, masters.pop(index), cfg, vendor, expert, stream)
        layers[index] = Layer(torch, cfg, index, block.mlp, packed, vendor, counters)
        block.mlp.forward = layers[index]
    for idx, layer in layers.items():
        layer.next_layer = layers.get(idx + 1)
    return layers, counters
