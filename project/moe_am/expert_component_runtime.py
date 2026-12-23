"""Run identical BF16 expert math through the four component settings."""

from contextlib import ExitStack
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from .deepseek_grouped_13g import rebind


class DynamicSlots:
    def __init__(self, torch, slot_type, cache, shapes):
        self.torch, self.slot_type = torch, slot_type
        self.slots, self.transfer = cache.slots, cache.transfer_stream
        self.compute = torch.cuda.current_stream(cache.device)
        self.shapes = shapes
        self.elements = sum(shape.numel() for shape in shapes)
        self.calls = 0

    def __call__(self, index):
        torch = self.torch
        with torch.cuda.stream(self.transfer):
            storage = torch.empty(self.elements, dtype=torch.bfloat16, device=self.transfer.device)
            # Allocation-stream ordering covers the H2D write. Reclamation
            # also needs to wait for previously submitted reads on the model stream.
            storage.record_stream(self.compute)
        self.slots[index] = self.slot_type(self.shapes, storage)
        self.calls += 1
        return storage.data_ptr()


def make_cache(torch, native):
    from finemoe.runtime.expert_cache import DecodeWorkspace, ExpertCache, ExpertSlot

    class Slot(ExpertSlot):
        # Use the same batched/eager prefill, including expert batches of size one.
        compute = ExpertSlot.eager

    initialize = _derive(ExpertCache.__init__, (
        ('def __init__(self, host_weights, capacity, device):',
         'def __init__(self, host_weights, capacity, device, dynamic):'),
        ('self.storage = torch.empty(self.capacity, sum(shape.numel() for shape in shapes),',
         'self.storage = torch.empty(0 if dynamic else self.capacity, sum(shape.numel() for shape in shapes),'),
        ('self.slots = [ExpertSlot(shapes, row) for row in self.storage]',
         'self.slots = [None] * self.capacity if dynamic else [ExpertSlot(shapes, row) for row in self.storage]'),
        ('[slot.storage.data_ptr() for slot in self.slots]',
         '[0 if slot is None else slot.storage.data_ptr() for slot in self.slots]'),
    ), ExpertSlot=Slot)

    class Cache(ExpertCache):
        def __init__(self, host_weights, capacity, device, method):
            self.method = method
            self.use_graphs = method in ('graph', 'full')
            initialize(self, host_weights, capacity, device, method == 'dynamic')
            self.allocator = None
            if method == 'dynamic':
                shapes = [weight.shape for weight in next(iter(self.host_weights.values()))]
                self.allocator = DynamicSlots(torch, Slot, self, shapes)
                native.set_slot_allocator(self._native, self.allocator)

        @torch.inference_mode()
        def warmup_graphs(self):
            if self.use_graphs:
                super().warmup_graphs()
            else:
                shape = next(iter(self.host_weights.values()))[0].shape
                prototype = self.storage.new_empty(()).expand(shape)
                self.workspace = DecodeWorkspace(SimpleNamespace(weights=(prototype,)))
                ws = self.workspace
                native.configure(self._native, [0] * self.capacity, ws.input.data_ptr(), ws.weight.data_ptr(),
                                 ws.accumulator.data_ptr(), ws.input.numel() * ws.input.element_size(), ws)

        def clear(self):
            super().clear()
            if self.allocator is not None:
                self.slots[:] = [None] * self.capacity

        @torch.inference_mode()
        def compute_layer(self, ranked_keys, hidden, weights, layer):
            if self.method == 'full':
                return super().compute_routed(ranked_keys, hidden, weights, layer.graph, layer.graph_output)

            native_cache = self._native
            stream = torch.cuda.current_stream(self.device).cuda_stream
            native.start_routed(native_cache, hidden.data_ptr(), stream)
            ranked = [(rank, self._indices[key]) for rank, key in ranked_keys]
            mask = sum(1 << (expert % 64) for _, expert in ranked)
            pointer, stride = weights.data_ptr(), weights.stride(0) * weights.element_size()
            workspace = self.workspace
            for i, (rank, expert) in enumerate(ranked):
                following = ranked[i + 1][1] if i + 1 < len(ranked) else None
                index, _ = native.prepare_prefill(native_cache, expert, following, stream, mask)
                try:
                    if i == 0:
                        if self.use_graphs:
                            layer.graph.replay()
                            shared = layer.graph_output
                        else:
                            shared = layer.shared(layer.graph_input)
                    native.wait_prefill(native_cache, index, stream)
                    native.set_routed_weight(native_cache, pointer + stride * rank, stream)
                    slot = self.slots[index]
                    if self.use_graphs:
                        slot.graph.replay()
                    else:
                        workspace.run(slot.weights)
                finally:
                    native.release(native_cache, index, stream)
            return workspace.accumulator.clone(), shared

    return Cache


def initialize(model, cfg, torch, native, lifetime):
    from . import finemoe_residual_runtime as residual
    from .deepseek_wildchat_ablation_runtime import demand_engine
    from .finemoe_prefill_overlap import optimized_forward

    cache_type = make_cache(torch, native)
    original_warmup = residual.ResidualLayer.warmup

    def warm_layer(layer):
        cache = layer.engine.cache
        if cache.use_graphs:
            original_warmup(layer)
        else:
            layer.graph_input = cache.storage.new_zeros((1, layer.engine.model.config.hidden_size))

    def edit_forward(original, edits, **bindings):
        return _derive(original, (*edits, (
            '    self.engine.predictor.advance(self.engine.iteration, self.index)\n', '',
        ), (
            'routed, shared = cache.compute_routed(ordered, flat, weights[0].to(flat.dtype),\n'
            '                                              self.graph, self.graph_output)',
            'routed, shared = cache.compute_layer(ordered, flat, weights[0].to(flat.dtype), self)',
        )), **bindings)

    build_forward = rebind(optimized_forward, _derive=edit_forward)
    forward = build_forward(residual.author.DeepSeekMoE.forward, torch, native, gather=True, overlap=True)
    lifetime.enter_context(patch.object(residual.ResidualLayer, 'forward', forward))
    lifetime.enter_context(patch.object(residual.ResidualLayer, 'warmup', warm_layer))
    initializer = rebind(residual.FineMoEResidual._initialize,
                         ExpertCache=partial(cache_type, method='full'))
    with patch.object(residual.FineMoEResidual, '_initialize', initializer):
        engine = demand_engine(model, cfg, native)
    lifetime.callback(engine.close)
    host_weights = engine.cache.host_weights
    layers = tuple(block.mlp for block in model.model.layers[1:])

    def select(method):
        if engine.cache.method != method:
            engine.cache.synchronize()
            for layer in layers:
                layer.graph = layer.graph_input = layer.graph_output = None
            engine.cache = None
            torch.cuda.empty_cache()
            engine.cache = cache_type(host_weights, cfg['expert_slots'], 'cuda:0', method)
            engine.cache.warmup_graphs()
            for layer in layers:
                layer.warmup()
            native.set_timing_nodes(engine.cache._native, cfg['timing_nodes'])
        cache = engine.cache
        if (cache.capacity, cache.weight_bytes, bool(cache.allocator), cache.use_graphs) != (
                cfg['expert_slots'], cfg['expert_slot_bytes'], method == 'dynamic', method in ('graph', 'full')):
            raise ValueError('Unexpected component mode or byte budget')
        cache.clear()
        return cache

    return engine, select


def capture_decode(engine, measure, row, maximum):
    from hashlib import sha256

    outputs = []

    def snapshot(_layer, _args, value):
        if engine.phase == 'decode':
            outputs.append(value.detach().clone())

    with ExitStack() as stack:
        for block in engine.model.model.layers[1:]:
            stack.callback(block.mlp.register_forward_hook(snapshot).remove)
        item = measure(engine, row, maximum)
    if len(outputs) != item['decode_steps'] * 26:
        raise ValueError('Incomplete real decode MoE branch audit')
    if outputs:
        payload = engine.torch.stack(outputs).cpu().contiguous().view(engine.torch.uint8).numpy().tobytes()
    else:
        payload = b''
    return item, sha256(payload).hexdigest()
