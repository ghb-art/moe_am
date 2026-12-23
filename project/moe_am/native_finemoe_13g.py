"""DeepSeek MLA frontend for FineMoE's released map and expert-cache runtime."""

import torch
from torch import nn

from finemoe.memory import ExpertMapStore, ExpertTracer
from finemoe.runtime.config import FineMoEConfig
from finemoe.runtime.expert_cache import ExpertCache
from finemoe.runtime.predictor import MapPredictor

from . import native_author_workload as workload


class DeepSeekMoE(nn.Module):
    """Only model layout and the native DeepSeek routing formula live here."""

    def __init__(self, original, index, engine):
        super().__init__()
        self.gate = original.gate
        self.shared = original.shared_experts
        self.index = index
        self.engine = engine
        self.top_k = original.config.num_experts_per_tok
        self.graph = None

    @torch.inference_mode()
    def warmup(self):
        cache = self.engine.cache
        self.graph_input = cache.storage.new_zeros((1, self.engine.model.config.hidden_size))
        stream = cache._capture_stream
        stream.wait_stream(torch.cuda.current_stream(cache.device))
        with torch.cuda.stream(stream):
            self.shared(self.graph_input)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.graph_output = self.shared(self.graph_input)
        self.graph = graph

    def forward(self, hidden):
        b, n, h = hidden.shape
        flat = hidden.reshape(-1, h)
        self.engine.predictor.advance(self.engine.iteration, self.index)
        logits, weights, selected = self.gate(hidden)
        probabilities = logits.softmax(-1, dtype=torch.float32)
        self.engine.observe(self.index, probabilities.view(b, n, -1), selected.view(b, n, -1))
        cache = self.engine.cache
        if len(flat) == 1:
            ids = selected[0].tolist()
            ordered = [(rank, (self.index, ids[rank]))
                       for rank in sorted(range(len(ids)), key=ids.__getitem__)]
            self.graph_input.copy_(flat)
            routed, shared = cache.compute_routed(ordered, flat, weights[0].to(flat.dtype),
                                                  self.graph, self.graph_output)
        else:
            routed = torch.zeros_like(flat)
            flat_ids = selected.flatten()
            for expert in sorted(set(flat_ids.tolist())):
                occurrence = (flat_ids == expert).nonzero(as_tuple=True)[0]
                token = occurrence // self.top_k
                value = cache.compute((self.index, expert), flat.index_select(0, token))
                coeff = weights.flatten().index_select(0, occurrence).unsqueeze(1)
                routed.index_add_(0, token, (value * coeff).to(flat.dtype))
            shared = self.shared(flat)
        return (routed + shared).view(b, n, h)


class DeepSeekFineMoE:
    """Use the public asynchronous map scheduler for the DeepSeek frontend."""

    def __init__(self, model, config):
        self.model = model
        self.options = FineMoEConfig(devices=['cuda:0'], store_capacity=1000, prefetch_distance=3,
                                     collect_maps=True, eval_mode='online')
        self.iteration = -1
        self.first = self.prefill = True
        self.maps = ExpertMapStore(1000, 26, 64, model.config.hidden_size, 3)
        self.tracer = ExpertTracer(26, 64, self.maps, self.options.trace_capacity)
        weights = {}
        layers = []
        for physical, layer in enumerate(model.model.layers[1:], 1):
            original = layer.mlp
            index = physical - 1
            for expert_id, (gate_up, down) in enumerate(zip(original.experts.gate_up_proj,
                                                           original.experts.down_proj, strict=True)):
                packed = torch.empty(gate_up.numel() + down.numel(),
                                     dtype=torch.bfloat16, device='cpu', pin_memory=True)
                gate_view = packed[:gate_up.numel()].view(gate_up.shape).copy_(gate_up.detach())
                down_view = packed[gate_up.numel():].view(down.shape).copy_(down.detach())
                weights[index, expert_id] = gate_view, down_view
            layer.mlp = DeepSeekMoE(original, index, self)
            layers.append(layer.mlp)
            del original, gate_up, down
        if len(weights) != 26 * 64:
            raise ValueError('Unexpected routed weights for the fixed DeepSeek checkpoint')
        model.to('cuda:0').eval()
        expert_bytes = sum(t.numel() * t.element_size() for t in weights[0, 0])
        budget = config['allocator_bytes'] - torch.cuda.memory_reserved() - self.options.reserve_bytes
        slots = min(budget // expert_bytes, len(weights))
        self.cache = ExpertCache(weights, slots, 'cuda:0')
        self.cache.warmup_graphs()
        for layer in layers:
            layer.warmup()
        self.predictor = MapPredictor(self.maps, self.cache, 6, self.options)
        self.hook = model.get_input_embeddings().register_forward_hook(self.begin_iteration)

    def begin_iteration(self, _module, _args, embedding):
        self.iteration += 1
        self.prefill, self.first = self.first, False
        self.trajectory = []
        self.embeddings = embedding[:, -1].detach()
        mask = torch.ones(embedding.shape[:2], dtype=torch.bool, device=embedding.device)
        self.tracer.begin_iteration(embedding.detach(), mask, self.prefill)
        self.predictor.advance(self.iteration, -1)
        if self.prefill:
            self.cache.reset_probabilities(1.0 / 64)
            self.prompt_embeddings = embedding[mask].detach()
        else:
            self.predictor.publish(self.iteration, 'semantic', self.embeddings)

    def observe(self, layer, probabilities, selected):
        self.tracer.observe(layer, probabilities.detach(), selected.detach())
        self.trajectory.append(probabilities.detach())
        if not self.prefill and layer + self.options.prefetch_distance < 26:
            self.predictor.publish(self.iteration, 'trajectory',
                                   lambda: torch.stack([row[:, -1] for row in self.trajectory], dim=1))
        if layer == 25:
            if self.prefill:
                maps = torch.stack(self.trajectory, dim=2).flatten(0, 1)
                self.predictor.publish(self.iteration, 'update', maps, self.prompt_embeddings)
            else:
                maps = torch.stack([row[:, -1] for row in self.trajectory], dim=1)
                self.predictor.publish(self.iteration, 'update', maps, self.embeddings)

    def begin_request(self):
        self.first = True
        self.tracer.start_request(1)
        self.cache.synchronize()

    def end_request(self):
        self.predictor.advance(-1, 26)
        self.predictor.drain()

    def receipt(self):
        return dict(capacity=self.cache.capacity, weight_bytes=self.cache.weight_bytes,
                    map_capacity=1000, distance=3, dropped_updates=self.predictor.dropped_updates,
                    cache_hits=self.cache.stats.hits, cache_misses=self.cache.stats.misses,
                    completed_maps=self.maps.data_size)

    def close(self):
        try:
            self.predictor.close()
            self.cache.synchronize()
        finally:
            self.hook.remove()


if __name__ == '__main__':
    workload.run(workload.parser(__doc__).parse_args(), DeepSeekFineMoE)
