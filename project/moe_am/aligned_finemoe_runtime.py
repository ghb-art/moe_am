"""Single-device FineMoE. Imported only after checking the upstream tree and extension."""

from dataclasses import replace
from hashlib import sha256
from threading import Lock

import torch
from torch import nn

from finemoe import FineMoEConfig, MoE, OffloadEngine
from finemoe.memory import ExpertMapStore, ExpertTracer
from finemoe.models.sparse_qwen import OffloadedQwenMoeBlock
from finemoe.runtime.cuda_predictor import CudaMapPredictor
from finemoe.runtime.expert_cache import ExpertCache
from finemoe.runtime.placement import DeviceContext
from finemoe.runtime.predictor import MapPredictor

from .aligned_finemoe import DISTANCE, HISTORY_GENERATION, MAP_CAPACITY
from .common import digest


class DeepSeekBlock(OffloadedQwenMoeBlock):
    """Keep native DeepSeek gate scaling and the ungated shared MLP."""

    def __init__(self, original, layer_id, engine):
        nn.Module.__init__(self)
        self.gate, self.shared_expert = original.gate, original.shared_experts
        self.num_experts, self.top_k = self.gate.num_experts, self.gate.top_k
        self.layer_id, self.engine = layer_id, engine
        self._router_graph = self._shared_graph = None

    def _shared_eager(self, hidden):
        return self.shared_expert(hidden)

    def _route_eager(self, hidden):
        logits, weights, ids = self.gate(hidden)
        probs = logits.softmax(-1, dtype=torch.float32)
        if hidden.shape[0] == 1:
            self.engine.gpu_predictor.record(self.layer_id, probs, ids)
            if getattr(self.engine, 'fp32_routing', False) is True:
                if weights.dtype != torch.float32 or weights.stride(-1) != 1:
                    raise ValueError('Expected native FP32 DeepSeek routing weights')
            else:
                # The separate legacy runner uses the unmodified two-byte dispatcher.
                weights = weights.to(torch.bfloat16)
        return logits, probs, weights, ids

    def forward(self, hidden_states):
        if hidden_states.shape[:2] == (1, 1):
            return super().forward(hidden_states)
        # DeepSeek's prefill uses FP32 gate coefficients and casts after multiplication.
        batch, length, width = hidden_states.shape
        flat = hidden_states.reshape(-1, width)
        self.engine.advance(self.layer_id)
        _, probs, weights, ids = self._route_eager(flat)
        self.engine.observe(self.layer_id, probs.view(batch, length, -1), ids.view(batch, length, -1))
        result = torch.zeros_like(flat)
        order = ids.flatten().argsort(stable=True)
        tokens = order // self.top_k
        coeff = weights.flatten().index_select(0, order).unsqueeze(-1)
        counts = torch.bincount(ids.flatten(), minlength=self.num_experts).tolist()
        active = [(idx, count) for idx, count in enumerate(counts) if count]
        offset = 0
        for i, (expert, count) in enumerate(active):
            token = tokens[offset:offset + count]
            next_key = (self.layer_id, active[i + 1][0]) if i + 1 < len(active) else None
            value = self.engine.cache.compute((self.layer_id, expert), flat.index_select(0, token), next_key)
            result.index_add_(0, token, (value * coeff[offset:offset + count]).to(flat.dtype))
            offset += count
        return (result + self._shared_eager(flat)).view_as(hidden_states)


def pack_layer(experts, layout, guard):
    """Interleave gate/up and down exactly once. ExpertCache reuses these pinned views."""
    weights = (experts.gate_up_proj.detach(), experts.down_proj.detach())
    if any(w.device.type != 'cpu' or w.dtype != torch.bfloat16 or w.shape[0] != layout.experts
           or not w.is_contiguous() for w in weights):
        raise ValueError('Expected contiguous BF16 checkpoint expert masters')
    shapes = [w.shape[1:] for w in weights]
    sizes = [shape.numel() for shape in shapes]
    if sum(sizes) * 2 != layout.expert_bytes or sum(layout.chunks) != layout.experts:
        raise ValueError('Incompatible expert layout')
    start = 0
    for count in layout.chunks:
        guard()
        group = torch.empty((count, sum(sizes)), dtype=torch.bfloat16, pin_memory=True)
        for target, source in zip(group.split(sizes, dim=1), weights, strict=True):
            # Fault in cold checkpoint pages in short slices under the I/O cap.
            # The pinned slab and the native cache still see the same contiguous rows.
            step = max(1, (32 << 20) // (target.shape[1] * target.element_size()))
            for offset in range(0, count, step):
                guard()
                length = min(count - offset, step)
                view = source.narrow(0, start + offset, length)
                target.narrow(0, offset, length).copy_(view.view(length, -1))
        for row in group:
            yield tuple(part.view(shape) for part, shape in zip(row.split(sizes), shapes, strict=True))
        start += count


class SingleDeviceEngine(OffloadEngine):
    """Use the release request, iteration, observation and prediction implementations."""

    def __init__(self, model, layers, layout, guard, family, phase=None):
        self.device = torch.device('cuda:0')
        self.devices = (self.device,)
        self.qwen_graphs = family == 'qwen' and phase is not None
        if phase is None:
            # Preserve the original fixed-slot contract of the separate C4 runner.
            self.options = FineMoEConfig(devices=self.devices, cache_size=layout.slots,
                                         store_capacity=MAP_CAPACITY, prefetch_distance=DISTANCE,
                                         collect_maps=True, eval_mode='online', trace_capacity=1)
        else:
            from .wc_finemoe_policy import RATIO, RESERVE, TRACE_CAPACITY
            self.options = FineMoEConfig(devices=self.devices, store_capacity=MAP_CAPACITY,
                                         prefetch_distance=DISTANCE, eval_mode=phase,
                                         collect_maps=phase == 'online', trace_capacity=TRACE_CAPACITY)
            if (self.options.cache_size is not None or self.options.device_memory_ratio != RATIO
                    or self.options.reserve_bytes != RESERVE):
                raise ValueError('Unexpected FineMoE memory defaults')
        self.model = model
        self._request_lock = Lock()
        self._active = self._graphs_ready = self._closed = self._gpu_iteration = False
        self._iteration = -1
        self._request_done = {self.device: torch.cuda.Event()}
        self._request_recorded = False
        self.num_layers, self.num_experts, self.top_k = layout.layers, layout.experts, layout.top_k
        self.layer_devices = (self.device,) * self.num_layers
        self.contexts = {self.device: DeviceContext(self, self.device)}
        hidden = model.get_input_embeddings().weight.shape[1]
        if len(layers) != self.num_layers or hidden != 2048:
            raise ValueError('Unexpected MoE layer count or hidden width')
        self.expert_map_store = ExpertMapStore(MAP_CAPACITY, self.num_layers, self.num_experts, hidden, DISTANCE)
        self.expert_tracer = ExpertTracer(self.num_layers, self.num_experts, self.expert_map_store,
                                          self.options.trace_capacity)

        block = DeepSeekBlock if family == 'deepseek' else OffloadedQwenMoeBlock
        self.blocks, weights = [], {}
        for idx, layer in enumerate(layers):
            for expert, views in enumerate(pack_layer(layer.mlp.experts, layout, guard)):
                weights[idx, expert] = views
            layer.mlp = block(layer.mlp, idx, self)
            if (layer.mlp.num_experts, layer.mlp.top_k) != (self.num_experts, self.top_k):
                raise ValueError('Native gate topology differs from the selected layout')
            self.blocks.append(layer.mlp)
        if family == 'deepseek':
            model.to(self.device)
        model.requires_grad_(False).eval()
        model.config.output_router_logits = False
        slots = self.options.cache_size
        if slots is None:
            from .wc_finemoe_policy import cache_plan
            guard()
            free, total = torch.cuda.mem_get_info(self.device)
            self.cache_plan = cache_plan(layout, cuda_free=free, cuda_total=total,
                                         nvml_used=guard.latest['used_bytes'],
                                         allocator_reserved=torch.cuda.memory_reserved(self.device))
            slots = self.cache_plan['expert_slots']
        self.fp32_routing = family == 'deepseek' and phase is not None
        cache_type = ExpertCache
        if self.fp32_routing:
            from .wc_finemoe_deepseek import cache_module
            cache_type = cache_module().ExpertCache
        self.cache = cache_type(weights, slots, self.device)
        if self.cache.capacity != slots or self.cache.weight_bytes != slots * layout.expert_bytes:
            raise ValueError('FineMoE cache does not match the requested slot budget')
        self.caches = {self.device: self.cache}
        self.contexts[self.device].cache = self.cache
        if self.qwen_graphs:
            from .wc_finemoe_qwen import attach_graph_layers
            attach_graph_layers(self)
            model.eval()
        self.gpu_predictor = None
        self.predictor = MapPredictor(self.expert_map_store, self.cache, self.top_k, self.options)
        self._hooks = [model.register_forward_pre_hook(self._before_forward, with_kwargs=True),
                       model.get_input_embeddings().register_forward_hook(self._embedding_hook)]

    def warmup(self):
        if self._graphs_ready or self._active or self._closed:
            raise RuntimeError('Expected a fresh FineMoE engine')
        if self.qwen_graphs:
            return super().warmup()
        self.predictor.drain()
        self.gpu_predictor = CudaMapPredictor(self)
        self.cache.warmup_graphs()
        if self.fp32_routing and self.cache.workspace.weight.dtype != torch.float32:
            raise RuntimeError('Invalid DeepSeek graph coefficient buffer')
        for block in self.blocks:
            block.warmup_graphs(self.cache._capture_stream)
        self.cache.synchronize()
        self._graphs_ready = True


class CheckpointMoE(MoE):
    def __init__(self, engine):
        self.engine, self.model, self.options = engine, engine.model, engine.options


def build(context, layout, *, phase=None):
    from transformers import AutoTokenizer

    if torch.cuda.device_count() != 1:
        raise RuntimeError('FineMoE requires the guarded single visible GPU')
    torch.set_num_threads(1)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    available = torch.cuda.get_device_properties(0).total_memory
    if available < layout.allocator:
        raise RuntimeError('Insufficient device memory for this allocator limit')
    torch.cuda.set_per_process_memory_fraction(layout.allocator / available, 0)
    if phase is not None:
        from .wc_finemoe_hf import verify_runtime
        verify_runtime(context.family)
    if context.family == 'qwen':
        if phase is None:
            from .qwen36_grouped_runtime import load_model
        else:
            from .wc_finemoe_qwen import load_checkpoint as load_model
        model, modules, tokenizer, _ = load_model(context.model_path, context.guard)
        del modules
        if phase is not None:
            from .wc_finemoe_qwen import text_model
            model = text_model(model)
            layers, cfg = model.model.layers, model.config
        else:
            layers, cfg = model.model.language_model.layers, model.config.text_config
    else:
        from .native_author_workload import load_deepseek

        model = load_deepseek(context.model_path)
        if phase is not None:
            from .wc_finemoe_deepseek import verify_attention
            verify_attention(model)
        tokenizer = AutoTokenizer.from_pretrained(context.model_path, local_files_only=True,
                                                  trust_remote_code=False)
        layers, cfg = model.model.layers[1:], model.config
    engine = SingleDeviceEngine(model, layers, layout, context.guard, context.family, phase)
    owner = CheckpointMoE(engine)
    owner.history_pad_id = tokenizer.eos_token_id if phase is not None else None
    return owner, tokenizer, cfg.max_position_embeddings


def generate(owner, ids, maximum, guard, *, history=False):
    from contextlib import nullcontext
    from transformers import GenerationConfig
    from .adapters import reset_request_state
    if (getattr(owner.engine, 'qwen_graphs', False) is True
            or getattr(owner.engine, 'fp32_routing', False) is True):
        from .wc_finemoe_hf import hf_request
    else:
        from .wc_timing import hf_request

    guard()
    device = owner.engine.device
    original = owner.model.generation_config
    eos = original.eos_token_id
    stop_ids = eos if isinstance(eos, (tuple, list)) else [eos]
    calls = 0
    prior_iteration = owner.engine._iteration
    if not history:
        stats = owner.engine.cache.stats
        before_hits, before_misses = stats.hits, stats.misses

    def boundary(_model, _args):
        nonlocal calls
        calls += 1
        guard()

    hook = owner.model.register_forward_pre_hook(boundary, prepend=True)
    try:
        with (nullcontext() if history else hf_request()) as request:
            if not history:
                reset_request_state(owner.model)
            inputs = torch.tensor([ids], dtype=torch.long, device=device)
            mask = torch.ones_like(inputs)
            if history and owner.history_pad_id is not None:
                output = owner.generate(inputs, attention_mask=mask, max_new_tokens=maximum,
                                        min_new_tokens=maximum, do_sample=False, pad_token_id=owner.history_pad_id)
            else:
                config = GenerationConfig(max_new_tokens=maximum, min_new_tokens=maximum if history else 0,
                                          do_sample=False, num_beams=1,
                                          use_cache=True, disable_compile=True, bos_token_id=original.bos_token_id,
                                          eos_token_id=eos, pad_token_id=(original.pad_token_id
                                              if original.pad_token_id is not None else stop_ids[0]))
                output = owner.generate(inputs, attention_mask=mask, generation_config=config)
            owner.engine.cache.synchronize()
            generated = output[0, len(ids):].tolist()
    finally:
        hook.remove()
    guard()
    if (calls != len(generated) or owner.engine._iteration - prior_iteration != calls
            or not 1 <= calls <= maximum or (history and calls != maximum)):
        raise ValueError('FineMoE forward count or output length mismatch')
    durations = {} if history else request.finish(generated)
    if not history:
        stats = owner.engine.cache.stats
        hits, misses = stats.hits - before_hits, stats.misses - before_misses
        if min(hits, misses) < 0:
            raise RuntimeError('FineMoE cache counters reset during a request')
        durations.update(expert_hits=hits, expert_misses=misses,
                         expert_hit_rate=hits / (hits + misses) if hits + misses else None)
    return dict(generated_ids=generated, model_input_sha256=digest(ids), decode_steps=calls - 1,
                stop_reason='eos' if generated[-1] in stop_ids else 'max_new_tokens' if calls == maximum else 'other',
                **durations)


def collect(owner, history, guard):
    """Collect only history, freeze the store, and discard all calibration cache state."""
    engine = owner.engine
    for ids in history:
        generate(owner, ids, HISTORY_GENERATION, guard, history=True)
    engine.predictor.drain()
    store = engine.expert_map_store
    expected = min(MAP_CAPACITY, sum(len(ids) + HISTORY_GENERATION - 1 for ids in history))
    if engine.predictor.dropped_updates or store.data_size != expected or not expected:
        raise RuntimeError('FineMoE did not collect all history updates')
    set_offline(owner)
    engine.gpu_predictor.refresh()
    engine.cache.synchronize()
    engine.cache.clear()
    if engine.cache.stats.hits or engine.cache.stats.misses:
        raise RuntimeError('History cache stats survived the evaluation boundary')
    return snapshot(engine)


def set_offline(owner):
    engine = owner.engine
    offline = replace(engine.options, collect_maps=False, eval_mode='offline')
    owner.options = engine.options = engine.predictor.options = offline


def snapshot(engine):
    store = engine.expert_map_store
    h = sha256()
    for tensor in (store.store_embed, store.store_traj):
        h.update(memoryview(tensor[:store.data_size].numpy()).cast('B'))
    return dict(map_sha256=h.hexdigest(), map_size=store.data_size, map_version=store._version,
                dropped_updates=engine.predictor.dropped_updates)


def load_maps(owner, directory, manifest):
    """Match demo.eval: import before graph capture and verify the payload after import."""
    engine = owner.engine
    if engine.expert_map_store.data_size or engine.gpu_predictor is not None:
        raise RuntimeError('Only a fresh FineMoE engine can load offline maps')
    set_offline(owner)
    engine.expert_map_store.import_store_data(directory / 'maps')
    frozen = snapshot(engine)
    if any(frozen[key] != manifest[key] for key in ('map_sha256', 'map_size', 'dropped_updates')):
        raise RuntimeError('The loaded FineMoE map differs from the verified archive')
    return frozen


def verify_offline(engine, frozen, steps, *, inspect_routes=False):
    gpu = engine.gpu_predictor
    if (engine.options.collect_maps or engine.options.eval_mode != 'offline' or engine.predictor.dropped_updates
            or engine.expert_map_store._version != frozen['map_version'] or gpu.version != frozen['map_version']
            or gpu.size != frozen['map_size']):
        raise RuntimeError('Offline map data or scheduler settings changed')
    if steps and not (gpu.active and engine._gpu_iteration and engine.predictor._external_scheduler):
        raise RuntimeError('Single token decode bypassed CudaMapPredictor')
    if inspect_routes:
        if (getattr(engine, 'qwen_graphs', False) and engine.graph_positions.source is None):
            raise RuntimeError('Qwen single-token decode did not stage SDPA graph positions')
        for layer in range(engine.num_layers - DISTANCE):
            metadata = gpu.metadata[layer].tolist()[engine.top_k:]
            if not all(0 <= index < gpu.size for index in metadata[::2]):
                raise RuntimeError('CUDA prediction returned no valid historical map')
