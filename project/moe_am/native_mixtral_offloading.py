"""DeepSeek BF16 frontend for the released Mixtral Offloading demand cache."""

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from vendor.mixtral_offloading.expert_cache import ExpertCache


UPSTREAM_COMMIT = 'ce545188b804238f0b23a59fc45e6a8f8b390c40'
BUFFER_COUNT = 4
EXPERT_BYTES = 17_301_504


class PackedExpert(nn.Module):
    """Expose the DeepSeek gate/up and down weights as one swappable storage."""

    def __init__(self, hidden_size, intermediate_size, device):
        super().__init__()
        split = 2 * intermediate_size * hidden_size
        weights = torch.empty(3 * intermediate_size * hidden_size, device=device, dtype=torch.bfloat16)
        self.storage = weights.untyped_storage()
        self.gate_up = weights[:split].view(2 * intermediate_size, hidden_size)
        self.down = weights[split:].view(hidden_size, intermediate_size)

    def forward(self, hidden):
        gate, up = F.linear(hidden, self.gate_up).chunk(2, dim=-1)
        return F.linear(F.silu(gate) * up, self.down)


class DemandCache(ExpertCache):
    """Count successful exchanges while leaving author scheduling intact."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.swaps = 0
        self.host_arenas = []

    def add_host_slots(self, count):
        if not count:
            return
        # Fixed-size views keep the author's slots while avoiding a separate
        # rounded pinned allocation for each 16.5 MiB expert.
        arena = torch.empty(count * self.module_size, dtype=torch.uint8, device='cpu', pin_memory=True)
        self.host_arenas.append(arena)
        storage = arena.untyped_storage()
        for offset in range(0, len(storage), self.module_size):
            self.offloaded_storages.append(storage[offset:offset + self.module_size])
            self.offloaded_infos.append(None)

    def _swap(self, info_to_load, info_to_evict):
        expert = super()._swap(info_to_load, info_to_evict)
        self.swaps += 1
        return expert


class DeepSeekDemandLayer(nn.Module):
    def __init__(self, original, layer, cache, observe=None):
        super().__init__()
        self.gate = original.gate
        self.shared = original.shared_experts
        self.num_experts = original.config.n_routed_experts
        self.layer = layer
        self.cache = cache
        self.observe = observe
        self.register_buffer('single_row', torch.zeros(1, dtype=torch.long), persistent=False)

    def _active_experts(self, ids):
        for (_, expert_id), expert in self.cache.load_experts(
            *((self.layer, expert_id) for expert_id in ids), unordered=True
        ):
            yield expert_id, expert

    def forward(self, hidden):
        _, weights, selected = self.gate(hidden)
        flat = hidden.reshape(-1, hidden.shape[-1])
        contributions = {}
        if flat.shape[0] == 1:
            ids = selected[0].tolist()
            if self.observe is not None:
                self.observe(self.layer, ids)
            ranks = {expert_id: rank for rank, expert_id in enumerate(ids)}
            active = sorted(ranks)
            for expert_id, expert in self._active_experts(active):
                rank = ranks[expert_id]
                contributions[expert_id] = self.single_row, expert(flat) * weights[:, rank:rank + 1]
        else:
            active = selected.unique(sorted=True).tolist()
            mask = F.one_hot(selected, num_classes=self.num_experts).permute(2, 1, 0)
            for expert_id, expert in self._active_experts(active):
                rank, token = torch.where(mask[expert_id])
                contributions[expert_id] = token, expert(flat[token]) * weights[token, rank, None]

        # Evaluate cache hits first and reduce in the native DeepSeek expert-ID
        # order. Moving BF16 additions would also change the next layer's Gate.
        routed = torch.zeros_like(flat)
        for expert_id in active:
            token, value = contributions[expert_id]
            routed.index_add_(0, token, value.to(flat.dtype))
        return routed.view_as(hidden) + self.shared(hidden)


class DeepSeekMixtralOffloading:
    """Keep one resident expert set per layer and share four exchange buffers."""

    @torch.no_grad()
    def __init__(self, model, config, *, observe=None, check=lambda: None):
        self.model = model
        self.device = torch.device('cuda:0')
        cfg = model.config
        layers = model.model.layers[cfg.first_k_dense_replace:]
        routed_layers, experts = len(layers), cfg.n_routed_experts
        hidden, intermediate = cfg.hidden_size, cfg.moe_intermediate_size
        slots = config['slots_per_layer']
        if (routed_layers, experts, hidden, intermediate, cfg.hidden_act) != (26, 64, 2048, 1408, 'silu'):
            raise ValueError('Expected the frozen BF16 DeepSeek-V2-Lite expert layout')
        if type(slots) is not int or not 1 <= slots <= experts:
            raise ValueError('Invalid resident expert slots per MoE layer')

        self.cache = DemandCache(partial(PackedExpert, hidden, intermediate, self.device),
                                 main_size=routed_layers * slots, offload_size=0, buffer_size=BUFFER_COUNT)
        self.slots_per_layer = slots
        staging = PackedExpert(hidden, intermediate, 'cpu')
        for physical, layer in enumerate(layers, cfg.first_k_dense_replace):
            check()
            original = layer.mlp
            gate_up, down = original.experts.gate_up_proj, original.experts.down_proj
            if (gate_up.shape != (experts, 2 * intermediate, hidden)
                    or down.shape != (experts, hidden, intermediate)
                    or any(t.device.type != 'cpu' or t.dtype != torch.bfloat16 for t in (gate_up, down))):
                raise ValueError(f'Unexpected routed weights for DeepSeek layer {physical}')
            self.cache.add_host_slots(experts - slots)
            for expert_id in range(experts):
                staging.gate_up.copy_(gate_up[expert_id])
                staging.down.copy_(down[expert_id])
                self.cache.add_expert_storage((physical, expert_id), staging.storage, eviction_group=physical,
                                              offload=expert_id < experts - slots)
            layer.mlp = DeepSeekDemandLayer(original, physical, self.cache, observe)
            del original, gate_up, down

        if self.cache.module_size != EXPERT_BYTES or len(self.cache.registered_experts) != routed_layers * experts:
            raise ValueError('The author cache did not register the complete BF16 expert inventory')
        model.to(self.device).eval()
        torch.cuda.synchronize(self.device)
        check()

    def begin_request(self):
        # Like the author implementation, keep the LRU warm across requests.
        if self.cache.active:
            raise RuntimeError('The previous request still owns the exchange buffers')

    def end_request(self):
        if self.cache.active:
            raise RuntimeError('An expert iterator did not release the exchange buffers')

    def receipt(self):
        return dict(author_commit=UPSTREAM_COMMIT, slots_per_layer=self.slots_per_layer,
                    resident_slots=len(self.cache.main_modules), temporary_slots=len(self.cache.device_expert_buffers),
                    cpu_slots=len(self.cache.offloaded_storages), expert_bytes=self.cache.module_size,
                    cache_hits=sum(group.hits for group in self.cache.group_infos.values()),
                    cache_misses=sum(group.misses for group in self.cache.group_infos.values()),
                    swaps=self.cache.swaps, demand_prefetch_copies=0,
                    h2d_bytes=self.cache.swaps * self.cache.module_size,
                    d2h_bytes=self.cache.swaps * self.cache.module_size)

    def close(self):
        torch.cuda.synchronize(self.device)
