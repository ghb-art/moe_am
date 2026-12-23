"""DALI model bindings. Keep the upstream forward, scheduler, prediction and replacement policy."""
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from .aligned_dali_source import bindings
from .common import digest


@dataclass(frozen=True)
class Layout:
    """One aligned GPU allocation per slot, mapped onto v4 projection shapes."""
    shapes: tuple
    total_bytes: int
    scale_dtype: object
    gu_qw_shape: tuple

    @classmethod
    def from_weights(cls, weights, dtype):
        shapes = []
        cursor = 0
        for w in weights:
            if not w.is_contiguous() or not w.is_pinned() or w.device.type != 'cpu':
                raise ValueError('DALI requires contiguous, pinned host projections')
            shapes.append((cursor, w.nbytes, w.dtype, tuple(w.shape)))
            cursor += (w.nbytes + 255) // 256 * 256
        if len(weights) not in (3, 6):
            raise ValueError('Expected three BF16 matrices or three Marlin weight/scale pairs')
        return cls(tuple(shapes), cursor, dtype, shapes[0][-1])

    def views(self, storage):
        return tuple(storage[start:start+size].view(dtype).view(shape)
                     for start, size, dtype, shape in self.shapes)

    def make_1d_views(self, storage):
        parts = self.views(storage)
        if len(parts) == 6:
            return parts[:2], parts[2:4], parts[4:], None
        return *parts, None

    def make_batched_views(self, storage):
        return tuple(zip(*(self.make_1d_views(row) for row in storage.unbind(0)), strict=True))


def _matrices(bank, expert, deep):
    if not deep:
        return tuple(t[expert] for t in bank.owners)
    return tuple(t for projs in (bank.gate_projs, bank.up_projs, bank.down_projs)
                 for t in (projs[expert].marlin_q_w, projs[expert].marlin_s))


def bind_pool(api, bank, layer, experts, deep, layout):
    import numpy as np
    import torch

    class Pool(api.pool):
        def h2d(self, storage, eid):
            address = storage.data_ptr()
            if address not in self.destinations:
                self.destinations[address] = layout.views(storage)
            for dest, source in zip(self.destinations[address], self.host_packed[eid], strict=True):
                dest.copy_(source, non_blocking=True)

    pool = Pool()
    pool.destinations = {}
    pool.device, pool.layout, pool.scale_dtype = 'cuda', layout, layout.scale_dtype
    pool.layer_id, pool.expert_num, pool.cache_size = layer, experts, 0
    pool.layer_compute_done_event = torch.cuda.Event()
    pool.expert_to_slot = np.full(experts, -1, dtype=np.int32)
    pool.cached_mask_np = np.zeros(experts, dtype=np.uint8)
    pool.host_packed = tuple(_matrices(bank, eid, deep) for eid in range(experts))
    if any(Layout.from_weights(w, layout.scale_dtype) != layout for w in pool.host_packed):
        raise ValueError(f'Inconsistent routed matrix layout at MoE layer {layer}')
    api.rt.layer_pools[layer] = pool
    return pool


def _marlin_project(x, pair, projection):
    import KTransformersOps
    import torch.nn.functional as F

    qw, scales = pair
    if projection.in_features != x.shape[1]:
        x = F.pad(x, (0, projection.in_features - x.shape[1]))
    value = KTransformersOps.gptq_marlin_gemm(
        x, qw, scales.to(x.dtype), projection.g_idx, projection.sort_indices,
        projection.workspace.scratch, projection.num_bits, x.shape[0],
        projection.n, x.shape[-1], projection.is_k_full)
    return value[:, :projection.orin_out_features]


def bind_operator(api, bank, layer, pool, top_k, deep):
    import numpy as np
    import torch
    import torch.nn.functional as F

    op = api.expert()
    op.pool, op.layer_id, op.expert_num = pool, layer, pool.expert_num
    op.cpu_infer, op.moe = bank.cpu_infer, bank.moe
    op.out_device, op.act_dtype = 'cuda', torch.bfloat16
    op.num_bits = 4 if deep else 16
    op._has_cpp_moe_batch, op._is_silu = False, True
    op._cpu_mask_np = np.zeros(pool.expert_num, dtype=np.bool_)
    op._cpu_lut_host = torch.zeros(pool.expert_num, dtype=torch.bool, device='cpu', pin_memory=True)
    op.config = SimpleNamespace(hidden_size=2048, num_experts_per_tok=top_k,
                                moe_intermediate_size=bank.config.moe_intermediate_size if deep else 512)
    if deep:
        # Every routed projection of a given kind shares geometry and empty GPTQ
        # indexes. The owning expert bank keeps the v4 Marlin scratch alive.
        gate, up, down = (p[0] for p in (bank.gate_projs, bank.up_projs, bank.down_projs))
        for projections in (bank.gate_projs, bank.up_projs, bank.down_projs):
            for p in projections:
                if p.g_idx.numel() or p.sort_indices.numel() or p.has_bias or p.num_bits != 4:
                    raise ValueError('Unsupported routed INT4 layout')

        def mlp(x, weight, g, u, d, _unused, _rt):
            h = F.silu(_marlin_project(x, g, gate)).mul_(_marlin_project(x, u, up))
            return _marlin_project(h.contiguous(), d, down).mul_(weight)
    else:
        def mlp(x, weight, g, u, d, _unused, _rt):
            return F.linear(F.silu(F.linear(x, g)).mul_(F.linear(x, u)), d).mul_(weight)
    op._run_expert_mlp = mlp
    return op


def configure_policy(api, gates, residual, experts, top_k, slots):
    import numpy as np

    layers = len(gates)
    rt, pf = api.rt, api.prefetch
    if len(residual) != layers - 1 or any(tuple(w.shape) != (experts, 2048) for w in gates):
        raise ValueError('DALI gate or residual geometry differs from the routed-layer layout')
    rt.config.cache_expert_num = slots
    cfg = SimpleNamespace(num_hidden_layers=layers, num_experts=experts)
    api.cache.set_attr(SimpleNamespace(config=cfg), cache_expert_num=slots,
                       w_size=rt.config.w_size, update_size=rt.config.u_size)
    pf.moe_layers, pf.expert_num_per_layer, pf.num_experts_per_tok = layers, experts, top_k
    pf.gate_weights = list(gates)
    pf.hidden_size, pf.topk = 2048, rt.config.prefetch_num
    pf.res_vec_list = [vec.reshape(2048) for vec in residual]
    pf.prev_workload_np = [np.zeros(experts, dtype=np.float32) for _ in gates]
    pf.have_set_attr = True
    pf.reset_sequence()


def quality(native, predicted, layers, top_k, steps, offset):
    """Full-width predictions before cache filtering, separate from upstream DMA counters."""
    import numpy as np

    targets = layers - 1
    if len(native) != steps * layers or len(predicted) != steps * targets:
        raise ValueError('Incomplete DALI forecast coverage')
    if not steps:
        return digest([]), []
    actual = np.asarray(native).reshape(steps, layers, top_k)
    preds = np.asarray(predicted).reshape(steps, targets, top_k)
    hits = (preds[..., None] == actual[:, 1:, None, :]).any(axis=-1).sum(axis=-1)
    rows = [dict(layer=offset+i+1, first_hits=int(hits[0, i]), main_hits=int(hits[1:, i].sum()),
                 main_exact=int((hits[1:, i] == top_k).sum())) for i in range(targets)]
    return digest(actual.tolist()), rows


class Pipeline:
    def __init__(self, model, banks, gates, residual, experts, top_k, slots, offset, guard):
        import torch

        self.model, self.banks, self.offset, self.top_k = model, banks, offset, top_k
        self.api = bindings(torch)
        configure_policy(self.api, gates, residual, experts, top_k, slots)
        deep = offset == 1
        layout = Layout.from_weights(_matrices(banks[0], 0, deep), torch.bfloat16)
        self.api.rt.ensure_cuda_initialized(layout, 2048)
        self.operators = []
        for layer, bank in enumerate(banks):
            guard()
            pool = bind_pool(self.api, bank, layer, experts, deep, layout)
            self.operators.append(bind_operator(self.api, bank, layer, pool, top_k, deep))
        guard()
        self.profile = self.api.warm_up(self.operators[0], model_tag='deepseek-v4' if deep else 'qwen36-bf16',
                                        save=False)
        self.profile['trans_ms'] = self.api.solver.trans_time
        self.profile['expert_bytes'] = layout.total_bytes
        guard()

    def forward(self, bank, hidden, ids, weights, shared=None):
        layer = self.layer
        if self.banks[layer] is not bank or hidden.ndim != 2 or ids.shape != (len(hidden), self.top_k):
            raise ValueError(f'DALI routing geometry/order changed at MoE layer {layer}')
        op = self.operators[layer]
        result = op.forward(hidden, ids.long(), weights, shared_experts_fn=shared,
                            seq_len_in_step=len(hidden))
        if self.calls > 1:
            self.native.append(ids[0])
            if layer + 1 < len(self.banks):
                self.predicted.append(self.api.prefetch._last_full_pred_topk[layer+1])
        self.layer = (layer + 1) % len(self.banks)
        return result

    @contextmanager
    def request(self, index):
        import torch

        self.calls, self.layer, self.native, self.predicted = 0, 0, [], []
        self.decode_start = None
        self.api.rt.reset_stats()
        self.api.prefetch.reset_state()
        self.api.cache.init_cache(seed=1234 + index)

        def begin(_model, _inputs):
            if self.layer:
                raise ValueError('Partial DALI MoE pass at token boundary')
            self.calls += 1
            if self.calls == 2:
                self.decode_start = perf_counter_ns()

        def dispatch(block, hidden_states):
            ids, weights, _ = block.gate(hidden_states)
            hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
            shared = None
            if block.config.n_shared_experts is not None:
                def shared():
                    return block.shared_experts(hidden_states).reshape_as(hidden)
            out = self.forward(block.experts.generate_experts, hidden, ids, weights, shared=shared)
            return out.reshape_as(hidden_states)

        handle = self.model.register_forward_pre_hook(begin)
        try:
            if self.offset:
                with patch.object(type(self.model.model.layers[1].mlp), 'forward', dispatch):
                    yield
            else:
                yield
        finally:
            handle.remove()
            torch.cuda.synchronize()

    def quality(self, steps):
        import torch

        rt = self.api.rt
        if self.calls != steps+1 or self.layer or rt.active_prefetches or rt.sched_calls != self.calls * len(self.banks):
            raise ValueError('Incomplete DALI execution')
        native = torch.stack(self.native).cpu().numpy() if self.native else []
        return quality(native, self.predicted, len(self.banks), self.top_k, steps, self.offset)

    def counters(self):
        rt, pf = self.api.rt, self.api.prefetch
        return dict(prefetch=pf.get_stats(), cache=self.api.cache.get_stats(),
                    cpu=rt.total_cpu_experts_assigned, gpu=rt.total_gpu_experts_assigned,
                    gpu_cached=rt.total_gpu_cached_assigned, gpu_prefetched=rt.total_gpu_prefetched_assigned,
                    gpu_misses=rt.total_gpu_miss_assigned, h2d_swaps=rt.total_cache_h2d_swaps,
                    d2d_swaps=rt.total_cache_d2d_swaps, decode_dma_hits=pf.pf_activated_hits,
                    decode_dma_gpu_used=pf.pf_gpu_used_hits)
