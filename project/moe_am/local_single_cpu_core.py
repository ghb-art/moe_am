"""CPU-resident, single-stage local cross-layer prediction prototype.

The model's native forward remains untouched.  An actor may reveal detached
CUDA snapshots in causal order; this module transfers each one to CPU before
projection, exhaustive search and target routing.  Each target owns exactly
one FP32 weight matrix, shared by projection and the CPU native-order Gate.

CPU/GPU rounding is not assumed to match. ``compare_sealed_predictions`` is a
diagnostic for already-sealed events and must never run in the hot path.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .common import check_lease
from .local_single_reference import SingleLocalRequest, SingleSharedLocalIndex


class CpuGateBank:
    """One CPU FP32 Gate matrix per layer; BF16 gamma is kept once."""

    def __init__(self, layers, *, epsilon, top_k, norm_topk_prob=False,
                 routed_scaling_factor=1.0, _adopt_fp32=False):
        import torch
        if not layers or not 0 < float(epsilon) or type(top_k) is not int or top_k < 1:
            raise ValueError('Invalid CPU gate configuration')
        self.device = torch.device('cpu')
        self.layers, self.epsilon, self.top_k = {}, float(epsilon), top_k
        if norm_topk_prob:
            raise ValueError('The fixed native router does not normalize top-k weights')
        self.norm_topk_prob = False
        self.routed_scaling_factor = float(routed_scaling_factor)
        if not self.routed_scaling_factor > 0:
            raise ValueError('Expected positive routed scaling factor')
        for layer, (gamma, weight) in layers.items():
            if type(layer) is not int or layer < 0:
                raise ValueError('Layer must be a physical integer')
            if (not isinstance(gamma, torch.Tensor) or not isinstance(weight, torch.Tensor)
                    or gamma.device.type != 'cpu' or weight.device.type != 'cpu'
                    or gamma.ndim != 1 or weight.ndim != 2 or weight.shape[1] != gamma.numel()
                    or weight.shape[0] < top_k or gamma.dtype != torch.bfloat16
                    or weight.dtype not in (torch.bfloat16, torch.float32)):
                raise ValueError('Expected CPU BF16 gamma and BF16/FP32 expert matrix')
            # Original BF16 values convert exactly to FP32. No BF16 matrix is
            # retained by this owner and no per-request matrix is constructed.
            g = gamma.detach().clone().contiguous()
            # The checkpoint loader creates an exclusively owned FP32 matrix
            # already, so it can transfer ownership without another full copy.
            # External constructor arguments are defensively copied instead.
            w = weight.detach().to(dtype=torch.float32,
                copy=not (_adopt_fp32 and weight.dtype == torch.float32 and weight.is_contiguous())).contiguous()
            if not bool(torch.isfinite(g).all()) or not bool(torch.isfinite(w).all()):
                raise ValueError('Nonfinite CPU gate parameters')
            self.layers[layer] = (g, w)

    @classmethod
    def from_checkpoint(cls, model_path, *, layers=tuple(range(1, 27))):
        """Read the fixed checkpoint weights once, without loading the model."""
        import torch
        from safetensors import safe_open
        root = Path(model_path).resolve()
        with (root/'config.json').open(encoding='utf-8') as f:
            config = json.load(f)
        with (root/'model.safetensors.index.json').open(encoding='utf-8') as f:
            weight_map = json.load(f)['weight_map']
        if config.get('topk_method') != 'greedy':
            raise ValueError('Only the pinned greedy router is supported')
        hidden, experts = int(config['hidden_size']), int(config['n_routed_experts'])
        keys_by_file, tensors = {}, {}
        for layer in layers:
            if type(layer) is not int or layer < 1 or layer >= int(config['num_hidden_layers']):
                raise ValueError('Invalid routed physical layer')
            for tail in ('post_attention_layernorm.weight', 'mlp.gate.weight'):
                key = f'model.layers.{layer}.{tail}'
                name = weight_map.get(key)
                if not isinstance(name, str) or Path(name).name != name:
                    raise ValueError('Missing or unsafe checkpoint shard')
                keys_by_file.setdefault(name, []).append(key)
        for name, keys in keys_by_file.items():
            path = root/name
            if path.is_symlink() or not path.is_file():
                raise ValueError('Checkpoint shard missing or symlinked')
            with safe_open(str(path), framework='pt', device='cpu') as f:
                for key in keys:
                    value = f.get_tensor(key)
                    expected = (hidden,) if key.endswith('layernorm.weight') else (experts, hidden)
                    if value.dtype != torch.bfloat16 or tuple(value.shape) != expected:
                        raise ValueError('Checkpoint native gamma or gate shape/dtype differs')
                    # Materialize the single FP32 matrix at the checkpoint
                    # boundary; the BF16 shard view itself is not retained.
                    tensors[key] = (value.clone() if value.ndim == 1
                                    else value.to(torch.float32, copy=True))
        rows = {layer:(tensors[f'model.layers.{layer}.post_attention_layernorm.weight'],
                       tensors[f'model.layers.{layer}.mlp.gate.weight']) for layer in layers}
        return cls(rows, epsilon=config['rms_norm_eps'], top_k=int(config['num_experts_per_tok']),
                   norm_topk_prob=config.get('norm_topk_prob', False),
                   routed_scaling_factor=config.get('routed_scaling_factor', 1.0), _adopt_fp32=True)

    def project(self, layer, vector):
        import torch
        import torch.nn.functional as F
        value = torch.as_tensor(vector)
        if value.device.type != 'cpu' or value.ndim != 2:
            raise ValueError('Projection requires a CPU row matrix')
        gamma, weight = self.layers[layer]
        if value.shape[1] != gamma.numel():
            raise ValueError('Projection hidden dimension differs')
        with torch.inference_mode():
            return F.linear(value.to(torch.float32)*gamma.to(torch.float32), weight)

    def norm(self, layer, state):
        import torch
        gamma, _ = self.layers[layer]
        value = torch.as_tensor(state)
        if value.device.type != 'cpu' or value.dtype != torch.bfloat16 or value.numel() != gamma.numel():
            raise ValueError('Native-order CPU RMSNorm requires one BF16 CPU vector')
        with torch.inference_mode():
            x = value.reshape(1, 1, -1).to(torch.float32)
            variance = x.pow(2).mean(-1, keepdim=True)
            unit = x * torch.rsqrt(variance+self.epsilon)
            # Preserve original order: round the normalized activation to
            # BF16 before multiplying the original BF16 gamma.
            return gamma*unit.to(torch.bfloat16)

    def native_details(self, layer, state):
        import torch
        import torch.nn.functional as F
        _, weight = self.layers[layer]
        with torch.inference_mode():
            logits = F.linear(self.norm(layer, state).to(torch.float32), weight)
            probabilities = logits.softmax(dim=-1, dtype=torch.float32)
            selected_weights, ids = torch.topk(probabilities, k=self.top_k, dim=-1, sorted=False)
            selected_weights = selected_weights * self.routed_scaling_factor
            return logits, selected_weights, ids

    def route(self, layer, state, mode):
        if mode != 'native':
            raise ValueError('Only native-order CPU routing is supported')
        return self.native_details(layer, state)[2].reshape(-1)

    def storage_bytes(self):
        seen, total = set(), 0
        for gamma, weight in self.layers.values():
            for tensor in (gamma, weight):
                storage = tensor.untyped_storage()
                key = (storage.data_ptr(), storage.nbytes())
                if key not in seen:
                    seen.add(key); total += storage.nbytes()
        return total

    def description(self):
        import torch
        return {'device': 'cpu', 'weight_dtype': 'torch.float32', 'gamma_dtype': 'torch.bfloat16',
                'weight_matrices_per_layer': 1, 'weight_storage_bytes': self.storage_bytes(),
                'layers': sorted(self.layers), 'top_k': self.top_k,
                'torch_version': torch.__version__, 'torch_threads': torch.get_num_threads(),
                'torch_interop_threads': torch.get_num_interop_threads(),
                'omp_mkl_openblas_environment': {k: os.environ.get(k) for k in
                    ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
                'note': 'Same native operation order; CPU/GPU FP32 and TopK parity must be measured.'}


class CpuSingleHistory(SingleSharedLocalIndex):
    """Full sorted history; optionally reuse reference-GPU offline key maths."""

    def __init__(self, records, cpu_gate, *, history_gate=None, layers=tuple(range(2, 27)),
                 expert_count=64, top_k=6, lease_path=None):
        if str(cpu_gate.device) != 'cpu':
            raise ValueError('Runtime Gate must reside on CPU')
        if cpu_gate.top_k != top_k:
            raise ValueError('CPU gate and history Top-K differ')
        key_gate = history_gate if history_gate is not None else cpu_gate
        super().__init__(records, key_gate, layers=layers, expert_count=expert_count,
                         top_k=top_k, lease_path=lease_path)
        self.history_key_origin = 'provided_reference_gate' if history_gate is not None else 'cpu_gate'
        # The offline NumPy keys own their CPU storage. Dropping this reference
        # to any setup-only GPU gate leaves all online prediction CPU-resident.
        self.gate = cpu_gate

    def for_request(self, record, *, capacity=64, audit=False):
        return CpuSingleRequest(self, record, capacity=capacity, audit=audit)


class CpuSingleRequest(SingleLocalRequest):
    """Own CPU copies of revealed branches; no target-layer second pass."""

    def reveal(self, branch, layer, value):
        if branch == 'm':
            branch = 'ffn'
        if self.step is None or branch not in ('a', 'ffn') or type(layer) is not int or layer < 0:
            raise ValueError('Invalid branch reveal')
        key = (branch, layer)
        if key in self.current:
            raise ValueError('Branch revealed more than once')
        # In async use, cuda_actor_prepare first waits on the producer's CUDA
        # event and records tensor lifetime on the actor's transfer stream.
        # ``to(cpu)`` synchronizes only that transfer's stream before the CPU
        # reads it. The main model stream never waits for this CPU prediction.
        self.current[key] = value.detach().reshape(-1).to('cpu', copy=True)

    def first(self, layer, z):
        # D2H transfer is inside the actor's first-call/CPU-ready wall boundary.
        return super().first(layer, z.detach().reshape(-1).to('cpu', copy=True))

    def finish_token(self):
        import torch
        check_lease(self.bank.lease_path)
        if self.step is None:
            raise ValueError('No token to commit')
        required = {('a', l) for l in range(1, max(self.bank.layers)+1)} | {
            ('ffn', l) for l in range(max(self.bank.layers))}
        if not required.issubset(self.current):
            raise ValueError('Cannot publish incomplete token')
        if self.events:
            raise ValueError('Prediction event still active')
        step = self.step
        # Each reveal already owns its CPU copy; transfer ownership directly
        # instead of copying every branch a second time at commit.
        completed = self.current
        if step >= 1:
            for layer in self.bank.layers:
                a, old_m = completed[('a', layer-1)], completed[('ffn', layer-2)]
                dummy = torch.zeros_like(a)
                projected, valid, zero = self._project(layer, [dummy, dummy, a, old_m, dummy])
                for name, i in [('a', 2), ('old', 3)]:
                    dest = self.online[layer][name]
                    dest[0][step] = projected[i]; dest[1][step] = valid[i]; dest[2][step] = zero[i]
                self.online[layer]['value_a'][step] = bool(torch.isfinite(completed[('a', layer)]).all())
                self.online[layer]['value_m'][step] = bool(torch.isfinite(completed[('ffn', layer-1)]).all())
        self.completed.append(completed)
        self.version += 1
        self.step, self.current = None, {}


def compare_sealed_predictions(layer, cpu_result, gpu_result, cpu_gate, native_gpu_gate):
    """Explicitly compare CPU/GPU candidates, BF16 states and *same-state* Gate.

    Only call after both predictions have been sealed. This intentionally does
    device transfers and GPU work and therefore is a calibration diagnostic,
    never part of the CPU-only predictor's real-time path.
    """
    import torch
    cs = cpu_result['state'].detach().reshape(-1).to('cpu')
    gs = gpu_result['state'].detach().reshape(-1).to('cpu')
    if cs.dtype != torch.bfloat16 or gs.dtype != torch.bfloat16 or cs.shape != gs.shape:
        raise ValueError('Expected two equal-shape BF16 prediction states')
    cpu_logits, cpu_weights, cpu_ids = cpu_gate.native_details(layer, cs)
    with torch.inference_mode():
        same_state = cs.to(native_gpu_gate.device)
        gpu_norm = native_gpu_gate.layers[layer][0](same_state.reshape(1,1,-1)).detach().cpu()
        gpu_logits, gpu_weights, gpu_ids = native_gpu_gate.native_details(layer, same_state)
        gpu_logits, gpu_weights, gpu_ids = (x.detach().reshape(-1).cpu() for x in
                                             (gpu_logits,gpu_weights,gpu_ids))
    cpu_logits, cpu_weights, cpu_ids = (x.detach().reshape(-1).cpu() for x in
                                         (cpu_logits,cpu_weights,cpu_ids))
    cpu_norm = cpu_gate.norm(layer, cs).detach().cpu()
    cpu_score, gpu_score = cpu_logits.float(), gpu_logits.float()
    if cpu_score.shape != gpu_score.shape or not bool(torch.isfinite(cpu_score).all() & torch.isfinite(gpu_score).all()):
        raise ValueError('Nonfinite or mismatched calibration logits')
    k = cpu_gate.top_k
    def boundary(values):
        top = torch.sort(values, descending=True).values
        return {'exact_tie': bool(top[k-1] == top[k]) if len(top) > k else None,
                'gap': float(top[k-1]-top[k]) if len(top) > k else None}
    def ids_list(value):
        if isinstance(value, torch.Tensor):
            value = value.detach().reshape(-1).cpu().tolist()
        return [int(x) for x in value]
    cids, gids = ids_list(cpu_ids), ids_list(gpu_ids)
    cpu_by_id = dict(zip(cids, cpu_weights.tolist()))
    gpu_by_id = dict(zip(gids, gpu_weights.tolist()))
    common = sorted(set(cpu_by_id) & set(gpu_by_id))
    weight_error = max((abs(cpu_by_id[i]-gpu_by_id[i]) for i in common), default=None)
    state_diff = (cs.float()-gs.float()).abs()
    norm_diff = (cpu_norm.float()-gpu_norm.float()).abs()
    logit_diff = (cpu_score-gpu_score).abs()
    return {'candidate_equal': cpu_result.get('candidate') == gpu_result.get('candidate'),
            'fallback_equal': cpu_result.get('fallback_reason') == gpu_result.get('fallback_reason'),
            'predicted_topk_set_equal': set(ids_list(cpu_result['ids'])) == set(ids_list(gpu_result['ids'])),
            'predicted_bf16_state_bitwise_equal': torch.equal(cs, gs),
            'predicted_bf16_state_differing_elements': int((cs != gs).sum()),
            'predicted_bf16_state_max_abs': float(state_diff.max()),
            'same_state_norm_bitwise_equal': torch.equal(cpu_norm, gpu_norm),
            'same_state_norm_differing_elements': int((cpu_norm != gpu_norm).sum()),
            'same_state_norm_max_abs': float(norm_diff.max()),
            'same_state_gate_topk_set_equal': set(cids) == set(gids),
            'same_state_gate_logits_max_abs': float(logit_diff.max()),
            'same_state_gate_logits_mean_abs': float(logit_diff.mean()),
            'same_state_gate_weights_max_abs_on_common_experts': weight_error,
            'same_state_gate_weights_common_experts': len(common),
            'cpu_logit_boundary': boundary(cpu_score), 'gpu_logit_boundary': boundary(gpu_score),
            'same_state_used_for_both_gates': True,
            'note': 'Gate diagnostics run only after event sealing and outside the predictor timing path.'}
