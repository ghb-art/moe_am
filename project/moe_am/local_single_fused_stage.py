"""Experimental single-kernel staging into existing incremental history slots.

This is not wired into the frozen benchmark.  The guarded caller must select
its own Triton cache before the first launch and validate actual GPU results,
memory and timing.  No fallback or GPU synchronisation is performed here.
"""
from __future__ import annotations

import time

from .local_single_incremental import IncrementalFinalRequest, IncrementalHistory
from .local_single_final_adapter import FinalHistory

_KERNEL = None


def _stage_kernel():
    global _KERNEL, triton, tl
    if _KERNEL is not None:
        return _KERNEL
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=['U'])
    def stage(Q, VALID, A, M, AK, MK, AV, MV, KV, LV, FV, GV,
              U, H: tl.constexpr, E: tl.constexpr,
              QS0: tl.constexpr, QS1: tl.constexpr, VS: tl.constexpr,
              AS: tl.constexpr, MS: tl.constexpr,
              AK0: tl.constexpr, AK1: tl.constexpr, MK0: tl.constexpr, MK1: tl.constexpr,
              AV0: tl.constexpr, AV1: tl.constexpr, MV0: tl.constexpr, MV1: tl.constexpr,
              KVS: tl.constexpr, LVS: tl.constexpr, FVS: tl.constexpr, GVS: tl.constexpr,
              B: tl.constexpr):
        i = tl.arange(0, B)
        k = i < E
        h = i < H
        qa = tl.load(Q + i * QS1, mask=k, other=0)
        qm = tl.load(Q + QS0 + i * QS1, mask=k, other=0)
        a = tl.load(A + i * AS, mask=h, other=0)
        m = tl.load(M + i * MS, mask=h, other=0)
        # Match the eager store sequence.  The barriers are within the one CTA;
        # other streams must not observe the slot until same-stream publication.
        tl.store(AK + U * AK0 + i * AK1, qa, mask=k)
        tl.debug_barrier()
        tl.store(MK + U * MK0 + i * MK1, qm, mask=k)
        tl.debug_barrier()
        tl.store(AV + U * AV0 + i * AV1, a, mask=h)
        tl.debug_barrier()
        tl.store(MV + U * MV0 + i * MV1, m, mask=h)
        tl.debug_barrier()
        va = tl.load(VALID)
        vm = tl.load(VALID + VS)
        tl.store(KV + U * KVS, va)
        tl.debug_barrier()
        tl.store(LV + U * LVS, vm)
        tl.debug_barrier()
        af = a.to(tl.float32)
        mf = m.to(tl.float32)
        af_good = (af == af) & (tl.abs(af) != float('inf'))
        mf_good = (mf == mf) & (tl.abs(mf) != float('inf'))
        a_finite = tl.sum(tl.where(h, (~af_good).to(tl.int32), 0), 0) == 0
        m_finite = tl.sum(tl.where(h, (~mf_good).to(tl.int32), 0), 0) == 0
        tl.store(FV + U * FVS, a_finite)
        tl.debug_barrier()
        tl.store(GV + U * GVS, m_finite)

    _KERNEL = stage
    return stage


def stage_into_existing_slot(target, u, q, valid, a, m):
    """Enqueue one kernel; retain buffers and owning stream through completion."""
    import torch
    if not all(x.device.type == 'cuda' for x in (q, valid, a, m)):
        raise ValueError('Fused staging explicitly requires CUDA tensors')
    # The immutable index constructor validates destination shape/dtype/device.
    # No new tensor, staging buffer, history row or cached projection is made.
    kernel = _stage_kernel()
    h, e = a.shape[0], q.shape[1]
    kernel[(1,)](q, valid, a, m, target.attention_key, target.old_moe_key,
                 target.attention_value, target.moe_value, target.attention_valid,
                 target.old_moe_valid, target.attention_value_valid, target.moe_value_valid,
                 U=u, H=h, E=e, QS0=q.stride(0), QS1=q.stride(1), VS=valid.stride(0),
                 AS=a.stride(0), MS=m.stride(0),
                 AK0=target.attention_key.stride(0), AK1=target.attention_key.stride(1),
                 MK0=target.old_moe_key.stride(0), MK1=target.old_moe_key.stride(1),
                 AV0=target.attention_value.stride(0), AV1=target.attention_value.stride(1),
                 MV0=target.moe_value.stride(0), MV1=target.moe_value.stride(1),
                 KVS=target.attention_valid.stride(0), LVS=target.old_moe_valid.stride(0),
                 FVS=target.attention_value_valid.stride(0), GVS=target.moe_value_valid.stride(0),
                 B=triton.next_power_of_2(max(h, e)), num_warps=4)


class FusedStageRequest(IncrementalFinalRequest):
    """The original incremental logic with only its slot write replaced."""
    def _stage_if_ready(self, layer):
        import torch
        if layer in self._staged:
            return
        inner = self.inner
        a_key, m_key = ('a', layer), ('ffn', layer - 1)
        if a_key not in self.current or m_key not in self.current or layer not in inner._query_cache:
            return
        if (self.step is None or inner._active_step != self.step or self.step != inner.completed
                or not 0 <= self.step < inner.capacity):
            raise ValueError('Staging token differs from the unpublished online slot')
        a, m = self.current[a_key], self.current[m_key]
        for x in (a, m):
            if x.shape != (self.bank.index.hidden,) or x.dtype != torch.bfloat16 or x.device != self.bank.index.device:
                raise ValueError('True staged values must be native device BF16 vectors')
        q, valid, _ = inner._query_cache[layer]
        if (q.shape != (2, self.bank.index.expert_count) or q.dtype != torch.float32
                or valid.shape != (2,) or valid.dtype != torch.bool):
            raise ValueError('Cached query keys have invalid shape or dtype')
        started = time.perf_counter_ns() if self.audit else None
        stage_into_existing_slot(inner.online[layer], self.step, q, valid, a, m)
        self._staged.add(layer)
        if self.audit:
            self.stage_events.append({'step': self.step, 'target_layer': layer,
                'cpu_enqueue_ms': (time.perf_counter_ns()-started)/1e6,
                'before_publication_completed': inner.completed})


class FusedStageHistory(IncrementalHistory):
    def __init__(self, history):
        if not isinstance(history, FinalHistory) or history.backend != 'triton':
            raise ValueError('Fused staging requires the explicit final Triton history')
        super().__init__(history)

    def for_request(self, record, *, audit=False):
        return FusedStageRequest(self.history, record, audit=audit)
