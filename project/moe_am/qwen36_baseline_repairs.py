"""Qwen transport and EAM fixes for the pinned comparison backends."""

from types import MethodType

from paper80_v2.resident import _derive

from . import qwen36_decode_cache as decode, qwen36_prefill_cache as prefill
from . import qwen36_wildchat_infinity as infinity, qwen36_wildchat_other as old
from .deepseek_grouped_13g import rebind
from .finemoe_residual_copies import replace_once
from .qwen36_spec import LAYERS


def instrument(name, source):
    source = decode.instrument(name, source)
    if name != 'cache.cpp':
        return source
    # Both model owners register pinned checkpoint tensors at setup. Strip
    # the old per-expert staging branch for both prefill and decode.
    predicate = '    if (!prompt_order_.empty() || (decode_mode_.load(std::memory_order_relaxed) && in_decode())) {\n'
    direct, _ = prefill.DIRECT_COPY.split('    } else {', 1)
    direct = direct.split('\n', 1)[1]
    staged_start = prefill.base.PACK_COPY.index('    auto& stage = stages_[next_stage_];')
    staged = '\n'.join('    ' + line for line in prefill.base.PACK_COPY[staged_start:].splitlines())
    return replace_once(source, predicate + direct + '    } else {\n' + staged + '\n    }',
                        '\n'.join(line[4:] for line in direct.splitlines()))


build_finemoe = _derive(prefill.base.original_build, (), instrument=instrument)


class DirectWeights:
    """Copy DALI's original BF16 projections from pinned master tensors."""

    def __init__(self, torch):
        self.torch = torch
        self.stream = torch.cuda.Stream()
        self.demand = self.speculative = 0

    def stage(self, weights, speculative, target=None):
        torch = self.torch
        gate, down = weights
        with torch.cuda.stream(self.stream):
            if target is None:
                target = torch.empty(gate.numel() + down.numel(), dtype=gate.dtype, device=self.stream.device)
            cut = gate.numel()
            target[:cut].copy_(gate.view(-1), non_blocking=True)
            target[cut:].copy_(down.view(-1), non_blocking=True)
            event = torch.cuda.Event()
            event.record(self.stream)
        if speculative:
            self.speculative += 1
        else:
            self.demand += 1
        return target, event


class Dali(old.Dali):
    __init__ = _derive(old.Dali.__init__, (
        ('self.transfer = StagedWeights(torch)', 'self.transfer = DirectWeights(torch)'),
        ('pinned_staging_bytes=self.transfer.arena.nbytes', 'pinned_staging_bytes=0'),
    ), DirectWeights=DirectWeights)

def rank_observed(predictor, matrix, target, limit):
    return [expert for expert, _ in predictor.ranked_candidates(matrix, target)[:limit]]


class Infinity(infinity.InfinityEngine):
    def __init__(self, moe, torch, storage):
        super().__init__(moe, torch, storage)
        predictor = moe.engine.expert_predictor
        # Keep the released EAM similarity and decay for supported entries.
        # The old epsilon turned every unobserved expert into an admission.
        original = type(predictor).predict
        observed_only = _derive(original, ((
            'expert_matrix[l] + 1e-8',
            'expert_matrix[l] + (expert_matrix[l] > 0) * 1e-8',
        ),))
        predictor.predict = MethodType(observed_only, predictor)
        self.eam = predictor
        self.policy = self.prefetcher.phase_policy
        if self.policy.decode_prefetch_top_k <= 0:
            raise ValueError('The author decode prefetch limit is required for EAM')
        self.eam_offers = 0
        # EAM supplies the decode forecast. The executor still submits native
        # real demand. Disable the duplicate prediction lane that applied this
        # layer's expert IDs to the next layer's cache after the wait barrier.
        moe.engine.expert_executor.set_prefetcher(None)

        for block in moe.engine.expert_layer_modules:
            cast_routed = _derive(type(block).forward, ((
                'expert_output = expert_output.view(-1, hidden_dim) + shared_output',
                'expert_output = expert_output.view(-1, hidden_dim).to(hidden_states.dtype) + shared_output',
            ),))
            block.forward = MethodType(cast_routed, block)

    def _dispatch(self, layer, hidden, mask, *args, **kwargs):
        import numpy as np
        from moe_infinity.memory.expert_policy import ExpertPhase

        seq, = self.moe.seq_id_list
        ids = (np.asarray(self.routes[self.step][layer], dtype=np.int64) if self.step >= 0
               else mask.nonzero(as_tuple=True)[1].cpu().numpy())
        if self.size and self.step >= 0 and layer + 1 < LAYERS:
            target = layer + 1
            matrix = self.eam.predict(seq, ids, layer)
            candidates = rank_observed(self.eam, matrix, target, self.policy.decode_prefetch_top_k)
            self.prefetcher.prefetch_experts_list(target, candidates, priority=self.policy.decode_prefetch_priority,
                                                 phase=ExpertPhase.DECODE)
            self.eam_offers += len(candidates)
            self.predictions += 1
        else:
            self.tracer.update_entry(seq, ids, layer)
        return self.dispatch(layer, hidden, mask, *args, **kwargs)

    def begin(self, *args):
        self.eam_offers_start = self.eam_offers
        super().begin(*args)


load_infinity = rebind(infinity.load, InfinityEngine=Infinity)
