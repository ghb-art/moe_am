"""Single-pass WildChat collection with native gates and demand-only expert transfers."""

from contextlib import ExitStack
from functools import partial

import torch

from .aligned_promoe_runtime import Engine, build, host_layer
from .aligned_promoe_runtime_cache import FetchScheduler


def _masters(original, count, intermediate, guard, pin):
    if count != 256 or not pin:
        return host_layer(original, count, intermediate, guard, pin)
    # Perform the native shape/dtype check before copying. Exact power-of-two
    # chunks keep the Qwen pinning footprint unchanged and shorten guard gaps.
    host_layer(original, count, intermediate, guard, False)
    result = []
    for start in range(0, count, 32):
        guard()
        gu = original.gate_up_proj.detach()[start:start+32].pin_memory()
        guard()
        down = original.down_proj.detach()[start:start+32].pin_memory()
        result.extend(zip(gu.unbind(), down.unbind(), strict=True))
    return tuple(result)


def _build(context, layout, counts, heads, mapping, engine):
    from paper80_v2.resident import _derive

    builder = _derive(build, (), Engine=engine, host_layer=_masters)
    return builder(context, layout, counts, heads, mapping)


def collector(context, layout, counts):
    return _build(context, layout, counts, None, None, Capture)


def evaluator(context, layout, counts, heads, mapping):
    return _build(context, layout, counts, heads, mapping, Engine)


class DemandOnly:
    """RoutedExperts only requests experts selected by the actual gate."""

    @staticmethod
    def consume(step, layer):
        return ()


class Capture:
    def __init__(self, model, layers, counts, heads, mapping, experts, k, transfer, guard):
        if heads is not None or mapping is not None:
            raise ValueError('Calibration cannot load predictor weights')
        self.model, self.layers, self.transfer = model, layers, transfer
        self.guard, self.experts, self.k = guard, experts, k
        self.cache = FetchScheduler(counts, transfer.copy)
        self.predictor = DemandOnly()
        self.zero = torch.zeros(1, dtype=torch.long, device=transfer.device)

    def __enter__(self):
        with ExitStack() as stack:
            stack.enter_context(self.cache)
            stack.callback(self.model.register_forward_pre_hook(self._start).remove)
            for index, layer in enumerate(self.layers):
                stack.callback(layer.mlp.gate.register_forward_hook(partial(self._gate, index)).remove)
                stack.callback(layer.register_forward_hook(partial(self._output, index)).remove)
            self.stack = stack.pop_all()
        return self

    def __exit__(self, *args):
        try:
            self.stack.__exit__(*args)
        finally:
            self.transfer.drain()

    def _start(self, _module, _args):
        if self.layer != len(self.layers):
            raise RuntimeError('Incomplete calibration forward')
        self.step += 1
        self.layer = 0
        self.guard()

    def _gate(self, index, _module, args, output):
        if self.step < 0:
            return
        inputs, logits, selected = args[0], output[0], output[2]
        if (index != self.layer or self.gates != self.step * len(self.layers) + index
                or inputs.dtype != torch.bfloat16 or inputs.numel() != 2048
                or logits.shape != (1, self.experts) or not logits.is_floating_point()
                or selected.dtype != torch.long or selected.shape != (1, self.k)):
            raise ValueError('Unexpected calibration router input, order or IDs')
        self.norm[self.step, index].copy_(inputs.view(-1))
        self.ids[self.step, index].copy_(selected[0])
        self.logits[self.step, index].copy_(logits[0])
        self.gates += 1

    def _output(self, index, _module, _args, output):
        if self.step < 0:
            return
        if (index + 1 != self.layer or self.outputs != self.step * len(self.layers) + index
                or output.shape != (1, 1, 2048) or output.dtype != torch.bfloat16):
            raise ValueError('Unexpected calibration decoder layer output')
        self.state[self.step, index].copy_(output[0, 0])
        self.outputs += 1

    @torch.no_grad()
    def generate(self, ids, maximum):
        from .adapters import reset_request_state
        from .collector import generation_config

        reset_request_state(self.model)
        self.cache.reset()
        self.step, self.layer = -2, len(self.layers)  # Prefill always counts as -1.
        self.outputs = self.gates = 0
        device = self.transfer.device
        shape = maximum - 1, len(self.layers)
        self.state = torch.empty((*shape, 2048), dtype=torch.bfloat16, device=device)
        self.norm = torch.empty_like(self.state)
        self.ids = torch.empty((*shape, self.k), dtype=torch.long, device=device)
        self.logits = torch.empty((*shape, self.experts), dtype=torch.float32, device=device)
        config = generation_config(self.model, maximum)
        inputs = torch.tensor([ids], dtype=torch.long, device=device)
        output = self.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                     generation_config=config)
        tokens = output.sequences[0, len(ids):].tolist()
        steps = self.step + 1
        stats = self.cache.finish()
        self.transfer.drain()
        if (steps + 1 != len(tokens) or not 1 <= len(tokens) <= maximum or self.layer != len(self.layers)
                or self.gates != steps * len(self.layers) or self.outputs != self.gates
                or stats.get('prefetch_projections', 0)):
            raise RuntimeError('Calibration requires complete demand-only decoder passes')
        eos = config.eos_token_id
        stop = tokens[-1] in eos if isinstance(eos, (list, tuple)) else tokens[-1] == eos
        if not stop and len(tokens) != maximum:
            raise RuntimeError('Unexpected calibration stop')
        x, y, logits, norm = (a[:steps].cpu() for a in (self.state, self.ids, self.logits, self.norm))
        del self.state, self.ids, self.logits, self.norm
        if (not x.isfinite().all() or not logits.isfinite().all() or not norm.isfinite().all() or (y < 0).any()
                or (y >= self.experts).any() or (y.sort().values.diff() == 0).any()):
            raise ValueError('Invalid calibration layer output, norm or selected expert')
        # Exclude the first decode position separately in each request, as in DALI v4.
        gate = norm[1:].float()
        delta = (gate[:, 1:] - gate[:, :-1]).sum(dim=0, dtype=torch.float64)
        self.guard()
        return x, y, logits, delta, tokens, 'eos' if stop else 'length'
