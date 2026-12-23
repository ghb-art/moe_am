"""ProMoE on native Transformers decoder layers. Imported only in the inference worker."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from .aligned_promoe_native import Heads, Scheduler
from .aligned_promoe_runtime_cache import FetchScheduler
from .aligned_promoe_train import SPECS


def projections(row, intermediate):
    size = row.numel() // 3
    return row[:2*size].view(2 * intermediate, -1), row[2*size:].view(-1, intermediate)


def host_layer(original, count, intermediate, guard, pin):
    """Return fused projection views without retaining a second set of pageable masters."""
    gu, down = original.gate_up_proj.detach(), original.down_proj.detach()
    if (gu.shape != (count, 2*intermediate, 2048) or down.shape != (count, 2048, intermediate)
            or any(w.device.type != 'cpu' or w.dtype != torch.bfloat16 or not w.is_contiguous()
                   for w in (gu, down))):
        raise ValueError('ProMoE expected contiguous checkpoint BF16 experts on the host')
    if not pin:
        guard()
        return tuple(zip(gu.unbind(), down.unbind(), strict=True))
    if count == 256:
        # Qwen's two blocks are exactly 1 GiB and 512 MiB. Pin once per layer.
        guard()
        pinned_gu = gu.pin_memory()
        guard()
        pinned_down = down.pin_memory()
        return tuple(zip(pinned_gu.unbind(), pinned_down.unbind(), strict=True))

    # DeepSeek's 16.5 MiB rows would round to 32 MiB if pinned individually.
    rows = []
    size = intermediate * 2048
    for start in range(0, count, 62):
        guard()
        length = min(count - start, 62)
        slab = torch.empty((length, 3 * size), dtype=torch.bfloat16, pin_memory=True)
        slab[:, :2*size].copy_(gu[start:start+length].flatten(1))
        slab[:, 2*size:].copy_(down[start:start+length].flatten(1))
        rows.extend(projections(row, intermediate) for row in slab)
    return tuple(rows)


class Transfer:
    def __init__(self, slots, intermediate, pinned_layers, n):
        self.compute = torch.cuda.current_stream()
        self.device = self.compute.device
        self.stream = torch.cuda.Stream(device=self.device)
        self.masters = []
        self.intermediate = intermediate
        self.pinned_layers = pinned_layers
        if pinned_layers < n:
            # A single copy worker owns this temporary until stream completion.
            stage = torch.empty(3 * 2048 * intermediate, dtype=torch.bfloat16, pin_memory=True)
            self.staging = projections(stage, intermediate)
        arena = torch.empty((slots, 3 * 2048 * intermediate), dtype=torch.bfloat16, device=self.device)
        self.views = [projections(row, intermediate) for row in arena]
        self.stream.wait_stream(self.compute)

    @torch.inference_mode()
    def copy(self, layer, expert, index, start, stop, fence):
        # Speculation transfers one projection. Exact demand transfers the entire suffix.
        dst_gu, dst_down = self.views[index]
        src_gu, src_down = self.masters[layer][expert]
        a, b = start * self.intermediate, min(2, stop) * self.intermediate
        if layer >= self.pinned_layers:
            staged_gu, staged_down = self.staging
            if start < 2:
                staged_gu[a:b].copy_(src_gu[a:b])
            if stop == 3:
                staged_down.copy_(src_down)
            src_gu, src_down = self.staging
        with torch.cuda.stream(self.stream):
            if fence is not None:
                self.stream.wait_event(fence)
            # FetchWorker submits one transfer per parameter, including an
            # exact suffix. HF stores gate and up together in one tensor.
            for offset in range(a, b, self.intermediate):
                part = slice(offset, offset + self.intermediate)
                dst_gu[part].copy_(src_gu[part], non_blocking=True)
            if stop == 3:
                dst_down.copy_(src_down, non_blocking=True)
            # As in FetchWorker, completion is observed by the copy thread only.
            self.stream.synchronize()

    def used(self):
        return self.compute.record_event()

    def snapshot(self, output):
        if output.device != self.device or output.dtype != torch.bfloat16 or output.shape != (1, 1, 2048):
            raise ValueError('ProMoE needs the native BF16 decode layer output')
        host = torch.empty((1, 2048), dtype=output.dtype, device='cpu', pin_memory=True)
        host.copy_(output.detach().view_as(host), non_blocking=True)
        return self.compute.record_event(), host

    def drain(self):
        self.stream.synchronize()
        self.compute.synchronize()


def predict_one(head, state, experts, k):
    scores = head(state)
    if scores.shape != (1, experts) or scores.device.type != 'cpu' or not torch.isfinite(scores).all():
        raise ValueError('Invalid SepPredictor output')
    # PredictOutput::rank_experts uses descending sort, including its tie behavior.
    return scores.sort(dim=-1, descending=True).indices[0, :k].tolist()


class Predictor:
    """One ordered CPU queue. Publish each target immediately after its own inference."""

    def __init__(self, heads, mapping, experts, k, cache, transfer):
        self.heads, self.mapping, self.n = heads, mapping, len(mapping)-1
        self.experts, self.k, self.cache, self.transfer = experts, k, cache, transfer
        self.prefix = mapping[self.n][1]
        self.jobs = {}
        self.single_prompt = False
        pairs = {(src, dst) for src, span in mapping.items() for dst in range(*span)}
        if (set(heads) != pairs or sorted(dst for _, dst in pairs) != list(range(self.n))
                or any(src == 0 or (src != self.n and dst < src) for src, dst in pairs)):
            raise ValueError('Missing, duplicate or noncausal ProMoE heads')

    def begin_request(self, single_prompt):
        if self.jobs:
            raise RuntimeError('Unconsumed ProMoE jobs at a request boundary')
        self.single_prompt = single_prompt

    @torch.inference_mode()
    def _prepare(self, snapshot):
        event, host = snapshot
        event.synchronize()
        return host if isinstance(self.heads, Heads) else host.float()

    @torch.inference_mode()
    def _infer(self, source, target, prepared):
        state = prepared.result()
        if isinstance(self.heads, Heads):
            ids = self.heads.predict(source, target, state)
        else:
            ids = predict_one(self.heads[source, target], state, self.experts, self.k)
        self.cache.predict(target, ids)
        return ids

    def post(self, step, source, output):
        start, stop = self.mapping[source]
        if output.shape[1] != 1 or start == stop:
            return
        # SepPredictor synchronizes and converts once for the source. The
        # ordered queue publishes each target immediately after its own head.
        prepared = self.pool.submit(self._prepare, self.transfer.snapshot(output))
        for target in range(start, stop):
            key = step + int(source == self.n), target
            if key in self.jobs:
                raise RuntimeError('Duplicate ProMoE prediction')
            self.jobs[key] = self.pool.submit(self._infer, source, target, prepared)

    def consume(self, step, layer):
        # A one-token prompt produces its own forecasts, including the prefix
        # of decode step zero. No prediction labels cross request boundaries.
        if step < 0 and not self.single_prompt:
            return []
        if step == (-1 if self.single_prompt else 0) and layer < self.prefix:
            return []
        # report_one_layer waits for prediction progress, not for speculative DMA.
        return self.jobs.pop((step, layer)).result()

    def finish(self, steps):
        unused = {(steps, layer) for layer in range(self.prefix)} if steps or self.single_prompt else set()
        if set(self.jobs) != unused:
            raise RuntimeError('Prediction did not align with the request boundary')
        for future in self.jobs.values():
            future.result()
        self.jobs.clear()
        return len(unused)


class RoutedExperts(nn.Module):
    """Replace just experts.forward. The original gate and shared path stay in place."""

    def __init__(self, engine, layer, activation):
        super().__init__()
        self.engine, self.layer, self.activation = engine, layer, activation

    def forward(self, hidden_states, top_k_index, top_k_weights):
        engine, layer = self.engine, self.layer
        if (layer != engine.layer or top_k_index.shape != (len(hidden_states), engine.k)
                or top_k_weights.shape != top_k_index.shape or (engine.step >= 0 and len(hidden_states) != 1)):
            raise ValueError('Unexpected gate order, width or batch size')
        engine.layer += 1
        if len(hidden_states) == 1:
            ids = top_k_index[0].tolist()
            ranks = {e: rank for rank, e in enumerate(ids)}
            active = sorted(ranks)
            if len(active) != engine.k:
                raise ValueError('Duplicate native expert')
        else:
            # Group in the same rank-major order as torch.where(one_hot.permute(2,1,0)).
            flat = top_k_index.T.reshape(-1)
            order = flat.argsort(stable=True)
            counts = torch.bincount(flat, minlength=engine.experts).tolist()
            active = [e for e, count in enumerate(counts) if count]
            ranks, tokens = order // len(hidden_states), order % len(hidden_states)
            offsets, offset = {}, 0
            for e in active:
                offsets[e] = slice(offset, offset + counts[e])
                offset += counts[e]
        if not active or active[0] < 0 or active[-1] >= engine.experts:
            raise ValueError('Out-of-range native gate output')
        predicted = engine.predictor.consume(engine.step, layer)
        # The C++ status profiler distinguishes length-one forwards from
        # longer ones. Forecast precision below is strictly decode-only.
        stage = 'decode' if len(hidden_states) == 1 else 'prefill'
        execution = engine.cache.demand(layer, active, stage)
        if predicted and engine.step >= 0:
            engine.stats['predicted_experts'] += len(predicted)
            engine.stats['prediction_hits'] += len(set(predicted).intersection(active))

        terms = {}
        for expert in execution:
            if len(hidden_states) == 1:
                rank = ranks[expert]
                token, x, coeff = engine.zero, hidden_states, top_k_weights[:, rank:rank+1]
            else:
                token, rank = tokens[offsets[expert]], ranks[offsets[expert]]
                x, coeff = hidden_states[token], top_k_weights[token, rank, None]
            index = engine.cache.acquire(layer, expert, stage)
            gu, down = engine.transfer.views[index]
            gate, up = F.linear(x, gu).chunk(2, dim=-1)
            value = F.linear(self.activation(gate) * up, down)
            engine.cache.release(layer, expert, engine.transfer.used())
            terms[expert] = token, (value * coeff).to(hidden_states.dtype)

        # Only execution is reordered. BF16 accumulation follows native expert IDs.
        result = torch.zeros_like(hidden_states)
        for expert in active:
            token, value = terms[expert]
            result.index_add_(0, token, value)
        return result


class Engine:
    def __init__(self, model, layers, counts, heads, mapping, experts, k, transfer, guard):
        self.model, self.layers, self.transfer = model, layers, transfer
        self.guard, self.experts, self.k = guard, experts, k
        self.cache = (Scheduler(heads.lib, counts, experts, transfer.copy)
                      if isinstance(heads, Heads) else FetchScheduler(counts, transfer.copy))
        self.predictor = Predictor(heads, mapping, experts, k, self.cache, transfer)
        self.zero = torch.zeros(1, dtype=torch.long, device=transfer.device)
        self.terminal_layers = 0

    def __enter__(self):
        with ExitStack() as stack:
            stack.enter_context(self.cache)
            self.predictor.pool = stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix='promoe-predict'))
            stack.callback(self.model.register_forward_pre_hook(self._start).remove)
            for source, block in enumerate(self.layers, 1):
                hook = block.register_forward_hook(partial(self._output, source))
                stack.callback(hook.remove)
            self.stack = stack.pop_all()
        return self

    def __exit__(self, *args):
        try:
            self.stack.__exit__(*args)
        finally:
            self.transfer.drain()

    def _start(self, _module, _args):
        if self.layer != len(self.layers):
            raise RuntimeError('Incomplete previous MoE pass')
        self.step += 1
        self.layer = 0
        self.guard()

    def _output(self, source, _module, _args, output):
        if self.layer != source:
            raise RuntimeError('Expected a completed routed transformer layer')
        self.predictor.post(self.step, source, output)

    @torch.inference_mode()
    def generate(self, ids, maximum):
        from .adapters import reset_request_state
        from .collector import generation_config

        from .wc_timing import hf_request
        with hf_request() as request:
            reset_request_state(self.model)
            self.cache.begin_request()
            self.predictor.begin_request(len(ids) == 1)
            self.step, self.layer = -2, len(self.layers)
            self.stats = Counter(previous_terminal_layers=self.terminal_layers,
                                 single_token_prompts=int(len(ids) == 1))
            config = generation_config(self.model, maximum)
            inputs = torch.tensor([ids], dtype=torch.long, device=self.transfer.device)
            mask = torch.ones_like(inputs)
            output = self.model.generate(input_ids=inputs, attention_mask=mask, generation_config=config)
            tokens = output.sequences[0, len(ids):].tolist()
            steps = self.step + 1
            if (steps + 1 != len(tokens) or not 1 <= len(tokens) <= maximum or self.layer != len(self.layers)):
                raise RuntimeError('ProMoE routed forwards and native generation disagree')
            terminal = self.predictor.finish(steps)
            self.stats.update(self.cache.finish(complete_prefetch=True))
            self.transfer.drain()
        self.terminal_layers = terminal
        self.stats['terminal_prediction_layers'] = terminal
        expected = (steps * len(self.layers) - (0 if len(ids) == 1 else terminal)) * self.k
        if self.stats['predicted_experts'] != expected:
            raise RuntimeError('Incomplete ProMoE prediction coverage')
        projections = self.stats['demand_projections'] + self.stats['prefetch_projections']
        self.stats['h2d_expert_bytes'] = projections * self.transfer.intermediate * 2048 * 2
        eos = config.eos_token_id
        stop = tokens[-1] in eos if isinstance(eos, (list, tuple)) else tokens[-1] == eos
        if not stop and len(tokens) != maximum:
            raise RuntimeError('Unexpected early stop')
        return dict(generated_ids=tokens, decode_steps=steps, stop_reason='eos' if stop else 'length',
                    promoe=dict(self.stats), **request.finish(tokens))


def build(context, layout, counts, heads, mapping):
    from .cuda_driver_uuid import verify_current_cuda_uuid

    if torch.cuda.device_count() != 1:
        raise RuntimeError('ProMoE requires a single guarded GPU')
    torch.set_num_threads(1)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    available = torch.cuda.get_device_properties(0).total_memory
    if available < layout.allocator:
        raise ValueError('Insufficient device memory for the allocator limit')
    torch.cuda.set_per_process_memory_fraction(layout.allocator / available, 0)
    torch.cuda.synchronize()
    context.guard()
    verify_current_cuda_uuid(torch, context.guard.latest['uuid'])
    n, experts, k, dense, _ = SPECS[context.family]
    if context.family == 'qwen':
        from .qwen36_grouped_runtime import load_model
        model, modules, tokenizer, _ = load_model(context.model_path, context.guard)
        del modules
        layers, cfg = model.model.language_model.layers, model.config.text_config
    else:
        from .native_author_workload import load_deepseek
        model = load_deepseek(context.model_path)
        tokenizer = None
        layers, cfg = model.model.layers[dense:], model.config

    if (len(layers) != n or cfg.hidden_size != 2048 or cfg.moe_intermediate_size != layout.intermediate
            or min(counts) < k or max(counts) > experts or sum(counts) != layout.slots):
        raise ValueError('Invalid ProMoE model or cache layout')
    transfer = Transfer(layout.slots, layout.intermediate, layout.pinned_layers, n)
    engine = Engine(model, layers, counts, heads, mapping, experts, k, transfer, context.guard)
    for index, layer in enumerate(layers):
        block = layer.mlp
        if (block.gate.num_experts, block.gate.top_k) != (experts, k):
            raise ValueError('Unexpected native gate')
        transfer.masters.append(host_layer(block.experts, experts, layout.intermediate, context.guard,
                                           pin=index < layout.pinned_layers))
        block.experts = RoutedExperts(engine, index, block.experts.act_fn)
    if context.family == 'deepseek':
        model.to(transfer.device)
    model.requires_grad_(False).eval()
    transfer.drain()
    context.guard()
    return engine, tokenizer, cfg.max_position_embeddings
