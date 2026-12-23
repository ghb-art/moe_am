"""Group prompt activations and compute the shared FFN before the first copy wait."""

from collections import Counter
from contextlib import ExitStack
from functools import partial
from hashlib import sha256

from paper80_v2.resident import _derive

from .finemoe_prefill import prefill_forward


def first_prompt_expert(torch, native, cache, key, hidden, next_key, shared_ffn, flat):
    stream = torch.cuda.current_stream(cache.device).cuda_stream
    indices = cache._indices
    following = None if next_key is None else indices[next_key]
    slot, pending = native.prepare_prefill(cache._native, indices[key], following, stream)
    try:
        shared = None
        if pending:
            shared = shared_ffn(flat)
            native.wait_prefill(cache._native, slot, stream)
        with torch.inference_mode():
            return cache.slots[slot].compute(hidden), shared
    finally:
        native.release(cache._native, slot, stream)


def route_prompt(flat, selected, weights, cache, layer, top_k, shared_ffn, *, gather, first_expert):
    flat_ids = selected.reshape(-1)
    groups = sorted(Counter(flat_ids.tolist()).items())
    occurrences = flat_ids.argsort(stable=True)
    tokens = occurrences // top_k
    coefficients = weights.reshape(-1).index_select(0, occurrences).unsqueeze(1)
    packed = flat.index_select(0, tokens) if gather else None
    routed = flat.new_zeros(flat.shape)
    shared = None
    offset = 0
    for index, (expert, count) in enumerate(groups):
        end = offset + count
        token = tokens[offset:end]
        hidden = flat.index_select(0, token) if packed is None else packed[offset:end]
        next_key = (layer, groups[index + 1][0]) if index + 1 < len(groups) else None
        key = (layer, expert)
        if index == 0 and first_expert is not None:
            value, shared = first_expert(cache, key, hidden, next_key, shared_ffn, flat)
        else:
            value = cache.compute(key, hidden, next_key=next_key)
        routed.index_add_(0, token, (value * coefficients[offset:end]).to(flat.dtype))
        offset = end
    if shared is None:
        shared = shared_ffn(flat)
    return routed, shared


def optimized_forward(author_forward, torch, native, *, gather, overlap):
    if not gather and not overlap:
        return prefill_forward(author_forward, lookahead=True)
    first = partial(first_prompt_expert, torch, native) if overlap else None
    prompt = partial(route_prompt, gather=gather, first_expert=first)
    return _derive(author_forward, (
        ('logits, weights, selected = self.gate(hidden)\n'
         '    probabilities = logits.softmax(-1, dtype=torch.float32)\n'
         '    self.engine.observe(self.index, probabilities.view(b, n, -1), selected.view(b, n, -1))',
         '_, weights, selected = self.gate(hidden)'),
        ('ids = selected[0].tolist()', 'ids = selected[0].tolist()\n'
         '        self.engine.readback(self.index + 1, ids)'),
        ('        routed = torch.zeros_like(flat)\n'
         '        flat_ids = selected.flatten()\n'
         '        for expert in sorted(set(flat_ids.tolist())):\n'
         '            occurrence = (flat_ids == expert).nonzero(as_tuple=True)[0]\n'
         '            token = occurrence // self.top_k\n'
         '            value = cache.compute((self.index, expert), flat.index_select(0, token))\n'
         '            coeff = weights.flatten().index_select(0, occurrence).unsqueeze(1)\n'
         '            routed.index_add_(0, token, (value * coeff).to(flat.dtype))\n'
         '        shared = self.shared(flat)',
         '        routed, shared = prompt(flat, selected, weights, cache, self.index, self.top_k, self.shared)'),
    ), prompt=prompt)


def audit_prefill(measure):
    """Compare real prompt outputs and Gate IDs in the two short GPU runs."""
    def with_fingerprints(engine, row, maximum):
        selected, outputs = {}, {}

        def capture(target, layer, extract, _module, _args, result):
            if engine.phase == 'prefill':
                if layer in target:
                    raise ValueError('Duplicate prompt capture')
                target[layer] = extract(result).detach().clone()

        with ExitStack() as hooks:
            for layer, block in enumerate(engine.model.model.layers[1:], 1):
                gate = block.mlp.gate.register_forward_hook(partial(capture, selected, layer, lambda out: out[2]))
                hooks.callback(gate.remove)
                mlp = block.mlp.register_forward_hook(partial(capture, outputs, layer, lambda out: out))
                hooks.callback(mlp.remove)
            item = measure(engine, row, maximum)
        expected = set(range(1, 27))
        if selected.keys() != expected or outputs.keys() != expected:
            raise ValueError('Incomplete prompt branch and Gate audit')

        def fingerprints(tensors):
            return [sha256(tensors[layer].cpu().contiguous().view(engine.torch.uint8).numpy().tobytes()).hexdigest()
                    for layer in range(1, 27)]

        item['prefill_gate_sha256'] = fingerprints(selected)
        item['prefill_moe_sha256'] = fingerprints(outputs)
        return item

    return with_fingerprints
