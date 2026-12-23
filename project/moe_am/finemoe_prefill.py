"""Use the real prompt routes to group tokens and overlap expert copies."""

from collections import Counter

from paper80_v2.resident import _derive


def route_prompt(flat, selected, weights, cache, layer, top_k, *, lookahead):
    flat_ids = selected.reshape(-1)
    groups = sorted(Counter(flat_ids.tolist()).items())
    occurrences = flat_ids.argsort(stable=True)
    tokens = occurrences // top_k
    coefficients = weights.reshape(-1).index_select(0, occurrences).unsqueeze(1)
    routed = flat.new_zeros(flat.shape)
    offset = 0
    for index, (expert, count) in enumerate(groups):
        end = offset + count
        token = tokens[offset:end]
        next_key = None
        if lookahead and index + 1 < len(groups):
            next_key = (layer, groups[index + 1][0])
        value = cache.compute((layer, expert), flat.index_select(0, token), next_key=next_key)
        routed.index_add_(0, token, (value * coefficients[offset:end]).to(flat.dtype))
        offset = end
    return routed


def prefill_forward(author_forward, *, lookahead):
    """Keep the residual adapter's single-token branch and replace its prompt traversal."""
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
         '            routed.index_add_(0, token, (value * coeff).to(flat.dtype))',
         '        routed = route_prompt(flat, selected, weights, cache, self.index, self.top_k,\n'
         '                              lookahead=prefill_lookahead)'),
    ), route_prompt=route_prompt, prefill_lookahead=lookahead)
