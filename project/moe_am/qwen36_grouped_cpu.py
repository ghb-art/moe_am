"""CPU residual prediction and two text-router baselines for Qwen3.6."""

from collections import OrderedDict, defaultdict
from itertools import accumulate

from .common import sha_file
from .qwen36_spec import EXPERTS, HIDDEN, LAYERS, TARGETS, TOP_K


LENGTHS = (5, 5, 5, 5, 5, 5, 4, 4)
GROUPS = tuple(tuple(range(start, start + length))
               for start, length in zip(accumulate(LENGTHS[:-1], initial=2), LENGTHS, strict=True))
SOURCES = {1 if group[0] == 2 else group[0] - 2: i for i, group in enumerate(GROUPS)}
SOURCES_BY_LAYER = {target: source for source, group in zip(SOURCES, GROUPS, strict=True) for target in group}
CAPS = {layer: TOP_K - int(layer == group[-1]) for group in GROUPS for layer in group}
PREFIX_END = GROUPS[0][-1]
COARSE, FINE = 384, 64


def choose_history(items):
    """Round-robin the disjoint history requests, spreading rows along each decode."""
    from fractions import Fraction

    # A breadth-first bisection of the legal interval, with deterministic ties.
    positions = [Fraction(1, 2)]
    for level in range(2, 9):
        positions.extend(Fraction(i, 2**level) for i in range(1, 2**level, 2))
    selected = {item['id']: set() for item in items}
    for fraction in positions:
        for item in items:
            n = item['n_decode'] - 1
            if n <= 0:
                continue
            selected[item['id']].add(1 + min(n - 1, int(n * fraction)))
            if sum(map(len, selected.values())) == COARSE:
                return [(rid, step) for rid, steps in sorted(selected.items()) for step in sorted(steps)]
    raise ValueError('The original Qwen history could not supply 384 legal tokens')


class Scorer:
    def __init__(self, modules, *, epsilon):
        import torch

        self.torch = torch
        self.weight = torch.stack([modules[layer][2].gate.weight.detach().to('cpu', torch.float32)
                                   for layer in range(LAYERS)])
        self.gain = torch.stack([1 + modules[layer][3].weight.detach().to('cpu', torch.float32)
                                 for layer in range(LAYERS)])
        self.epsilon = epsilon

    def normalized(self, residual):
        x = residual.float()
        return (x * self.torch.rsqrt(x.square().mean(-1, keepdim=True) + self.epsilon)
                * self.gain).to(self.torch.bfloat16)

    def raw(self, layer, value):
        return self.torch.nn.functional.linear(value.float(), self.weight[layer])

    def project(self, layer, value, *, round_gain=True):
        scaled = value.float() * self.gain[layer]
        return self.raw(layer, scaled.to(self.torch.bfloat16) if round_gain else scaled)

    def scores_from_anchor(self, group, value):
        start, end = group[0], group[-1] + 1
        scaled = (value.float() * self.gain[start:end]).to(self.torch.bfloat16).float()
        return self.torch.bmm(self.weight[start:end], scaled.unsqueeze(-1)).squeeze(-1)

    def key(self, scores):
        centered = scores - scores.mean(dim=-1, keepdim=True)
        norm = self.torch.linalg.vector_norm(centered, dim=-1, keepdim=True)
        valid = norm.isfinite() & norm.gt(0)
        normalized = self.torch.where(valid, centered / norm, 0)
        return normalized, valid.squeeze(-1)

    def table(self, residual, attention, ffn, *, key_cache=None, scores_cache=None):
        """Prepare score keys and paired target increments from complete true tokens."""
        first = GROUPS[0]
        last = first[-1] + 1
        prefix = (ffn[..., 1:last - 1, :].float() + attention[..., 2:last, :].float()).cumsum(dim=-2)
        if key_cache is None:
            keys = [self.key(self.project(group[0], residual[..., source, :]))[0]
                    for source, group in zip(SOURCES, GROUPS, strict=True)]
            key_cache = self.torch.stack(keys, dim=-2)
        rows = []
        for layer in TARGETS:
            if layer <= PREFIX_END:
                delta = self.project(layer, prefix[..., layer-2, :], round_gain=False)
            else:
                lookup = (self.project(layer, residual[..., SOURCES_BY_LAYER[layer], :])
                          if scores_cache is None else scores_cache[layer-2])
                delta = self.project(layer, residual[..., layer, :]) - lookup
            rows.append(delta)
        deltas = self.torch.stack(rows, dim=-2)
        valid = key_cache.square().sum(dim=-1).gt(0).all(dim=-1) & deltas.isfinite().all(dim=(-1, -2))
        return key_cache, deltas, valid

    def ranked(self, logits):
        # Top-k values are ordered by score, then by expert ID for equal scores.
        return self.torch.argsort(logits, descending=True, stable=True, dim=-1)[..., :TOP_K]


def build(scorer, items, guard):
    """Load only selected BF16 rows and a streamed DALI calibration sum."""
    from safetensors import safe_open

    torch = scorer.torch
    coordinates = choose_history(items)
    locations = defaultdict(list)
    for rid, step in coordinates:
        locations[rid].append(step)
    table_keys, table_deltas = [], []
    normalized_sum = torch.zeros((LAYERS, HIDDEN), dtype=torch.float64)
    total = 0
    for item in items:
        guard()
        if sha_file(item['trace_path']) != item['trace_sha256']:
            raise ValueError(f"Qwen history SHA changed for {item['id']}")
        with safe_open(item['trace_path'], framework='pt', device='cpu') as stream:
            residual = stream.get_tensor('router_residual')
            count = item['n_decode']
            if tuple(residual.shape) != (count, LAYERS, HIDDEN) or residual.dtype != torch.bfloat16:
                raise ValueError('Expected calibrated Qwen BF16 residuals')
            norm = scorer.normalized(residual[1:]).float()
            if not bool(norm.isfinite().all()):
                raise ValueError('Nonfinite DALI calibration input')
            normalized_sum[1:] += (norm[:, 1:] - norm[:, :-1]).sum(0, dtype=torch.float64)
            total += len(norm)
            indices = locations[item['id']]
            if indices:
                a = stream.get_slice('a')
                m = stream.get_slice('ffn')
                small_a = torch.stack([a[i, :PREFIX_END + 1] for i in indices])
                small_m = torch.stack([m[i, :PREFIX_END + 1] for i in indices])
                keys, delta, valid = scorer.table(residual[indices], small_a, small_m)
                if not bool(valid.all()):
                    raise ValueError('The selected Qwen bank contains a nonfinite or zero search key')
                table_keys.append(keys)
                table_deltas.append(delta)
    bank = torch.cat(table_keys).transpose(0, 1).contiguous(), torch.cat(table_deltas)
    if len(bank[1]) != COARSE or total <= 0:
        raise ValueError('Qwen grouped bank size differs')
    return (bank, coordinates), (normalized_sum / total).to(torch.bfloat16), total


class FineHistory:
    def __init__(self, scorer, coarse):
        self.scorer, ((self.coarse_keys, self.coarse_delta), self.coarse_ids) = scorer, coarse
        self.clock = OrderedDict()
        self.keys = scorer.torch.empty((len(GROUPS), FINE, EXPERTS))
        self.delta = scorer.torch.empty((FINE, len(TARGETS), EXPERTS))
        self.group = {}

    def match(self, group_no, key, rid, group, step):
        scores = self.scorer.torch.mv(self.coarse_keys[group_no], key)
        index = int(scores.argmax())
        best, coord, delta = float(scores[index]), self.coarse_ids[index], self.coarse_delta[index]
        fine = None
        if self.clock:
            scores = self.scorer.torch.mv(self.keys[group_no, :len(self.clock)], key)
            for candidate, slot in self.clock.items():
                # Same request is legal strictly after its true-token commit.
                if ((candidate[0] == rid and candidate[1] >= step)
                        or (candidate[0] != rid and self.group[candidate] == group)):
                    continue
                score = float(scores[slot])
                if score > best or score == best and candidate < coord:
                    best, coord, delta, fine = score, candidate, self.delta[slot], candidate
            if fine is not None:
                self.clock.move_to_end(fine)
        return coord, delta

    def commit(self, rid, group, step, residual, attention, ffn, forecasts):
        if step == 0:  # Cold-start tokens cannot serve as history endpoints.
            return
        coordinate = rid, step
        if coordinate in self.clock:
            raise ValueError('Repeated online Qwen history publication')
        keys, scores = forecasts
        keys, delta, valid = self.scorer.table(residual, attention, ffn, key_cache=keys, scores_cache=scores)
        if not bool(valid):
            return
        if len(self.clock) == FINE:
            old, slot = self.clock.popitem(last=False)
            del self.group[old]
        else:
            slot = len(self.clock)
        self.keys[:, slot].copy_(keys)
        self.delta[slot].copy_(delta)
        self.clock[coordinate] = slot
        self.group[coordinate] = group


class Prediction:
    def __init__(self, method, scorer, bank, correction, rid, group):
        self.method, self.scorer, self.bank, self.correction = method, scorer, bank, correction
        self.rid, self.group = rid, group
        self.done = 0
        if method == 'ours':
            t = scorer.torch
            self.keys = t.empty((len(GROUPS), EXPERTS))
            self.scores = t.empty((len(TARGETS), EXPERTS))

    def forecast(self, step, source, value):
        scorer = self.scorer
        if self.method != 'ours':
            layer = source + 1
            corrected = value + self.correction[layer] if self.method == 'dali' else value
            return [(layer, scorer.ranked(scorer.raw(layer, corrected)).tolist(), None)]
        group_no = SOURCES[source]
        layers = GROUPS[group_no]
        base = scorer.scores_from_anchor(layers, value)
        key, valid = scorer.key(base[0])
        self.keys[group_no].copy_(key)
        where = slice(layers[0]-2, layers[-1]-1)
        self.scores[where].copy_(base)
        if bool(valid):
            coord, delta = self.bank.match(group_no, key, self.rid, self.group, step)
            base = base + delta[where]
        else:
            coord = None
        ids = scorer.ranked(base).tolist()
        return [(layer, row, coord) for layer, row in zip(layers, ids, strict=True)]

    def commit(self, step, residual, a, m):
        if step != self.done:
            raise ValueError('Fine history must follow complete consecutive decode tokens')
        self.bank.commit(self.rid, self.group, step, residual, a, m, (self.keys, self.scores))
        self.done += 1
