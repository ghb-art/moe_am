"""Algorithm-only variants of the single-hop paired residual predictor."""
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import torch
from paper80_v2 import matcher
from paper80_v2.resident import _derive

from . import paired_residual_replay as replay
from .coarse1000_layer1_eval import INTERNAL_VALUES, TARGETS
from .paper1600_local import ScoredPredictor26
from .wildchat_ready_cpu import scheduling_order

WIDTHS = (64, 48, 32)
MAX_KEY_NORM2 = 1.0001 ** 2


@dataclass(frozen=True)
class Variant:
    basis: str
    width: int
    prune: bool = False
    projected: bool = False

    @property
    def name(self):
        parts = [f'{self.basis}{self.width}']
        if self.prune:
            parts.append('prune')
        if self.projected:
            parts.append('projected')
        return '_'.join(parts)

    @property
    def search(self):
        return self.basis, self.width


BASELINE = Variant('dual', 64)
VARIANTS = (
    BASELINE, Variant('dual', 48), Variant('dual', 32), Variant('dual', 64, prune=True),
    Variant('residual', 64), Variant('residual', 64, projected=True),
    *(Variant('dual', width, prune=prune, projected=projected)
      for width in WIDTHS for prune, projected in ((True, False), (False, True), (True, True))
      if (width, prune, projected) != (64, True, False)),
    *(Variant('residual', width, projected=projected)
      for width in (48, 32) for projected in (False, True)),
)
SEARCHES = tuple(dict.fromkeys(variant.search for variant in VARIANTS))


class AnchorGate:
    """Apply the same rounded gamma as the native no-increment route."""

    def __init__(self, gate):
        self.layers = gate.layers

    def project(self, target, values):
        gamma, weight = self.layers[target]
        return torch.nn.functional.linear((gamma * values).float(), weight)


def direction_order(arrays, basis):
    """Use only variation among fixed coarse representatives to pick directions."""
    variance = np.var(arrays['keys_a'], axis=1, dtype=np.float64)
    if basis == 'dual':
        variance = .4 * variance + .6 * np.var(arrays['keys_m'], axis=1, dtype=np.float64)
    return np.argsort(-variance, axis=1, kind='stable')


def compact_bank(arrays, coords, directions):
    """Restrict normalized keys to the chosen directions and renormalize.

    Centering removes the original common offset. Renormalization cancels the
    original full-width scale. A zero tail preserves the shared layer-1 layout.
    """
    result = dict(arrays)
    for field in ('keys_a', 'keys_m'):
        keys = arrays[field]
        packed = np.zeros_like(keys)
        packed[0] = keys[0]
        for i, selected in enumerate(directions[1:], 1):
            partial = keys[i][:, selected].copy(order='C')
            partial -= partial.mean(axis=1, keepdims=True, dtype=np.float32)
            norm = np.linalg.norm(partial, axis=1, keepdims=True)
            np.divide(partial, norm, out=packed[i, :, :len(selected)],
                      where=(norm > 0) & np.isfinite(norm))
        result[field] = packed
    return result, coords


def bounded(keys):
    norm2 = np.einsum('...i,...i->...', keys, keys, dtype=np.float64)
    return bool(np.all(norm2 <= MAX_KEY_NORM2))


class History(replay.WeightedHistory):
    def __init__(self, variant, bank, dots, *, coarse_delta, token_projector, observe):
        super().__init__(*bank, policy='lru', capacity=64,
                         target_layers=TARGETS, value_layers=INTERNAL_VALUES)
        self.variant, self.dots = variant, dots
        self.observe = observe
        # Per target and bank: dense attention rows, executed rows, active searches.
        self.pruning = np.zeros((26, 2, 3), dtype=np.int64)
        self.bounded_coarse = not variant.prune or bounded(self.coarse['keys_a'][1:])
        self.bounded_fine = True
        self.coarse_delta = coarse_delta if variant.projected else None
        self.fine_delta = np.empty((len(replay.LAYERS), self.capacity, 64), np.float32) if variant.projected else None
        self.token_projector = token_projector if variant.projected else None

    def score_eligible(self, source, layer, qa, qm, legal, previous):
        mode = self.variant
        if layer == 0 or (mode.basis == 'dual' and mode.width == 64 and not mode.prune):
            return super()._score_layer(source, layer, qa, qm)
        bank = self.coarse if source == 'coarse' else self.fine
        scores = self._work[source]
        a, m = bank['keys_a'][layer], bank['keys_m'][layer]
        if mode.basis == 'residual':
            self.dots.single(a, qa, mode.width, scores['score'])
            return scores['score']
        args = (a, m, qa, qm, mode.width)
        scratch = (scores['a'], scores['m'], scores['score'])
        rows = len(a)
        if mode.prune and (self.bounded_coarse if source == 'coarse' else self.bounded_fine):
            incumbent = -np.inf if previous is None else previous[0]
            computed = self.dots.prune(*args, legal, incumbent, *scratch)
        else:
            self.dots.dual(*args, *scratch)
            computed = rows
        if mode.prune and self.observe:
            self.pruning[layer, int(source == 'fine')] += (rows, computed, 1)
        return scores['score']

    def commit(self, record, coordinate, **kwargs):
        result = super().commit(record, coordinate, **kwargs)
        if result['action'] == 'insert':
            slot = result['slot']
            if self.variant.prune and self.bounded_fine:
                self.bounded_fine = bounded(record['keys_a'][1:])
            if self.token_projector is not None:
                a = torch.from_numpy(record['a'][2:27]).view(torch.bfloat16)
                m = torch.from_numpy(record['m'][1:26]).view(torch.bfloat16)
                self.fine_delta[:, slot] = self.token_projector.project(m, a).numpy()
        return result

    def contribution(self, target, match):
        bank = self.coarse_delta if match['source'] == 'coarse' else self.fine_delta
        # Access is synchronous with match; publication occurs after all targets.
        return torch.from_numpy(bank[target-2, match['row']])


def score_eligible(state, source, layer, qa, qm, legal, previous):
    if isinstance(state, History):
        return state.score_eligible(source, layer, qa, qm, legal, previous)
    return state._score_layer(source, layer, qa, qm)


@contextmanager
def installed():
    # Reuse causal masking, accounting, cross-bank tie order and LRU mutation.
    chooser = _derive(matcher._bank_winner, [
        ('scores = state._score_layer(source, li, qa, qm)',
         'scores = score_eligible(state, source, li, qa, qm, legal, previous)')],
        score_eligible=score_eligible)
    with matcher.installed(), patch.object(matcher, '_bank_winner', chooser):
        yield


class Predictor(ScoredPredictor26):
    def __init__(self, history, params, native, projections, rules):
        super().__init__(history, *params)
        self.variant = history.variant
        self.algorithm = native
        self.projections = projections
        self.rules = rules

    def predict(self, target, z, query_a, query_m, *, request_id, group, step, cutoff):
        variant = self.variant
        proj = self.projections[target]
        anchor = None
        if variant.basis == 'residual':
            anchor = proj.base(z)
            keys, valid, zero = proj.residual_key(anchor)
        elif variant.width < 64:
            keys, valid, zero = proj.dual(query_a, query_m)
        else:
            features = self.native.match(target, query_a, query_m, 0)
            keys, valid, zero = features.keys, features.valid, features.zero
        qa, qm = keys.numpy()
        match = self.state.match(target-1, qa, qm, request_id=request_id,
                                 group=group, step=step, cutoff=cutoff)
        reason = next(('zero_query' if zero[i] else 'nonfinite_query'
                       for i in range(2) if not valid[i]), None) or match['fallback_reason']
        selected = None if reason or match['coordinate'] is None else match
        scale = 1.
        if selected is not None and step and self.rules is not None:
            threshold, low_scale = self.rules[target-2]
            if match['score'] <= threshold:
                scale = low_scale
        state, ids = None, None
        if variant.projected:
            if anchor is None:
                anchor = proj.base(z)
            effective_scale = scale if selected is not None else 0.
            delta = self.state.contribution(target, selected) if effective_scale else anchor
            ids, scores = self.algorithm.rank(anchor, delta, effective_scale)
        projected_fallback = variant.projected and ids is None
        if ids is None:
            route = self._scored.routes[target].route
            if selected is not None and scale != 0.:
                raw_m, raw_a = self.state.values(selected, target)
                m = torch.from_numpy(raw_m).view(torch.bfloat16)
                a = torch.from_numpy(raw_a).view(torch.bfloat16)
                state, ids, finite, scores = (route(z, m, a, True) if scale == 1.
                                               else route(z, m * scale, a * scale, True))
            else:
                state, ids, finite, scores = route(z, z, z, False)
            if not finite:
                reason, selected = 'nonfinite_composed_state', None
        ids, scores = ids.tolist(), scores.tolist()
        return dict(ids=ids, state=state, candidate=selected['coordinate'] if selected else None,
                    source=selected['source'] if selected else None,
                    publish_seq=selected['publish_seq'] if selected else None,
                    score=selected['score'] if selected else None, fallback_reason=reason,
                    query_keys=keys, query_valid=valid, query_zero=zero,
                    raw_candidates=match['raw_candidates'], valid_candidates=match['valid_candidates'],
                    legal_publish_cutoff=cutoff, prediction_scores=scores,
                    schedule_ids=scheduling_order(ids, scores), scale=scale,
                    projected_fallback=projected_fallback)


class Shared:
    """Prepare one read-only bank per key definition and borrow the full Gate."""

    def __init__(self, native, params, bank, build, embedding, guard):
        from time import perf_counter

        started = perf_counter()
        self.native, self.params = native, params
        gate, _, provider, _ = params
        self.dots = native.DotProducts(*provider)
        single = replay.residual_bank(bank, build, embedding, AnchorGate(gate), guard)
        self.banks, self.projections, self.directions = {}, {}, {}
        for basis, source in (('dual', bank), ('residual', single)):
            order = direction_order(source[0], basis)
            for width in WIDTHS:
                chosen = np.sort(order[:, :width], axis=1).tolist()
                # Keep both the projection and the whole-width resident-layer update.
                chosen[0] = list(range(64))
                key = (basis, width)
                self.directions[key] = chosen
                self.banks[key] = source if width == 64 else compact_bank(*source, chosen)
                self.projections[key] = {layer: native.Projection(*gate.layers[layer], chosen[layer-1], basis == 'dual')
                                         for layer in replay.LAYERS}
                guard()
        self.index_seconds = perf_counter() - started
        started = perf_counter()
        gammas, weights = zip(*(gate.layers[layer] for layer in replay.LAYERS), strict=True)
        self.token_projector = native.TokenContributions(gammas, weights)
        values = bank[0]
        a = torch.from_numpy(values['values_a']).view(torch.bfloat16)
        m = torch.from_numpy(values['values_m']).view(torch.bfloat16)
        self.coarse_delta = np.stack([
            self.projections[BASELINE.search][layer].contribution(m[:, layer-1], a[:, layer]).numpy()
            for layer in replay.LAYERS])
        if not np.isfinite(self.coarse_delta).all():
            raise ValueError('Coarse bank contains a nonfinite projected contribution')
        self.delta_seconds = perf_counter() - started

    def predictor(self, variant, rules=None, *, observe=False):
        history = History(variant, self.banks[variant.search], self.dots,
                          coarse_delta=self.coarse_delta, token_projector=self.token_projector,
                          observe=observe)
        return Predictor(history, self.params, self.native, self.projections[variant.search], rules)


def native_contracts(shared):
    """Exercise score rounding, cutoff-safe ties, and the anchor-only limit."""
    rng = np.random.default_rng(17)
    rows = 64
    work = tuple(np.empty(rows, np.float32) for _ in range(3))
    sparse = np.empty(rows, np.float32)
    mask = np.ones(rows, dtype=bool)
    mask[1] = False
    for width in WIDTHS:
        for trial in range(16):
            a = np.zeros((rows, 64), np.float32)
            m = np.zeros_like(a)
            a[:, :width], m[:, :width] = rng.normal(size=(2, rows, width)).astype(np.float32)
            a /= np.linalg.norm(a, axis=1, keepdims=True)
            m /= np.linalg.norm(m, axis=1, keepdims=True)
            # Legal duplicated high keys in different tiles, and a masked copy.
            a[[1, 48]], m[[1, 48]] = a[0], m[0]
            qa, qm = a[0].copy(), m[0].copy()
            if trial % 2:
                qa[:] = a[40]
            shared.dots.dual(a, m, qa, qm, width, *work)
            dense = work[-1].copy()
            evaluated = shared.dots.prune(a, m, qa, qm, width, mask, -np.inf, work[0], work[1], sparse)
            actual, expected = sparse.max(where=mask, initial=-np.inf), dense.max(where=mask, initial=-np.inf)
            if not 0 < evaluated <= rows or actual != expected or not np.array_equal(
                    mask & (sparse == actual), mask & (dense == expected)):
                raise ValueError(f'Bounded search failed dense ties at width {width}')
            direct = .4 * (np.ascontiguousarray(a[:, :width]) @ qa[:width])
            direct += .6 * (np.ascontiguousarray(m[:, :width]) @ qm[:width])
            np.testing.assert_allclose(dense, direct, rtol=1e-5, atol=2e-7)

    gate, _, _, scored = shared.params
    for target in (2, 12, 25):
        gamma, weight = gate.layers[target]
        old = scored.ScoredRoute(gamma, weight)
        proj = shared.projections[BASELINE.search][target]
        for row in range(8):
            z = torch.from_numpy(rng.normal(size=2048).astype(np.float32)).to(torch.bfloat16)
            anchor = proj.base(z)
            ids, scores = shared.native.rank(anchor, anchor, 0.)
            _, ref_ids, _, ref_scores = old.route(z, z, z, False)
            if not (torch.equal(ids, ref_ids) and torch.equal(scores, ref_scores)):
                raise ValueError(f'Zero correction changed the original route at {target}, row {row}')
    return dict(bounded_synthetic=48, zero_correction_exact=24,
                coarse_norm_check=bounded(shared.banks[BASELINE.search][0]['keys_a'][1:]))
