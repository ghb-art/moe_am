"""Forecast 6544 groups from a real residual, with optional earlier history keys."""

from contextlib import contextmanager

from paper80_v2.resident import _derive

from . import infinity6544_predictor as original
from .warm_block_handoff import ANCHORS, CAPS


ORIGINAL_LOADER = original.load_predictor.__wrapped__


def source_layer(anchor, earlier):
    if anchor not in ANCHORS:
        raise ValueError(f'{anchor} is not a prediction group')
    return anchor - (2 if earlier and anchor != ANCHORS[0] else 1)


EARLY_SOURCE = {
    target: source_layer(anchor, True)
    for anchor in ANCHORS[1:]
    for target in range(anchor, min(anchor + len(CAPS), 27))
}


def reconstruct(fields):
    """Recover the true post-attention residuals in native BF16 addition order."""
    z = fields[0] + fields[1]
    yield z
    for physical in range(1, 27):
        z = (z + fields[physical * 2]) + fields[physical * 2 + 1]
        yield z


def earlier_bank(replay, bank, build, embedding, gate, guard):
    import numpy as np

    phases = {}
    before = '        key, valid, _ = _normalized_projected(gate, target, z, 64)'
    collect = _derive(replay.residual_bank, (
        (before, '        phases[target - 1] = z\n' + before),
        ('    return dict(arrays, keys_a=keys_a, keys_m=keys_m), coordinates',
         '    phases[26] = (z + moe[:, 25]) + attention[:, 26]\n'
         '    return dict(arrays, keys_a=keys_a, keys_m=keys_m), coordinates'),
    ), phases=phases)
    arrays, coordinates = collect(bank, build, embedding, gate, guard)
    for anchor in ANCHORS[1:]:
        key, valid, _ = replay._normalized_projected(gate, anchor, phases[EARLY_SOURCE[anchor]], 64)
        if not valid.all():
            raise ValueError('Earlier history contains an invalid source-phase key')
        arrays['keys_a'][anchor - 1] = arrays['keys_m'][anchor - 1] = key
    # The correction is in the score space of the target Gate at both endpoints.
    delta = np.stack([
        (gate.project(target, phases[target]) -
         gate.project(target, phases[EARLY_SOURCE[target]])).numpy()
        for target in EARLY_SOURCE
    ])
    return arrays, coordinates, delta


@contextmanager
def load_predictor(config, model_path, guard, budget, rows, *, earlier=False):
    edits = [('@contextmanager\n', ''), (
        '            state = History(variant, (arrays, coords), native.DotProducts(*blas),\n'
        '                            coarse_delta=delta, token_projector=projector, observe=False)\n'
        '            predictor = algorithm.Predictor(state, (gate, matcher, blas, load_scored()),\n'
        '                                            native, projections, rules)',
        '            scored = load_scored()\n'
        '            def new_peer():\n'
        '                state = History(variant, (arrays, coords), native.DotProducts(*blas),\n'
        '                    coarse_delta=delta, token_projector=None if earlier else projector,\n'
        '                    observe=False)\n'
        '                return algorithm.Predictor(state, (gate, matcher, blas, scored),\n'
        '                                           native, projections, rules)\n'
        '            predictor = new_peer()\n'
        '            predictor.new_peer = new_peer',
    )]
    if earlier:
        edits.extend((
            ('            arrays, coords = replay.residual_bank(bank, build[\'traces\'], embedding,\n'
             '                                                  algorithm.AnchorGate(gate), guard)',
             '            arrays, coords, early_delta = earlier_bank(replay, bank, build["traces"],\n'
             '                embedding, algorithm.AnchorGate(gate), guard)'),
            ('            if len(rules) != 25', '            delta[4:] = early_delta\n'
             '            del early_delta\n'
             '            if len(rules) != 25'),
        ))
    prepare = _derive(ORIGINAL_LOADER, edits, earlier_bank=earlier_bank, earlier=earlier)
    with contextmanager(prepare)(config, model_path, guard, budget, rows) as predictor:
        yield predictor


class EvidenceRequest(original.Request):
    """Reuse the original forecast publication and group expansion."""

    _anchor = _derive(original.Request._anchor, (
        ('first = req.first(target, self.z)', 'first = self._evaluate(target)'),
    ))

    def __init__(self, predictor, row, publish, audit=False):
        super().__init__(predictor, row, publish, audit)
        self.matches = []

    def evaluate(self, target):
        return self.request.first(target, self.z)

    def _evaluate(self, target):
        value = self.evaluate(target)
        if self.smoke:
            names = ('candidate', 'source', 'publish_seq', 'legal_publish_cutoff', 'score',
                     'scale', 'fallback_reason', 'ids', 'schedule_ids', 'prediction_scores')
            self.matches.append((self.request.step, target, *(value[k] for k in names),
                                 int(value['raw_candidates']), int(value['valid_candidates'])))
        return value


class DirectRequest(EvidenceRequest):
    def __init__(self, predictor, row, publish, audit=False, *, earlier=False):
        super().__init__(predictor, row, publish, audit)
        self.earlier = earlier
        self.anchors = {}

    def evaluate(self, target):
        req = self.request
        if req.predicted or req.current:
            raise ValueError('The predictor may only see the current group residual')
        value = req.predictor.predict(target, self.z, None, None, request_id=req.id,
            group=req.group, step=req.step, cutoff=req.state.sequence)
        if self.earlier and target in EARLY_SOURCE and value['projected_fallback']:
            raise ValueError('An early forecast cannot fall back to a later-phase residual increment')
        keys = value['query_keys'].numpy()
        req.ka[target - 1], req.km[target - 1] = keys
        req.valid[target - 1] = value['query_valid']
        req.zero[target - 1] = value['query_zero']
        return value

    def predict(self, step, anchor, residual):
        if anchor == ANCHORS[0]:
            self.request.begin_token(step)
        if (self.request.step != step or len(self.anchors) >= len(ANCHORS)
                or anchor != ANCHORS[len(self.anchors)]):
            raise ValueError('Group residuals must arrive in causal order, once each')
        self.z = residual
        self.anchors[anchor] = residual
        self._anchor(anchor)

    def consume(self, step, anchor, buffer, audit=None):
        if anchor is not None:
            return self.predict(step, anchor, buffer)
        if self.request.step != step or tuple(self.anchors) != ANCHORS:
            raise ValueError('History commit reached an incomplete token')
        started = original.perf_counter_ns()
        req = self.request
        if self.smoke or self.earlier:
            phases = tuple(reconstruct(buffer))
            if self.smoke:
                for target, z in self.anchors.items():
                    self._check_z_against(z, phases[source_layer(target, self.earlier)])
        req.reveal('e', 0, buffer[0])
        req.reveal('a', 0, buffer[1])
        self._fill_keys(1)
        req.predicted.add(1)
        for physical in range(1, 27):
            req.reveal('m', physical - 1, buffer[physical * 2])
            req.reveal('a', physical, buffer[physical * 2 + 1])
            target = physical + 1
            if target < 27:
                if target not in self.anchors:
                    self._fill_keys(target)
                req.predicted.add(target)
        committed = req.finish_token()
        if self.earlier and committed['action'] == 'insert':
            self._commit_delta(committed['slot'], phases)
        self.commits += 1
        self.commit_ns += original.perf_counter_ns() - started
        self.z = None
        self.anchors.clear()

    def _check_z_against(self, value, expected):
        from .paired_residual_replay import bitwise_equal

        if not bitwise_equal(value, expected):
            raise ValueError('Delivered residual disagrees with native BF16 branch reconstruction')
        self.residual_checks += 1

    def _commit_delta(self, slot, phases):
        req = self.request
        prefix = (req.m[1:5].float() + req.a[2:6].float()).cumsum(dim=0)
        for target, projection in req.predictor.projections.items():
            if target in EARLY_SOURCE:
                delta = projection.base(phases[target]) - projection.base(phases[EARLY_SOURCE[target]])
            else:
                add = prefix[target - 2]
                delta = projection.contribution(add, add.new_zeros(()))
            req.state.fine_delta[target - 2, slot] = delta.reshape(-1).numpy()
