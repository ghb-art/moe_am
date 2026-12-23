"""Compare group sizes and prefetch widths with the same real-residual trigger."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from time import perf_counter_ns

from paper80_v2.resident import _derive

from . import residual_anchor_core as reference


@dataclass(frozen=True)
class Plan:
    caps: tuple

    @cached_property
    def anchors(self):
        return tuple(range(2, 27, len(self.caps)))

    def source(self, anchor):
        return 1 if anchor == 2 else anchor - 2

    def targets(self, anchor):
        return range(anchor, min(anchor + len(self.caps), 27))

    def width(self, target):
        return self.caps[(target - 2) % len(self.caps)]

    @cached_property
    def earlier(self):
        return {target: self.source(anchor) for anchor in self.anchors[1:]
                for target in self.targets(anchor)}

    @cached_property
    def inputs(self):
        groups = {}
        for anchor in self.anchors:
            groups.setdefault(self.source(anchor), []).append(anchor)
        return {source: tuple(targets) for source, targets in groups.items()}


PLANS = {name: Plan(caps) for name, caps in (
    ('6544', (6, 5, 4, 4)), ('6788', (6, 7, 8, 8)), ('77', (7, 7)), ('single6', (6,)),
)}
RANK_BUILD = Path('/opt/moe/data/execution/deepseek_wildchat_lru24g_paired_residual_6788_v1/native')


def collect_residuals(replay, bank, rows, embedding, gate, guard):
    phases = {}
    marker = '        key, valid, _ = _normalized_projected(gate, target, z, 64)'
    collect = _derive(replay.residual_bank, (
        (marker, '        phases[target - 1] = z\n' + marker),
        ('    return dict(arrays, keys_a=keys_a, keys_m=keys_m), coordinates',
         '    phases[26] = (z + moe[:, 25]) + attention[:, 26]\n'
         '    return dict(arrays, keys_a=keys_a, keys_m=keys_m), coordinates'),
    ), phases=phases)
    arrays, coords = collect(bank, rows, embedding, gate, guard)
    return arrays, coords, phases


def first_group_prefix(plan, a, m):
    end = min(2 + len(plan.caps), 27)
    return (m[..., 1:end - 1, :].float() + a[..., 2:end, :].float()).cumsum(dim=-2)


def make_tables(plan, arrays, phases, gate, projections, replay):
    import numpy as np
    import torch

    adapted = dict(arrays, keys_a=arrays['keys_a'].copy(), keys_m=arrays['keys_m'].copy())
    for anchor in plan.anchors[1:]:
        key, valid, _ = replay._normalized_projected(gate, anchor, phases[plan.source(anchor)], 64)
        if not valid.all():
            raise ValueError('Invalid earlier source-phase key')
        adapted['keys_a'][anchor - 1] = adapted['keys_m'][anchor - 1] = key
    prefix = first_group_prefix(plan, *(torch.from_numpy(arrays[f'values_{b}']).view(torch.bfloat16)
                                      for b in ('a', 'm')))
    zero = torch.zeros((), dtype=torch.float32)
    delta = np.stack([
        (gate.project(target, phases[target]) - gate.project(target, phases[plan.earlier[target]])).numpy()
        if target in plan.earlier else projections[target].contribution(prefix[:, target - 2], zero).numpy()
        for target in replay.LAYERS
    ])
    if not np.isfinite(delta).all():
        raise ValueError('A projected history correction is nonfinite')
    return adapted, delta


@contextmanager
def load_predictors(config, model_path, guard, budget, rows, methods, *, check_rank=False):
    import torch

    from . import history_bank_capacity as capacity, paired_residual_replay as replay
    from . import paired_residual_speed_core as algorithm, paired_residual_6788_rank as rank
    from .coarse_replay import context
    from .common import read_json, sha_file
    from .paired_residual_live_runtime import load_native
    from .paper1600_sealed_bank import load_banks
    from .wildchat_ready_cpu import load as load_scored

    native = load_native(config['extension'])
    wide = rank.load(RANK_BUILD) if any(max(PLANS[m].caps) > 6 for m in methods) else None
    if check_rank and wide is not None:
        rank.check_native(native, wide)
    calibration = config['calibration_path']
    variant = algorithm.Variant('residual', 64, projected=True)
    if sha_file(calibration) != config['calibration_sha256']:
        raise ValueError('The existing residual scaling rules changed')
    rules = tuple(tuple(row) for row in read_json(calibration)[variant.name])

    class History(algorithm.History):
        def match(self, *args, **kwargs):
            self.selected = super().match(*args, **kwargs)
            return self.selected

    class Predictor(algorithm.Predictor):
        predict = _derive(algorithm.Predictor.predict, (
            ('state, ids = None, None', 'state, ids, extra = None, None, ()'),
            ('ids, scores = self.algorithm.rank(anchor, delta, effective_scale)',
             'ids, scores, extra = self.rank(target, anchor, delta, effective_scale)'),
            ('projected_fallback=projected_fallback)', 'projected_fallback=projected_fallback, extra_ids=extra)'),
        ))

        def rank(self, target, base, delta, scale):
            extra = self.plan.width(target) - 6
            if extra > 0:
                return wide.rank_wide(base, delta, scale, extra)
            ids, scores = native.rank(base, delta, scale)
            return ids, scores, ()

    with algorithm.installed():
        with torch.inference_mode(), load_banks(guard=guard, budget=budget) as (loaded, build, _, _, embedding):
            arrays, coords, _ = loaded['candidate']
            order = read_json(capacity.previous.SELECTION)['representatives']
            bank = capacity.prefix(arrays, coords, order, 384)
            wanted_ids = {r['id'] for r in rows}
            wanted_groups = {r['document_group'] for r in rows}
            if any(r['request_id'] in wanted_ids or r['document_group'] in wanted_groups for r in bank[1]):
                raise ValueError('The paired request set overlaps the historical coarse bank')
            gate, matcher, blas = context(str(model_path))
            anchor_gate = algorithm.AnchorGate(gate)
            arrays, coords, phases = collect_residuals(replay, bank, build['traces'], embedding, anchor_gate, guard)
            projections = {l: native.Projection(*gate.layers[l], list(range(64)), False) for l in replay.LAYERS}
            tables = {span: make_tables(next(PLANS[m] for m in methods if len(PLANS[m].caps) == span),
                                        arrays, phases, anchor_gate, projections, replay)
                      for span in {len(PLANS[m].caps) for m in methods}}
            params = (gate, matcher, blas, load_scored())
            predictors = {}
            for method in methods:
                plan = PLANS[method]
                adapted, delta = tables[len(plan.caps)]
                state = History(variant, (adapted, coords), native.DotProducts(*blas),
                                coarse_delta=delta, token_projector=None, observe=False)
                predictor = Predictor(state, params, native, projections, rules)
                predictor.plan = plan
                predictors[method] = predictor
            del phases, loaded, build, embedding, bank, arrays
        yield predictors


class Request(reference.DirectRequest):
    def __init__(self, predictor, row, publish, audit=False):
        super().__init__(predictor, row, publish, audit, earlier=True)
        self.plan = predictor.plan
        self.offers = []

    evaluate = _derive(reference.DirectRequest.evaluate, (
        ('target in EARLY_SOURCE', 'target in self.plan.earlier'),
    ))

    predict = _derive(reference.DirectRequest.predict, (
        ('if anchor == ANCHORS[0]:', 'if anchor == self.plan.anchors[0]:'),
        ('len(self.anchors) >= len(ANCHORS)', 'len(self.anchors) >= len(self.plan.anchors)'),
        ('anchor != ANCHORS[len(self.anchors)]', 'anchor != self.plan.anchors[len(self.anchors)]'),
    ))

    consume = _derive(reference.DirectRequest.consume, (
        ('return self.predict(step, anchor, buffer)',
         'for target in self.plan.inputs[self.plan.source(anchor)]:\n'
         '            self.predict(step, target, buffer)\n'
         '        return'),
        ('tuple(self.anchors) != ANCHORS', 'tuple(self.anchors) != self.plan.anchors'),
        ('source_layer(target, self.earlier)', 'self.plan.source(target)'),
    ))

    def _commit_delta(self, slot, phases):
        req = self.request
        prefix = first_group_prefix(self.plan, req.a, req.m)
        for target, projection in req.predictor.projections.items():
            source = self.plan.earlier.get(target)
            if source is None:
                add = prefix[target - 2]
                delta = projection.contribution(add, add.new_zeros(()))
            else:
                delta = projection.base(phases[target]) - projection.base(phases[source])
            req.state.fine_delta[target - 2, slot] = delta.reshape(-1).numpy()

    def _publish(self, target, order, extra):
        step = self.request.step
        ranked = tuple(order)
        offered = (ranked + tuple(extra))[:self.plan.width(target)]
        self.publish(step, target, offered)
        if self.smoke:
            if len(set(offered)) != len(offered):
                raise ValueError('Duplicate predicted prefetch expert')
            self.forecasts.append((step, target, ranked))
            self.offers.append((step, target, offered))

    def _anchor(self, anchor):
        from .wildchat_ready_cpu import scheduling_order

        started = perf_counter_ns()
        first = self._evaluate(anchor)
        self.anchor_core_ns.append(perf_counter_ns() - started)
        self._publish(anchor, first['schedule_ids'], first['extra_ids'])
        predictor = self.request.predictor
        winner = self.request.state.selected
        self.request.state.selected = None
        failed = first['fallback_reason'] is not None or first['projected_fallback']
        scale = first['scale']
        for target in self.plan.targets(anchor)[1:]:
            order, extra = (), ()
            if not failed:
                base = predictor.projections[target].base(self.z)
                delta = predictor.state.contribution(target, winner) if scale else base
                ids, probabilities, extra = predictor.rank(target, base, delta, scale)
                if ids is not None:
                    order = scheduling_order(ids.tolist(), probabilities.tolist())
            self._publish(target, order, extra)
