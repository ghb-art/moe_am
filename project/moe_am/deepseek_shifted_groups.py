"""Specified eight-group source layout, on the existing CPU residual predictor."""

from copy import copy
from dataclasses import dataclass
from functools import cached_property
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_grouped_13g_current as current
from . import residual_group_sweep_core as core
from . import residual_group_sweep_ours_runtime as live
from . import residual_mixed_groups as mixed


GROUPS = ((0, (1, 2)), (1, (3, 4, 5)), (4, (6, 7, 8)), (7, (9, 10, 11)),
          (10, (12, 13, 14)), (13, (15, 16, 17, 18)), (17, (19, 20, 21, 22)),
          (21, (23, 24, 25, 26)))
TARGETS = tuple(range(1, 27))


@dataclass(frozen=True)
class Layout:
    groups: tuple = GROUPS

    def __post_init__(self):
        flat = tuple(layer for source, targets in self.groups for layer in targets)
        sources = tuple(source for source, _ in self.groups)
        if (flat != TARGETS or sources != tuple(sorted(set(sources))) or
                any(not 0 <= source < targets[0] for source, targets in self.groups)):
            raise ValueError('Expected ordered causal groups covering physical layers 1–26')

    @cached_property
    def anchors(self):
        return tuple(targets[0] for _, targets in self.groups)

    @cached_property
    def inputs(self):
        return {source: (targets[0],) for source, targets in self.groups}

    @cached_property
    def by_anchor(self):
        return {targets[0]: (source, targets) for source, targets in self.groups}

    @cached_property
    def earlier(self):
        return {target: source for source, targets in self.groups[1:] for target in targets}

    @cached_property
    def caps(self):
        tails = {targets[-1] for _, targets in self.groups if len(targets) > 1}
        return tuple(5 if target in tails else 6 for target in TARGETS)

    def source(self, anchor):
        return self.by_anchor[anchor][0]

    def targets(self, anchor):
        return self.by_anchor[anchor][1]

    def width(self, target):
        return self.caps[target - 1]


PLAN = Layout()
collect_residuals = _derive(core.collect_residuals, (
    ('    ), phases=phases)',
     "        ('    z = zero\\n', '    z = zero\\n    phases[0] = z\\n'),\n    ), phases=phases)"),
))


def first_prefix(a, m):
    end = len(PLAN.targets(1))
    return (m[..., :end, :].float() + a[..., 1:end + 1, :].float()).cumsum(dim=-2)


def make_tables(plan, arrays, phases, gate, projections, replay):
    if plan is not PLAN:
        return mixed.make_tables(plan, arrays, phases, gate, projections, replay)
    import numpy as np
    import torch

    keys = arrays['keys_a'].copy()
    for head in plan.anchors:
        key, valid, _ = replay._normalized_projected(gate, head, phases[plan.source(head)], 64)
        if not valid.all():
            raise ValueError(f'Invalid fixed historical source at shifted head {head}')
        keys[head - 1] = key
    prefix = first_prefix(*(torch.from_numpy(arrays[f'values_{branch}']).view(torch.bfloat16)
                            for branch in ('a', 'm')))
    zero = torch.zeros((), dtype=torch.float32)
    delta = np.stack([
        (gate.project(l, phases[l]) - gate.project(l, phases[plan.earlier[l]])).numpy()
        if l in plan.earlier else projections[l].contribution(prefix[:, l - 1], zero).numpy()
        for l in TARGETS
    ])
    if not np.isfinite(delta).all():
        raise ValueError('Nonfinite shifted historical projection')
    return dict(arrays, keys_a=keys, keys_m=keys), delta


def loader(original_plan):
    # The two layouts share the canonical 384 coordinates and Gate objects.
    return _derive(core.load_predictors.__wrapped__, (
        ('for l in replay.LAYERS}', 'for l in TARGETS}'),
        ('tables = {span: make_tables(next(PLANS[m] for m in methods if len(PLANS[m].caps) == span),\n'
         '                                        arrays, phases, anchor_gate, projections, replay)\n'
         '                      for span in {len(PLANS[m].caps) for m in methods}}',
         'tables = {m: make_tables(PLANS[m], arrays, phases, anchor_gate, projections, replay) for m in methods}'),
        ('adapted, delta = tables[len(plan.caps)]', 'adapted, delta = tables[method]'),
        ('                predictor = Predictor(state, params, native, projections, rules)',
         '                if method == "shifted":\n'
         '                    # The retained predictor indexes thresholds by target - 2.\n'
         '                    # Layer 1 has no frozen threshold and uses unit scale.\n'
         '                    target_rules = (*rules, (0., 1.))\n'
         '                    target_projections = projections\n'
         '                else:\n'
         '                    target_rules = rules\n'
         '                    target_projections = {l: projections[l] for l in replay.LAYERS}\n'
         '                predictor = Predictor(state, params, native, target_projections, target_rules)'),
    ), PLANS=dict(fixed=original_plan, shifted=PLAN), TARGETS=TARGETS,
       make_tables=make_tables, collect_residuals=collect_residuals)


def predictor_for(reference):
    import numpy as np
    import torch

    from .grouped_fine_history import GroupHeadHistory

    class ShiftedHistory(GroupHeadHistory):
        def contribution(self, target, match):
            bank = self.coarse_delta if match['source'] == 'coarse' else self.fine_delta
            return torch.from_numpy(bank[target - 1, match['row']])

    predictor = copy(reference)
    predictor.state = ShiftedHistory(reference.state, PLAN.anchors)
    predictor.state.fine_delta = np.empty((26, predictor.state.capacity, 64), np.float32)
    return predictor


def capture_type(base_capture):
    from .grouped_fine_history import GroupHeadRequest
    from .residual_anchor_capture import make_capture
    from .residual_history_projection_reuse_runtime import capture_types, source_for_history

    class ShiftedRequest(GroupHeadRequest):
        def project_delta(self, phases, destination):
            req = self.request
            prefix = first_prefix(req.a, req.m)
            for layer, projection in req.predictor.projections.items():
                if layer in PLAN.earlier:
                    source = phases[PLAN.earlier[layer]]
                    delta = projection.base(phases[layer]) - source_for_history(self, layer, projection, source)
                else:
                    add = prefix[layer - 1]
                    delta = projection.contribution(add, add.new_zeros(()))
                destination[layer - 1] = delta.reshape(-1).numpy()

    _, base = capture_types(base_capture, PLAN)

    class ShiftedCapture(base):
        request_type = ShiftedRequest

        # Pre-norm publication is needed only at the eight group sources.
        install = _derive(base.install, ((
            '        add(block.post_attention_layernorm.register_forward_pre_hook',
            '        if layer in self.sources:\n'
            '            add(block.post_attention_layernorm.register_forward_pre_hook',
        ),))

        # Layer 2 is still reported by the shared actor, now released with layer 1.
        _enqueue = _derive(make_capture(True)._enqueue, (
            ('    producer.record(self.torch.cuda.current_stream())',
             '    if target == 1:\n'
             '        self.layer2_release_ns[step] = started\n'
             '    producer.record(self.torch.cuda.current_stream())'),
        ))

    return ShiftedCapture


runner_factory = _derive(live.request_runner, (
    ("        ('            for layer in range(1,27):stack.callback', '            for layer in range(2,27):stack.callback'),\n", ''),
    ("        ('expected_predictions=steps*26', 'expected_predictions=steps*25'),\n", ''),
))


def shifted_runner(underlying):
    def run(ctx, *args, **kwargs):
        from . import cpu_background_runtime
        from .first_layer_prefetch_runtime import ExtendedIdSink

        class AllTargetsArbiter(cpu_background_runtime.BackgroundArbiter):
            def __init__(self, *args, **kwargs):
                kwargs['targets'] = TARGETS
                super().__init__(*args, **kwargs)

        with (patch.object(cpu_background_runtime, 'BackgroundArbiter', AllTargetsArbiter),
              patch.object(ctx.sink, 'inner', ExtendedIdSink(ctx.sink.inner))):
            return underlying(ctx, *args, **kwargs)
    return run


def measure(ctx, components, record, metadata, *, maximum, buffers, predictor, smoke):
    pool, _ = buffers
    if not hasattr(pool, 'shifted_capture'):
        _, captured = current.base.accepted.previous.existing.mixed_capture(PLAN)
        pool.shifted_capture = capture_type(captured)
    with (patch.object(pool, 'early_history_types', {'reuse': pool.shifted_capture}, create=True),
          patch.object(current.policy, 'installed', current.installed)):
        return current.base.accepted.measure(ctx, (*components[:-1], shifted_runner(runner_factory())),
            record, metadata, maximum=maximum, buffers=(pool, pool.shifted_capture),
            predictor=predictor, smoke=smoke, diagnose=False)
