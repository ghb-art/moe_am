"""Exact CPU fine-history key construction for the fixed group predictor."""

from functools import wraps
from pathlib import Path

from paper80_v2.resident import _derive

from . import deepseek_grouped_13g as baseline
from . import history_bitwidth_native
from . import residual_history_projection_reuse_runtime as reuse
from . import residual_mixed_groups as mixed
from .residual_anchor_core import DirectRequest


NAME = 'moe_fine_history_keys_v1'
SOURCE = Path(__file__).with_suffix('.cpp')
_SOURCE_EDIT = (("with_name('history_bitwidth_kernel.cpp')", "with_name('fine_history_keys.cpp')"),)
build = _derive(history_bitwidth_native.build, _SOURCE_EDIT, NAME=NAME)
load = _derive(history_bitwidth_native.load, _SOURCE_EDIT, NAME=NAME)


def non_heads(plan):
    return tuple(target for target in range(1, 27) if target not in plan.anchors)


def make_builder(native, gate_layers, plan):
    builder = native.FineKeyBuilder()
    for layer in non_heads(plan):
        builder.add_layer(layer, *gate_layers[layer])
    return builder


def fill_keys(request, builder):
    builder.fill(request.current['e', 0], request.a, request.m,
                 request.ka, request.km, request.valid, request.zero)


def _fill(request):
    fill_keys(request.request, request.request.predictor.fine_key_builder)


# Native fill happens only after all the original reveal and causality checks.
# The same Python preparation and commit still compute and check every flag.
_reveal = _derive(DirectRequest.consume, (
    ("def consume(self, step, anchor, buffer, audit=None):\n"
     "    if anchor is not None:\n        return self.predict(step, anchor, buffer)",
     "def consume(self, step, buffer):"),
    ('tuple(self.anchors) != ANCHORS', 'tuple(self.anchors) != self.plan.anchors'),
    ('source_layer(target, self.earlier)', 'self.plan.source(target)'),
    ('    started = original.perf_counter_ns()\n', ''),
    ('    self._fill_keys(1)\n', ''),
    ('            if target not in self.anchors:\n                self._fill_keys(target)\n', ''),
    ("    committed = req.finish_token()\n"
     "    if self.earlier and committed['action'] == 'insert':\n"
     "        self._commit_delta(committed['slot'], phases)\n"
     "    self.commits += 1\n"
     "    self.commit_ns += original.perf_counter_ns() - started\n"
     "    self.z = None\n"
     "    self.anchors.clear()", "    _fill(self)\n    return phases"),
), _fill=_fill)


class FineKeyRequest(reuse.ProjectionReuseRequest):
    consume = baseline.rebind(reuse.ProjectionReuseRequest.consume, _reveal_history=_reveal)


def loader_for(plans, request_plan, native):
    """Attach a single builder using the same CPU Gate tensors already loaded."""
    # The loader is derived from load_predictors. Bind at its constructor to
    # borrow parameters without loading another set of Gate weights.
    def load_predictor(state, params, module, projections, rules, factory):
        predictor = factory(state, params, module, projections, rules)
        predictor.fine_key_builder = make_builder(native, params[0].layers, request_plan)
        return predictor

    from .residual_group_sweep_core import load_predictors

    # The generated loader has no source file. Derive from its source once
    # with the same fixed layout edits as mixed.make_loader.
    mixed_layout = (
        ('tables = {span: make_tables(next(PLANS[m] for m in methods if len(PLANS[m].caps) == span),\n'
         '                                        arrays, phases, anchor_gate, projections, replay)\n'
         '                      for span in {len(PLANS[m].caps) for m in methods}}',
         'tables = {name: make_tables(PLANS[name], arrays, phases, anchor_gate, projections, replay) for name in methods}'),
        ('adapted, delta = tables[len(plan.caps)]', 'adapted, delta = tables[method]'),
    )
    return _derive(load_predictors.__wrapped__, (*mixed_layout, (
        'predictor = Predictor(state, params, native, projections, rules)',
        'predictor = load_predictor(state, params, native, projections, rules, Predictor)',
    )), PLANS=plans, make_tables=mixed.make_tables, load_predictor=load_predictor)
