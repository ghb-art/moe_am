"""Use the same MoE-Infinity transport for each group and offer plan."""

from contextlib import ExitStack, contextmanager
from functools import partial
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import infinity6544 as control, infinity6544_capture, infinity6544_predictor
from . import infinity6544_stream, infinity6544_transport, residual_anchor_capture as previous
from .residual_group_sweep_core import PLANS, Request, load_predictors


def types_for(plan):
    sources = {source: targets[0] for source, targets in plan.inputs.items()}
    slots = {anchor: index for index, anchor in enumerate(sources.values())}
    messages = len(sources) + 1
    anchor_count = len(plan.anchors)
    DirectCapture = previous.make_capture(earlier=True)

    class Buffers:
        def __init__(self, torch, smoke):
            self.values = torch.empty((64, 54, 2048), dtype=torch.bfloat16, pin_memory=True)
            self.anchors = torch.empty((64, messages - 1, 2048), dtype=torch.bfloat16, pin_memory=True)
            self.residuals = None
            self.stream = torch.cuda.Stream()
            self.events = [(torch.cuda.Event(), torch.cuda.Event()) for _ in range(64 * messages)]

    class Capture(DirectCapture):
        __init__ = _derive(infinity6544_capture.Capture.__init__, (
            ('self.request = Request(predictor, row, transport.publish, smoke)',
             'self.request = PlannedRequest(predictor, row, transport.publish, smoke)'),
            ('Queue(maxsize=64 * 8 + 1)', 'Queue(maxsize=64 * messages + 1)'),
        ), PlannedRequest=Request, messages=messages)

        _consume = _derive(DirectCapture._consume, (
            ('ANCHORS.index(target)', 'slots[target]'),
        ), slots=slots)

        finish = _derive(infinity6544_capture.Capture.finish, (
            ('steps * 8', 'steps * messages'),
            ('steps * len(ANCHORS)', 'steps * anchor_count'),
            ('steps * 26', 'steps * anchor_count'),
        ), messages=messages, anchor_count=anchor_count)

    Capture.sources = sources
    submit = _derive(infinity6544_transport.Transport.publish, (
        ('CAPS[(layer - 2) % len(CAPS)]', 'plan.width(layer)'),
    ), plan=plan)

    class Transport(infinity6544_transport.Transport):
        publish = submit

    class Diagnostic(previous.DiagnosticTransport):
        def publish(self, step, layer, ranked):
            # The parent method's hard-coded prefetch cap does not apply here.
            self.ids_ready[step, layer] = perf_counter_ns()
            submit(self, step, layer, ranked)

        measurements = _derive(previous.DiagnosticTransport.measurements, (), ANCHORS=plan.anchors)

    return Buffers, Capture, Transport, Diagnostic


@contextmanager
def predictor_for(method, config, model, guard, budget, rows):
    with load_predictors(config, model, guard, budget, rows, (method,)) as modes:
        yield modes[method]


def stream(args, root, budget):
    plan = PLANS[args.arm]
    buffers, capture, transport, diagnostic = types_for(plan)
    args.config = root/'config.json'
    # Preserve model generation and dispatch, with diagnostic receipt access
    # enabled only on paired short runs outside formal timing.
    one = _derive(infinity6544_stream.one_request, (
        ('            intercept = Capture(model, observer, pool, predictor, row, transport, guard, smoke)',
         '            if smoke:\n'
         '                transport.bind_topology(engine.get_topology(model))\n'
         '            intercept = Capture(model, observer, pool, predictor, row, transport, guard, smoke)'),
        ("            result['forecasts'] = intercept.request.forecasts",
         "            result['forecasts'] = intercept.request.forecasts\n"
         "            result['offers'] = intercept.request.offers\n"
         "            result['prefetch_diagnostic'] = transport.measurements(native_ids)"),
    ))
    run = _derive(infinity6544_stream.run, (
        ('    limit, maximum = modes(args.phase)',
         "    limit, maximum = (cfg['smoke_requests'], 9) if args.phase == 'smoke' else (cfg['timing_requests'], 65)"),
        ("        if args.arm == 'prefetch6544':", '        if args.arm in PLANS:'),
        ('pinned_prediction_bytes=0 if pool is None else pool.values.nbytes',
         'pinned_prediction_bytes=pool.values.nbytes + pool.anchors.nbytes'),
    ), one_request=one, PLANS=PLANS)
    with ExitStack() as scopes:
        scopes.enter_context(patch.object(control, 'budget', budget))
        scopes.enter_context(patch.multiple(infinity6544_capture, Buffers=buffers, Capture=capture))
        scopes.enter_context(patch.object(infinity6544_predictor, 'load_predictor',
                                         partial(predictor_for, args.arm)))
        scopes.enter_context(patch.object(infinity6544_transport, 'Transport',
                                         diagnostic if args.phase == 'smoke' else transport))
        run(args)
