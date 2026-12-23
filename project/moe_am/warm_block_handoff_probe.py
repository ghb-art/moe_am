"""Short-request probes for equivalence, model-stream waits, and native IDs."""

from contextlib import contextmanager
import hashlib
import time
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import warm_block_layer_probe as timeline


def update_tensor(digest, value):
    import torch

    digest.update(value.detach().reshape(-1).contiguous().view(torch.uint8).numpy().tobytes())


@contextmanager
def equivalence(ctx):
    """Hash true inputs, fine keys, composed states, IDs, and scores in smoke only."""
    from .coarse1000_layer1_eval import Request26

    history, route = hashlib.sha256(), hashlib.sha256()
    counts = dict(tokens=0, routed=0)
    routes = ctx.cpu_history.predictor.native.routes
    originals = dict(routes)
    finish = Request26.finish_token

    def commit(request):
        for value in (request.current['e', 0], request.a, request.m):
            update_tensor(history, value)
        for values in (request.ka, request.km, request.valid, request.zero):
            history.update(values.tobytes())
        counts['tokens'] += 1
        return finish(request)

    class Route:
        def __init__(self, layer, original):
            self.layer, self.original = layer, original

        def route(self, *args):
            state, ids, finite, scores = self.original.route(*args)
            route.update(bytes((self.layer, int(finite))))
            for value in (args[0], state, ids, scores):
                update_tensor(route, value)
            counts['routed'] += 1
            return state, ids, finite, scores

    routes.update({layer: Route(layer, original) for layer, original in originals.items()})
    try:
        with patch.object(Request26, 'finish_token', commit):
            yield lambda: dict(**counts, truth_and_keys_sha256=history.hexdigest(),
                               route_state_and_ids_sha256=route.hexdigest())
    finally:
        routes.update(originals)


@contextmanager
def native_ids(get_probe):
    """Split the old native-ID bracket at the real CPU delivery and demand entry."""
    from . import cpu_pooled_runner

    stamps = {}
    def stamp(layer, name):
        probe = get_probe()
        if probe is not None and probe.step is not None:
            values = stamps.setdefault((probe.step, layer), {})
            values[name] = time.perf_counter_ns()

    def decode(*args, **kwargs):
        # The admitted request installs the native and shared-branch handlers
        # after this probe. Resolve the same live binding as the original.
        return cpu_pooled_runner.decode_experts_forward(*args, **kwargs)

    measured = _derive(cpu_pooled_runner.grouped_forward, (
        ("    cpu_ids = ids.detach().reshape(-1).to('cpu').tolist()",
         "    stamp(layer, 'transfer_start')\n"
         "    host_ids = ids.detach().reshape(-1).to('cpu')\n"
         "    stamp(layer, 'transfer_end')\n"
         "    cpu_ids = host_ids.tolist()\n"
         "    stamp(layer, 'ids_ready')"),
        ('    if concurrent:\n        cache.begin_demand(keys)\n',
         "    stamp(layer, 'demand_start')\n"
         '    if concurrent:\n        cache.begin_demand(keys)\n'
         "    stamp(layer, 'demand_registered')\n"),
    ), stamp=stamp, decode_experts_forward=decode)
    with patch.object(cpu_pooled_runner, 'grouped_forward', measured):
        yield stamps


def resolve(result, probe, stamps):
    from .warm_block_layer_report import stages

    definition = (
        ('before_ID_transfer', 'gate_end', 'transfer_start'),
        ('ID_transfer_CPU_wall', 'transfer_start', 'transfer_end'),
        ('ID_unpack', 'transfer_end', 'ids_ready'),
        ('demand_key_preparation', 'ids_ready', 'demand_start'),
        ('demand_registration', 'demand_start', 'demand_registered'),
        ('demand_dispatch_remainder', 'demand_registered', 'native_ids'),
    )
    out = []
    trace = probe.resolve(result, result['shared_copy'])
    if len(stamps) != trace['steps'] * 26:
        raise ValueError('Incomplete same-request real ID markers')
    for step, token in enumerate(trace['tokens']):
        for layer, (gpu, cpu, wait, copies, _) in enumerate(token[2]):
            split = {}
            if layer:
                marks = dict(stamps[step, layer],
                             gate_end=probe.layers[step, layer]['gate_end'][1],
                             native_ids=probe.layers[step, layer]['native_ids'][1])
                split = {key: marks[end] - marks[start] for key, start, end in definition}
                if min(split.values()) < 0:
                    raise ValueError('Real ID CPU markers ran out of order')
            out.append(dict(step=step, layer=layer, demand_copies=copies,
                            stream_ns=stages(gpu, wait, layer),
                            cpu_ns={**stages(cpu, 0, layer), **split}))
    return out
