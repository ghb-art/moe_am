"""Parameterize the validated warm-cache block predictor by its rank prefix."""

from functools import lru_cache
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import warm_block3_policy as block, warm_block3_probe as device, warm_lookahead_policy as rolling


TARGETS = range(2, 27)


@lru_cache(maxsize=9)
def prepare(caps):
    """Use identical scoring and deadlines with blocks of three or four."""
    if len(caps) not in (3, 4) or any(type(k) is not int or not 1 <= k <= 6 for k in caps):
        raise ValueError('Expected a three- or four-layer Top-k plan within the original Top-6')
    span = len(caps)
    anchors = tuple(range(2, 27, span))
    limits = dict(enumerate(caps, 1))

    def horizon(target):
        return (target - 2) % span + 1

    class Previews(block.BlockPreviews):
        after = _derive(rolling.Previews.after, (
            ('min(layer + 2, 26)', 'min(layer + span - 1, 26)'),
            ('        ranked = ()', '        ranked, native_ids, probabilities = (), [], []'),
            ('                    ranked = tuple(scheduling_order(ids.tolist(), scores.tolist()))',
             '                    native_ids, probabilities = ids.tolist(), scores.tolist()\n'
             '                    ranked = scheduling_order(native_ids, probabilities)'),
            ('ranked_ids=ranked, ready_ns=ready, core_ns=ready - started)',
             'ranked_ids=ranked, predicted_ids=native_ids, prediction_scores=probabilities,\n'
             '                         ready_ns=ready, core_ns=ready - started)'),
        ), span=span)

        def matched(self, layer_index, request_id, step, cutoff, winner):
            if layer_index + 1 not in anchors:
                raise ValueError('A non-anchor attempted a history lookup')
            rolling.Previews.matched(self, layer_index, request_id, step, cutoff, winner)

        verify = _derive(block.BlockPreviews.verify, (), horizon=horizon)

    actor_scope = _derive(block._actor_scope.__wrapped__, (), ANCHORS=anchors)
    installed = _derive(block.installed.__wrapped__, (), BlockPreviews=Previews, _actor_scope=actor_scope)
    delivered = _derive(block._delivered, (), ANCHORS=anchors)
    runner = _derive(block.runner, (), _delivered=delivered)()
    submit = _derive(block.submit, (), CAPS=limits, horizon=horizon)()

    class Probe(device.Probe):
        resolve = _derive(device.Probe.resolve, (), horizon=horizon)

    capture = _derive(device.capture.__wrapped__, (), Probe=Probe)
    return SimpleNamespace(caps=limits, span=span, anchors=anchors, horizon=horizon,
                           previews=Previews, installed=installed, runner=runner, submit=submit,
                           capture=capture)


def counts_for(policy):
    from .warm_block3 import forecast_counts

    return _derive(forecast_counts, (
        ('    from .warm_block3_policy import ANCHORS, CAPS, horizon\n\n', ''),
        ("twoahead_started=counts[2]['copies'] + counts[3]['copies']",
         "twoahead_started=sum(c['copies'] for h, c in counts.items() if h > 1)"),
    ), ANCHORS=policy.anchors, CAPS=policy.caps, horizon=policy.horizon)
