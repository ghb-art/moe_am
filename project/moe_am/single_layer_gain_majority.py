"""Run the same grouped Top-8 scheduler with full credit for a correct prefetch."""

from math import inf

from paper80_v2.resident import _derive

from . import single_layer_gain_policy as prior
from .shifted_rank6_cost import rebind


def gain_ns(probability, remaining_ns):
    copy_ns = prior.COPY_NS
    overrun_ns = max(0, copy_ns - max(0, remaining_ns))
    return probability * copy_ns - (1 - probability) * overrun_ns


def expiry_ns(deadline_ns, probability):
    """Exclusive latest submission time for positive gain under the same formula."""
    if probability > .5:
        return inf
    if probability == 0:
        return -inf
    minimum_remaining = prior.COPY_NS * (1 - 2 * probability) / (1 - probability)
    return deadline_ns - minimum_remaining


class MajorityGain(prior.LayerGain):
    process = _derive(prior.LayerGain.process, ((
        "row['gain_deadline_ns'] - (1 - probability) * COPY_NS",
        "expiry_ns(row['gain_deadline_ns'], probability)",
    ),), gain_ns=gain_ns, expiry_ns=expiry_ns)


# The original submission path rejects when now >= expiry, a gate has closed,
# a nearer layer owns the queue, or a required copy is pending.
_measure = rebind(prior.measure_case, LayerGain=MajorityGain)


def measure_case(*args, **kwargs):
    result = _measure(*args, **kwargs)
    result['method'] = 'gain50'
    return result
