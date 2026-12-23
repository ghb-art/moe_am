"""Vary the published forecast prefix on the grouped gain-based scheduler."""

from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import single_layer_gain_policy as base
from . import single_layer_gain_schedule_factors as factors
from . import single_layer_gain_wide as wide
from .common import digest
from .shifted_rank6_cost import rebind


WIDTHS = {'top6': 6, 'top7': 7, 'top8': 8}


def publication_for_width(width):
    if width == 8:
        return wide

    class PrefixScores(wide.LayerScores):
        candidates = _derive(wide.LayerScores.candidates, (
            ('    for expert in ranked:',
             '    if width == len(ranked):\n        return tuple(ranked), scores\n'
             '    for expert in ranked:'),
            ('range(2)', 'range(width - len(ranked))'),
        ), width=width)

    check = _derive(wide.checked_candidates, (('8 if ranked', 'width if ranked'),), width=width)
    install = contextmanager(rebind(wide.installed.__wrapped__, LayerScores=PrefixScores))
    return SimpleNamespace(installed=install,
                           summarize=rebind(wide.summarize, checked_candidates=check))


def prefix_quality(result, width):
    native = result['native_actual_ids']
    prefixes = range(6, width + 1)
    orders = {k: [] for k in prefixes}
    hits, actual = Counter(), 0
    for event in result['gate_events']:
        step, layer, candidates = event['step'], event['target'], event['prefetch_ids']
        routed = set(native[step][layer - 1])
        if step:
            actual += len(routed)
        for k in prefixes:
            offered = candidates[:k]
            orders[k].append((step, layer, offered))
            if step:
                hits[k] += len(routed.intersection(offered))
    return {str(k): dict(order_sha256=digest(orders[k]), hits=hits[k], actual=actual) for k in prefixes}


measure = _derive(base.measure_case, (
    ('    from . import single_layer_gain_wide as wide\n', ''),
    ('    return item', "    item['prefix_coverage'] = prefix_quality(result, width)\n    return item"),
), LayerGain=factors.NoExtraDrain, submit_reserved=factors.no_extra_submit, prefix_quality=prefix_quality)

MEASURE = {method: rebind(measure, wide=publication_for_width(width), width=width)
           for method, width in WIDTHS.items()}


def measure_case(method, *args, **kwargs):
    item = MEASURE[method](*args, **kwargs)
    item['method'] = method
    width = WIDTHS[method]
    stats = item['scheduling']
    coverage = item['prefix_coverage'][str(width)]
    if (stats.pop('top8_hits'), stats.pop('top8_actual')) != (coverage['hits'], coverage['actual']):
        raise ValueError('Candidate coverage disagrees with native expert IDs')
    if item['decode_prefetch_copies'] and stats.get('physical_guard_seen') != 1:
        raise ValueError('The foreground submission guard was not used')
    return item
