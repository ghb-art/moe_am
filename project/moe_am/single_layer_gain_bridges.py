"""Bridge the original rank-six and grouped top-eight implementations one change at a time."""

from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_shifted_groups, shifted_rank6_cost_runtime as cost
from . import single_layer_gain_majority as majority, single_layer_gain_policy as gain
from . import single_layer_gain_wide as wide


# Compute all eight IDs and scores using the new delivery path. Only expose
# the original layer-specific five/six prefix to the original scheduler.
old_offer = _derive(wide.LayerScores.publish, (
    ('prefetch_ids=ids)', 'prefetch_ids=original_offered)'),
    ("if tuple(event['prefetch_ids']) != ids:", "if tuple(event['prefetch_ids']) != original_offered:"),
))


def original_width(layer):
    return deepseek_shifted_groups.PLAN.width(layer)


# Retain the true eight-wide publication for comparing forecasts, but allow
# only the original prefix to be admitted. Protect the original six IDs in LRU.
prepare_prefix = _derive(gain.LayerGain.prepare, (
    ("ranked = row['prefetch_ids']", """ranked = row['prefetch_ids'][:original_width(layer)]
    target.protected = tuple((layer, e) for e in row['ranked_prediction_ids'])"""),
    ("zip(ranked, row['prefetch_scores'], strict=True)",
     "zip(ranked, row['prefetch_scores'][:len(ranked)], strict=True)"),
), original_width=original_width)


def measure_case(method, ctx, components, record, metadata, *, buffers, predictor, model, smoke):
    args = (ctx, components, record, metadata)
    kwargs = dict(buffers=buffers, predictor=predictor, smoke=smoke)
    if method == 'wide_old':
        if model is None:
            raise ValueError('The original scheduler needs its rank-six probability history')
        with patch.object(wide.LayerScores, 'publish', old_offer), wide.installed():
            item = cost.collect(cost.FULL, *args, model=model, diagnose=False, **kwargs)
    elif method == 'near_oldwidth':
        with patch.object(majority.MajorityGain, 'prepare', prepare_prefix):
            item = majority.measure_case(*args, **kwargs)
        if any(item['scheduling']['starts_by_rank'].get(rank, 0) for rank in (7, 8)):
            raise ValueError('A transfer exceeded the original prediction prefix')
    else:
        raise ValueError(f'Unknown bridge method {method!r}')
    item['method'] = method
    return item
