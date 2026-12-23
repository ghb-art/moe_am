"""Evaluate late-window cost ratios on the same non-draining Top8 scheduler."""

from collections import Counter
from functools import partial
from math import inf
from statistics import median

from paper80_v2.resident import _derive
from . import single_layer_gain_policy as base
from . import single_layer_gain_schedule_factors as factors
from .shifted_rank6_cost import rebind


def weighted_gain(p, remaining, *, loss_ratio):
    overrun = max(0, base.COPY_NS - max(0, remaining))
    return p * base.COPY_NS - loss_ratio * (1 - p) * overrun


def weighted_expiry(deadline, p, *, loss_ratio, threshold):
    if p > threshold:
        return inf
    if p == 0:
        return -inf
    return deadline - base.COPY_NS * (1 - p / (loss_ratio * (1 - p)))


def conservative_expiry(deadline, p):
    return deadline - (1 - p) * base.COPY_NS if p else -inf


def queue_rules(threshold):
    if threshold is None:
        score, expiry = base.gain_ns, conservative_expiry
    else:
        ratio = threshold / (1 - threshold)
        score = partial(weighted_gain, loss_ratio=ratio)
        expiry = partial(weighted_expiry, loss_ratio=ratio, threshold=threshold)
    queue = rebind(factors.NoExtraDrain.run_queue, gain_ns=score, expiry_ns=expiry)

    class ReviewedGain(factors.NoExtraDrain):
        run_queue = queue
    return ReviewedGain


MODELS = {'late40': queue_rules(.4), 'no_extra_drain': factors.NoExtraDrain,
          'late60': queue_rules(.6), 'lead_credit': queue_rules(None)}


def diagnostics(result, ready):
    """Off the timed path. Count each inspected missing candidate only once."""
    totals = Counter()
    bins = {}
    time_errors = []
    for row in result['gate_events']:
        if 'gain_probabilities' not in row:
            continue
        key = row['step'], row['target']
        truth = set(result['native_actual_ids'][key[0]][key[1] - 1])
        error = row['gain_deadline_ns'] - ready[key]
        time_errors.append(error)
        for expert, p in row['gain_probabilities'].items():
            bucket = int(min(9, p * 10))
            cell = bins.setdefault(bucket, [0, 0, 0.0])
            cell[0] += 1
            cell[1] += int(expert in truth)
            cell[2] += p
        for expert in row.get('started_generations', ()):
            p = row['gain_probabilities'][expert]
            remaining = row['gain_deadline_ns'] - row['admitted_ns'][expert]
            # Counterfactuals refer only to actual starts and the same instant.
            if remaining <= 0:
                totals['estimated_window_expired_at_admission'] += 1
            if remaining < base.COPY_NS:
                totals['less_than_one_copy_at_admission'] += 1
            for label, ratio in [('40',2/3),('50',1.),('60',1.5)]:
                if weighted_gain(p, remaining, loss_ratio=ratio) <= 0:
                    totals['would_reject_' + label] += 1
    return dict(missing_probability_bins=bins, starts=dict(totals),
        inspected_windows=len(time_errors),
        mean_absolute_window_error_ns=sum(map(abs,time_errors))/len(time_errors) if time_errors else None,
        median_window_error_ns=median(time_errors) if time_errors else None)


measured = _derive(base.measure_case, ((
    '    return item', "    item['review'] = diagnostics(result, model.native_ready)\n    return item",
),), diagnostics=diagnostics)


def measure_case(method, *args, **kwargs):
    collect = rebind(measured, LayerGain=MODELS[method], submit_reserved=factors.no_extra_submit)
    item = collect(*args, **kwargs)
    item['method'] = method
    if item['decode_prefetch_copies'] and item['scheduling'].get('physical_guard_seen') != 1:
        raise ValueError('The foreground demand guard was not verified')
    return item
