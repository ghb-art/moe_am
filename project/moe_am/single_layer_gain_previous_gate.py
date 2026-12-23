"""Refresh the remaining window when the same token reaches the preceding gate."""

from statistics import median

from paper80_v2.resident import _derive
from . import single_layer_gain_schedule_factors as factors
from . import single_layer_gain_majority as majority, single_layer_gain_policy as base
from .deepseek_shifted_groups import GROUPS
from .shifted_rank6_cost import rebind

FOLLOWERS = frozenset(layer for _, group in GROUPS for layer in group[1:])
original_defer = factors.no_extra_submit.__globals__['defer']


class PreviousGateClock(factors.NoExtraDrain):
    def process(self, arbiter):
        arbiter.previous_gate_clock = self
        super().process(arbiter)

    def prepare(self, arbiter, target, states):
        super().prepare(arbiter, target, states)
        step, layer = target.key
        if step and layer in FOLLOWERS:
            row = target.record
            row['landmark_original_deadline_ns'] = row['gain_deadline_ns']
            gaps = []
            for past in range(max(0, step - 3), step):
                end = self.native_ready.get((past, layer))
                start = self.native_ready.get((past, layer - 1))
                if start is not None and end is not None and end > start:
                    gaps.append(end - start)
            if gaps:
                row['landmark_gap_ns'] = median(gaps)

    def refresh(self, row):
        gap = row.get('landmark_gap_ns')
        if gap is None:
            return False
        start = self.native_ready.get((row['step'], row['target'] - 1))
        if start is None:
            return False
        del row['landmark_gap_ns']
        if start < row['cpu_ready_ns']:
            return False
        row['gain_deadline_ns'] = start + gap
        self.counts['refreshed_layers'] += 1
        return True

    run_queue = factors.process(((
        '        tail = demand_tail(arbiter.cache)\n'
        '        if tail is not None:\n'
        "            self.counts['demand_completion_waits'] += 1\n"
        '            arbiter._wait_copy_completion(tail)\n'
        '            continue\n', ''),
        ("            probability = row['gain_probabilities'][expert]\n            now = perf_counter_ns()",
         "            probability = row['gain_probabilities'][expert]\n"
         "            if probability <= .5:\n                self.refresh(row)\n"
         "            now = perf_counter_ns()"),
    ))


def refresh_defer(cache, key):
    arbiter = cache.coordinator
    step, layer, expert = arbiter._admitted
    row = arbiter.events[step, layer]
    # A real ID can arrive between the initial admission and reservation.
    if row['gain_probabilities'][expert] <= .5 and arbiter.previous_gate_clock.refresh(row):
        row['gain_expiry_ns'] = majority.expiry_ns(row['gain_deadline_ns'], row['gain_probabilities'][expert])
    return original_defer(cache,key)


def landmarks(result, native):
    original_errors, updated_errors = [], []
    for row in result['gate_events']:
        step, layer = row['step'], row['target']
        if not step or layer not in FOLLOWERS or 'gain_deadline_ns' not in row:
            continue
        prev, actual = native[step,layer-1], native[step,layer]
        if not row['cpu_ready_ns'] <= prev < actual:
            continue
        gaps = [native[t,layer] - native[t,layer-1] for t in range(max(0,step-3),step)]
        original = row.get('landmark_original_deadline_ns', row['gain_deadline_ns'])
        original_errors.append(abs(max(prev,original) - actual))
        updated_errors.append(abs(prev + median(gaps) - actual))
    return dict(forecasts=len(original_errors), original_absolute_ns=sum(original_errors),
                updated_absolute_ns=sum(updated_errors))


measured = _derive(base.measure_case, ((
    '    return item', "    item['clock_check'] = landmarks(result, model.native_ready)\n    return item",
),), landmarks=landmarks)
models = dict(no_extra_drain=(factors.NoExtraDrain, factors.no_extra_submit),
              previous_gate=(PreviousGateClock, rebind(factors.no_extra_submit, defer=refresh_defer)))


def measure_case(method,*args,**kwargs):
    model, submit = models[method]
    item = rebind(measured, LayerGain=model, submit_reserved=submit)(*args,**kwargs)
    if item['decode_prefetch_copies'] and item['scheduling'].get('physical_guard_seen') != 1:
        raise ValueError('Missing actual foreground priority guard')
    item['method'] = method
    return item
