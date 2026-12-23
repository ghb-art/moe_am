"""Common priority, admission and native submission for the two ReTrace models."""

from array import array
from collections import Counter
from statistics import median
from time import perf_counter_ns

from paper80_v2.resident import _derive

from .deepseek_grouped_13g import rebind
from .finemoe_probability_native import PREFETCH
from .finemoe_rank6_native import ADMISSION, CHECK
from .finemoe_residual_copies import build, replace_once
from .shifted_rank6_score_13g_80 import RankSix


def priority(layer, expert, probability, progress):
    return -probability / (layer - progress), layer, expert


def submit(native, cache, key, scores, protected, rule, epoch):
    return native.prefetch_probability(cache._native, cache._indices[key], scores, protected, rule, epoch)


class Admission(RankSix):
    record = _derive(RankSix.record, (
        ("event['ranked_prediction_ids'][5]", "event['ranked_prediction_ids'][-1]"),
    ))

    def rule(self, events, row, expert):
        step, layer = row['step'], row['target']
        earlier = [(past, layer) for past in range(max(0, step - self.policy['history_steps']), step)]
        samples = [self.native_ready[key] - events[key]['cpu_ready_ns'] for key in earlier
                   if key in self.native_ready and key in events]
        if samples:
            window, probability, fallback = median(samples), self.probability(layer, expert), -1
        else:
            window, probability = 0., 0.
            fallback = int(layer not in self.policy['fallback_skip_layers'])
        return (row['cpu_ready_ns'], window, probability, self.policy['copy_ns'],
                self.policy['threshold_ns'], fallback)


def install_deep(lifetime):
    from unittest.mock import patch

    from .finemoe_probability_runtime import ProbabilityScheduler
    from .finemoe_residual_runtime import ResidualScheduler
    from . import finemoe_timing_nodes_runtime as runtime

    dispatch = _derive(ResidualScheduler._dispatch, (
        ('(-self._pending[k][1] / (k[0] - layer), k)', 'priority(*k, self._pending[k][1], layer)'),
        ('submitted = self.cache.prefetch(key)', 'submitted = self.submit_candidate(iteration, key)'),
    ), priority=priority)
    submit_candidate = _derive(ProbabilityScheduler.submit_candidate, (
        ('            window, fallback = copy_window(self.model, self, row)\n'
         '            probability = self.model.probability(layer + 1, expert) if fallback < 0 else 0.\n'
         '            row["admission"] = (window, probability, fallback)\n'
         '        window, probability, fallback = row["admission"]\n'
         '        rule = (row["cpu_ready_ns"], window, probability, self.model.policy["copy_ns"],\n'
         '                self.model.policy["threshold_ns"], fallback)',
         '            row["admission"] = self.model.rule(self.events, row, expert)\n'
         '        rule = row["admission"]\n'
         '        fallback = rule[-1]'),
        ('self.native.prefetch_probability(\n'
         '        self.cache._native, self.cache._indices[key], payload, mask, rule)',
         'submit(self.native, self.cache, key, payload, mask, rule, iteration)'),
    ), submit=submit)

    class UnifiedScheduler(runtime.GateCutoffScheduler):
        def __init__(self, cache, options, policy, native):
            super().__init__(cache, options, policy, native)
            self.model = Admission(policy, {})

        def offer(self, iteration, layer, experts, scores):
            if layer + 1 in self.model.policy['boundary_layers'] and len(experts) == 6:
                step, target = iteration - self.first_decode, layer + 1
                self.events[step, target] = dict(step=step, target=target, ranked_prediction_ids=experts,
                    cpu_ready_ns=perf_counter_ns(), states_at_owner_ingest={})
            top_scores, payload, mask = scores
            if experts:
                self.forecast_scores[layer] = iteration, payload, mask
            return ResidualScheduler.offer(self, iteration, layer, experts, top_scores)

        _dispatch = dispatch

    UnifiedScheduler.submit_candidate = submit_candidate
    initialize = rebind(runtime.FineMoETimingNodes._initialize, GateCutoffScheduler=UnifiedScheduler)
    lifetime.enter_context(patch.object(runtime.FineMoETimingNodes, '_initialize', initialize))


def qwen_instrument(name, source):
    from .qwen36_baseline_repairs import instrument

    source = instrument(name, source)
    if name == 'cache.h':
        source = replace_once(source, 'class ExpertCache {',
                              ADMISSION.replace('rejected };', 'rejected, expired };') + 'class ExpertCache {')
        return replace_once(source, '    bool prefetch(int expert, int step = -1);',
            '    bool prefetch(int expert, int step = -1);\n'
            '    PrefetchResult prefetch_result(int expert, const PrefetchAdmission* rule,\n'
            '                                   const float* probabilities, std::uint64_t protected_ids, int step);')
    if name == 'cache.cpp':
        source = replace_once(source, '#include <limits>', '#include <limits>\n#include <ctime>')
        source = replace_once(source, 'class DemandGuard {', CHECK + 'class DemandGuard {')
        source = replace_once(source, 'int ExpertCache::load(int index, bool speculative, int step) {',
            'int ExpertCache::load(int index, bool speculative, int step, const float* probabilities) {')
        source = replace_once(source, 'const double score = local_ ? (speculative ? resident.probability : 0.) : scores[i];',
            'const double score = local_ ? (speculative ? (probabilities ? probabilities[candidate.expert % 256]\n'
            '                                                       : resident.probability) : 0.) : scores[i];')
        start = source.index('bool ExpertCache::prefetch(int expert, int step) {')
        end = source.index('void ExpertCache::expire_locked(', start)
        method = source[start:end]
        method = replace_once(method, '    if (experts_[expert].slot >= 0 || late(step, experts_[expert].layer)) return true;',
            '    if (late(step, experts_[expert].layer)) return PrefetchResult::expired;\n'
            '    if (experts_[expert].slot >= 0) return PrefetchResult::present;')
        method = replace_once(method, '    int slot = load(expert, true, step);\n'
            '    if (slot < 0) return late(step, experts_[expert].layer);',
            '    if (rule && !admit(*rule)) return PrefetchResult::rejected;\n'
            '    int slot = load(expert, true, step, probabilities);\n'
            '    if (slot < 0) return late(step, experts_[expert].layer)\n'
            '        ? PrefetchResult::expired : PrefetchResult::busy;')
        method = method.replace('return false;', 'return PrefetchResult::busy;')
        method = replace_once(method, '    return true;', '    return PrefetchResult::started;')
        method = replace_once(method, 'bool ExpertCache::prefetch(int expert, int step) {',
            'bool ExpertCache::prefetch(int expert, int step) {\n'
            '    return prefetch_result(expert, nullptr, nullptr, 0, step) != PrefetchResult::busy;\n'
            '}\n\n'
            'PrefetchResult ExpertCache::prefetch_result(int expert, const PrefetchAdmission* rule,\n'
            '                                            const float* probabilities, std::uint64_t protected_ids, int step) {\n'
            '    if (protected_ids) throw std::invalid_argument("Qwen uses slot-based protection");')
        return source[:start] + method + source[end:]
    if name == 'bindings.cpp':
        binding = PREFETCH.replace('"OOOKO"', '"OOOKOi"').replace('mask, ready;', 'mask, ready;\n        int step;')
        binding = binding.replace('&mask, &admission)', '&mask, &admission, &step)')
        binding = binding.replace('float, 64', 'float, 256').replace('expected 64 FP32', 'expected 256 FP32')
        binding = binding.replace('nullptr, mask);', 'nullptr, mask, step);')
        source = replace_once(source, '#include "cache.h"', '#include "cache.h"\n#include <array>\n#include <cstring>')
        source = replace_once(source, 'PyObject* expire(', binding + 'PyObject* expire(')
        return replace_once(source, '    {"prefetch", prefetch, METH_VARARGS, nullptr},',
            '    {"prefetch", prefetch, METH_VARARGS, nullptr},\n'
            '    {"prefetch_probability", prefetch_probability, METH_VARARGS, nullptr},')
    return source


def instrument(name, source):
    result = qwen_instrument(name, source)
    if name == 'cache.h':
        result = replace_once(result, '    int load(int expert, bool speculative, int step = -1);',
            '    int load(int expert, bool speculative, int step = -1, const float* probabilities = nullptr);')
    return result


build_qwen = _derive(build, (), instrument=instrument)


def qwen_actor(grouped, extension, policy, caps):
    from .qwen36_spec import LAYERS

    admission = Admission(policy, {})

    class Actor(grouped.Actor):
        def __init__(self, *args):
            self.events, self.counts = {}, Counter()
            self.boundaries = frozenset(policy['boundary_layers'])
            admission.native_ready.clear()
            super().__init__(*args)

        def _predict(self):
            try:
                with self.torch.inference_mode():
                    while (job := self.jobs.get()) is not None:
                        step, source, event, started = job
                        value = self._copy_input(step, source, event)
                        if source is None:
                            self.predictor.commit(step, value[:LAYERS + 1], value[LAYERS + 1:], value[:0])
                            continue
                        predictions = self.predictor.forecast(step, source, value)
                        ready = perf_counter_ns()
                        self.ready.append((ready - started) / 1e6)
                        self.offer(step, predictions, ready)
            except BaseException as error:
                self._fail(error)

        def offer(self, step, predictions, ready):
            batch = []
            with self.cv:
                current_step, current_layer = self.progress
                active = not self.closed and current_step == step
            for target, ids, _, scores in predictions:
                candidates = ids[:caps[target]]
                self.forecasts[step, target] = ids
                live = active and target > current_layer
                boundary = candidates[-1] if target in self.boundaries else None
                missing = live and boundary is not None and not self.cache.contains((target, boundary))
                payload = array('f', scores).tobytes() if live else None
                batch.append((target, boundary, candidates, scores, missing, payload))
            with self.cv:
                for target, boundary, candidates, scores, missing, payload in batch:
                    live = payload is not None and not self.closed and self.progress[0] == step and target > self.progress[1]
                    if boundary is not None:
                        self.events[step, target] = dict(step=step, target=target, cpu_ready_ns=ready,
                            ranked_prediction_ids=candidates,
                            states_at_owner_ingest={boundary: 'missing'} if live and missing else {})
                    if live:
                        self.pending.update({(step, target, expert): (scores[expert], payload, expert == boundary)
                                             for expert in candidates})
                self.cv.notify()

        def observe(self, step, layer):
            if layer in self.boundaries:
                admission.native_ready[step, layer] = perf_counter_ns()

        def _prefetch(self):
            try:
                while True:
                    with self.cv:
                        if self.closed:
                            return
                        step, layer = self.progress
                        for key in tuple(self.pending):
                            if key[0] != step or key[1] <= layer:
                                del self.pending[key]
                        if not self.pending:
                            self.cv.wait()
                            continue
                        key = min(self.pending, key=lambda k: priority(k[1], k[2], self.pending[k][0], layer))
                        _, target, expert = key
                        _, scores, boundary = self.pending[key]
                        row = self.events.get((step, target)) if boundary else None
                        rule = None if row is None else row.get('rule')
                        if row is not None and rule is None:
                            rule = row['rule'] = admission.rule(self.events, row, expert)
                    outcome = submit(extension, self.cache, (target, expert), scores, 0, rule, step)
                    with self.cv:
                        if not outcome:
                            self.cv.wait(.0001)
                        else:
                            self.pending.pop(key)
                            if boundary:
                                self.counts[('busy', 'present', 'started', 'rejected', 'expired')[outcome]] += 1
            except BaseException as error:
                self._fail(error)

        def learn(self, routes):
            for (step, layer), row in self.events.items():
                expert = row['ranked_prediction_ids'][-1]
                # The shared estimator counts the last admitted rank of each
                # forecast, which is model-configurable.
                admission.record(row, expert in routes[step][layer], learn=True)

    return Actor
