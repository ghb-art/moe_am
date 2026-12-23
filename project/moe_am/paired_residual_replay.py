"""CPU replay of two changes to the paired residual predictor."""
from collections import defaultdict
from statistics import fmean
from time import perf_counter_ns

import numpy as np
import torch

from paper80_v2.resident import resident_match

from .cache_followup_history import score_components
from .coarse1000_layer1_eval import INTERNAL_VALUES, Request26, TARGETS
from .fine_replacement_policy import ReplacementFineState
from .history_evaluation import _normalized_projected
from .paper1600_local import ScoredPredictor26
from .prefetch_net_match import OptimizedFineState
from .residual_increment_capture import sidecar
from .wildchat_ready_cpu import scheduling_order

LAYERS = TARGETS[1:]
ARMS = ('dual', 'residual_key', 'scaled_increments')
SCALES = (1., .5, 0.)
FIELDS = ('events', 'hits', 'exact', 'fallback', 'fine', 'scaled',
          'simulated_events', 'missing', 'missing_hits', 'wrong_missing_predictions')


class WeightedHistory(ReplacementFineState, OptimizedFineState):
    def _score_layer(self, source, layer, qa, qm):
        return score_components(self, source, layer, qa, qm, np.float32(.4), np.float32(.6))


class ResidualHistory(WeightedHistory):
    def _score_layer(self, source, layer, qa, qm):
        if layer == 0:
            return super()._score_layer(source, layer, qa, qm)
        area = self.coarse if source == 'coarse' else self.fine
        scores = self._work[source]['score']
        np.dot(area['keys_a'][layer], qa, out=scores)
        return scores


def residual_bank(bank, build_rows, embedding, gate, guard):
    """Rebuild the coarse source residual from saved native BF16 branches."""
    arrays, coordinates = bank
    by_request = defaultdict(list)
    for i, coordinate in enumerate(coordinates):
        by_request[coordinate['request_id']].append((coordinate['decode_step'], i))
    build = {row['id']: row for row in build_rows}
    zero = torch.empty((len(coordinates), 2048), dtype=torch.bfloat16)
    one = torch.empty_like(zero)
    for rid, locations in by_request.items():
        guard()
        positions = {step: index for step, index in locations}
        # Build sidecars were saved for all representatives of the original
        # 1000-row bank, so take exactly our 384-row prefix from each sidecar.
        from coarse1000_lru256_v1.runner import stem
        from .common import read_json
        from .residual_increment_study import ROOT

        receipt = read_json(ROOT / 'a0' / 'build' / (stem(build[rid]) + '.json'))
        data = sidecar('build', build[rid], receipt['steps'])
        if data is None or not positions.keys() <= set(receipt['steps']):
            raise ValueError('Missing native coarse source residual anchors')
        for j, step in enumerate(receipt['steps']):
            if step in positions:
                i = positions[step]
                zero[i] = embedding[data['input_token_ids'][j]] + data['attention_a0'][j]
                one[i] = data['residual_z1'][j]
    # Retain the two-array storage interface of Request26 for the common
    # publication logic. Both arrays hold the same key at layers 2 through 26.
    keys_a, keys_m = arrays['keys_a'].copy(), arrays['keys_m'].copy()
    attention = torch.from_numpy(arrays['values_a']).view(torch.bfloat16)
    moe = torch.from_numpy(arrays['values_m']).view(torch.bfloat16)
    z = zero
    for target in LAYERS:
        z = (z + moe[:, target-2]) + attention[:, target-1]
        if target == 2 and not bitwise_equal(z, one):
            raise ValueError('Reconstructed coarse z1 differs from the native anchor')
        key, valid, _ = _normalized_projected(gate, target, z, 64)
        if not valid.all():
            raise ValueError('An original coarse candidate has no finite residual key')
        keys_a[target-1] = keys_m[target-1] = key
    return dict(arrays, keys_a=keys_a, keys_m=keys_m), coordinates


def bitwise_equal(left, right):
    return torch.equal(left.view(torch.uint16), right.view(torch.uint16))


def audit_trace(row, trace, supplement):
    count = row['n_decode']
    if (tuple(trace['router_residual'].shape) != (count, 26, 2048)
            or tuple(trace['expert_ids'].shape) != (count, 26, 6)
            or trace['decode_steps'].tolist() != list(range(count))
            or not torch.equal(supplement['input_token_ids'], trace['input_token_ids'])):
        raise ValueError('Missing or misaligned native trace')
    z = trace['router_residual']
    first = (supplement['residual_z0'] + trace['dense_m0']) + trace['a'][:, 0]
    later = (z[:, :-1] + trace['ffn'][:, :25]) + trace['a'][:, 1:]
    if not bitwise_equal(z[:, 0], first) or not bitwise_equal(z[:, 1:], later):
        raise ValueError('Reconstructed evaluation residual differs from the native trace')
    ids = trace['expert_ids'].numpy()
    ordered = np.sort(ids, axis=-1)
    if ids.dtype != np.int64 or (ids < 0).any() or (ids >= 64).any() or (np.diff(ordered, axis=-1) == 0).any():
        raise ValueError('Expected six distinct native experts per event')


class ReplayPredictor(ScoredPredictor26):
    """Use the same native composition, gamma-only Gate and ranked Top-6."""

    def __init__(self, state, gate, module, provider, scored, *, single=False,
                 calibration=None, collect_calibration=False):
        super().__init__(state, gate, module, provider, scored)
        self.gate, self.single = gate, single
        self.calibration = calibration
        self.collect_calibration = collect_calibration

    def predict(self, target, z, query_a, query_m, *, request_id, group, step, cutoff):
        if self.single:
            key, valid, zero = _normalized_projected(self.gate, target, z.reshape(1, -1), 64)
            keys = torch.from_numpy(key).expand(2, -1)
            valid, zero = (bool(valid[0]),)*2, (bool(zero[0]),)*2
        else:
            features = self.native.match(target, query_a, query_m, 0)
            keys = features.keys
            valid, zero = tuple(features.valid), tuple(features.zero)
        qa, qm = keys.numpy()
        match = self.state.match(target-1, qa, qm, request_id=request_id,
                                 group=group, step=step, cutoff=cutoff)
        reason = next(('zero_query' if zero[i] else 'nonfinite_query'
                       for i in range(2) if not valid[i]), None) or match['fallback_reason']
        selected = None if reason or match['coordinate'] is None else match
        scale = 1.
        if selected is not None and step and self.calibration is not None:
            rule = self.calibration[str(target)]
            if match['score'] <= rule['threshold']:
                scale = rule['scale']
        route = self._scored.routes[target].route
        if selected is not None and scale != 0.:
            raw_m, raw_a = self.state.values(selected, target)
            m = torch.from_numpy(raw_m).view(torch.bfloat16)
            a = torch.from_numpy(raw_a).view(torch.bfloat16)
            state, ids, finite, scores = (
                route(z, m, a, True) if scale == 1. else route(z, m * scale, a * scale, True))
        else:
            state, ids, finite, scores = route(z, z, z, False)
        if not finite:
            reason, selected = 'nonfinite_composed_state', None
        ids, scores = ids.tolist(), scores.tolist()
        answer = dict(ids=ids, state=state, candidate=selected['coordinate'] if selected else None,
                      source=selected['source'] if selected else None,
                      publish_seq=selected['publish_seq'] if selected else None,
                      score=selected['score'] if selected else None, fallback_reason=reason,
                      query_keys=keys, query_valid=valid, query_zero=zero,
                      raw_candidates=match['raw_candidates'], valid_candidates=match['valid_candidates'],
                      legal_publish_cutoff=cutoff, prediction_scores=scores,
                      schedule_ids=scheduling_order(ids, scores), scale=scale)
        if self.collect_calibration and selected is not None and step:
            # Calibration runs at full amplitude. It scores these alternatives
            # only after the predictions are available and never touches LRU twice.
            if scale != 1.:
                raise ValueError('Calibration requires an unscaled reference')
            answer['alternatives'] = (ids, route(z, m * .5, a * .5, True)[1].tolist(),
                                      route(z, z, z, False)[1].tolist())
        return answer


def predictor_for(arm, bank, params, *, calibration=None, collect_calibration=False):
    single = arm == 'residual_key'
    history_class = ResidualHistory if single else WeightedHistory
    history = history_class(*bank, policy='lru', capacity=64,
                            target_layers=TARGETS, value_layers=INTERNAL_VALUES)
    if arm == 'reference':
        return ScoredPredictor26(history, *params)
    return ReplayPredictor(history, *params, single=single,
                           calibration=calibration if arm == 'scaled_increments' else None,
                           collect_calibration=collect_calibration)


def replay(predictor, row, trace, supplement, *, timing=False, audit=False):
    """Run one request with the same causal reveals and BF16 CPU reconstruction."""
    if timing and audit:
        raise ValueError('Time the predictor without per-event audit work')
    history = predictor.state
    count = row['n_decode']
    a, m = trace['a'], trace['ffn']
    dense = trace['dense_m0']
    events, pred_ns, token_ns, commit_ns = [], [], [], []
    clock = perf_counter_ns
    started = clock()
    request = Request26(history, predictor, row)
    for step in range(count):
        token_start = clock() if timing else 0
        request.begin_token(step)
        e, a0 = supplement['embedding'][step], supplement['attention_a0'][step]
        request.reveal('e', 0, e)
        request.reveal('a', 0, a0)
        z = e + a0
        # The actual 24 GB layout keeps layer 1 resident. Preserve its key
        # construction and LRU touch, without measuring a forecast for it.
        resident_match(request)
        for target in LAYERS:
            real_m = dense[step] if target == 2 else m[step, target-3]
            real_a = a[step, target-2]
            z = (z + real_m) + real_a
            request.reveal('m', target-2, real_m)
            request.reveal('a', target-1, real_a)
            start = clock() if timing else 0
            result = request.first(target, z)
            if timing:
                pred_ns.append(clock() - start)
            if audit:
                events.append(result)
        request.reveal('m', 25, m[step, 24])
        request.reveal('a', 26, a[step, 25])
        commit_start = clock() if timing else 0
        request.finish_token()
        if timing:
            end = clock()
            token_ns.append(end - token_start)
            commit_ns.append(end - commit_start)
    request.end_request()
    return dict(events=events, prediction_ns=pred_ns, token_ns=token_ns, commit_ns=commit_ns,
                request_ms=(clock() - started)/1e6)


def decode_lru(ids):
    """Shadow demand-only LRU with fully determined, prefill-independent states.

    Skip scoring until each layer's decode prefix has filled its entire LRU
    stack. Prefill accesses, residency and CUDA waits are absent from the
    archived vector traces. The shadow cache computes logical misses only.
    """
    n_steps = len(ids)
    ready = [[None for _ in LAYERS] for _ in range(n_steps)]
    for j, target in enumerate(LAYERS):
        capacity = 34 if target <= 7 else 33
        stack = []
        for step in range(n_steps):
            if len(stack) == capacity:
                ready[step][j] = frozenset(stack)
            required = sorted(ids[step][j])
            chosen = set(required)
            stack = ([e for e in stack if e not in chosen] + required)[-capacity:]
    return ready


def score_request(events, ids, ready):
    totals = np.zeros((2, len(LAYERS), len(FIELDS)), dtype=np.int64)
    for k, event in enumerate(events):
        step, layer = divmod(k, len(LAYERS))
        truth, predicted = set(ids[step][layer]), set(event['ids'])
        hits = len(truth & predicted)
        resident = ready[step][layer]
        missing = truth - resident if resident is not None else set()
        false_miss = predicted - truth - resident if resident is not None else set()
        totals[int(step > 0), layer] += (
            1, hits, hits == 6, event['fallback_reason'] is not None, event['source'] == 'fine',
            event.get('scale', 1.) < 1., resident is not None, len(missing),
            len(predicted & missing), len(false_miss))
    return totals


def calibration_observations(events, ids):
    values = np.full((len(ids), len(LAYERS), 1 + len(SCALES)), np.nan, dtype=np.float64)
    for k, event in enumerate(events):
        step, layer = divmod(k, len(LAYERS))
        if 'alternatives' in event:
            truth = set(ids[step][layer])
            values[step, layer] = (event['score'], *(len(truth.intersection(p)) for p in event['alternatives']))
    return values[1:]


def fit_scales(observations, rows):
    """Fit only on development requests, favoring the original scale on ties."""
    groups = sorted({row['category'] for row in rows})
    rules = {}
    for j, target in enumerate(LAYERS):
        scores = np.concatenate([part[:, j, 0] for part in observations])
        threshold = float(np.quantile(scores[np.isfinite(scores)], .25))
        by_category = defaultdict(list)
        n_low = 0
        for row, part in zip(rows, observations, strict=True):
            if not len(part):
                continue
            low = part[:, j, 0] <= threshold
            n_low += int(low.sum())
            # A common denominator includes unchanged events, including any
            # missing score. Fit the change to all main events of the request.
            delta = part[low, j, 1:] - part[low, j, 1:2]
            by_category[row['category']].append(delta.sum(axis=0)/(6*len(part)))
        gains = np.mean([np.mean(by_category[g], axis=0) for g in groups], axis=0)
        chosen = int(np.argmax(gains))
        rules[str(target)] = dict(threshold=threshold, scale=SCALES[chosen], low_events=n_low,
                                  development_recall_deltas=gains.tolist())
    return rules


def timing_row(arm, row, round_no, result):
    return dict(arm=arm, request_id=row['id'], category=row['category'], round=round_no,
                decode_steps=row['n_decode'], mean_prediction_us=fmean(result['prediction_ns'])/1e3,
                p50_prediction_us=float(np.median(result['prediction_ns']))/1e3,
                p95_prediction_us=float(np.quantile(result['prediction_ns'], .95))/1e3,
                token_ms=fmean(result['token_ns'])/1e6,
                commit_us=fmean(result['commit_ns'])/1e3, request_ms=result['request_ms'])
