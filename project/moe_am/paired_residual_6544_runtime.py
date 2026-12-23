"""Projected residual increments for the frozen 6544 group and copy geometry."""
from contextlib import ExitStack, contextmanager
from time import perf_counter_ns
from types import MethodType
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import paired_residual_live_runtime as one, warm_block_handoff as handoff
from .cache_followup_live import require


def cumulative_pairs(m, a):
    """Sum in FP32, independently within each contiguous four-layer block."""
    pair = m.float() + a.float()
    if pair.shape[-2:] != (25, 2048):
        raise ValueError('Expected paired branch vectors for physical targets 2–26')
    blocks = pair[..., :-1, :].unflatten(-2, (len(handoff.ANCHORS) - 1, len(handoff.CAPS)))
    blocks.copy_(blocks.cumsum(dim=-2))
    return pair


class GroupContributions:
    def __init__(self, native):
        import torch

        self.native = native
        self.zero = torch.zeros((), dtype=torch.float32, device='cpu')

    def project(self, m, a):
        return self.native.project(cumulative_pairs(m, a), self.zero)


def coarse_contributions(projections, m, a, zero):
    import numpy as np

    pairs = cumulative_pairs(m[:, 1:26], a[:, 2:27])
    return np.stack([projections[layer].contribution(pairs[:, layer-2], zero).numpy()
                     for layer in range(2, 27)])


@contextmanager
def histories(config, guard):
    """Build both variants once using shared unprojected source arrays and weights."""
    from . import paper1600_model

    standard = paper1600_model.StreamHistory26
    adapted = _derive(one.projected_history.__wrapped__, (
        ('self, *args, **kwargs):\n            result = super().predict(*args, **kwargs)',
         'self, target, z, *args, **kwargs):\n            result = super().predict(target, z, *args, **kwargs)\n'
         "            result['group_anchor'] = z"),
        ('scored_module=None, bindings=None):', 'scored_module=None, bindings=None, prepared_bank=None):'),
        ("bank = capacity.prefix(arrays, coordinates, ranked, config['coarse'])", 'bank = prepared_bank'),
        ('self.token_projector = native.TokenContributions(gammas, weights)',
         'self.token_projector = GroupContributions(native.TokenContributions(gammas, weights))'),
        ('self.coarse_delta = np.stack([\n'
         '                    self.projections[layer].contribution(m[:, layer-1], a[:, layer]).numpy()\n'
         '                    for layer in replay.LAYERS])',
         'self.coarse_delta = coarse_contributions(self.projections, m, a, self.token_projector.zero)'),
    ), GroupContributions=GroupContributions, coarse_contributions=coarse_contributions)

    with adapted(config, guard):
        variant = paper1600_model.StreamHistory26

        def construct(*args, **kwargs):
            reference = standard(*args, **kwargs)
            reference.projected_6544 = variant(*args, **kwargs, prepared_bank=(reference.arrays, reference.coordinates))
            return reference

        with patch.object(paper1600_model, 'StreamHistory26', construct):
            yield


def after_anchor(session, request, layer, first):
    """Fan out to the next three targets using the real anchor and one historic row."""
    from .wildchat_ready_cpu import scheduling_order

    if layer == 26:
        return
    started = perf_counter_ns()
    if session._pending is None or session.state is not request.state:
        raise RuntimeError('Missing group identity for projected previews')
    rid, step, anchor, cutoff, winner = session._pending
    session._pending = None
    require((rid, step, anchor, cutoff) == (request.id, request.step, layer, request.state.sequence),
            'Projected preview crossed its original Token or cutoff')
    candidate = first['candidate']
    reason = first['fallback_reason']
    if reason is None:
        require(candidate is not None and candidate == winner['coordinate'], 'Projected anchor selected another row')
    if first['projected_fallback']:
        reason = 'nonfinite_projected_forecast'
    predictor = request.predictor
    scale = first['scale']
    z = first['group_anchor']
    for target in range(layer+1, min(layer+3, 26)+1):
        ids, probabilities, ranked = [], [], ()
        if reason is None:
            scores = predictor.projections[target].base(z)
            delta = request.state.contribution(target, winner) if scale else scores
            selected, probs = predictor.algorithm.rank(scores, delta, scale)
            if selected is None:
                reason = 'nonfinite_projected_preview'
            else:
                ids, probabilities = selected.tolist(), probs.tolist()
                ranked = scheduling_order(ids, probabilities)
        ready = perf_counter_ns()
        event = dict(request_id=rid, step=step, source_layer=layer-1, target=target,
                     horizon=target-layer+1, candidate=candidate, legal_publish_cutoff=cutoff,
                     fallback_reason=reason, predicted_ids=ids, prediction_scores=probabilities,
                     ranked_ids=ranked, ready_ns=ready, core_ns=ready-started)
        session.events.append(event)
        session.publish(event)
        started = perf_counter_ns()


@contextmanager
def predictor_session(ctx, policy, *, projected):
    with policy.installed(ctx) as session:
        if projected:
            session.after = MethodType(after_anchor, session)
        yield session


def inspect_forecasts(labels, result, previews, counters):
    """Retain the original physical-copy reconciliation and expose each horizon."""
    labels = labels.tolist()
    counts = counters(result, labels, previews)
    steps = result['decode_steps']
    summary = {f'h{h}_{field}': 0 for h in range(1, 5)
               for field in ('main_events', 'top6_hits', 'top6_exact', 'prefix_hits', 'offered_main')}
    for layer in range(2, 27):
        h = (layer - 2) % 4 + 1
        summary[f'h{h}_main_events'] += max(steps-1, 0)
    for item in result['gate_events']:
        step, layer = item['step'], item['target']
        if step == 0:
            continue
        h = (layer - 2) % 4 + 1
        truth = set(labels[step][layer-1])
        hits = len(truth.intersection(item['predicted_ids']))
        summary[f'h{h}_top6_hits'] += hits
        summary[f'h{h}_top6_exact'] += hits == 6
        summary[f'h{h}_prefix_hits'] += len(truth.intersection(item['schedule_ids'][:handoff.CAPS[h-1]]))
        summary[f'h{h}_offered_main'] += 1
    require(len(result['prediction_events']) == steps * len(handoff.ANCHORS), 'Observed anchor coverage differs')
    return dict(counts, **summary)


def verify_smoke(ctx, audit, record, result, ref):
    """Replay real captures with independent BF16 recurrence and direct score checks."""
    import numpy as np
    import torch
    from torch.nn.functional import linear

    from . import paired_residual_replay as replay, warm_block3_policy as block
    from .coarse1000_layer1_eval import Request26

    history = ctx.cpu_history
    state = history.state
    shadow = ref.state
    request = Request26(shadow, ref, record)
    steps = result['decode_steps']
    require(steps == 8 and len(audit.tokens) == steps and len(audit.anchors) == 25*steps
            and len(audit.predictions) == len(handoff.ANCHORS)*steps, 'Incomplete grouped smoke inputs')
    scheduled = {(r['step'], r['target']): r for r in result['gate_events']}
    count, checked_projections = 0, 0
    fields = ('ids', 'schedule_ids', 'prediction_scores', 'candidate', 'source', 'publish_seq', 'score',
              'fallback_reason', 'legal_publish_cutoff', 'scale', 'projected_fallback')
    with torch.inference_mode():
        for step in range(steps):
            e, a, m = audit.tokens[step]
            request.begin_token(step)
            request.reveal('e', 0, e)
            request.reveal('a', 0, a[0])
            block.history_keys(request, 1)
            z = e + a[0]
            for layer in range(2, 27):
                z = (z + m[layer-2]) + a[layer-1]
                require(replay.bitwise_equal(z, audit.anchors[step, layer]), 'Real grouped residual changed')
                request.reveal('m', layer-2, m[layer-2])
                request.reveal('a', layer-1, a[layer-1])
                if layer not in handoff.ANCHORS:
                    block.history_keys(request, layer)
                    continue
                expected = request.first(layer, z)
                observed = audit.predictions[step, layer]
                require(all(expected[k] == observed[k] for k in fields), 'Grouped anchor differs in CPU replay')
                origin = expected['source']
                if origin is not None:
                    coords = shadow.coarse_coordinates if origin == 'coarse' else shadow.coordinates
                    index = coords.index(expected['candidate'])
                    values = shadow.coarse if origin == 'coarse' else shadow.fine
                    pair_m = torch.from_numpy(values['values_m'][index]).view(torch.bfloat16)
                    pair_a = torch.from_numpy(values['values_a'][index]).view(torch.bfloat16)
                    cumulative = torch.zeros(2048)
                for target in range(layer, min(layer+3, 26)+1):
                    if origin is None or expected['projected_fallback']:
                        require(target == layer or (step, target) not in scheduled, 'Invalid row offered deeper experts')
                        continue
                    gamma, weight = history.gate.layers[target]
                    cumulative += pair_m[target-1].float() + pair_a[target].float()
                    direct = linear(cumulative*gamma.float(), weight)
                    delta = shadow.contribution(target, dict(row=index, source=origin))
                    torch.testing.assert_close(delta, direct, atol=2e-4, rtol=2e-5)
                    base = linear((gamma*z.reshape(1, 1, 2048)).float(), weight)
                    logits = torch.add(base, delta, alpha=expected['scale'])
                    probs, ids = torch.softmax(logits, dim=-1).topk(6, sorted=False)
                    ids, probs = ids.reshape(6).tolist(), probs.reshape(6).tolist()
                    reference_ids = tuple(e for e, _ in sorted(zip(ids, probs), key=lambda pair: (-pair[1], pair[0])))
                    row = scheduled[step, target]
                    require(tuple(row['predicted_ids']) == tuple(ids)
                            and tuple(row['ranked_prediction_ids']) == reference_ids
                            and row['prefetch_top_k'] == handoff.CAPS[target-layer],
                            'Grouped score projection or prefix differs from independent CPU calculation')
                    checked_projections += 1
                count += 1
            request.reveal('m', 25, m[25])
            request.reveal('a', 26, a[26])
            request.finish_token()
        request.end_request()
    require(state.lru_slots == shadow.lru_slots and state.coordinates == shadow.coordinates
            and state.sequence == shadow.sequence, 'Fine LRU state diverged from grouped CPU replay')
    active = state.lru_slots
    require(np.array_equal(state.fine_delta[:, active], shadow.fine_delta[:, active]),
            'Grouped fine contribution state changed between model and replay')
    return dict(anchor_matches=count, norm_checks=len(audit.anchors), projection_checks=checked_projections)
