"""Widen only the speculative offer on the existing four-layer warm stream."""

from collections import Counter
from contextlib import contextmanager
from types import MethodType

from paper80_v2 import batch
from paper80_v2.resident import _derive

from . import warm_block_handoff as handoff, warm_block_handoff_probe as handoff_probe
from . import warm_lookahead_policy as rolling, warm_block3_probe as device
from .cache_followup_live import fingerprint, require


CAPS = (6, 7, 8, 8)
ANCHORS = handoff.ANCHORS


def position(target):
    return (target - 2) % len(CAPS)


def extension(order, extra, target):
    width = CAPS[position(target)]
    if len(extra) != width - 6 or any(type(e) is not int or not 0 <= e < 64 for e in extra):
        raise ValueError('Unexpected expert rank extension')
    scheduled = tuple(order) + tuple(extra)
    if len(set(scheduled)) != width:
        raise ValueError('Duplicate speculative candidate')
    return scheduled


submit = _derive(batch._submit, (
    ('    key = step, layer', "    scheduled = extension(order, metadata.get('prefetch_extra_ids', ()), layer)\n"
     '    key = step, layer'),
    ('schedule_ids=order, prefetch_top_k=6', 'schedule_ids=order, prefetch_ids=scheduled, prefetch_top_k=len(scheduled)'),
    ("dict.fromkeys(order, 'late_prediction')", "dict.fromkeys(scheduled, 'late_prediction')"),
    ('        self.pending.add(Batch(key, record))',
     '        candidate = Batch(key, record)\n'
     '        candidate.experts = scheduled\n'
     '        candidate.protected = tuple((layer, expert) for expert in scheduled)\n'
     '        self.pending.add(candidate)'),
), extension=extension)


after = _derive(rolling.Previews.after, (
    ('min(layer + 2, 26)', 'min(layer + 3, 26)'),
    ('        ranked = ()', '        ranked, native_ids, probabilities, extra = (), [], [], []'),
    ('state, ids, finite, scores = request.predictor.native.routes[target].route(\n'
     '                    state, m, a, True)',
     'state, ids, finite, scores, extra = request.predictor.native.routes[target].route_wide(\n'
     '                    state, m, a, True, CAPS[horizon - 1] - 6)'),
    ('                    ranked = tuple(scheduling_order(ids.tolist(), scores.tolist()))',
     '                    native_ids, probabilities = ids.tolist(), scores.tolist()\n'
     '                    ranked = scheduling_order(native_ids, probabilities)'),
    ('ranked_ids=ranked, ready_ns=ready, core_ns=ready - started)',
     'ranked_ids=ranked, predicted_ids=native_ids, prediction_scores=probabilities,\n'
     '                     extra_ids=extra, ready_ns=ready, core_ns=ready - started)'),
), CAPS=CAPS)


@contextmanager
def installed(ctx, deferred):
    def publish(event):
        if event['ranked_ids']:
            ctx.sink(dict(request_id=event['request_id'], decode_step=event['step'],
                          target_layer=event['target'], schedule_ids=event['ranked_ids'],
                          prediction_scores=event['prediction_scores'],
                          schedule_score_source='same_native_unsorted_topk_values',
                          prefetch_extra_ids=event['extra_ids']), event['predicted_ids'])

    with deferred.installed(ctx) as session:
        session.after = MethodType(after, session)
        session.publish = publish
        yield session


equivalence = _derive(handoff_probe.equivalence.__wrapped__, (
    ('            return state, ids, finite, scores\n',
     '            return state, ids, finite, scores\n\n'
     '        def route_wide(self, *args):\n'
     '            state, ids, finite, scores, extra = self.original.route_wide(*args)\n'
     '            route.update(bytes((self.layer, int(finite))))\n'
     '            for value in (args[0], state, ids, scores):\n'
     '                update_tensor(route, value)\n'
     "            counts['routed'] += 1\n"
     '            return state, ids, finite, scores, extra\n'),
))


def counts(result, labels, previews):
    steps = result['decode_steps']
    records = result['gate_events']
    invalid = {(e['step'], e['target']) for e in previews.events if not e['ranked_ids']}
    expected = {(step, target) for step in range(steps) for target in range(2, 27)} - invalid
    lookups = len(result['prediction_events'])
    require({(r['step'], r['target']) for r in records} == expected and len(records) == len(expected)
            and lookups == steps * len(ANCHORS), 'Forecast delivery or real history lookup changed')

    physical, by_rank = Counter(), Counter()
    hits = early_copies = 0
    for row in records:
        step, target = row['step'], row['target']
        truth = set(labels[step][target - 1])
        first, order = tuple(row['schedule_ids']), tuple(row['prefetch_ids'])
        width = CAPS[position(target)]
        started = row.get('started_generations', {})
        require(len(first) == 6 and set(first) == set(row['predicted_ids']) and first == order[:6]
                and len(order) == width == row['prefetch_top_k'] and set(started) <= set(order)
                and len(started) == row['new_prefetch_copies_started'], 'Copy or candidate escaped its rank list')
        hits += len(truth.intersection(first))
        early_copies += len(started) if target not in ANCHORS else 0
        physical.update((target, expert) for expert in started)
        for rank, expert in enumerate(order[6:], 7):
            by_rank[rank, 'offered'] += 1
            by_rank[rank, 'hits'] += expert in truth
            by_rank[rank, 'copied'] += expert in started
            by_rank[rank, 'copies_matched'] += expert in started and expert in truth

    copies = Counter((r['layer'], r['expert']) for r in result['transfers']
                     if r['phase'] == 'decode' and r['kind'] == 'prefetch')
    require(copies == physical, 'Forecast ledger disagrees with the physical copies')
    extra_hits = sum(by_rank[r, 'hits'] for r in (7, 8))
    return dict(twoahead_started=early_copies, history_lookups=lookups, top6_hits=hits,
                expanded_hits=hits + extra_hits, quality_opportunities=6 * steps * 25,
                valid_forecasts=len(records),
                forecast_sha256=fingerprint([(r['step'], r['target'], r['schedule_ids']) for r in records]),
                **{f'rank{r}_{k}': by_rank[r, k] for r in (7, 8)
                   for k in ('offered', 'hits', 'copied', 'copies_matched')})


class Diagnostic(device.Probe):
    def resolve(self, result):
        from .gap80_probe import EVENT_RESOLUTION_NS, _offset

        physical = [r for r in result['transfers'] if r['phase'] == 'decode']
        require(len(physical) == len(self.copies)
                and len(self.gates) == 26 * result['decode_steps'], 'Incomplete physical copy trace')
        ranks = {(r['step'], r['target'], e): rank for r in result['gate_events']
                 for rank, e in enumerate(r['prefetch_ids'], 1)}
        gates = {key: _offset(self.first, event) for key, event in self.gates.items()}
        rows = []
        for expected, (actual, start, end, origin) in zip(physical, self.copies, strict=True):
            require(expected == actual, 'Physical copy ordering changed')
            if origin is not None:
                step, target, expert = origin
                started, finished = _offset(self.first, start), _offset(self.first, end)
                delta = gates[step, target] - finished
                status = ('uncertain' if abs(delta) <= EVENT_RESOLUTION_NS else
                          'before_gate' if delta > 0 else 'after_gate')
                rows.append(dict(step=step, layer=target, expert=expert, rank=ranks[origin],
                                 start_ns=started, end_ns=finished, gate_ns=gates[step, target], status=status))
        return rows


capture = _derive(device.capture.__wrapped__, (), Probe=Diagnostic)
