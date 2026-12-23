"""Keep the projected 6544 forecasts and admit ranks seven and eight."""
from contextlib import ExitStack

from paper80_v2.resident import _derive

from . import paired_residual_6544_runtime as projected, paired_residual_6788_rank as rank
from . import warm_block3, warm_block_6788_policy as wide
from .cache_followup_live import require

after = _derive(projected.after_anchor, (
    ('ids, probabilities, ranked = [], [], ()', 'ids, probabilities, ranked, extra = [], [], (), []'),
    ('selected, probs = predictor.algorithm.rank(scores, delta, scale)',
     'selected, probs, extra = session.rank_wide(scores, delta, scale, CAPS[target-layer]-6)'),
    ('ranked_ids=ranked, ready_ns=ready, core_ns=ready-started)',
     'ranked_ids=ranked, extra_ids=extra, ready_ns=ready, core_ns=ready-started)'),
), CAPS=wide.CAPS)

installed = _derive(wide.installed.__wrapped__, (), after=after)

counts = _derive(warm_block3.forecast_counts, (
    ('    from .warm_block3_policy import ANCHORS, CAPS, horizon\n\n', ''),
    ("ids = event['schedule_ids'][:width]", "ids = event['prefetch_ids']\n"
     "        require(tuple(ids[:6]) == tuple(event['schedule_ids']), 'The original six changed')"),
    ('    started = Counter()', '    started, ranks = Counter(), Counter()'),
    ('        n[\'selected\'] += len(true.intersection(actual))',
     "        n['selected'] += len(true.intersection(actual))\n"
     '        for rank, expert in enumerate(ids[6:], 7):\n'
     "            ranks[rank, 'offered'] += 1\n"
     "            ranks[rank, 'hits'] += expert in true\n"
     "            ranks[rank, 'copies'] += expert in actual\n"
     "            ranks[rank, 'copies_matched'] += expert in actual and expert in true"),
    ("twoahead_started=counts[2]['copies'] + counts[3]['copies']", 
     "twoahead_started=sum(c['copies'] for h, c in counts.items() if h > 1)"),
    ('    return out', "    out['offer_sha256'] = fingerprint([(*key, row['prefetch_ids']) for key, row in delivered.items()])\n"
     "    for rank in (7, 8):\n"
     "        for metric in ('offered', 'hits', 'copies', 'copies_matched'):\n"
     "            out[f'rank{rank}_{metric}'] = ranks[rank, metric]\n"
     '    return out'),
), ANCHORS=wide.ANCHORS, CAPS=dict(enumerate(wide.CAPS, 1)),
   horizon=lambda target: wide.position(target)+1)

inspect_forecasts = _derive(projected.inspect_forecasts, (
    ("truth.intersection(item['schedule_ids'][:handoff.CAPS[h-1]])",
     "truth.intersection(item['prefetch_ids'])"),
))

verify_smoke = _derive(projected.verify_smoke, (
    ('probs, ids = torch.softmax(logits, dim=-1).topk(6, sorted=False)',
     'full = torch.softmax(logits, dim=-1)\n'
     '                    probs, ids = full.topk(6, sorted=False)'),
    ("                    row = scheduled[step, target]",
     "                    remaining = set(range(64))-set(ids)\n"
     "                    all_probs = full.reshape(64).tolist()\n"
     "                    extra = sorted(remaining, key=lambda e: (-all_probs[e], e))[:CAPS[target-layer]-6]\n"
     "                    row = scheduled[step, target]"),
    ("and row['prefetch_top_k'] == handoff.CAPS[target-layer],",
     "and tuple(row['prefetch_ids']) == (*reference_ids, *extra)\n"
     "                            and row['prefetch_top_k'] == CAPS[target-layer],"),
), CAPS=wide.CAPS)


def execute_request(ctx, arm, args, *, directory, maximum, active, deferred, native, record,
                    submit_scope, local_request):
    from .paired_residual_live_runtime import collect_smoke

    if 'rank_wide' not in active:
        active['rank_wide'] = rank.load(directory).rank_wide
    with ExitStack() as scopes:
        scopes.enter_context(active['native_id_scope'].install_capture())
        scopes.enter_context(submit_scope(wide))
        session = scopes.enter_context(installed(ctx, deferred))
        session.rank_wide = active['rank_wide']
        scopes.enter_context(projected.handoff.attach_grouping(native))
        audit = scopes.enter_context(collect_smoke(ctx)) if active['trace'] else None
        clock_probe = scopes.enter_context(wide.capture(ctx)) if audit else None
        result = local_request(*args, maximum, deferred.runner)
        result['_early'] = inspect_forecasts(record['expert_ids'], result, session.events, counts)
        if clock_probe is not None:
            result['_copy_probe'] = clock_probe.resolve(result)
    if audit is not None:
        if 'shadow' not in active:
            active['shadow'] = ctx.cpu_history.new_predictor()
        result['_projection_audit'] = verify_smoke(ctx, audit, record, result, active['shadow'])
        require(result['_early']['h1_prefix_hits'] == result['_early']['h1_top6_hits'],
                'The widened policy changed the group anchor list')
    return result
