"""Per-layer diagnostics on the three sealed projected-residual request paths."""
import gzip
import json

from paper80_v2.resident import _derive

from . import paired_residual_6788 as measured
from . import warm_block_layer_probe as timeline
from .cache_followup_live import require
from .common import read_json, sha_file
from .warm_block_latest_timeline import cpu_splits


DISPATCH_FIELDS = ('prefetch_copies', 'matched_prefetch_copies', 'offered',
                   'top6_hits', 'offered_hits', 'gate_minus_id_ns')


def sealed_rows(cfg):
    require(sha_file(measured.ROOT/'complete.json') == cfg['projected_6788_complete_sha256'],
            'The uninstrumented comparison seal changed')
    cells = measured.accepted(read_json(measured.ROOT/'config.json'))
    rows = {method: cell[1] for method, cell in cells.items()}
    smoke = read_json(measured.ROOT/'full/r0/new6544/diagnostic.json')
    return rows, smoke


def verify_request(item, expected):
    identity = [*measured.NATIVE, 'native_id_source']
    if item['method'] != 'lru':
        identity.extend(('prediction_sha256', 'anchor_metadata_sha256'))
        identity.extend(f'h{position}_{name}' for position in range(1, 5)
                        for name in ('main_events', 'top6_hits', 'top6_exact', 'prefix_hits', 'offered_main'))
    if item['method'] == 'new6788':
        identity.append('offer_sha256')
    require(all(str(item[k]) == expected[k] for k in identity),
            f"Timeline changed native output, historical lookup or offered experts at "
            f"{item['method']} request {item['index']}")


def dispatch_rows(result, labels):
    steps = result['decode_steps']
    rows = [[[0, 0, None, None, None, None] for _ in range(27)] for _ in range(steps)]
    physical = sum(r['phase'] == 'decode' and r['kind'] == 'prefetch' for r in result['transfers'])
    for event in result.get('gate_events', ()):
        t, layer = event['step'], event['target']
        require(0 <= t < steps and 2 <= layer <= 26 and rows[t][layer][2] is None,
                'Invalid or duplicate forecast in the layer trace')
        truth = set(labels[t][layer-1])
        selected = set(event['predicted_ids'])
        offers = event['prefetch_ids'] if 'prefetch_ids' in event else event['schedule_ids'][:event['prefetch_top_k']]
        offers = set(offers)
        copied = set(event.get('started_generations', {}))
        require(len(truth) == len(selected) == 6 and len(offers) == event['prefetch_top_k']
                and copied <= offers and len(copied) == event['new_prefetch_copies_started'],
                'Expert rank prefix or physical copy identity changed')
        rows[t][layer] = [len(copied), len(copied & truth), len(offers), len(selected & truth),
                          len(offers & truth), event['native_gate_cpu_ns'] - event['cpu_ready_ns']]
    require(sum(layer[0] for step in rows for layer in step) == physical,
            'Forecast copy counts differ from the decode transfer ledger')
    return rows


def diagnostic_request(ctx, arm, args, *, active, record, **options):
    if active['short']:
        return measured.execute_request(ctx, arm, args, active=active, record=record, **options)
    with timeline.capture(ctx) as probe:
        active['timeline'] = probe
        try:
            result = measured.execute_request(ctx, arm, args, active=active, record=record, **options)
        finally:
            active.pop('timeline', None)
    # run_one validates shared-expert leases after this dispatch returns. Keep
    # this request's markers and a view of its labels until that validation.
    labels = record['expert_ids'][:result['decode_steps']] if arm == 'local' else None
    result['_layer_progress'] = probe, active['native_id_scope'].stamps, labels
    return result


def save_timeline(folder, index, item, result, files, budget):
    from .paper1600_system_worker import _atomic_bytes

    probe, stamps, labels = result.pop('_layer_progress')
    trace = probe.resolve(result, result['shared_copy'])
    trace['cpu_id_ns'] = cpu_splits(probe, stamps, trace['steps'])
    trace['dispatch'] = dispatch_rows(result, labels.tolist() if labels is not None else None)
    require(sum(row[3] for _, _, layers in trace['tokens'] for row in layers) == item['decode_demand_copies'],
            'Layer demand copies differ from the sealed request count')
    require(sum(row[0] for token in trace['dispatch'] for row in token) == item['decode_prefetch_copies'],
            'Layer prefetch copies differ from the sealed request count')
    trace.update(id=item['id'], index=index)
    payload = gzip.compress(json.dumps(trace, separators=(',', ':')).encode(), compresslevel=3, mtime=0)
    budget(len(payload) + 65_536)
    name = f'timeline/{index:03d}.json.gz'
    _atomic_bytes(folder/name, payload)
    files[name] = sha_file(folder/name)


def make_worker():
    from . import projected_progress as campaign

    # Extend the same final worker generator as the sealed three-arm run. In
    # particular, keep the CPU-dispatch gate reader, projected matcher, wide
    # ranking, warm resets, physical placement and request/smoke checks intact.
    def instrument_worker(original, edits, **scope):
        edits = (*edits,
            ('with native_ids.dispatch(reuse=True) as scope:',
             "with native_ids.dispatch(reuse=True, get_probe=None if active['short'] else "
             "lambda: active.get('timeline')) as scope:"),
            ('compare_formal(item, old_full[index])', 'compare_formal(item, old_full[method][index])'),
            ('                    results.append(item)\n                    del result',
             '                    save_timeline(folder, index, item, result, files, budget)\n'
             '                    results.append(item)\n                    del result'),
            ("'residual6788_' + job['attempt_nonce']", "'projected_progress_' + job['attempt_nonce']"),
        )
        scope.update(ROOT=campaign.ROOT, EXECUTION=campaign.EXECUTION, budget=campaign.budget,
                     reference_forecasts=sealed_rows, execute_request=diagnostic_request,
                     compare_formal=verify_request, save_timeline=save_timeline)
        return _derive(original, edits, **scope)

    def extend_factory(original, edits, **scope):
        return _derive(original, edits, _derive=instrument_worker, **scope)

    return _derive(measured.make_worker, (), _derive=extend_factory)()
