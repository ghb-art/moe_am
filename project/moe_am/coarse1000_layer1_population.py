"""Audit request-level candidate coverage without creating experiment data."""
from collections import Counter


def summarize_population(request_reports, rows, layer1_flags, final_valid):
    """Account for every source request and each row retained by selection.

    Source diagnostic counts can overlap, so they are retained as diagnostics,
    not added together as disjoint reasons. ``final_valid`` must be the exact
    complete-key/value mask used by selection, in the same row order.
    """
    reports = [dict(r) for r in request_reports]
    flags, valid = list(layer1_flags), list(final_valid)
    if len(rows) != len(flags) or len(rows) != len(valid):
        raise ValueError('Candidate population masks differ from rows')
    requests = {}
    for r in reports:
        rid, category = r.get('request_id'), r.get('category')
        if (not isinstance(rid, str) or not rid or rid in requests
                or not isinstance(category, str) or not category
                or type(r.get('recorded_decode')) is not int or r['recorded_decode'] < 0
                or type(r.get('eligible_candidates')) is not int or r['eligible_candidates'] < 0):
            raise ValueError('Invalid or duplicate source request audit')
        possible = max(0, r['recorded_decode'] - 1)
        if r['eligible_candidates'] > possible:
            raise ValueError('More source candidates than history positions')
        r.update(possible_candidates=possible, layer1_flag_rejected=0,
                 normalized_key_rejected=0, final_eligible_candidates=0)
        requests[rid] = r
    seen = Counter()
    for row, flag, accepted in zip(rows, flags, valid):
        rid = row.get('request_id')
        if rid not in requests or row.get('category') != requests[rid]['category']:
            raise ValueError('Candidate does not belong to its recorded request')
        flag, accepted = bool(flag), bool(accepted)
        if accepted and not flag:
            raise ValueError('Final validity cannot restore an invalid layer1 flag')
        seen[rid] += 1
        if not flag:
            requests[rid]['layer1_flag_rejected'] += 1
        elif not accepted:
            requests[rid]['normalized_key_rejected'] += 1
        else:
            requests[rid]['final_eligible_candidates'] += 1
    categories = {}
    for r in reports:
        if seen[r['request_id']] != r['eligible_candidates']:
            raise ValueError('Source eligible count does not match joined rows')
        count = r['final_eligible_candidates']
        r['zero_candidate_reason'] = None if count else (
            'decode_lt_2' if r['recorded_decode'] < 2 else
            'source_layers_2_26_filter' if not r['eligible_candidates'] else
            'layer1_or_normalized_key_filter')
        c = categories.setdefault(r['category'], {'source_requests': 0,
            'requests_with_history_position': 0, 'source_eligible_requests': 0,
            'final_eligible_requests': 0, 'final_zero_requests': 0,
            'possible_candidates': 0, 'source_eligible_candidates': 0, 'final_eligible_candidates': 0})
        c['source_requests'] += 1
        c['requests_with_history_position'] += int(r['recorded_decode'] >= 2)
        c['source_eligible_requests'] += int(r['eligible_candidates'] > 0)
        c['final_eligible_requests'] += int(count > 0)
        c['final_zero_requests'] += int(count == 0)
        c['possible_candidates'] += r['possible_candidates']
        c['source_eligible_candidates'] += r['eligible_candidates']
        c['final_eligible_candidates'] += count
    return {'source_requests': len(reports),
            'final_eligible_requests': sum(r['final_eligible_candidates'] > 0 for r in reports),
            'zero_candidate_requests': sum(r['final_eligible_candidates'] == 0 for r in reports),
            'by_category': categories, 'requests': reports,
            'reason_counts_can_overlap': True}
