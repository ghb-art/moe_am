"""Input-only semantic review and deterministic replacements before collection.

This never reads generated output. The original stratified draw remains fixed;
only rejected slots receive a reserve, retaining category, split and stage rank.
"""
from collections import Counter

from .common import digest


def apply_review(pool, build, validation, review, *, require_approved=True):
    rows = {row['id']: row for row in pool}
    decisions = review.get('decisions', {})
    if review.get('schema') != 'wildchat-semantic-review-v1':
        raise ValueError('Missing fixed input semantic-review schema')
    for rid, item in decisions.items():
        if (rid not in rows or item.get('text_sha256') != rows[rid]['text_sha256']
                or item.get('decision') not in ('accept', 'reject')):
            raise ValueError('Semantic review identity/decision differs: ' + rid)
    rejected = {rid for rid, item in decisions.items() if item['decision'] == 'reject'}
    original = list(build) + list(validation)
    used_groups = {r['document_group'] for r in original if r['id'] not in rejected}
    reserved_order = sorted(rows.values(), key=lambda r: (
        digest([17, 'formal-review-reserve-v1', r['category'], r['length_bin'], r['id']]), r['id']))
    replacements, output = [], {}
    # As in the original draw, validation has first access to available groups.
    for row in list(validation) + list(build):
        if row['id'] not in rejected:
            output[row['id']] = row
            continue
        candidates = [r for r in reserved_order
                      if r['category'] == row['category'] and r['id'] not in rejected
                      and r['document_group'] not in used_groups]
        if not candidates:
            raise ValueError('No legal review reserve remains for ' + row['category'])
        # Stable sorting retains the seed-17 reserve order within preferences.
        candidates.sort(key=lambda r: (r['length_bin'] != row['length_bin'],
                                       r['topic'] != row['topic']))
        chosen = candidates[0]
        replacement = dict(chosen, split=row['split'], stage_rank=row['stage_rank'],
                           first_stage=row.get('first_stage'), review_replaces=row['id'])
        output[row['id']] = replacement
        used_groups.add(chosen['document_group'])
        replacements.append({'rejected_id': row['id'], 'replacement_id': chosen['id'],
                             'category': row['category'], 'split': row['split'],
                             'same_length_bin': chosen['length_bin'] == row['length_bin'],
                             'same_topic': chosen['topic'] == row['topic']})
    new_build = [output[r['id']] for r in build]
    new_validation = [output[r['id']] for r in validation]
    result = new_build + new_validation
    if len({r['document_group'] for r in result}) != len(result):
        raise ValueError('Review replacement leaked a conversation group')
    for before, after in ((build, new_build), (validation, new_validation)):
        if Counter(r['category'] for r in before) != Counter(r['category'] for r in after):
            raise ValueError('Review replacement changed category quotas')
    pending = [r['id'] for r in result if decisions.get(r['id'], {}).get('decision') != 'accept']
    if pending and require_approved:
        raise ValueError('Selected inputs still need semantic review: ' + ','.join(pending))
    return new_build, new_validation, {
        'reviewed_inputs': len(decisions), 'rejected_candidate_ids': sorted(rejected),
        'replacements': replacements, 'pending_selected_ids': pending,
        'reserve_order': 'seed17 digest; category fixed; prefer same length bin then topic',
        'model_outputs_used': False,
    }
