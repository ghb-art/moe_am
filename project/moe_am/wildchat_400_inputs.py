"""Input-only preparation for an interleaved 8 x 50 WildChat evaluation.

This module never loads a model, reads generated outputs, changes existing
artifacts, or claims that mechanically sampled additions have been reviewed.
The first 360 inputs already have real decode traces; the last 40 require
both input-only review and real generation before they can be evaluated.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random

from .common import check_lease, digest, now, read_json, sha_file
from .wildchat_data import GroupPool, stratified_take
from .wildchat_oneahead_data import (CATEGORIES, OLD, ROOT as ONEAHEAD, FINE,
                                     identities, isolation, read_rows,
                                     require, validate_row)

DEFAULT_ROOT = Path('/opt/moe/data/results/deepseek_coarse2500_fifo500_v1')
PURPOSE = 'fine500-400-extra-inputs-v1'
SEED = 17
PER_CATEGORY = 5
RESERVES_PER_CATEGORY = 20


def _write_once(path, value, *, jsonl=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if jsonl:
        body = ''.join(json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'))+'\n'
                       for x in value).encode('utf-8')
    else:
        body = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)+'\n').encode('utf-8')
    # Exclusive creation: never replace another job's data.
    with path.open('xb') as stream:
        stream.write(body)
    return {'path': str(path), 'sha256': sha_file(path), 'bytes': len(body)}


def draw_extras(groups, excluded, rejected_groups, *, validate=validate_row, guard=lambda:None):
    """Deterministic balanced draw; returning a row does not certify review."""
    excluded_identities = identities(excluded)
    rejected = set(rejected_groups)
    available = []
    for i,row in enumerate(groups):
        if i % 64 == 0:
            guard()
        own = identities([row])
        if row['document_group'] in rejected or any(own[k] & excluded_identities[k] for k in own):
            continue
        validate(row)
        available.append(row)
    primary, reserves, allocations = [], [], {}
    for category in CATEGORIES:
        candidates = [r for r in available if r['category'] == category]
        require(len(candidates) >= PER_CATEGORY, 'Insufficient independent groups for ' + category)
        chosen, allocation = stratified_take(candidates, PER_CATEGORY, category, PURPOSE)
        chosen_groups = {r['document_group'] for r in chosen}
        remain = [r for r in candidates if r['document_group'] not in chosen_groups]
        remain.sort(key=lambda r: (digest([SEED, PURPOSE, 'reserve', category, r['id']]), r['id']))
        primary.extend(dict(r, split='fine500_extra', semantic_review_status='pending_input_only_review')
                       for r in chosen)
        reserves.extend(dict(r, split='fine500_extra_reserve', semantic_review_status='pending_input_only_review')
                        for r in remain[:RESERVES_PER_CATEGORY])
        allocations[category] = {'available_groups':len(candidates), 'primary':allocation,
                                 'reserve_count': min(len(remain), RESERVES_PER_CATEGORY)}
    require(Counter(r['category'] for r in primary) == Counter({c:PER_CATEGORY for c in CATEGORIES}),
            'Extra sample must contain 5 per category')
    proof = isolation(primary, excluded)
    require(len({r['document_group'] for r in primary}) == len(primary), 'Duplicate selected group')
    return primary, reserves, allocations, proof


def internal_identity_audit(entries):
    """Disallow duplicates across or within cohorts, including all source turns."""
    fields = ('id', 'document_group', 'text_sha256', 'normalized_text_sha256', 'input_ids_sha256')
    seen = {field:{} for field in (*fields, 'turn_identifiers')}
    cohort_counts = Counter()
    for entry in entries:
        row, cohort = entry['row'], entry['cohort']
        rid = row.get('id')
        require(isinstance(cohort, str) and cohort and isinstance(rid, str) and rid,
                'Each existing input needs a request ID and cohort')
        cohort_counts[cohort] += 1
        for field in fields:
            value = row.get(field)
            require(isinstance(value, str) and value, 'Missing identity: '+field)
            if value in seen[field]:
                raise ValueError('Repeated '+field+' between '+seen[field][value]+' and '+rid)
            seen[field][value] = rid
        source = row.get('source') or {}
        turns = set(source.get('turn_identifiers') or [])
        if source.get('first_user_turn_identifier'):
            turns.add(source['first_user_turn_identifier'])
        for value in turns:
            if not value:
                continue
            value = str(value)
            if value in seen['turn_identifiers']:
                raise ValueError('Repeated turn_identifiers between '+seen['turn_identifiers'][value]+' and '+rid)
            seen['turn_identifiers'][value] = rid
    return {'passed':True, 'requests':len(entries), 'cohorts':dict(cohort_counts),
            'identity_counts':{k:len(v) for k,v in seen.items()},
            'checks':'unique IDs, connected-component groups, exact/normalized text, token IDs and source turns'}


def guarded_regroup(records, parents, *, guard=lambda:None):
    """Reproduce the original union-find grouping with bounded lease checks."""
    require(len(records) == len(parents), 'Candidate pool/checkpoint length mismatch')
    require(all(type(x) is int and 0 <= x < len(parents) for x in parents),
            'Invalid resumed conversation grouping')
    pool = GroupPool()
    for index, row in enumerate(records):
        if index % 64 == 0:
            guard()
        pool._append(row)
    pool.parents = list(parents)
    for index in range(len(parents)):
        if index % 64 == 0:
            guard()
        pool.find(index)
    pool._canonical_by_root = {}
    for index in range(len(parents)):
        if index % 64 == 0:
            guard()
        root = pool.find(index)
        old = pool._canonical_by_root.get(root)
        if old is None or pool.records[index]['id'] < pool.records[old]['id']:
            pool._canonical_by_root[root] = index
    pool._group_counts = Counter(pool.records[index]['category']
                                 for index in pool._canonical_by_root.values())
    guard()
    groups = pool.canonical()
    by_canonical = {row['id']:row['document_group'] for row in groups}
    members = {}
    for index, row in enumerate(pool.records):
        if index % 64 == 0:
            guard()
        canonical = pool._canonical_by_root[pool.find(index)]
        members[row['id']] = by_canonical[pool.records[canonical]['id']]
    guard()
    return groups, members


def alternating_order(entries, *, expected_per_category=50, seed=SEED):
    """Deterministically shuffle each category and vary their order per round."""
    buckets = {c: [] for c in CATEGORIES}
    for entry in entries:
        category = entry['row']['category']
        require(category in buckets, 'Unexpected category')
        buckets[category].append(entry)
    require(all(len(v) == expected_per_category for v in buckets.values()), 'Category count differs')
    generator = random.Random(seed)
    for category in CATEGORIES:
        buckets[category].sort(key=lambda x: x['row']['id'])
        generator.shuffle(buckets[category])
    result, previous = [], None
    for round_index in range(expected_per_category):
        order = list(CATEGORIES)
        generator.shuffle(order)
        if order[0] == previous:
            order[0], order[1] = order[1], order[0]
        result.extend(buckets[c][round_index] for c in order)
        previous = order[-1]
    require(len(result) == expected_per_category*len(CATEGORIES), 'Incomplete order')
    require(all(result[i]['row']['category'] != result[i-1]['row']['category']
                for i in range(1, len(result))), 'Adjacent categories must differ')
    return result


def prepare(output=DEFAULT_ROOT/'inputs', *, lease=None):
    guard = lambda:check_lease(lease)
    guard()
    output = Path(output).resolve()
    require(output.is_relative_to(DEFAULT_ROOT.resolve()) and output.name == 'inputs',
            'Use the independent experiment input directory')
    require(not output.exists() or not any(output.iterdir()),
            'Prepared input directory exists; never overwrite')
    pool_path, checkpoint_path = OLD/'inputs/candidate_pool.jsonl', OLD/'inputs/scan_checkpoint.json'
    formal_path, one_review_path = OLD/'inputs/formal_review.json', ONEAHEAD/'inputs/review_complete.json'
    master_path, validation_path = OLD/'inputs/build.jsonl', OLD/'inputs/validation.jsonl'
    fine_path, evaluation_path = FINE/'inputs/test.jsonl', ONEAHEAD/'inputs/evaluation.jsonl'
    source_paths = [pool_path, checkpoint_path, formal_path, one_review_path,
                    master_path, validation_path, fine_path, evaluation_path]
    hashes = {}
    for path in source_paths:
        guard()
        hashes[str(path)] = sha_file(path)
    master, prior_validation = read_rows(master_path), read_rows(validation_path)
    fine_test, recent = read_rows(fine_path), read_rows(evaluation_path)
    require(len(master) == 1000 and len(prior_validation) == len(recent) == 80 and len(fine_test) == 200,
            'Preserved 1000/80/200/80 input scopes changed')
    actual_build = [r for r in master if r['stage_rank'] <= 100]
    require(Counter(r['category'] for r in actual_build) == Counter({c:100 for c in CATEGORIES}),
            'Actual fixed-bank source is not the original 800 request scope')
    require({r['id'] for r in fine_test} == {r['id'] for r in master if r['stage_rank'] > 100},
            'Fine-test input identity differs from held-out 200')
    for index,row in enumerate(master + prior_validation + fine_test + recent):
        if index % 64 == 0:
            guard()
        validate_row(row)
    entries = ([{'cohort':'prior_validation80', 'row':r} for r in prior_validation]
              + [{'cohort':'fine_test200', 'row':r} for r in fine_test]
              + [{'cohort':'oneahead80', 'row':r} for r in recent])
    existing = [x['row'] for x in entries]
    require(Counter(r['category'] for r in existing) == Counter({c:45 for c in CATEGORIES}),
            'Existing sources must provide 45 per category')
    existing_identities = internal_identity_audit(entries)
    existing_isolation = isolation(existing, actual_build)
    records, checkpoint = read_rows(pool_path), read_json(checkpoint_path)
    groups, members = guarded_regroup(records, checkpoint['parents'], guard=guard)
    for row in existing + actual_build:
        require(members.get(row['id']) == row['document_group'],
                'Saved source connected-component group differs for '+row['id'])
    old_decisions, recent_review = read_json(formal_path)['decisions'], read_json(one_review_path)
    require(recent_review.get('finalized') is True and recent_review.get('all_current_inputs_accepted') is True,
            'The existing oneahead review receipt is incomplete')
    rejected_ids = {rid for rid, item in old_decisions.items() if item.get('decision') == 'reject'}
    rejected_ids.update(recent_review.get('rejected', {}))
    rejected_groups = {members[rid] for rid in rejected_ids if rid in members}
    # Exclude all 1000 original master inputs, even though only the first 800
    # built the bank, plus its earlier validation and the later oneahead set.
    excluded = master + prior_validation + recent
    primary, reserves, allocation, proof = draw_extras(groups, excluded, rejected_groups, guard=guard)
    planned = entries + [{'cohort':'fresh40_pending_review', 'row':r} for r in primary]
    planned_identities = internal_identity_audit(planned)
    for row in primary:
        require(members.get(row['id']) == row['document_group'],
                'Selected source connected-component group differs for '+row['id'])
    planned_isolation = isolation([x['row'] for x in planned], actual_build)
    ordered = alternating_order(planned)
    guard()
    outputs = {}
    for name,filename,rows in (
            ('existing360','existing360.jsonl',entries),
            ('new40_pending_review','new40_pending_review.jsonl',primary),
            ('new_reserves_pending_review','new_reserves_pending_review.jsonl',reserves),
            ('planned400_pending_review','planned400_pending_review.jsonl',ordered)):
        guard()
        outputs[name] = _write_once(output/filename, rows, jsonl=True)
    # Never publish a preparation receipt before all source SHA checks finish.
    for path,wanted in hashes.items():
        guard()
        require(sha_file(path) == wanted, 'Input source changed during preparation')
    audit = {'schema':'wildchat-400-input-preparation-v1', 'at':now(), 'seed':SEED,
             'purpose':PURPOSE, 'dataset_scope':'360 previously captured plus 40 fresh input-only candidates',
             'existing_counts':dict(Counter(r['category'] for r in existing)),
             'new_counts':dict(Counter(r['category'] for r in primary)), 'allocation':allocation,
             'source_sha256':hashes, 'candidate_records':len(records), 'canonical_groups':len(groups),
             'rejected_groups':len(rejected_groups), 'existing_isolation':existing_isolation,
             'existing_internal_identities':existing_identities,
             'planned_internal_identities':planned_identities,
             'original_connected_component_group_verified_for_all_1200_inputs':True,
             'new_isolation':proof, 'planned400_vs_build800_isolation':planned_isolation,
             'order':'seed17 shuffle within category; shuffled categories per round; no adjacent same category',
             'semantic_review_complete':False, 'fresh40_generation_complete':False,
             'claims':'The 360 old requests have informed prior analysis; do not label them fresh confirmation.',
             'outputs':outputs}
    audit['identity'] = digest(audit)
    guard()
    _write_once(output/'preparation.json', audit)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_ROOT/'inputs')
    parser.add_argument('--lease', type=Path)
    args = parser.parse_args()
    result = prepare(args.output, lease=args.lease)
    print(json.dumps({'passed':True,'pending_review':40,'existing_traces':360,
                      'identity':result['identity']}))


if __name__ == '__main__':
    main()
