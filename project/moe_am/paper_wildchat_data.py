"""Prepare a frozen, independently reviewed WildChat test set; no model work.

Sampling is input-only.  A sampled row is *not* a semantically reviewed row:
every selected input needs an explicit accepted decision before publication.
The original connected components and all earlier rejection groups are kept.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from .common import atomic_json, digest, now, read_json, sha_file
from .wildchat_data import CATEGORIES, stratified_take
from .wildchat_oneahead_data import identities, isolation, read_rows, validate_row
from .wildchat_400_inputs import guarded_regroup, internal_identity_audit

ROOT = Path('/opt/moe/data/results/deepseek_paper_wildchat1600_v1')
OLD = ROOT.parent / 'deepseek_wildchat_coarse_v1' / 'inputs'
RECENT = ROOT.parent / 'deepseek_wildchat_oneahead_v1' / 'inputs'
EXTRA = ROOT.parent / 'deepseek_coarse2500_fifo500_v1' / 'inputs'
SEED = 17
PER_CATEGORY = 200
PURPOSE = 'paper-wildchat-independent-1600-v1'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def source_files():
    return {
        'pool': OLD / 'candidate_pool.jsonl', 'checkpoint': OLD / 'scan_checkpoint.json',
        'old_review': OLD / 'formal_review.json', 'master': OLD / 'build.jsonl',
        'old_validation': OLD / 'validation.jsonl', 'recent': RECENT / 'evaluation.jsonl',
        'recent_review': RECENT / 'review_complete.json',
        'extra': EXTRA / 'new40_reviewed.jsonl', 'extra_review': EXTRA / 'new40_review.json',
    }


def _write_jsonl(path, rows):
    path = Path(path)
    body = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(',', ':'))+'\n'
                   for row in rows).encode('utf-8')
    with path.open('xb') as stream:
        stream.write(body)
    return {'path': str(path), 'sha256': sha_file(path), 'bytes': len(body)}


def load_population(guard=lambda: None):
    paths = source_files()
    source_hashes = {str(p): sha_file(p) for p in paths.values()}
    master, val, recent, extra = (read_rows(paths[k]) for k in ('master', 'old_validation', 'recent', 'extra'))
    need((len(master), len(val), len(recent), len(extra)) == (1000, 80, 80, 40),
         'Expected original master1000, validation80, recent80 and extra40')
    used = master + val + recent + extra
    need(len({r['id'] for r in used}) == 1200, 'Earlier used requests differ or overlap')
    need(Counter(r['category'] for r in used) == Counter({c:150 for c in CATEGORIES}),
         'Previous category scope changed')
    records = read_rows(paths['pool'])
    checkpoint = read_json(paths['checkpoint'])
    groups, members = guarded_regroup(records, checkpoint['parents'], guard=guard)
    for row in used:
        need(members.get(row['id']) == row['document_group'], 'Used group identity changed: '+row['id'])
    old = read_json(paths['old_review'])['decisions']
    recent_review = read_json(paths['recent_review'])
    extra_review = read_json(paths['extra_review'])
    need(recent_review.get('finalized') and recent_review.get('all_current_inputs_accepted'), 'Recent review incomplete')
    need(extra_review.get('finalized') and extra_review.get('all_current_inputs_accepted'), 'Extra review incomplete')
    rejected_ids = {rid for rid, item in old.items() if item.get('decision') == 'reject'}
    rejected_ids.update(recent_review.get('rejected', {}))
    rejected_ids.update(extra_review.get('rejected_primary', {}))
    rejected_ids.update(extra_review.get('rejected_reserve', {}))
    unknown_rejected = sorted(rejected_ids - members.keys())
    need(not unknown_rejected, 'Prior rejected IDs missing from original pool: '+str(unknown_rejected[:4]))
    rejected_groups = {members[rid] for rid in rejected_ids}
    excluded = identities(used)
    available, errors = [], Counter()
    for i, row in enumerate(groups):
        if i % 64 == 0:
            guard()
        own = identities([row])
        if row['document_group'] in rejected_groups or any(own[k] & excluded[k] for k in own):
            continue
        try:
            validate_row(row)
        except (KeyError, ValueError, TypeError) as error:
            errors[str(error)] += 1
            continue
        available.append(row)
    for p, sha in source_hashes.items():
        need(sha_file(p) == sha, 'Source changed: '+p)
    return available, used, {'source_sha256': source_hashes, 'pool_records':len(records),
        'canonical_groups':len(groups), 'used_requests':len(used),
        'rejected_ids':len(rejected_ids), 'rejected_groups':len(rejected_groups),
        'available_per_category':dict(Counter(r['category'] for r in available)),
        'current_rule_exclusions':dict(errors), 'built_at':now()}


def sample(available, used, *, per_category=PER_CATEGORY):
    by_category = defaultdict(list)
    for row in available:
        by_category[row['category']].append(row)
    shortages = {c: {'required':per_category, 'available':len(by_category[c])}
                 for c in CATEGORIES if len(by_category[c]) < per_category}
    if shortages:
        return [], [], {'passed':False, 'shortages':shortages}
    primary, reserves, allocation = [], [], {}
    for cat in CATEGORIES:
        chosen, detail = stratified_take(by_category[cat], per_category, cat, PURPOSE)
        picked = {r['id'] for r in chosen}
        remaining = [r for r in by_category[cat] if r['id'] not in picked]
        remaining.sort(key=lambda r:(digest([SEED, PURPOSE, 'reserve',cat,r['id']]), r['id']))
        # A fixed order is retained even though each same-bin replacement is preferred.
        primary.extend(dict(r, split='paper1600', semantic_review_status='pending') for r in chosen)
        reserves.extend(dict(r, split='paper1600_reserve', semantic_review_status='pending') for r in remaining)
        allocation[cat] = {'draw':detail, 'reserves':len(remaining)}
    proof = isolation(primary, used)
    internal_identity_audit([{'cohort':'paper1600', 'row':row} for row in primary])
    return primary, reserves, {'passed':True, 'allocation':allocation, 'isolation':proof}


def prepare(output=ROOT/'inputs', *, guard=lambda:None):
    output = Path(output)
    need(output.resolve().is_relative_to(ROOT.resolve()), 'Output must stay in this independent experiment')
    need(not output.exists() or not any(output.iterdir()), 'Refuse to overwrite existing inputs')
    available, used, audit = load_population(guard)
    primary, reserves, selection = sample(available, used)
    output.mkdir(parents=True, exist_ok=True)
    result = {'schema':'paper-wildchat1600-input-preparation-v1','seed':SEED,
        'source':audit, 'selection':selection, 'semantic_review_complete':False,
        'ready_for_gpu':False, 'input_only':True}
    if selection['passed']:
        result['primary'] = _write_jsonl(output/'primary.jsonl', primary)
        result['reserves'] = _write_jsonl(output/'reserves.jsonl', reserves)
        result['review'] = _write_jsonl(output/'review_pending.jsonl', [dict(
            id=r['id'],category=r['category'],prompt=r['prompt'],tokens=len(r['input_ids']),
            decision=None,reason=None) for r in primary])
    atomic_json(output/'preparation.json', result)
    return result


def _decisions(path):
    rows = read_rows(path)
    result = {}
    for row in rows:
        rid, decision, reason = row.get('id'), row.get('decision'), row.get('reason')
        need(isinstance(rid,str) and rid not in result, 'Missing/duplicate review ID')
        need(decision in ('accept','reject') and isinstance(reason,str) and reason.strip(),
             'Each input needs an explicit accept/reject and reason: '+rid)
        result[rid] = {'decision':decision, 'reason':reason.strip()}
    return result


def review_bounds(primary, reserves, rows, *, required=PER_CATEGORY):
    """Bound viable inputs from individually documented, input-only decisions.

    Unreviewed candidates are optimistically assumed acceptable. A category
    whose upper bound is below the required count is objectively short under
    the supplied review decisions; this does not settle disputed decisions.
    """
    sources = {r['id']:(r,'primary') for r in primary}
    need(len(sources)==len(primary), 'Repeated primary identity')
    for row in reserves:
        need(row['id'] not in sources, 'Repeated primary/reserve identity')
        sources[row['id']] = (row,'reserve')
    decisions = {}
    for review in rows:
        rid = review.get('id')
        need(rid in sources and rid not in decisions, 'Unknown/duplicate review ID')
        source, population = sources[rid]
        need(review.get('category') == source['category'] and review.get('population') == population,
             'Review category or population differs: '+rid)
        need(review.get('text_sha256') == source['text_sha256']
             and review.get('input_sha256') == source['input_ids_sha256'], 'Review input hash differs: '+rid)
        need(review.get('prompt') == source['prompt'], 'Review prompt differs: '+rid)
        need(review.get('decision') in ('accept','reject') and isinstance(review.get('reason'),str)
             and bool(review['reason'].strip()), 'Review needs a decision and reason: '+rid)
        decisions[rid] = review['decision']
    out={}
    for cat in CATEGORIES:
        cat_primary=[r for r in primary if r['category']==cat]
        cat_reserve=[r for r in reserves if r['category']==cat]
        cp=Counter(decisions.get(r['id'],'unreviewed') for r in cat_primary)
        cr=Counter(decisions.get(r['id'],'unreviewed') for r in cat_reserve)
        upper=len(cat_primary)+len(cat_reserve)-cp['reject']-cr['reject']
        out[cat]={'required':required,'primary':len(cat_primary),'reserves':len(cat_reserve),
            'primary_decisions':dict(cp),'reserve_decisions':dict(cr),'optimistic_upper_bound':upper,
            'shortage_if_decisions_hold':max(0,required-upper),
            'semantic_review_complete':cp['unreviewed']==0 and cr['unreviewed']==0}
    return out


def finalize(review_paths, output=ROOT/'inputs'):
    """Publish only after every chosen input has a non-empty input-only review.

    Multiple review files may cover the fixed primary and sequential reserves.
    Reject replacements are selected from the same bin if available, otherwise
    the same category in fixed reserve order, never from generated outcomes.
    """
    output = Path(output)
    prep = read_json(output/'preparation.json')
    need(prep['selection']['passed'], 'Candidate pool shortage; no review can finalize')
    for key in ('primary','reserves','review'):
        need(sha_file(prep[key]['path']) == prep[key]['sha256'], 'Prepared input artifact changed')
    for path, sha in prep['source']['source_sha256'].items():
        need(sha_file(path) == sha, 'Source changed after sampling: '+path)
    primary = read_rows(output/'primary.jsonl')
    reserves = read_rows(output/'reserves.jsonl')
    decisions = {}
    for p in review_paths:
        new = _decisions(p)
        need(not (new.keys() & decisions.keys()), 'Duplicate review decision across files')
        decisions.update(new)
    rows_by_id = {r['id']:r for r in primary+reserves}
    need(len(rows_by_id) == len(primary)+len(reserves), 'Primary/reserve ID overlap')
    need(not (decisions.keys() - rows_by_id.keys()), 'Review contains an unprepared ID')
    available = list(reserves)
    chosen, pending, rejected = [], [], []
    for row in primary:
        current = row
        while True:
            decision = decisions.get(current['id'])
            if decision is None:
                pending.append(current['id'])
                chosen.append(current)
                break
            if decision['decision'] == 'accept':
                chosen.append(current)
                break
            rejected.append(current['id'])
            candidates = [r for r in available if r['category'] == row['category']]
            if not candidates:
                raise ValueError('Input review exhausted reserves for '+row['category'])
            same_bin = [r for r in candidates if r['length_bin'] == row['length_bin']]
            current = (same_bin or candidates)[0]
            available.remove(current)
    if pending:
        return {'finalized':False, 'pending_count':len(pending), 'pending_ids':pending,
                'rejected_count':len(rejected), 'ready_for_gpu':False}
    need(Counter(r['category'] for r in chosen) == Counter({c:PER_CATEGORY for c in CATEGORIES}), 'Category counts changed')
    internal_identity_audit([{'cohort':'paper1600','row':r} for r in chosen])
    result = []
    for cat in CATEGORIES:
        part = sorted((r for r in chosen if r['category']==cat), key=lambda r:r['id'])
        random.Random(int(digest([SEED,PURPOSE,'order',cat])[:32],16)).shuffle(part)
        result.extend(dict(row,split='paper1600', semantic_review_status='accepted_input_only_review')
                      for row in part)
    result = [dict(row,stream_index=index) for index,row in enumerate(result)]
    ids = [r['id'] for r in result]
    need(len(ids)==1600 and len(set(ids))==1600, 'Final stream identity invalid')
    output_files = [output/'evaluation.jsonl', output/'review_complete.json']
    need(not any(p.exists() for p in output_files), 'Published evaluation already exists')
    evaluation = _write_jsonl(output_files[0], result)
    review = {'schema':'paper-wildchat1600-review-v1','finalized':True,'ready_for_gpu':True,
        'review_scope':'explicit input-only semantic review','generated_outputs_read':False,
        'decisions':{rid:decisions[rid] for rid in ids},'rejected_ids':rejected,
        'evaluation':evaluation,'order':list(CATEGORIES),'seed':SEED,'at':now()}
    atomic_json(output_files[1], review)
    return review


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare','finalize','status'))
    parser.add_argument('--review', action='append', default=[])
    args=parser.parse_args()
    if args.command=='prepare': result=prepare()
    elif args.command=='finalize': result=finalize(args.review)
    else:
        p=ROOT/'inputs'/'review_complete.json'; q=ROOT/'inputs'/'preparation.json'
        result=read_json(p) if p.exists() else read_json(q) if q.exists() else {'ready_for_gpu':False,'status':'not_prepared'}
    print(json.dumps(result,ensure_ascii=False,sort_keys=True))


if __name__=='__main__': main()
