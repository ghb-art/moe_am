"""Freeze a new 80-prompt stream from the existing WildChat input reviews."""

from collections import Counter, defaultdict
from pathlib import Path
import re
from uuid import uuid4

from .common import atomic_json, digest, now, read_json, sha_file
from .paper_wildchat_data import ROOT as PAPER, _write_jsonl, source_files
from .wildchat_400_inputs import internal_identity_audit
from .wildchat_data import CATEGORIES, GroupPool, stratified_take
from .wildchat_oneahead_data import identities, isolation, read_rows, validate_row


PURPOSE = 'retrace-history-pack-holdout-v1'
PAPER_INPUTS = PAPER / 'inputs'
PER_CATEGORY = 10
KEY_PATTERN = re.compile(r'\bAIza[A-Za-z0-9_-]{35}\b|-----BEGIN [A-Z ]*PRIVATE KEY-----')


def prepare(root, assessments=None):
    """Prefer existing input-only accepts and draw the rest for input review."""
    if (root / 'holdout.jsonl').exists():
        raise ValueError('The evaluation inputs are already frozen')
    new_reviews = read_json(assessments) if assessments else {}
    frozen_path = PAPER_INPUTS / 'frozen_evaluation.json'
    frozen = read_json(frozen_path)
    recorded = {**frozen['source_files'], **frozen['review_files'],
                **{entry['path']: entry['rows_sha256'] for entry in frozen['streams'].values()}}
    hashes = {str(frozen_path): sha_file(frozen_path)}

    def read(path):
        path = Path(path)
        hashes[str(path)] = sha_file(path)
        if recorded.get(str(path), hashes[str(path)]) != hashes[str(path)]:
            raise ValueError(f'Frozen WildChat input changed at {path}')
        return read_rows(path)

    votes = defaultdict(list)
    for path in frozen['review_files']:
        if Path(path).suffix == '.jsonl':
            for review in read(path):
                if review.get('decision') in ('accept', 'reject'):
                    votes[review['id']].append(review)
    rejected = {rid for rid, reviews in votes.items()
                if any(review['decision'] == 'reject' for review in reviews)}
    earlier = source_files()
    used = read(frozen['streams']['main']['path'])
    for key in ('master', 'old_validation', 'recent', 'extra'):
        used.extend(read(earlier[key]))
    used.extend(entry['row'] for entry in read(earlier['extra'].with_name('planned400_reviewed.jsonl')))
    fine = PAPER.parent / 'deepseek_wildchat_fine_sim_lru_v1' / 'inputs'
    for name in ('validation.jsonl', 'test.jsonl'):
        used.extend(read(fine / name))
    used = list({row['id']: row for row in used}.values())
    excluded = identities(used)

    candidates = {}
    for name in ('primary.jsonl', 'reserves.jsonl', 'chat_recall/candidates.jsonl',
                 'chat_recall_extended_review_order.jsonl'):
        candidates.update((row['id'], row) for row in read(PAPER_INPUTS / name))
    rejected.update(rid for rid, row in candidates.items() if KEY_PATTERN.search(row['prompt']))
    for rid, decision in new_reviews.items():
        if candidates[rid]['text_sha256'] != decision['text_sha256']:
            raise ValueError(f'Reviewed text changed for {rid}')
        if decision['accept']:
            votes[rid].append(dict(decision, decision='accept', generated_output_consulted=False))
        else:
            rejected.add(rid)
    withheld = [row for rid, row in candidates.items() if rid in rejected]
    excluded['document_group'].update(row['document_group'] for row in withheld)
    near = GroupPool(list({row['id']: row for row in used + withheld}.values()))
    eligible = defaultdict(list)
    prior_accepts = {}
    for rid, row in candidates.items():
        if rid in rejected or any(ids & excluded[key] for key, ids in identities([row]).items()):
            continue
        validate_row(row)
        for decision in votes[rid]:
            if (decision['decision'] == 'accept' and decision.get('generated_output_consulted') is False
                    and decision.get('text_sha256') == row['text_sha256']):
                prior_accepts[rid] = decision['reason']
                break
        eligible[row['category']].append(row)

    selected = {}
    for category in CATEGORIES:
        remaining = eligible[category]
        current = []
        for reviewed in (True, False):
            pool = [row for row in remaining if (row['id'] in prior_accepts) == reviewed]
            while pool and len(current) < PER_CATEGORY:
                take = min(len(pool), PER_CATEGORY - len(current))
                if take < len({row['length_bin'] for row in pool}):
                    existing_lengths = Counter(row['length_bin'] for row in current)
                    choices = sorted(pool, key=lambda row: (
                        existing_lengths[row['length_bin']],
                        digest([17, PURPOSE, 'fill', row['id']]),
                    ))[:take]
                else:
                    choices, _ = stratified_take(pool, take, category, PURPOSE)
                chosen_ids = {row['id'] for row in choices}
                pool = [row for row in pool if row['id'] not in chosen_ids]
                for row in choices:
                    if near.matching(row):
                        continue
                    near.add(row)
                    reason = prior_accepts.get(row['id'])
                    provenance = 'holdout_input_only_review' if row['id'] in new_reviews else 'saved_input_only_review'
                    current.append(dict(row, existing_review_reason=reason,
                                        existing_review_provenance=provenance))
        if len(current) != PER_CATEGORY:
            raise ValueError(f'Only {len(current)} eligible independent inputs in {category}')
        current.sort(key=lambda row: digest([17, PURPOSE, 'order', row['id']]))
        selected[category] = current
    rows = [row for batch in zip(*(selected[cat] for cat in CATEGORIES), strict=True) for row in batch]
    internal_identity_audit([dict(cohort=PURPOSE, row=row) for row in rows])
    overlap = isolation(rows, used)
    root.mkdir(parents=True, exist_ok=True)
    pending = root / f'draft-{uuid4().hex}.tmp'
    draft = _write_jsonl(pending, rows)
    pending.replace(root / 'draft.jsonl')
    draft['path'] = str(root / 'draft.jsonl')
    atomic_json(root / 'draft.json', dict(input_only=True, seed=17, sources=hashes,
                selection=draft, excluded=overlap, rejection_ids=len(rejected),
                previously_reviewed=sum(bool(row['existing_review_reason']) for row in rows),
                remaining_review_ids=[row['id'] for row in rows if not row['existing_review_reason']]))
    return rows


def freeze(root, assessments):
    """Publish explicitly reviewed inputs before the GPU runs."""
    draft = read_json(root / 'draft.json')
    raw = Path(draft['selection']['path'])
    if sha_file(raw) != draft['selection']['sha256']:
        raise ValueError('Prepared holdout changed before review')
    reviews = read_json(assessments)
    if set(draft['remaining_review_ids']) - reviews.keys():
        raise ValueError('Some prepared inputs lack a review decision')
    rows = []
    for index, row in enumerate(read_rows(raw)):
        earlier = row.pop('existing_review_reason')
        provenance = row.pop('existing_review_provenance')
        if earlier:
            reason = earlier
        else:
            decision = reviews[row['id']]
            if decision.get('text_sha256') != row['text_sha256'] or not decision.get('accept'):
                raise ValueError(f'Input review mismatch for {row["id"]}')
            reason = decision['reason']
            provenance = 'holdout_input_only_review'
        rows.append(dict(row, stream_index=index, split=PURPOSE, semantic_review_status='accepted_input_only_review',
                         holdout_review=dict(provenance=provenance, reason=reason)))
    if Counter(row['category'] for row in rows) != Counter({c: PER_CATEGORY for c in CATEGORIES}):
        raise ValueError('Holdout category counts changed')
    published = _write_jsonl(root / 'holdout.jsonl', rows)
    proof = dict(**draft, frozen=published, at=now(), assessments_sha256=sha_file(assessments),
                 category_counts=dict(Counter(row['category'] for row in rows)))
    atomic_json(root / 'cohort.json', proof)
    return proof
