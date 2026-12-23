"""Unused WildChat inputs for the fixed one-layer Top6 predictor.

Preparation is input-only: no Torch, tokenizer loading, model or remote read.
The existing candidate pool and its original union-find parents are reused.
New draws exclude every request/group in the old master1000, validation80 and
fine-study input files, and every explicitly rejected old review group.
"""
from collections import Counter, defaultdict
from pathlib import Path
import json

from .common import atomic_json, digest, read_json, sha_file
from .coarse_sources import input_ids_sha, normalize_text, text_sha
from .wildchat_data import GroupPool, stratified_take, length_bin, quality_reason
from .wildchat_spec import CATEGORIES, CATEGORY_LABELS, DATA_REPO, DATA_REVISION

ROOT = Path('/opt/moe/data/results/deepseek_wildchat_oneahead_v1')
OLD = ROOT.parent/'deepseek_wildchat_coarse_v1'
FINE = ROOT.parent/'deepseek_wildchat_fine_sim_lru_v1'
SEED = 17
PURPOSE = 'oneahead-heldout-v1'
PER_CATEGORY = 10
RESERVES_PER_STRATUM = 10
MAX_BYTES = 128 << 20
IDENTITIES = ('id', 'document_group', 'text_sha256', 'normalized_text_sha256', 'input_ids_sha256')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read_rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def regroup(records, parents):
    """Use the exact old connected components, including noncanonical aliases."""
    require(len(records) == len(parents), 'Candidate pool/checkpoint length mismatch')
    pool = GroupPool(records, parents)
    groups = pool.canonical()
    by_canonical = {row['id']: row['document_group'] for row in groups}
    members = {}
    for index, row in enumerate(pool.records):
        canonical_index = pool._canonical_by_root[pool.find(index)]
        members[row['id']] = by_canonical[pool.records[canonical_index]['id']]
    return groups, members


def identities(rows):
    values = {name: set() for name in IDENTITIES}
    values['turn_identifiers'] = set()
    for row in rows:
        for name in IDENTITIES:
            require(isinstance(row.get(name), str) and row[name], 'Missing identity: '+name)
            values[name].add(row[name])
        source = row.get('source', {})
        turns = list(source.get('turn_identifiers', ()))
        if source.get('first_user_turn_identifier'):
            turns.append(source['first_user_turn_identifier'])
        values['turn_identifiers'].update(str(value) for value in turns if value)
    return values


def isolation(selected, excluded):
    selected_ids, excluded_ids = identities(selected), identities(excluded)
    collisions = {name: len(selected_ids[name] & excluded_ids[name]) for name in selected_ids}
    require(not any(collisions.values()), 'Evaluation leaked into used inputs/groups: '+str(collisions))
    require(len(selected) == len(selected_ids['id']) == len(selected_ids['document_group']),
            'Repeated evaluation request or conversation/near-duplicate group')
    return dict(passed=True, collisions=collisions, evaluation_requests=len(selected),
        excluded_unique_requests=len(excluded_ids['id']), excluded_unique_groups=len(excluded_ids['document_group']))


def validate_row(row):
    require(row.get('category') in CATEGORIES and row.get('domain') == row['category'], 'Unknown category/domain')
    require(row.get('quality', {}).get('passed') is True and quality_reason(row.get('prompt')) is None,
            'Original mechanical input quality check failed')
    require(row['source']['repo'] == DATA_REPO and row['source']['revision'] == DATA_REVISION,
            'Fixed WildChat source changed')
    ids = row.get('input_ids')
    require(isinstance(ids, list) and 1 <= len(ids) <= 512
            and all(type(value) is int and value >= 0 for value in ids), 'Native input IDs invalid')
    require(not row.get('truncated') and row['original_token_length'] == row['truncated_token_length'] == len(ids)
            and row['length_bin'] == length_bin(len(ids)), 'Prompt truncation/length changed')
    require(row['text_sha256'] == text_sha(row['prompt'])
            and row['normalized_text_sha256'] == text_sha(normalize_text(row['prompt']))
            and row['input_ids_sha256'] == input_ids_sha(ids), 'Original text or token-ID SHA changed')
    identities([row])
    return row


def select(groups, excluded, rejected_groups=()):
    excluded_ids = identities(excluded)
    reject = set(rejected_groups)
    available = []
    for row in groups:
        own = identities([row])
        if row['document_group'] in reject or any(own[key] & excluded_ids[key] for key in own):
            continue
        validate_row(row)
        available.append(row)
    primary, reserves, allocation = [], [], {}
    for category in CATEGORIES:
        rows = [row for row in available if row['category'] == category]
        require(len(rows) >= PER_CATEGORY, 'Insufficient unused groups for '+category)
        chosen, quotas = stratified_take(rows, PER_CATEGORY, category, PURPOSE)
        selected_groups = {row['document_group'] for row in chosen}
        for rank, row in enumerate(chosen, 1):
            primary.append(dict(row, split='oneahead_evaluation', stage_rank=None,
                evaluation_rank=rank, semantic_review_status='pending_input_only_review'))
        for bin_id in range(4):
            part = [row for row in rows if row['document_group'] not in selected_groups and row['length_bin'] == bin_id]
            part.sort(key=lambda row: (digest([SEED, PURPOSE, 'reserve', category, bin_id, row['id']]), row['id']))
            for rank, row in enumerate(part[:RESERVES_PER_STRATUM], 1):
                reserves.append(dict(row, split='oneahead_reserve', stage_rank=None,
                    reserve_rank=rank, semantic_review_status='pending_input_only_review'))
        allocation[category] = dict(available_groups=len(rows), primary=quotas,
            original_length_counts=dict(Counter(row['length_bin'] for row in rows)))
    require(Counter(row['category'] for row in primary) == Counter({category:10 for category in CATEGORIES}),
            'Exactly ten inputs in each of the eight categories are required')
    isolation(primary, excluded)
    return primary, reserves, allocation


def _write_once(path, body):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == body, 'Prepared input artifact changed: '+str(path))
    else:
        path.write_bytes(body)
    return dict(path=str(path), sha256=sha_file(path), bytes=len(body))


def _jsonl(path, rows):
    return _write_once(path, ''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':'))+'\n' for row in rows).encode())


def prepare(output=ROOT/'inputs'):
    output = Path(output)
    require(output.is_relative_to(ROOT) and output.name == 'inputs', 'Use the independent new input directory')
    if (output/'preparation.json').exists():
        previous = read_json(output/'preparation.json')
        for item in previous['outputs'].values():
            require(sha_file(item['path']) == item['sha256'], 'Immutable prepared input artifact changed')
        for path, expected in previous['source_hashes'].items():
            if sha_file(path) == expected:
                continue
            archive = ROOT.parent.parent/'execution'/ROOT.name/'preparation_source'/expected/Path(path).relative_to('/opt/moe/project')
            require(Path(path).resolve() == Path(__file__).resolve() and archive.is_file()
                    and sha_file(archive) == expected, 'Original preparation source/provenance changed')
        return previous
    pool_path, checkpoint_path = OLD/'inputs/candidate_pool.jsonl', OLD/'inputs/scan_checkpoint.json'
    reject_path = OLD/'inputs/formal_review.json'
    used_paths = [OLD/'inputs/build.jsonl', OLD/'inputs/validation.jsonl', FINE/'inputs/test.jsonl', FINE/'inputs/validation.jsonl']
    source_paths = [pool_path, checkpoint_path, reject_path, *used_paths,
        Path(__file__), Path(__file__).with_name('wildchat_data.py'), Path(__file__).with_name('coarse_sources.py')]
    source_hashes = {str(path): sha_file(path) for path in source_paths}
    records = read_rows(pool_path); checkpoint = read_json(checkpoint_path)
    groups, member_groups = regroup(records, checkpoint['parents'])
    excluded = [row for path in used_paths for row in read_rows(path)]
    rejected = {member_groups[rid] for rid, decision in read_json(reject_path)['decisions'].items()
                if decision.get('decision') == 'reject' and rid in member_groups}
    primary, reserves, allocation = select(groups, excluded, rejected)
    proof = isolation(primary, excluded)
    review = [dict(index=index, id=row['id'], category=row['category'], category_zh=CATEGORY_LABELS[row['category']],
        token_count=len(row['input_ids']), prompt=row['prompt'], document_group=row['document_group'],
        text_sha256=row['text_sha256'], classification=row['classification'], quality=row['quality'],
        review_decision=None, review_reason=None) for index, row in enumerate(primary, 1)]
    report = []
    for row in review:
        report.append(f"[{row['index']:02d}] {row['category']} / {row['category_zh']} / {row['token_count']} tokens / {row['id']}\n"
                      f"全文开始\n{row['prompt']}\n全文结束\n")
    outputs = {
        'primary': _jsonl(output/'primary.jsonl', primary),
        'reserves': _jsonl(output/'reserves.jsonl', reserves),
        'review': _jsonl(output/'review_primary.jsonl', review),
        'review_text': _write_once(output/'review_primary.txt', '\n'.join(report).encode()),
    }
    body = dict(schema='wildchat-oneahead-unused-inputs-v1', seed=SEED, sample_purpose=PURPOSE,
        source_repo=DATA_REPO, source_revision=DATA_REVISION, input_only=True,
        pool_records=len(records), canonical_groups=len(groups), original_used_unique_groups=len({row['document_group'] for row in excluded}),
        old_rejected_groups=len(rejected), sampling=allocation, isolation=proof,
        actual_counts=dict(Counter(row['category'] for row in primary)), outputs=outputs,
        source_hashes=source_hashes, grouping='Exact original GroupPool canonical connected components from saved parent vector; shared turns, normalized text, inputIDs and word5gram Jaccard>=0.90.',
        raw_source_reloaded_or_model_output_read=False, actual_input_IDs_preserved=True,
        state='sampled_pending_input_semantic_review', ready_for_GPU_collection=False,
        reserve_policy='Per category and original length stratum, deterministic seed17 digest order; up to10 reserves/stratum. Select replacements on input quality/category only, never model output/length/accuracy.')
    body['identity'] = digest(body)
    _write_once(output/'preparation.json', (json.dumps(body, ensure_ascii=False, sort_keys=True, indent=2)+'\n').encode())
    require(all(sha_file(path) == wanted for path, wanted in source_hashes.items()), 'Source changed during preparation')
    require(sum(path.stat().st_size for path in output.rglob('*') if path.is_file()) <= MAX_BYTES,
            'New preparation metadata exceeds128MiB')
    return body


def review_apply(rejections, *, round_name='round1', prior_round=None,
                 accepted=None, finalize=False, output=ROOT/'inputs'):
    """Apply input-only review in predetermined same-category/length order.

    Primary and reserve files remain immutable. Rejected rows can only be
    replaced by the next unused reserve from their original stratum. A final
    evaluation file is published only when all80 current rows are explicitly
    accepted; no generated text, trajectory length or accuracy is read here.
    """
    import re
    output = Path(output)
    require(re.fullmatch(r'round[1-9][0-9]*', round_name) is not None, 'Explicit review round name required')
    preparation = read_json(output/'preparation.json')
    for name in ('primary', 'reserves'):
        original = preparation['outputs'][name]
        require(sha_file(original['path']) == original['sha256'], 'Original sampled inputs changed')
    primary, reserves = read_rows(output/'primary.jsonl'), read_rows(output/'reserves.jsonl')
    rows = {row['id']: row for row in primary+reserves}
    require(len(rows) == len(primary)+len(reserves), 'Duplicate primary/reserve identity')

    def identify(value):
        if value in rows:
            return value
        matches = [rid for rid in rows if rid.removeprefix('wildchat:') == value]
        require(len(matches) == 1, 'Unknown/ambiguous reviewed request: '+str(value))
        return matches[0]

    previous = None if prior_round is None else read_json(prior_round)
    require(previous is None or previous['preparation_identity'] == preparation['identity'],
            'Review round crossed prepared input identity')
    current = [dict(rows[rid], split='oneahead_evaluation',
        evaluation_rank=primary[index]['evaluation_rank'])
        for index, rid in enumerate(previous['selected_ids'])] if previous else list(primary)
    rejected = dict(previous.get('rejected', {})) if previous else {}
    acceptance = dict(previous.get('accepted', {})) if previous else {}
    used = set(previous.get('ever_selected_ids', ())) if previous else {row['id'] for row in primary}
    if accepted:
        if isinstance(accepted, dict):
            updates = {identify(rid): reason for rid, reason in accepted.items()}
        else:
            updates = {identify(rid): '已完整阅读，类别与输入质量通过' for rid in accepted}
        require(all(isinstance(reason, str) and reason.strip() for reason in updates.values()),
                'Accepted inputs require explicit review reasons')
        acceptance.update(updates)
    current_ids = {row['id'] for row in current}
    pending = {identify(rid): reason for rid, reason in rejections.items()}
    require(set(pending) <= current_ids and not(set(pending) & set(acceptance)),
            'Reject only current inputs; do not accept and reject the same input')
    require(all(isinstance(reason, str) and reason.strip() for reason in pending.values()),
            'Rejected inputs require input-only reasons')
    actions = []
    for index, original in enumerate(current):
        if original['id'] not in pending:
            continue
        reason = pending[original['id']]
        rejected[original['id']] = reason
        candidates = [row for row in reserves if row['category'] == original['category']
            and row['length_bin'] == original['length_bin'] and row['id'] not in used
            and row['id'] not in rejected]
        candidates.sort(key=lambda row: (row['reserve_rank'], row['id']))
        require(candidates, 'No unused predetermined reserve in '+str((original['category'], original['length_bin'])))
        replacement = dict(candidates[0], split='oneahead_evaluation',
            evaluation_rank=primary[index]['evaluation_rank'], semantic_review_status='pending_input_only_review')
        current[index] = replacement; used.add(replacement['id'])
        actions.append(dict(index=index+1, category=original['category'], length_bin=original['length_bin'],
            rejected_id=original['id'], rejected_text_sha256=original['text_sha256'], reason=reason,
            replacement_id=replacement['id'], replacement_text_sha256=replacement['text_sha256'],
            reserve_rank=replacement['reserve_rank'], replacement_source=replacement['source'],
            candidate_rule='Next unused reserve in the same original category and length stratum'))
    require(Counter(row['category'] for row in current) == Counter({category:10 for category in CATEGORIES}),
            'Review changed the eight equal quotas')
    require(Counter((row['category'], row['length_bin']) for row in current)
            == Counter((row['category'], row['length_bin']) for row in primary), 'Review changed length-stratum quotas')
    require(len({row['document_group'] for row in current}) == len(current) == 80, 'Review introduced duplicate groups')
    selected_ids = [row['id'] for row in current]
    require(not(set(selected_ids) & set(rejected)), 'Rejected input remained in evaluation')
    require(set(acceptance) <= set(selected_ids), 'Acceptance includes an input no longer selected')
    selected_by_id = {row['id']: row for row in current}
    replacements = [dict(index=action['index'], id=action['replacement_id'],
        category=action['category'], category_zh=CATEGORY_LABELS[action['category']],
        token_count=len(selected_by_id[action['replacement_id']]['input_ids']),
        prompt=selected_by_id[action['replacement_id']]['prompt'],
        rejected_id=action['rejected_id'], rejection_reason=action['reason'],
        reserve_rank=action['reserve_rank'], length_bin=action['length_bin'],
        text_sha256=action['replacement_text_sha256']) for action in actions]
    review_outputs = {
        'replacements': _jsonl(output/f'review_replacements_{round_name}.jsonl', replacements),
        'replacement_text': _write_once(output/f'review_replacements_{round_name}.txt', '\n'.join(
            f"[{row['index']:02d}] {row['category']} / {row['category_zh']} / {row['token_count']} tokens / {row['id']}\n"
            f"替换 {row['rejected_id']}；原因：{row['rejection_reason']}\n全文开始\n{row['prompt']}\n全文结束\n"
            for row in replacements).encode()),
    }
    result = dict(schema='wildchat-oneahead-input-review-v1', round_name=round_name,
        preparation_identity=preparation['identity'], preparation_sha256=sha_file(output/'preparation.json'),
        source_sha256=sha_file(__file__), prior_round_path=str(prior_round) if prior_round else None,
        prior_round_sha256=sha_file(prior_round) if prior_round else None,
        selected_ids=selected_ids, ever_selected_ids=sorted(used), rejected=rejected, accepted=acceptance,
        actions=actions, outputs=review_outputs, all_current_inputs_accepted=set(acceptance) == set(selected_ids),
        finalized=bool(finalize), generated_outputs_read=False,
        selection_rule='Input quality and task category only; exact original category/length quotas and predetermined reserves')
    if finalize:
        require(result['all_current_inputs_accepted'], 'Every final input must be explicitly accepted before collection')
        final = [dict(row, semantic_review_status='accepted_input_only_review') for row in current]
        result['evaluation'] = _jsonl(output/'evaluation.jsonl', final)
    result['identity'] = digest(result)
    _write_once(output/f'review_{round_name}.json', (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)+'\n').encode())
    if finalize:
        _write_once(output/'review_complete.json', (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)+'\n').encode())
    return result
