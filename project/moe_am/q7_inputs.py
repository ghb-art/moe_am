"""Freeze Q7's two independent WildChat streams before any outcome is observed.

CPU, local inputs only. The validation order is the sealed ReTrace development order.
For the new holdout, review the first 10 eligible prompts/class in seeded order,
replacing only rejected inputs with the next in that category. The text-bound
review is part of the frozen dataset. No output tokens or benchmark metrics are read.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
import re

from .common import digest, read_json, sha_file
from .paper_wildchat_data import source_files, ROOT as PAPER
from .wildchat_400_inputs import internal_identity_audit
from .wildchat_data import CATEGORIES, GroupPool
from .wildchat_oneahead_data import identities, isolation, read_rows, validate_row, _write_once, _jsonl
from .retrace_pack_holdout import KEY_PATTERN

RESULTS = PAPER.parent
BASE = RESULTS / 'deepseek_retrace_q7_admission_v1'
OUT = BASE / 'inputs'
VALIDATION = OUT / 'validation80.jsonl'
EVALUATION = OUT / 'evaluation80.jsonl'
PROOF = OUT / 'isolation.json'
REVIEW = OUT / 'input_review.json'
PURPOSE = 'q7-rank-admission-valid-only-v1'
SEED = 17


def check(condition, message):
    if not condition:
        raise ValueError(message)


def order(rows):
    return [r['id'] for r in rows]


def audit_pair(rows, previous):
    proof = isolation(rows, previous)
    pool = GroupPool(previous)
    duplicates = sum(bool(pool.matching(row)) for row in rows)
    check(not duplicates, 'A repeated or nearly duplicated input was found')
    return dict(proof, near_duplicates=duplicates)


def populations():
    from .retrace_wildchat_bank import SELECTION
    from .retrace_hyperparams import stream
    files = source_files()
    frozen = read_json(PAPER/'inputs/frozen_evaluation.json')
    expected = {**frozen['source_files'], **frozen['review_files'],
                **{f['path']: f['rows_sha256'] for f in frozen['streams'].values()}}
    refs = {}

    def mark(p):
        p = Path(p)
        actual = sha_file(p)
        check(expected.get(str(p), actual) == actual, f'Frozen source changed at {p}')
        refs[str(p)] = actual
        return p

    def rows(p):
        return read_rows(mark(p))

    mark(PAPER / 'inputs/frozen_evaluation.json')
    cohorts = {k:rows(files[k]) for k in ('master','old_validation','recent','extra')}
    cohorts['earlier400'] = [r['row'] for r in rows(files['extra'].with_name('planned400_reviewed.jsonl'))]
    for k,p in {
        'repeat80':'deepseek_paper_wildchat1600_v1/inputs/repeat80.jsonl',
        'wildchat1600':'deepseek_paper_wildchat1600_v1/inputs/main.jsonl',
        'prior_pack_feedback80':'deepseek_retrace_pack_holdout80_v1/inputs/holdout.jsonl',
        'width160':'deepseek_qwen36_retrace_width160_v1/inputs.jsonl',
        'prior_prompt80':'deepseek_finemoe_prompt_staging_428_new80_v1/cohort.jsonl',
        'prior_fine_test200':'deepseek_wildchat_fine_sim_lru_v1/inputs/test.jsonl',
        'prior_fine_validation80':'deepseek_wildchat_fine_sim_lru_v1/inputs/validation.jsonl',
    }.items():
        cohorts[k] = rows(RESULTS/p)
    data = read_json(mark(RESULTS/'deepseek_wildchat_coarse_v1/collection/build/trace_manifest.json'))
    master = {r['id']:r for r in cohorts['master']}
    build = cohorts['build800'] = [master[r['id']] for r in data['traces']]
    check(data['passed'] and len(build)==800 and all(r['stage_rank']<=100 for r in build), 'Bad build manifest')
    selection = read_json(mark(SELECTION))
    ids = {r['request_id'] for r in selection['representatives'][:384]}
    check(selection['passed'] and ids <= set(order(build)), 'Unknown offline trajectory')
    cohorts['coarse384_sources'] = [master[rid] for rid in sorted(ids)]
    dev = stream()[0]
    params = read_json(mark(RESULTS/'retrace_hyperparameters_v1/config.json'))
    check(order(dev) == params['deepseek_ids'] and set(order(dev)) == set(order(cohorts['old_validation'])),
          'Development ordering or population changed')
    check(len(dev)==80 and Counter(r['category'] for r in dev)==Counter({c:10 for c in CATEGORIES}),
          'Missing validation category')
    for r in dev:
        validate_row(r)
    check(set(order(cohorts['repeat80'])) <= set(order(cohorts['wildchat1600'])), 'Unexpected repeat stream')
    check(len(cohorts['repeat80'])==80 and len(cohorts['wildchat1600'])==1600, 'Incomplete evaluation source')
    val_check = {k:audit_pair(dev,cohorts[k]) for k in ('build800','wildchat1600','repeat80')}
    used = {r['id']:r for group in cohorts.values() for r in group}
    # Cross-check ID coverage in saved experimental configs, including older tuning runs.
    config_refs, historical = {}, set()
    for p in sorted(RESULTS.rglob('config.json')):
        rel = p.relative_to(RESULTS)
        if rel.parts[0]==BASE.name or len(rel.parts)>6 or p.stat().st_size>2048000:
            continue
        matches = set(re.findall(r'wildchat:[a-f0-9]{24}',p.read_text()))
        if matches:
            config_refs[str(p)] = sha_file(p)
            historical |= matches
    check(historical<=used.keys(), 'Unaccounted historical requests')
    rejected = set()
    for file in frozen['review_files']:
        if file.endswith('.jsonl'):
            rejected.update(v['id'] for v in rows(file) if v.get('decision')=='reject')
    prior_check = read_json(mark(RESULTS/'deepseek_retrace_pack_holdout80_v1/inputs/input_review.json'))
    rejected.update(i for i,v in prior_check.items() if v['accept'] is False)
    pool = {}
    for name in ['primary.jsonl','reserves.jsonl','chat_recall/candidates.jsonl',
                 'chat_recall_extended_review_order.jsonl']:
        pool.update((r['id'],r) for r in rows(PAPER/'inputs'/name))
    rejected.update(i for i,r in pool.items() if KEY_PATTERN.search(r['prompt']))
    forbidden = {**used, **{i:pool[i] for i in rejected if i in pool}}
    excluded = identities(list(forbidden.values()))
    choices = {c:[] for c in CATEGORIES}
    for row in pool.values():
        if any(a & excluded[k] for k,a in identities([row]).items()):
            continue
        try:
            validate_row(row)
        except (KeyError, TypeError, ValueError):
            continue
        choices[row['category']].append(row)
    for c in CATEGORIES:
        choices[c].sort(key=lambda r: digest([SEED,PURPOSE,c,r['id']]))
    info = dict(sources=refs, validation80_vs=val_check,
                saved_configs=dict(files=len(config_refs), sources_sha256=digest(config_refs),
                    scope='config.json up to depth 6 and 2,048,000 bytes, excluding current experiment',
                    unique_ids=len(historical), unaccounted_ids=0),
                prior_streams={k:len(v) for k,v in cohorts.items()}, unique_historical_ids=len(used),
                rejected_ids=len(rejected), draw_pool_sizes={k:len(v) for k,v in choices.items()})
    return dev,cohorts,choices,list(forbidden.values()),info


def select(choices, forbidden, decisions):
    near = GroupPool(forbidden)
    selected = {}
    for c,values in choices.items():
        selected[c] = keep = []
        for r in values:
            if near.matching(r):
                continue
            if decisions is None:
                keep.append(r)
                if len(keep)==24:
                    break
                continue
            verdict = decisions.get(r['id'])
            check(verdict is not None and verdict['text_sha256']==r['text_sha256'],
                  'Need an input-only review of '+r['id'])
            if not verdict['accepted']:
                continue
            keep.append(r)
            near._append(r)
            if len(keep)==10:
                break
        check(len(keep)>=10, 'Not enough independent inputs for '+c)
    return selected


def prepare(preview=False):
    dev,cohorts,choices,forbidden,info = populations()
    if preview:
        return select(choices,forbidden,None)
    review_sha = sha_file(REVIEW)
    decisions = read_json(REVIEW)
    selected = select(choices,forbidden,decisions)
    rows = [dict(row, stream_index=i, split=PURPOSE, semantic_review_status='accepted_input_only_review')
            for i,row in enumerate(row for batch in zip(*selected.values(), strict=True) for row in batch)]
    check(len(rows)==80 and Counter(r['category'] for r in rows)==Counter({c:10 for c in CATEGORIES}), 'Not 8x10')
    distinct = internal_identity_audit([dict(row=r,cohort=k) for k,data in
                          [('calibration',dev),('evaluation',rows)] for r in data])
    overlap = {k:isolation(rows,prior) for k,prior in cohorts.items()}
    union = audit_pair(rows, forbidden)
    streams = {}
    for name, path, group in [('validation80',VALIDATION,dev),('evaluation80',EVALUATION,rows)]:
        streams[name] = dict(_jsonl(path,group), request_ids=order(group),
                categories=dict(Counter(r['category'] for r in group)), size=len(group),
                first_user_input=True, truncated=False, source=group[0]['source']['repo'],
                revision=group[0]['source']['revision'])
    check(sha_file(REVIEW)==review_sha,'Input review changed')
    proof = dict(info, passed=True, independent=True, evaluation80_vs=overlap, review_sha256=review_sha,
                evaluation80_vs_all_excluded=union, internal_distinct=distinct, streams=streams,
                evaluation_seed=SEED, evaluation_purpose=PURPOSE,
                calibration_order='retrace_hyperparams.stream()[0]',
                evaluation_order='Per category digest([17,purpose,category,id]), first 10 approved, round robin',
                notes='Previous frozen 80-question streams were used in method comparisons. New holdout drawn from local unused WildChat inputs. No inference outputs inspected during sampling.')
    _write_once(PROOF,(json.dumps(proof,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode())
    return proof


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args()
    result=prepare(args.preview)
    if args.preview:
        print(json.dumps(result,ensure_ascii=False))
    else:
        print('PASS',PROOF,sha_file(PROOF))
