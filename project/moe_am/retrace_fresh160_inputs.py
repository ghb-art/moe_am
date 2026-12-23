"""Input-only WildChat sampling and verification for the DeepSeek H=1..10 experiment.

The sampler reads local input manifests and reviews, never models or model outputs.
Run 'python3 -B -m moe_am.retrace_fresh160_inputs --preview' for the input review.
The default invocation freezes the new stream and re-checks it on later runs.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import re
from shutil import disk_usage

from .common import digest, read_json, sha_file
from .coarse_sources import normalize_text
from .paper_wildchat_data import source_files, ROOT as PAPER
from .retrace_pack_holdout import KEY_PATTERN
from .wildchat_400_inputs import internal_identity_audit
from .wildchat_data import CATEGORIES, GroupPool, NEAR_THRESHOLD
from .wildchat_oneahead_data import identities, isolation, read_rows, validate_row, _write_once, _jsonl

RESULTS = PAPER.parent
ROOT = RESULTS / 'deepseek_retrace_fresh160_v1'
OUT = ROOT / 'inputs'
INPUT = OUT / 'stream.jsonl'
AUDIT = OUT / 'audit.json'
REVIEW = OUT / 'input_review.json'
SEED = 17
PURPOSE = 'deepseek-retrace-fresh160-v1'
PER_CATEGORY = 20
Q7 = RESULTS / 'deepseek_retrace_q7_admission_v1/inputs'


def check(ok, why):
    if not ok:
        raise ValueError(why)


def words(row):
    # Also block punctuation variants of short prompts with <5 words, which
    # do not have a word 5-gram. Keep digits and normalize case and whitespace.
    return tuple(re.findall(r'\w+', normalize_text(row['prompt'])))


def other_ids(rows):
    return dict(conversation={r['source']['conversation_hash'] for r in rows if r['source'].get('conversation_hash')},
                words={words(r) for r in rows})


def overlap(rows, ref):
    info = isolation(rows, ref)
    present, earlier = other_ids(rows), other_ids(ref)
    info['collisions'].update({k: len(v & earlier[k]) for k,v in present.items()})
    check(not any(info['collisions'].values()), 'Unexpected normalized or conversation overlap')
    return info


def populations():
    # Verify the historical source manifest and reconstruct the full unions
    # including the 80 newer Q7 evaluation prompts and their rejected reserves.
    q7 = read_json(Q7/'isolation.json')
    check(q7['passed'] and q7['independent'], 'Q7 manifest missing')
    frozen = {**q7['sources'], str(Q7/'input_review.json'):q7['review_sha256'],
              **{v['path']:v['sha256'] for v in q7['streams'].values()}}
    for path, expected in frozen.items():
        check(sha_file(Path(path))==expected, f'Changed frozen input at {path}')

    def read(path):
        check(str(path) in frozen, 'Unbound input at '+str(path))
        return read_rows(path)
    files = source_files()
    cohorts = {k: read(files[k]) for k in ('master','old_validation','recent','extra')}
    cohorts['earlier400'] = [r['row'] for r in read(files['extra'].with_name('planned400_reviewed.jsonl'))]
    for key,name in {
        'repeat80':'deepseek_paper_wildchat1600_v1/inputs/repeat80.jsonl',
        'wildchat1600':'deepseek_paper_wildchat1600_v1/inputs/main.jsonl',
        'prior_pack_feedback80':'deepseek_retrace_pack_holdout80_v1/inputs/holdout.jsonl',
        'width160':'deepseek_qwen36_retrace_width160_v1/inputs.jsonl',
        'prior_prompt80':'deepseek_finemoe_prompt_staging_428_new80_v1/cohort.jsonl',
        'prior_fine_test200':'deepseek_wildchat_fine_sim_lru_v1/inputs/test.jsonl',
        'prior_fine_validation80':'deepseek_wildchat_fine_sim_lru_v1/inputs/validation.jsonl',
        'q7_eval80':'deepseek_retrace_q7_admission_v1/inputs/evaluation80.jsonl',
        'q7_dev80':'deepseek_retrace_q7_admission_v1/inputs/validation80.jsonl',
    }.items():
        cohorts[key] = read(RESULTS / name)
    master = {r['id']:r for r in cohorts['master']}
    build = read_json(RESULTS/'deepseek_wildchat_coarse_v1/collection/build/trace_manifest.json')
    cohorts['build800'] = [master[r['id']] for r in build['traces']]
    coords = read_json(RESULTS/'deepseek_coarse1000_sampled_v1/selection/selection.json')['representatives'][:384]
    check(len(coords)==384 and build['passed'], 'Unexpected offline bank selection')
    cohorts['coarse384_sources'] = [master[rid] for rid in sorted({p['request_id'] for p in coords})]
    for key,n in {**q7['prior_streams'],'q7_eval80':80,'q7_dev80':80}.items():
        check(len(cohorts[key])==n, 'Unexpected cohort size for '+key)
    used = {r['id']:r for group in cohorts.values() for r in group}
    check(len(used)==q7['unique_historical_ids']+80, 'Prior prompt count mismatch')
    # Independently check request IDs in the historical configuration files.
    config_files = {}
    historical = set()
    for path in sorted(RESULTS.rglob('config.json')):
        if path.is_relative_to(ROOT) or path.is_symlink() or not path.is_file():
            continue
        body = path.read_bytes()
        found = {v.decode('ascii') for v in re.findall(rb'wildchat:[0-9a-f]{24}', body)}
        if found:
            config_files[str(path)] = sha_file(path)
            historical.update(found)
    check(historical<=used.keys(), 'Unexpected historical requests: '+str(sorted(historical-used.keys())[:4]))
    paper = read_json(PAPER/'inputs/frozen_evaluation.json')
    rejected=set()
    for path in paper['review_files']:
        if path.endswith('.jsonl'):
            rejected.update(v['id'] for v in read(path) if v.get('decision')=='reject')
    rejected.update(i for i,v in read_json(RESULTS/'deepseek_retrace_pack_holdout80_v1/inputs/input_review.json').items()
                    if not v['accept'])
    rejected.update(i for i,v in read_json(Q7/'input_review.json').items() if not v['accepted'])
    pool={}
    for name in ['primary.jsonl','reserves.jsonl','chat_recall/candidates.jsonl',
                 'chat_recall_extended_review_order.jsonl']:
        pool.update((r['id'],r) for r in read(PAPER/'inputs'/name))
    rejected.update(i for i,r in pool.items() if KEY_PATTERN.search(r['prompt']))
    blocked = {**used, **{i:pool[i] for i in rejected if i in pool}}
    forbidden = list(blocked.values())
    ids = identities(forbidden)
    other = other_ids(forbidden)
    choices = {c:[] for c in CATEGORIES}
    for r in pool.values():
        if (any(v & ids[k] for k,v in identities([r]).items())
                or any(v & other[k] for k,v in other_ids([r]).items())):
            continue
        try:
            validate_row(r)
        except (ValueError,KeyError,TypeError):
            continue
        choices[r['category']].append(r)
    for cat,items in choices.items():
        items.sort(key=lambda r: (digest([SEED,PURPOSE,cat,r['id']]), r['id']))
    proof = dict(source_hashes={**frozen, str(Q7/'isolation.json'):sha_file(Q7/'isolation.json')},
                 config_crosscheck=dict(source_count=len(config_files), historical_ids=len(historical),
                                    unaccounted_ids=0, scope='Prior config.json files under results',
                                    manifest_sha256=digest(config_files)),
                 prior_unique_requests=len(used), prior_rejected=len(rejected), prior_union_plus_rejections=len(blocked),
                 candidate_counts={cat:len(rows) for cat,rows in choices.items()})
    return choices,cohorts,forbidden,proof


def prepare(preview=False):
    choices,cohorts,forbidden,proof = populations()
    near=GroupPool(forbidden)
    decisions={} if preview else read_json(REVIEW)
    reviewed=[]
    selected={}
    conversations=set()
    normalized=set()
    for cat,items in choices.items():
        selected[cat]=keep=[]
        for row in items:
            conversation=row['source'].get('conversation_hash')
            if near.matching(row) or (conversation and conversation in conversations) or words(row) in normalized:
                continue
            if preview:
                keep.append(row)
                if len(keep)>=128:
                    break
                continue
            rid=row['id']
            dec=decisions.get(rid)
            check(dec and dec['text_sha256']==row['text_sha256'] and dec['category']==cat and
                  dec['generated_output_consulted'] is False and dec['reason'] and type(dec['accepted']) is bool,
                  'Review required for '+str((rid,cat)))
            reviewed.append(rid)
            if dec['accepted']:
                keep.append(row)
                near._append(row)
                conversations.add(conversation)
                normalized.add(words(row))
                if len(keep)==PER_CATEGORY:
                    break
        check(len(keep)>=PER_CATEGORY, 'Too few eligible prompts for '+cat)
    if preview:
        return selected
    check(set(reviewed)==set(decisions), 'Unused review decision')
    rows=[dict(r,split='fresh160',semantic_review_status='accepted_input_only_review')
          for batch in zip(*selected.values(),strict=True) for r in batch]
    check([r['category'] for r in rows]==list(CATEGORIES)*PER_CATEGORY,'Category order changed')
    for r in rows:
        validate_row(r)
    distinct=internal_identity_audit([dict(row=r,cohort=PURPOSE) for r in rows])
    check(len(normalized)==len(rows), 'Repeated punctuation-insensitive prompt')
    prior={k:overlap(rows,v) for k,v in cohorts.items()}
    union=overlap(rows,forbidden)
    duplicate_pool=GroupPool(forbidden)
    for row in rows:
        check(not duplicate_pool.matching(row),'Repeated turn or near-duplicate')
        duplicate_pool._append(row)
    union['collisions']['near_duplicates']=0
    check(disk_usage(RESULTS).free >= (41<<29)+(4<<20), '20.5 GiB free space reserve')
    stream=_jsonl(INPUT,rows)
    proof.update(passed=True, independent=True, purpose=PURPOSE, seed=SEED,
                 order='First 20 accepted per category by SHA256 JSON([17,purpose,category,id]), round robin',
                 categories=dict(Counter(r['category'] for r in rows)), cohort_order=list(CATEGORIES),
                 size=len(rows), input_only=True, review_sha256=sha_file(REVIEW), reviewed=len(reviewed),
                 rejected=len(reviewed)-len(rows), accepted=len(rows), near_definition=NEAR_THRESHOLD,
                 vs_prior=prior, vs_prior_including_rejections=union, internal_distinct=distinct,
                 internal_near_duplicates=0, stream=stream, input_sha256=stream['sha256'],
                 request_ids=[r['id'] for r in rows], input_token_min=min(len(r['input_ids']) for r in rows),
                 input_token_max=max(len(r['input_ids']) for r in rows), truncated=0,
                 source_revision=rows[0]['source']['revision'])
    _write_once(AUDIT,(json.dumps(proof,sort_keys=True,indent=2,ensure_ascii=False)+'\n').encode())
    check(read_rows(INPUT)==rows and read_json(AUDIT)==proof, 'Immutable artifact verification failed')
    return proof


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args()
    info=prepare(args.preview)
    if args.preview:
        print(json.dumps(info,ensure_ascii=False))
    else:
        print('PASS',INPUT,info['input_sha256'],info['categories'])
