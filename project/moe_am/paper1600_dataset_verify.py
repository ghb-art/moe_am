"""Freeze and independently verify the input-only 1600-request study.

No model inference is performed here.  In particular, an existing ``passed``
flag or a caller-supplied digest alone is never sufficient for admission.
Every published stream is reconstructed from the pinned population, explicit
per-input reviews, fixed reserve order and the retained duplicate evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

from .common import atomic_json, digest, now, read_json, sha_file
from .paper_wildchat_data import (CATEGORIES, EXTRA, OLD, PER_CATEGORY, PURPOSE,
    RECENT, ROOT, SEED, internal_identity_audit, isolation, load_population,
    read_rows, sample, source_files)

INPUTS=ROOT/'inputs'
REVIEW=Path('/opt/moe/data/execution/deepseek_paper_wildchat1600_v1/input_review')
MODEL_REVISION='604d5664dddd88a0433dbae533b7fe9472482de0'
DATA_REVISION='264a684493dd7740541fa23a5310580a86b6f609'
SCOPES={'main':(1600,200),'repeat80':(80,10),'ablation16':(16,2)}
BASE_REVIEWS=(
    'knowledge_manual_review.jsonl','knowledge_reserves_review.jsonl',
    'math_manual_review.jsonl','math_reserves_review.jsonl',
    'code_manual_review.jsonl','code_reserves_review.jsonl',
    'writing_manual_review_v2.jsonl','writing_reserves_review.jsonl',
    'summary_manual_review.jsonl','summary_reserves_review.jsonl',
    'translation_manual_review.jsonl','translation_reserves_review.jsonl',
    'planning_manual_review_v2.jsonl','planning_reserves_review.jsonl',
    'planning_reserves_extra_review.jsonl','chat_manual_review.jsonl')
CONFLICT_FILES=('planning_same_task_pairs.json','translation_reserve_same_task_pairs.json',
    'writing_reserve_same_story_evidence.json','writing_reserve_same_task_pairs.json',
    'writing_same_task_pairs.json','chat_independence_confirmed_pairs_v2.json',
    'chat_recall_possible_same_task_pairs_extra.json')


def need(ok, message):
    if not ok:raise ValueError(message)


def order_sha256(ids):
    need(isinstance(ids,list) and len(ids)==len(set(ids)) and all(isinstance(i,str) and i for i in ids),
         'Stream IDs must be unique nonempty strings')
    return hashlib.sha256(json.dumps(ids,ensure_ascii=False,separators=(',',':')).encode('utf8')).hexdigest()


def rows_body(rows):
    return ''.join(json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n'
                   for row in rows).encode('utf8')


def recall_order(rows, *, extended=False):
    def key(row):
        value=json.dumps([17,'paper1600-chat-supplement-v2' if extended else 'paper1600-chat-supplement-v1',row['id']],ensure_ascii=False,
                         separators=(',',':')).encode('utf8')
        return hashlib.sha256(value).hexdigest(),row['id']
    return sorted(rows,key=key)


def verify_prior_recall_order(candidates, review_order):
    """Verify the frozen ranked review list against all source fields.

    The original queue records its zero-based rank in ``review_order``;
    that annotation is not part of the underlying candidate record.
    """
    need(all(isinstance(row,dict) and 'review_order' not in row for row in candidates),
         'Recall source candidate has unexpected review_order')
    ranked=recall_order(candidates)
    need(len(ranked)==len(review_order),'Seed17 supplemental recall count differs')
    for index,(candidate,record) in enumerate(zip(ranked,review_order)):
        need(isinstance(record,dict) and type(record.get('review_order')) is int
             and record['review_order']==index
             and record==dict(candidate,review_order=index),
             'Seed17 supplemental recall order or candidate content differs')
    return review_order


def _regular(path,root=None):
    path=Path(path)
    need(not path.is_symlink() and path.is_file(),'Missing or unsafe file: '+str(path))
    if root is not None:need(path.resolve().is_relative_to(Path(root).resolve()),'File escapes root: '+str(path))
    return path


def _verify_original_inputs():
    """Recompute the original 1600 draw rather than trusting its receipt."""
    prep=read_json(_regular(INPUTS/'preparation.json',INPUTS))
    need(prep.get('seed')==SEED and prep.get('selection',{}).get('passed') is True,
         'Original draw is not the fixed seed17 sample')
    for item in prep['source']['source_sha256'].items():
        path,want=item;need(sha_file(_regular(path))==want,'Original source changed: '+path)
    for key in ('primary','reserves','review'):
        info=prep[key];path=INPUTS/Path(info['path']).name
        need(str(path)==info['path'] and sha_file(_regular(path,INPUTS))==info['sha256'],
             'Original draw file changed: '+key)
    available,used,_=load_population()
    primary,reserves,proof=sample(available,used)
    need(proof['passed'] and primary==read_rows(INPUTS/'primary.jsonl')
         and reserves==read_rows(INPUTS/'reserves.jsonl'),'The original seed17 draw cannot be reproduced')
    return primary,reserves,used


def _protected_gsm8k():
    from .history_data import _tokenizer
    from .wildchat_data import old_evaluation_records
    from .wildchat_spec import MODEL
    tokenizer,fingerprint=_tokenizer(MODEL)
    protected,receipt=old_evaluation_records(tokenizer)
    need(len(protected)==100,'Expected original 100 GSM8K protected inputs')
    return protected,receipt,tokenizer,fingerprint


def _verify_recall(which, protected, receipt, tokenizer, fingerprint):
    """Recompute saved source-component membership including GSM8K bridges."""
    from .paper_wildchat_recall import fresh_pool,eligible,RECALL
    from . import paper_wildchat_recall
    from .wildchat_data import GroupPool
    need(which in ('chat_recall','chat_recall_extended'),'Unexpected recall source')
    d=INPUTS/which
    configpath=_regular(d/'config.json',INPUTS);completepath=_regular(d/'complete.json',INPUTS)
    statepath=_regular(d/'checkpoint.json',INPUTS); rawpath=_regular(d/'new_records.jsonl',INPUTS)
    candidatespath=_regular(d/'candidates.jsonl',INPUTS)
    config,done,state=map(read_json,(configpath,completepath,statepath))
    need(config.get('revision')==DATA_REVISION and config.get('seed')==17 and config.get('max_rows') is None,
         'Recall source identity or sampling scope differs')
    need(done.get('target_reached') is True and done.get('ready_for_gpu') is False
         and done.get('semantic_review_complete') is False,'Recall receipt has invalid review status')
    need(done.get('config_sha256')==state.get('config_sha256')==sha_file(configpath)
         and done.get('candidates_sha256')==sha_file(candidatespath)
         and state.get('raw_bytes')==rawpath.stat().st_size,'Recall journal or receipt changed')
    paths=(OLD/'source_inventory.json',OLD/'candidate_pool.jsonl',OLD/'scan_checkpoint.json',
           Path(paper_wildchat_recall.__file__))
    need(set(config.get('source_sha256',{}))=={str(p) for p in paths},
         'Recall source inventory incomplete or unexpected')
    need(config.get('schema')=='paper-chat-recall-v1' and config.get('rule')==RECALL.pattern
         and config.get('rule_sha256')==hashlib.sha256(RECALL.pattern.encode()).hexdigest()
         and config.get('tokenizer')==fingerprint,'Recall rule or tokenizer identity differs')
    for path,want in config['source_sha256'].items():
        need(sha_file(_regular(path))==want,'Recall bound source changed: '+path)
    need(receipt==config.get('protected_gsm8k'),'Protected GSM8K source identity changed')
    pool,old_count=fresh_pool(protected)
    need(state.get('protected_records')==old_count,'Recall protected geometry changed')
    raw=read_rows(rawpath)
    from .coarse_sources import input_ids_sha,normalize_text,text_sha
    from .wildchat_data import length_bin
    from .paper_wildchat_recall import recall_text
    for row in raw:
        source=row.get('source',{});prompt=row.get('prompt');ids=row.get('input_ids')
        need(isinstance(prompt,str) and bool(prompt.strip()) and recall_text(prompt)
             and source.get('repo')=='yuntian-deng/WildChat-4.8M' and source.get('revision')==DATA_REVISION
             and isinstance(source.get('shard'),str) and type(source.get('row_index')) is int
             and isinstance(ids,list) and 1<=len(ids)<=512 and row.get('truncated') is False,
             'Recalled input/source metadata invalid')
        need(row.get('text_sha256')==text_sha(prompt)
             and row.get('normalized_text_sha256')==text_sha(normalize_text(prompt))
             and row.get('input_ids_sha256')==input_ids_sha(ids)
             and row.get('original_token_length')==row.get('truncated_token_length')==len(ids)
             and row.get('length_bin')==length_bin(len(ids))
             and list(tokenizer.encode(prompt,add_special_tokens=True,truncation=False))==ids,
             'Recalled prompt, token IDs or length differ')
        rid='wildchat:'+digest([DATA_REVISION,source['shard'],source['row_index'],
                               source.get('first_user_turn_identifier','')])[:24]
        need(row['id']==rid and row.get('category')=='chat' and row.get('domain')=='chat',
             'Recalled source coordinate or category differs')
    pool=GroupPool(pool.records+raw,state['parents']);pool.turns.update(state['turn_aliases'])
    candidates=eligible(pool,old_count)
    need(candidates==read_rows(candidatespath) and len(candidates)==done.get('candidate_groups'),
         'Recall candidate components do not match saved parents')
    if which=='chat_recall':
        review_order=read_rows(_regular(INPUTS/'chat_recall_review_order.jsonl',INPUTS))
        verify_prior_recall_order(candidates,review_order)
    else:review_order=None
    return {'candidates':candidates,'review_order':review_order,'raw':raw,'state':state,'old_count':old_count}


def merge_recall_components(base, prior, extended):
    """Recompute one closure over old data, both journals, and turn aliases.

    An extended component touching any old protected source or any first-run
    recall component is excluded from the new pool. First-run components
    which acquire a bridge into a protected source are excluded as well.
    No unseen/discarded source row is represented by this closure.
    """
    from .wildchat_data import GroupPool
    old_count=len(base.records);a=prior['raw'];b=extended['raw']
    need(prior['old_count']==extended['old_count']==old_count,'Recall protected bases differ')
    records=list(base.records)+list(a)+list(b);na=len(a);total=len(records)
    need(len(prior['state']['parents'])==old_count+na
         and len(extended['state']['parents'])==old_count+len(b),'Recall parent geometry differs')
    # GroupPool supplies exact input/text/turn and numeric-preserving Jaccard
    # matching. A separate DSU combines both independently saved parent maps.
    lookup=GroupPool(records);parents=list(range(total))
    def find(x):
        while parents[x]!=x:
            parents[x]=parents[parents[x]];x=parents[x]
        return x
    def union(x,y):
        x,y=find(x),find(y)
        if x!=y:parents[max(x,y)]=min(x,y)
    def ext_index(i):return i if i<old_count else i+na
    for i,p in enumerate(prior['state']['parents']):
        need(type(p)is int and 0<=p<old_count+na,'Invalid first recall parent');union(i,p)
    for i,p in enumerate(extended['state']['parents']):
        need(type(p)is int and 0<=p<old_count+len(b),'Invalid extended recall parent');union(ext_index(i),ext_index(p))
    for i in range(old_count,total):
        for j in lookup.matching(records[i]):union(i,j)
    alias_owner=dict(lookup.turns)
    for state,mapping in ((prior['state'],lambda i:i),(extended['state'],ext_index)):
        for alias,index in state['turn_aliases'].items():
            need(type(index)is int and 0<=index<len(state['parents']),'Invalid saved turn alias')
            actual=mapping(index)
            if alias in alias_owner:union(actual,alias_owner[alias])
            else:alias_owner[alias]=actual
    ids={}
    for i,row in enumerate(records):
        rid=row['id']
        if rid in ids:
            previous=records[ids[rid]]
            need(row['normalized_text_sha256']==previous['normalized_text_sha256']
                 and row['input_ids_sha256']==previous['input_ids_sha256'],'Repeated source ID has changed contents')
            union(i,ids[rid])
        else:ids[rid]=i
    protected={find(i) for i in range(old_count)}
    prior_roots={find(i) for i in range(old_count,old_count+na)}
    members=defaultdict(set)
    for i,row in enumerate(records):members[find(i)].add(row['id'])
    def annotated(row,root):
        out=dict(row);out['document_group']='wildchat-merged-group-'+digest(sorted(members[root]))[:24]
        out['group_member_count']=len(members[root]);return out
    first=[];seen=set()
    for row in prior['review_order']:
        need(row['id'] in ids,'First recall candidate is absent from raw journal')
        root=find(ids[row['id']])
        if root in protected or root in seen:continue
        seen.add(root);first.append(annotated(row,root))
    extra_by_root={}
    for row in extended['candidates']:
        need(row['id'] in ids,'Extended recall candidate is absent from raw journal')
        root=find(ids[row['id']])
        if root in protected or root in prior_roots:continue
        old=extra_by_root.get(root)
        if old is None or row['id']<old['id']:extra_by_root[root]=row
    extra=recall_order([annotated(row,root) for root,row in extra_by_root.items()],extended=True)
    return first,extra,{'protected_records':old_count,'prior_raw_records':na,'extended_raw_records':len(b),
        'prior_candidates_before':len(prior['review_order']),'prior_components_after':len(first),
        'extended_candidates_before':len(extended['candidates']),'extended_components_after':len(extra),
        'scope':'retained old pool, protected GSM8K, both recall journals and turn aliases; not unseen corpus rows'}


def prepare_extended_review():
    """Publish the deterministic supplemental review queue, never acceptance."""
    from .paper_wildchat_recall import fresh_pool,budget
    protected,receipt,tokenizer,fingerprint=_protected_gsm8k()
    prior=_verify_recall('chat_recall',protected,receipt,tokenizer,fingerprint)
    extended=_verify_recall('chat_recall_extended',protected,receipt,tokenizer,fingerprint)
    base,_=fresh_pool(protected)
    first,extra,audit=merge_recall_components(base,prior,extended)
    path=INPUTS/'chat_recall_extended_review_order.jsonl';body=rows_body(extra)
    receiptpath=INPUTS/'chat_recall_extended_merge.json'
    inputs={str(INPUTS/name):sha_file(INPUTS/name) for name in ('chat_recall/complete.json',
        'chat_recall/checkpoint.json','chat_recall/new_records.jsonl','chat_recall_review_order.jsonl',
        'chat_recall_extended/complete.json','chat_recall_extended/checkpoint.json',
        'chat_recall_extended/new_records.jsonl','chat_recall_extended/candidates.jsonl')}
    audit.update({'schema':'paper1600-merged-recall-v1','seed':SEED,'inputs_sha256':inputs,
                  'extra_order_sha256':hashlib.sha256(body).hexdigest(),'semantic_review_complete':False})
    budget(len(body)+(2<<20))
    if path.exists():need(_regular(path,INPUTS).read_bytes()==body,'Existing extended review queue differs')
    else:
        fd,tmp=tempfile.mkstemp(prefix='.recall-order.',dir=INPUTS)
        try:
            with os.fdopen(fd,'wb') as f:f.write(body);f.flush();os.fsync(f.fileno())
            os.replace(tmp,path)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
    if receiptpath.exists():need(read_json(receiptpath)==audit,'Existing recall merge receipt differs')
    else:atomic_json(receiptpath,audit)
    return audit


def _review_files():
    paths=[REVIEW/name for name in BASE_REVIEWS]
    paths+=sorted(REVIEW.glob('chat_recall_review_[0-9]*.jsonl'))
    paths+=sorted(REVIEW.glob('chat_recall_extended_review_[0-9]*.jsonl'))
    for p in paths:_regular(p,REVIEW)
    return paths


def _reviews(paths, sources):
    decisions={}
    for path in paths:
        for item in read_rows(path):
            rid=item.get('id');row=sources.get(rid)
            need(row is not None and rid not in decisions,'Unknown or duplicate input review: '+str(rid))
            need(item.get('decision') in ('accept','reject','pending')
                 and isinstance(item.get('reason'),str) and item['reason'].strip()
                 and isinstance(item.get('reviewer'),str) and item['reviewer'].strip()
                 and item.get('generated_output_consulted') is False,'Incomplete input-only review: '+rid)
            need(item.get('text_sha256',item.get('prompt_sha256'))==row['text_sha256'],
                 'Review belongs to a different prompt: '+rid)
            if item.get('category') is not None:need(item['category']==row['category'],'Review category differs: '+rid)
            decisions[rid]=item
    return decisions


def _conflicts(sources):
    """Bind the known high-confidence same-task pairs to both input hashes."""
    edges=defaultdict(set)
    for name in CONFLICT_FILES:
        path=_regular(REVIEW/name,REVIEW);data=read_json(path)
        pairs=data['pairs'] if isinstance(data,dict) and 'pairs' in data else [data] if isinstance(data,dict) else data
        need(isinstance(pairs,list),'Bad same-task evidence: '+name)
        for pair in pairs:
            a,b=pair.get('candidate_id',pair.get('id')),pair.get('other_id')
            ah=pair.get('candidate_sha256',pair.get('candidate_text_sha256',pair.get('text_sha256')))
            bh=pair.get('other_sha256',pair.get('other_text_sha256'))
            need(a in sources and b in sources and a!=b and sources[a]['text_sha256']==ah
                 and sources[b]['text_sha256']==bh and isinstance(pair.get('basis',pair.get('topic',pair.get('evidence',pair.get('reason')))),str),
                 'Same-task evidence identity changed: '+name)
            edges[a].add(b);edges[b].add(a)
    return edges


def _row_matches_reference(row,reference):
    keys=('id','category','domain','prompt','input_ids','input_ids_sha256','text_sha256',
          'normalized_text_sha256','source','original_token_length',
          'truncated_token_length','truncated','length_bin')
    return (all(row.get(k)==reference.get(k) for k in keys)
            and ('document_group' not in reference or row.get('document_group')==reference['document_group']))


def choose(primary,reserves,recall,used,decisions,edges,*,required=PER_CATEGORY):
    """Keep accepted primary rows, then fill holes in fixed same-bin order.

    A missing or pending decision stops that hole: later accepted candidates
    are not silently promoted ahead of unreviewed ones.
    """
    protected={r['id'] for r in used}; selected={}; holes=[]; pending=[]; excluded=[]
    need(Counter(r['category'] for r in primary)==Counter({c:required for c in CATEGORIES}),
         'Primary category quota differs')
    # Hold all surviving primary IDs before considering reserve conflicts.
    for row in primary:
        rid=row['id']; decision=decisions.get(rid)
        if decision is None or decision['decision']=='pending':pending.append(rid);holes.append(row);continue
        if decision['decision']=='reject' or edges.get(rid,set()) & (protected|selected.keys()):
            excluded.append(rid);holes.append(row);continue
        selected[rid]=row
    if pending:return None,{'ready':False,'stage':'primary_review','pending_ids':pending,'excluded_ids':excluded}
    remaining=list(reserves)+list(recall)
    for original in holes:
        while True:
            pool=[r for r in remaining if r['category']==original['category']]
            if not pool:return None,{'ready':False,'stage':'reserve_shortage','category':original['category'],
                                     'selected_count':len(selected),'excluded_ids':excluded}
            same=[r for r in pool if r['length_bin']==original['length_bin']]
            candidate=(same or pool)[0];rid=candidate['id'];remaining.remove(candidate)
            if edges.get(rid,set()) & (protected|selected.keys()):excluded.append(rid);continue
            decision=decisions.get(rid)
            if decision is None or decision['decision']=='pending':
                return None,{'ready':False,'stage':'reserve_review','category':original['category'],
                             'pending_ids':[rid],'selected_count':len(selected),'excluded_ids':excluded}
            if decision['decision']=='reject':excluded.append(rid);continue
            selected[rid]=candidate;break
    rows=list(selected.values())
    need(len(rows)==required*len(CATEGORIES) and Counter(r['category'] for r in rows)==Counter({c:required for c in CATEGORIES}),
         'Selected quota differs')
    return rows,{'ready':True,'excluded_ids':excluded}


def make_streams(chosen,*,per_category=PER_CATEGORY):
    streams={'main':[],'repeat80':[],'ablation16':[]}
    for cat in CATEGORIES:
        part=sorted((dict(r,semantic_review_status='accepted_input_only_review',split='paper1600')
                     for r in chosen if r['category']==cat),key=lambda r:r['id'])
        need(len(part)==per_category,'Category missing from chosen records')
        random.Random(int(digest([SEED,PURPOSE,'order',cat])[:32],16)).shuffle(part)
        streams['main']+=part
        indices=sorted(random.Random(int(digest([SEED,PURPOSE,'repeat80',cat])[:32],16)).sample(range(per_category),10))
        repeated=[part[i] for i in indices];streams['repeat80']+=repeated
        ix=sorted(random.Random(int(digest([SEED,PURPOSE,'ablation16',cat])[:32],16)).sample(range(10),2))
        streams['ablation16'] += [repeated[i] for i in ix]
    for scope,rows in streams.items():
        need(len(rows)==SCOPES[scope][0],scope+' stream length differs')
    return streams


def evaluate_inputs():
    primary,reserves,used=_verify_original_inputs()
    if not (INPUTS/'chat_recall_extended/complete.json').is_file():
        return None,{'ready':False,'stage':'extended_recall_scan','reason':'Extended input scan has not completed'}
    protected,receipt,tokenizer,fingerprint=_protected_gsm8k()
    prior=_verify_recall('chat_recall',protected,receipt,tokenizer,fingerprint)
    extended=_verify_recall('chat_recall_extended',protected,receipt,tokenizer,fingerprint)
    from .paper_wildchat_recall import fresh_pool
    base,_=fresh_pool(protected)
    first,extra,merge=merge_recall_components(base,prior,extended)
    queue=INPUTS/'chat_recall_extended_review_order.jsonl'
    mergepath=INPUTS/'chat_recall_extended_merge.json'
    if not queue.is_file() or not mergepath.is_file():
        return None,{'ready':False,'stage':'extended_recall_queue','reason':'Merged input review queue not yet frozen',
                     'merge_counts':merge}
    from . import paper1600_merge_control_v3 as merge_control
    merge_control.verify_owner()
    need(_regular(queue,INPUTS).read_bytes()==rows_body(extra),'Merged supplemental review order changed')
    merge_receipt=read_json(_regular(mergepath,INPUTS))
    need(merge_receipt.get('seed')==17 and merge_receipt.get('extra_order_sha256')==sha_file(queue)
         and all(merge_receipt.get(k)==v for k,v in merge.items()),'Merged supplemental identity differs')
    merge_inputs=('chat_recall/complete.json','chat_recall/checkpoint.json','chat_recall/new_records.jsonl',
        'chat_recall_review_order.jsonl','chat_recall_extended/complete.json','chat_recall_extended/checkpoint.json',
        'chat_recall_extended/new_records.jsonl','chat_recall_extended/candidates.jsonl')
    expected_inputs={str(INPUTS/name):sha_file(_regular(INPUTS/name,INPUTS)) for name in merge_inputs}
    need(merge_receipt.get('inputs_sha256')==expected_inputs,'Merged supplemental sources changed or missing')
    oldpool=read_rows(OLD/'candidate_pool.jsonl')
    sources={r['id']:r for r in oldpool}
    for r in primary+reserves+prior['raw']+extended['raw']:
        if r['id'] in sources:need(_row_matches_reference(r,sources[r['id']]),'Candidate input differs from source')
        sources[r['id']]=r
    review_paths=_review_files();decisions=_reviews(review_paths,sources);edges=_conflicts(sources)
    chosen,state=choose(primary,reserves,first+extra,used,decisions,edges)
    if chosen is None:return None,state
    internal_identity_audit([{'cohort':'paper1600','row':r} for r in chosen]);isolation(chosen,used)
    # Recheck direct text/token and 5-gram exclusions against the independent
    # GSM8K set even though the recall closure already contains it.
    from .coarse_sources import EvaluationExclusion
    protected_eval=EvaluationExclusion(protected)
    previously_used=EvaluationExclusion(used)
    for row in chosen:
        need(not protected_eval.reason(row,row['input_ids_sha256']),
             'Chosen input overlaps the independent GSM8K protected set: '+row['id'])
        need(not previously_used.reason(row,row['input_ids_sha256']),
             'Chosen input overlaps a prior WildChat input: '+row['id'])
        need(list(tokenizer.encode(row['prompt'],add_special_tokens=True,truncation=False))==row['input_ids'],
             'Chosen prompt does not reproduce native token IDs: '+row['id'])
    streams=make_streams(chosen)
    return streams,{'ready':True,'selection':state,'review_files':{str(p):sha_file(p) for p in review_paths},
        'conflict_files':{str(REVIEW/n):sha_file(REVIEW/n) for n in CONFLICT_FILES},
        'source_files':{**{str(INPUTS/n):sha_file(INPUTS/n) for n in ('preparation.json','primary.jsonl',
            'reserves.jsonl','chat_recall/config.json','chat_recall/checkpoint.json',
            'chat_recall/complete.json','chat_recall/new_records.jsonl','chat_recall/candidates.jsonl',
            'chat_recall_review_order.jsonl','chat_recall_extended/config.json','chat_recall_extended/checkpoint.json',
            'chat_recall_extended/complete.json','chat_recall_extended/new_records.jsonl',
            'chat_recall_extended/candidates.jsonl','chat_recall_extended_review_order.jsonl',
            'chat_recall_extended_merge.json')},
            str(merge_control.CONTROL/'accepted.json'):sha_file(merge_control.CONTROL/'accepted.json')}}


def _manifest(streams,evidence):
    return {'schema':'paper1600-frozen-evaluation-v1','model_revision':MODEL_REVISION,
        'dataset_revision':DATA_REVISION,'seed':SEED,'review_files':evidence['review_files'],
        'conflict_files':evidence['conflict_files'],'source_files':evidence['source_files'],
        'streams':{scope:{'path':str(INPUTS/(scope+'.jsonl')),'rows_sha256':hashlib.sha256(rows_body(rows)).hexdigest(),
                          'order_sha256':order_sha256([r['id'] for r in rows]),'count':len(rows)}
                   for scope,rows in streams.items()}}


def publish():
    """Publish only a complete, reviewed 1600; pending returns diagnostics."""
    streams,evidence=evaluate_inputs()
    if streams is None:return evidence
    manifest=_manifest(streams,evidence)
    manifest_path=INPUTS/'frozen_evaluation.json'
    if manifest_path.exists():
        need(read_json(_regular(manifest_path,INPUTS))==manifest,'Existing frozen evaluation differs')
        for scope,rows in streams.items():
            need(_regular(INPUTS/(scope+'.jsonl'),INPUTS).read_bytes()==rows_body(rows),
                 'Existing frozen stream differs: '+scope)
        return {'ready':True,'already_published':True,'manifest_path':str(manifest_path),
                'manifest_sha256':sha_file(manifest_path),'streams':manifest['streams']}
    # A process can stop after atomically writing one or more streams but
    # before publishing the manifest. Reuse only byte-identical partial files.
    for scope,rows in streams.items():
        path=INPUTS/(scope+'.jsonl')
        if path.exists():need(_regular(path,INPUTS).read_bytes()==rows_body(rows),
                              'Incomplete stream differs: '+scope)
    from .paper_wildchat_recall import budget
    budget(sum(len(rows_body(r)) for r in streams.values())+(4<<20))
    for scope,rows in streams.items():
        path=INPUTS/(scope+'.jsonl')
        if path.exists():continue
        fd,tmp=tempfile.mkstemp(prefix='.'+scope+'.',dir=INPUTS)
        try:
            with os.fdopen(fd,'wb') as f:f.write(rows_body(rows));f.flush();os.fsync(f.fileno())
            os.replace(tmp,path)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
    atomic_json(manifest_path,manifest)
    return {'ready':True,'manifest_path':str(manifest_path),
            'manifest_sha256':sha_file(manifest_path),'streams':manifest['streams']}


def validate_frozen_evaluation(config):
    """Verify every source, review and stream from source data at admission."""
    expected=INPUTS/'frozen_evaluation.json';section=config.get('evaluation') if isinstance(config,dict) else None
    need(isinstance(config,dict) and config.get('model_revision')==MODEL_REVISION and isinstance(section,dict)
         and section.get('manifest_path')==str(expected),'Evaluation config identity differs')
    need(sha_file(_regular(expected,INPUTS))==section.get('manifest_sha256'),'Frozen manifest SHA differs')
    streams,evidence=evaluate_inputs()
    need(streams is not None,'Input review no longer completes: '+str(evidence))
    expected_manifest=_manifest(streams,evidence)
    need(read_json(expected)==expected_manifest,'Frozen manifest is not reproducible from source/review')
    for scope,rows in streams.items():
        path=INPUTS/(scope+'.jsonl');need(_regular(path,INPUTS).read_bytes()==rows_body(rows),
                                             'Frozen stream differs: '+scope)
    return {'passed':True,'evaluation_sha256':sha_file(expected),'streams':expected_manifest['streams']}


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('check','prepare-extended','publish','validate'))
    p.add_argument('--config');args=p.parse_args()
    if args.command=='check':
        _,result=evaluate_inputs()
    elif args.command=='prepare-extended':result=prepare_extended_review()
    elif args.command=='publish':result=publish()
    else:
        need(args.config,'--config is required for validate');result=validate_frozen_evaluation(read_json(args.config))
    print(json.dumps(result,ensure_ascii=False,sort_keys=True))

if __name__=='__main__':main()
