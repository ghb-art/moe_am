"""Publish the input-only review of the frozen 40-request draw.

Decisions are based solely on source prompts, before any generation, routing,
prediction or strategy results.  Replacements are from the frozen reserve.
"""
from __future__ import annotations
import json
from pathlib import Path
from collections import Counter

from .common import atomic_json, now, read_json, sha_file
from .wildchat_400_inputs import DEFAULT_ROOT, alternating_order, internal_identity_audit
from .wildchat_oneahead_data import CATEGORIES, isolation, read_rows, validate_row

INPUTS=DEFAULT_ROOT/'inputs'
# Reasoned rejection of primary draws; each has a fixed replacement below.
REPLACEMENTS={
 'wildchat:sample-0164':('wildchat:sample-0165','Career-path advice is the main intent, not an explanatory knowledge question.'),
 'wildchat:sample-0166':('wildchat:sample-0167','Russian game-description generation is neither English-led nor mathematics.'),
 'wildchat:sample-0168':('wildchat:sample-0169','The requested output is email content in JSON, rather than a clear programming task.'),
 'wildchat:sample-0170':('wildchat:sample-0171','OCR text lacks the actual question and relies on the missing screenshot.'),
 'wildchat:sample-0172':('wildchat:sample-0173','The primary request is Chinese debugging of an R error, not English summarization.'),
 'wildchat:sample-0174':('wildchat:sample-0175','Only a title/question is provided; the source text to summarize is missing.'),
 'wildchat:sample-0176':('wildchat:sample-0177','The main request is to write a new industry report, not summarize supplied text.'),
 'wildchat:sample-0178':('wildchat:sample-0179','The request combines choosing events, assigning codes and creative writing as primary tasks.'),
 'wildchat:sample-0180':('wildchat:sample-0181','The main action is writing a reply, not planning or comparison.'),
 'wildchat:sample-0182':('wildchat:sample-0183','The main action is changing C# application code, not a planning question.'),
}
RESERVE_REJECTIONS={
 'wildchat:sample-0184':'Contains a damaged control character in the source text.',
 'wildchat:sample-0185':'A factual vehicle specification question, not a mathematics task.',
 'wildchat:sample-0186':'Legal/ethical argument evaluation, not a mathematics task.',
 'wildchat:sample-0187':'Refers to a larger missing exam with mandatory questions.',
 'wildchat:sample-0188':'Near-template duplicate of an already accepted writing request.',
 'wildchat:sample-0189':'Combines summarization and a separate market-impact scoring task.',
 'wildchat:sample-0190':'Requests a summary but supplies no source material.',
 'wildchat:sample-0191':'Part of the source explicitly refers to a chart that is not supplied.',
 'wildchat:sample-0192':'Primarily asks for rewriting a sentence, not planning.',
 'wildchat:sample-0193':'Primary task is updating a dataframe/code workflow, not general planning.',
}
REASONS={
 'knowledge':'English explanatory or factual question with a self-contained topic.',
 'math':'English quantitative or mathematical problem with supplied operands/context.',
 'code':'English request for a programming implementation or technical code guidance.',
 'writing':'English request to compose a specified self-contained written piece.',
 'summary':'English request to summarize supplied source text.',
 'translation':'English-led request for translation or language/grammar correction, consistent with the original category.',
 'planning':'English request for comparative, procedural, or decision-making guidance.',
 'chat':'English-led standalone social conversation or greeting.',
}


def publish():
    prep_path=INPUTS/'preparation.json';prep=read_json(prep_path)
    if prep.get('semantic_review_complete') is not False:
        raise ValueError('Unexpected already reviewed preparation')
    for name in ('existing360','new40_pending_review','new_reserves_pending_review'):
        entry=prep['outputs'][name]
        if sha_file(entry['path'])!=entry['sha256']:raise ValueError('Prepared source changed')
    primary=read_rows(INPUTS/'new40_pending_review.jsonl')
    reserves=read_rows(INPUTS/'new_reserves_pending_review.jsonl')
    existing=read_rows(INPUTS/'existing360.jsonl')
    by_id={r['id']:r for r in [*primary,*reserves]}
    if len(by_id)!=len(primary)+len(reserves):raise ValueError('Duplicate prepared candidate')
    if not set(REPLACEMENTS).issubset({r['id'] for r in primary}):raise ValueError('Rejected primary changed')
    chosen=[];accepted={}
    for row in primary:
        if row['id'] in REPLACEMENTS:
            chosen_id=REPLACEMENTS[row['id']][0]
            if chosen_id not in by_id or by_id[chosen_id]['category']!=row['category']:
                raise ValueError('Fixed reserve is absent or changes category')
            row=by_id[chosen_id]
        row=dict(row,split='fine500_extra',semantic_review_status='accepted_input_only_review')
        validate_row(row)
        chosen.append(row);accepted[row['id']]=REASONS[row['category']]
    if len(chosen)!=40 or Counter(x['category'] for x in chosen)!=Counter({c:5 for c in CATEGORIES}):
        raise ValueError('Reviewed sample is not 5 per class')
    internal_identity_audit([{'cohort':'fresh40','row':r} for r in chosen])
    isolation(chosen,[x['row'] for x in existing])
    plan=alternating_order([*existing,*[{'cohort':'fresh40','row':r} for r in chosen]])
    for e in plan:e['analysis_split']='confirm_fresh40' if e['cohort']=='fresh40' else 'explore_previously_used360'
    internal_identity_audit(plan)
    paths=[INPUTS/'new40_reviewed.jsonl',INPUTS/'new40_review.json',INPUTS/'planned400_reviewed.jsonl']
    if any(p.exists() for p in paths):raise FileExistsError('Preserve published review artifacts')
    body=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n' for r in chosen)
    paths[0].write_text(body,encoding='utf-8')
    review={'finalized':True,'all_current_inputs_accepted':True,'review_type':'assistant input-only semantic review',
            'reviewed_before_generation_or_policy_results':True,'at':now(),
            'preparation_sha256':sha_file(prep_path),'selected_ids':[r['id'] for r in chosen],
            'accepted':accepted,'rejected_primary':{k:v[1] for k,v in REPLACEMENTS.items()},
            'rejected_reserve':RESERVE_REJECTIONS,
            'evaluation':{'path':str(paths[0]),'sha256':sha_file(paths[0])}}
    atomic_json(paths[1],review)
    paths[2].write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n' for r in plan),encoding='utf-8')
    from .wildchat_400_collect import reviewed_rows
    checked,_=reviewed_rows()
    if [x['id'] for x in checked]!=review['selected_ids']:
        raise ValueError('Capture reader did not accept reviewed inputs')
    return {'reviewed_count':len(chosen),'replaced_count':len(REPLACEMENTS),
            'ordered_count':len(plan),'review_sha256':sha_file(paths[1]),'plan_sha256':sha_file(paths[2])}


if __name__=='__main__':print(json.dumps(publish(),ensure_ascii=False))
