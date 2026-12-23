"""Seal a 400-request manifest from four existing real-decode collections.

This module does not collect trajectories or modify any old artifacts. Every
record is independently tied to reviewed inputs, model revision, request
metadata, original source and actual trace bytes. It refuses to publish until
all cohorts, including the 40 fresh requests, are completely available.
"""
from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import tempfile
import time

from .common import check_lease, digest, now, read_json, sha_file
from .coarse_sources import input_ids_sha, normalize_text, text_sha
from .wildchat_400_inputs import CATEGORIES, internal_identity_audit, read_rows
from .wildchat_oneahead_data import isolation

ROOT = Path('/opt/moe/data/results/deepseek_coarse2500_fifo500_v1')
EX = Path('/opt/moe/data/execution/deepseek_coarse2500_fifo500_v1')
OLD = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1')
ONE = Path('/opt/moe/data/results/deepseek_wildchat_oneahead_v1')
FINE = Path('/opt/moe/data/results/deepseek_wildchat_fine_sim_lru_v1')
PLAN = ROOT/'inputs/planned400_reviewed.jsonl'
REVIEW = ROOT/'inputs/new40_review.json'
REVIEWED = ROOT/'inputs/new40_reviewed.jsonl'
REVIEW_RECEIPT = EX/'review_complete.json'
MASTER = OLD/'inputs/build.jsonl'
BANK_INDEX = ROOT/'selection.json'
BANK_AUDIT = ROOT/'bank_audit.json'
FRESH_MANIFEST = ROOT/'collection/new40/complete.json'
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
SCHEMA = 'wildchat-400-real-trace-manifest-v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_sha(path, *, guard=lambda:None):
    """Cooperatively hash a stable, nonsymlink regular source file."""
    path = Path(path)
    guard()
    require(path.is_file() and not path.is_symlink(), 'Missing or symlinked source: '+str(path))
    before=path.stat()
    value=sha_file(path)
    after=path.stat()
    require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==
            (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),
            'Source changed while hashing: '+str(path))
    guard()
    return value


def _inside(path,root):
    root=Path(root).resolve()
    path=Path(os.path.abspath(path))
    resolved=path.resolve()
    require(path.is_relative_to(root) and resolved.is_relative_to(root)
            and path.is_file() and not path.is_symlink(),
            'Trace path escapes its original collection or is missing: '+str(path))
    # Reject a symlink directory anywhere between the packet and its collection.
    current=path.parent
    while current != root:
        require(current != current.parent and not current.is_symlink(),
                'A source path ancestor is symlinked')
        current=current.parent
    return resolved


def _by_id(items, expected, cohort):
    require(isinstance(items,list) and len(items)==expected, 'Wrong cohort count: '+cohort)
    result={item.get('id'):item for item in items}
    require(len(result)==len(items) and all(isinstance(k,str) and k for k in result),
            'Duplicate/missing request ID in cohort '+cohort)
    return result


def load_collections(*, one=ONE/'collection/complete.json',
                     native=OLD/'collection/validation/trace_manifest.json',
                     fine=FINE/'collection/test/trace_manifest.json',
                     fresh=FRESH_MANIFEST, guard=lambda:None):
    """Read four explicitly named scientific collection receipts."""
    definitions=(('oneahead80',Path(one),'oneahead',80),
                 ('prior_validation80',Path(native),'coarse_validation',80),
                 ('fine_test200',Path(fine),'fine_test',200),
                 ('fresh40',Path(fresh),'new_compact',40))
    result={}
    for cohort,path,kind,count in definitions:
        manifest_sha=checked_sha(path,guard=guard)
        value=read_json(path)
        require(value.get('passed') is True, 'Incomplete collection: '+cohort)
        if kind in ('oneahead','new_compact'):
            require(value.get('actual_cuda') is True and value.get('binding',{}).get('model_revision')==REVISION,
                    'Compact collection is not the fixed real model: '+cohort)
            items=value.get('requests')
            root=path.parent
        else:
            require(value.get('model_revision')==REVISION, 'Native model revision changed: '+cohort)
            items=value.get('traces')
            root=path.parent if cohort=='prior_validation80' else (FINE/'native_capture/test/collection/validation')
        require(value.get('request_count')==count, 'Wrong collection request_count: '+cohort)
        result[cohort]={'path':str(path.resolve()), 'sha256':manifest_sha, 'root':str(root.resolve()),
                        'format':kind, 'doc':value, 'items':_by_id(items,count,cohort)}
    return result


def _validated_input(row):
    for field in ('id','category','document_group','text_sha256','normalized_text_sha256','input_ids_sha256'):
        require(isinstance(row.get(field),str) and row[field], 'Missing input identity: '+field)
    require(row.get('category') in CATEGORIES and isinstance(row.get('prompt'),str), 'Invalid task input')
    require(row['text_sha256']==text_sha(row['prompt'])
            and row['normalized_text_sha256']==text_sha(normalize_text(row['prompt']))
            and row['input_ids_sha256']==input_ids_sha(row['input_ids']), 'Input text/token SHA differs')
    require(isinstance(row['input_ids'],list) and 1<=len(row['input_ids'])<=512
            and not row.get('truncated') and row.get('original_token_length')==len(row['input_ids']),
            'Input must be complete native token IDs with length <=512')


def assemble(plan, sources, bank_rows, *, expected_per_category=50,
             expected_counts=None, guard=lambda:None, validate_input=_validated_input):
    """Merge reviewed rows with actual bound trace metadata (no tensor parsing)."""
    plan=list(plan)
    expected_counts=expected_counts or {'oneahead80':80,'prior_validation80':80,'fine_test200':200,'fresh40':40}
    require(len(plan)==sum(expected_counts.values()), 'Reviewed plan has wrong total size')
    require(Counter(entry.get('cohort') for entry in plan)==Counter(expected_counts), 'Wrong cohort counts')
    require(Counter(entry['row']['category'] for entry in plan)==Counter({c:expected_per_category for c in CATEGORIES}),
            'Expected equal category quotas')
    internal=internal_identity_audit(plan)
    ids={entry['row']['id'] for entry in plan};groups={entry['row']['document_group'] for entry in plan}
    require(not any(row['request_id'] in ids or row['document_group'] in groups for row in bank_rows),
            'Evaluation overlaps the actual 2500-row coarse bank')
    formatted=[];included={name:set() for name in expected_counts}
    for pos, entry in enumerate(plan):
        guard()
        cohort,row=entry['cohort'],entry['row']
        require(cohort in sources, 'Missing scientific source cohort')
        validate_input(row)
        split='confirm_fresh40' if cohort=='fresh40' else 'explore_previously_used360'
        require(entry.get('analysis_split') == split, 'Incorrect exploration/confirmation classification')
        source=sources[cohort]; item=source['items'].get(row['id'])
        require(item is not None and row['id'] not in included[cohort], 'Missing or duplicated real trajectory')
        included[cohort].add(row['id'])
        require(item.get('category')==row['category'] and type(item.get('n_decode')) is int
                and 0<=item['n_decode']<=64, 'Trace category/decode identity differs')
        metadata_path=_inside(item['metadata_path'],source['root'])
        require(checked_sha(metadata_path,guard=guard)==item['metadata_sha256'], 'Request metadata SHA differs')
        metadata=read_json(metadata_path)
        require(metadata.get('passed') is True and metadata.get('actual_cuda') is True, 'Not a real native capture')
        for name in ('id','category','document_group','input_ids','source'):
            require(metadata.get(name)==row.get(name), 'Trace metadata differs from reviewed input: '+name)
        count=item['n_decode']
        require(metadata.get('n_decode')==count and isinstance(metadata.get('generated_token_ids'),list)
                and len(metadata['generated_token_ids'])==count+1
                and metadata.get('stop_reason') in ('eos','max_new_tokens'),
                'Generated tokens or natural stop reason differ')
        kind=source['format']
        record=dict(row)
        record.update({'analysis_split':split, 'cohort':cohort, 'trace_format':kind,
                       'collection_root':source['root'], 'n_decode':count,
                       'metadata_path':str(metadata_path), 'metadata_sha256':item['metadata_sha256'],
                       'source_collection_sha256':source['sha256'], 'input_row_sha256':digest(row),
                       'reviewed_order':pos})
        if kind in ('oneahead','new_compact'):
            require(metadata.get('kind')=='evaluation' and metadata.get('identity')==source['doc']['identity']
                    and metadata.get('row_sha256')==digest(row)
                    and metadata.get('cpu_BF16_reconstruction',{}).get('passed') is True
                    and metadata.get('native_route_argument_checks')==26*count,
                    'Compact capture identity or native reconstruction proof differs')
            packet=metadata.get('compact',{})
            relative=packet.get('path')
            require(isinstance(relative,str) and relative and not Path(relative).is_absolute(), 'Unsafe compact packet path')
            trace=_inside(Path(source['root'])/relative,source['root'])
            require(trace.stat().st_size==packet.get('stored_bytes') and
                    checked_sha(trace,guard=guard)==packet.get('sha256'), 'Compact packet SHA/size differs')
            record.update({'trace_path':str(trace),'trace_sha256':packet['sha256'],
                           'raw_sha256':packet.get('raw_sha256'), 'identity':metadata['identity'],
                           'row_sha256':metadata['row_sha256']})
        elif kind in ('coarse_validation','fine_test'):
            require(metadata.get('schema')=='deepseek-wildchat-native-bf16-v1'
                    and metadata.get('native_router_expert_arguments_equal') is True
                    and metadata.get('route_checks')==26*count and metadata.get('dense_layer0_stored') is True,
                    'Native expert/branch capture proof differs')
            trace=_inside(item['trace_path'],source['root'])
            require((Path(source['root'])/metadata['trace_path']).resolve()==trace
                    and metadata.get('trace_sha256')==item.get('trace_sha256')
                    and checked_sha(trace,guard=guard)==item['trace_sha256'], 'Native trace identity differs')
            record.update({'trace_path':str(trace),'trace_sha256':item['trace_sha256']})
            if kind=='fine_test':
                require(isinstance(item.get('storage'),dict) and item['storage']==metadata.get('storage')
                        and item['storage'].get('codec')=='gzip-safetensors-v1', 'Archived trace descriptor differs')
                record['storage']=item['storage']
        else:
            raise ValueError('Unknown trace format: '+str(kind))
        formatted.append(record)
    require(all(len(included[k])==expected_counts[k] for k in expected_counts), 'Source cohort is incomplete')
    require(all(formatted[i]['category']!=formatted[i-1]['category'] for i in range(1,len(formatted))),
            'Reviewed request order must alternate categories')
    return formatted,internal


def run(output, *, fresh=FRESH_MANIFEST, lease=None):
    output=Path(output).resolve()
    require(output.is_relative_to(ROOT.resolve()) and not output.exists(),
            'Manifest output must be new and inside the independent results root')
    guard=lambda:check_lease(lease)
    guard();started=time.monotonic()
    review_receipt=read_json(REVIEW_RECEIPT)
    require(review_receipt.get('passed') is True and checked_sha(PLAN,guard=guard)==review_receipt.get('plan_sha256')
            and checked_sha(REVIEW,guard=guard)==review_receipt.get('review_sha256'),
            'Reviewed 400 plan or input-only review receipt differs')
    review=read_json(REVIEW)
    require(review.get('finalized') is True and review.get('reviewed_before_generation_or_policy_results') is True,
            'The new input-only review is not complete')
    require(review.get('evaluation',{}).get('sha256')==checked_sha(REVIEWED,guard=guard),
            'Reviewed fresh input SHA differs')
    plan=read_rows(PLAN)
    reviewed=read_rows(REVIEWED)
    fresh_rows={entry['row']['id']:digest(entry['row']) for entry in plan if entry['cohort']=='fresh40'}
    require(fresh_rows=={row['id']:digest(row) for row in reviewed}
            and set(fresh_rows)==set(review['selected_ids']), 'Plan and fresh review inputs differ')
    source_hashes={str(PLAN):checked_sha(PLAN,guard=guard),str(REVIEW):checked_sha(REVIEW,guard=guard),
                   str(REVIEWED):checked_sha(REVIEWED,guard=guard),str(REVIEW_RECEIPT):checked_sha(REVIEW_RECEIPT,guard=guard),
                   str(MASTER):checked_sha(MASTER,guard=guard),str(BANK_INDEX):checked_sha(BANK_INDEX,guard=guard),
                   str(BANK_AUDIT):checked_sha(BANK_AUDIT,guard=guard)}
    bank,bank_audit=read_json(BANK_INDEX),read_json(BANK_AUDIT)
    require(bank.get('passed') is True and bank.get('selected_count')==2500
            and bank_audit.get('passed') is True and bank_audit.get('records')==2500
            and bank_audit.get('selection_index_sha256')==source_hashes[str(BANK_INDEX)],
            'The scientific 2500-row bank is not fully audited')
    master=read_rows(MASTER)
    build=[row for row in master if type(row.get('stage_rank')) is int and row['stage_rank']<=100]
    require(len(master)==1000 and Counter(row['category'] for row in build)==Counter({c:100 for c in CATEGORIES}),
            'Original coarse training scope differs')
    prior_isolation=isolation([entry['row'] for entry in plan],build)
    sources=load_collections(fresh=fresh,guard=guard)
    fresh_binding=sources['fresh40']['doc'].get('binding',{})
    require(fresh_binding.get('inputs',{}).get('sha256')==source_hashes[str(REVIEWED)]
            and fresh_binding.get('inputs',{}).get('review_sha256')==source_hashes[str(REVIEW)]
            and sources['fresh40']['doc'].get('prediction_or_performance_results') is False,
            'Fresh collection is not bound to the reviewed inputs or was not truth-only')
    rows,internal=assemble(plan,sources,bank['representatives'],guard=guard)
    sources_for_receipt={k:{x:v[x] for x in ('path','sha256','root','format')} for k,v in sources.items()}
    body={'passed':True,'schema':SCHEMA,'at':now(),'model_revision':REVISION,'request_count':len(rows),
          'requests':rows,'per_category':dict(Counter(row['category'] for row in rows)),
          'analysis_splits':dict(Counter(row['analysis_split'] for row in rows)),
          'cohorts':dict(Counter(row['cohort'] for row in rows)), 'internal_identity_audit':internal,
          'coarse800_isolation':prior_isolation,'sources':sources_for_receipt,'input_source_sha256':source_hashes,
          'capture_provenance':'All native records are from saved CUDA decode; no prefill or synthetic substitute.',
          'fresh_data_durability':'External packet paths must remain available; see fresh collection binding.',
          'selection_warning':'360 previously analyzed requests are exploratory; 40 newly reviewed requests form a fresh holdout only with a separately initialized stream.',
          'code_sha256':sha_file(__file__),'elapsed_seconds':time.monotonic()-started}
    body['identity']=digest(body)
    guard();output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',prefix='.manifest-',dir=output.parent,delete=False) as stream:
        temporary=Path(stream.name)
        try:
            import json
            json.dump(body,stream,ensure_ascii=False,sort_keys=True,allow_nan=False)
            stream.write('\n');stream.flush();os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        guard();os.link(temporary,output)
    finally:
        temporary.unlink(missing_ok=True)
    return body


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'request_manifest.json')
    parser.add_argument('--fresh-manifest',type=Path,default=FRESH_MANIFEST)
    parser.add_argument('--lease',type=Path,required=True)
    args=parser.parse_args();result=run(args.output,fresh=args.fresh_manifest,lease=args.lease)
    print({'passed':result['passed'],'request_count':result['request_count'],
           'cohorts':result['cohorts'],'analysis_splits':result['analysis_splits']},flush=True)


if __name__=='__main__':main()
