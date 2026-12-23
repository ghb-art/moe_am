"""Independent GSM8K >64-token / C4 256-token sampling for history v2."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from . import history_data as prior
from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from .spec import DATASETS

PROTOCOL='deepseek-history-prediction-gsm8k50-c4-200-v2'
ORDER=('gsm8k','c4')
COUNTS={'gsm8k':50,'c4':200}
PREVIOUS_ROOT=prior.RESULTS_ROOT/'deepseek_history_prediction_v1'


def accept_gsm(state,text,source,request_id,tokenizer,number,lease_path):
    """Screen complete encoded question strictly longer than 64; never truncate."""
    check_lease(lease_path)
    counts=state['counts'];counts['candidate_rows']+=1
    if not isinstance(text,str):raise ValueError('Source question is not text')
    if not text.strip():counts['empty_rows']+=1;return
    counts['nonempty_rows']+=1
    ids=list(tokenizer.encode(text,add_special_tokens=True,truncation=False))
    if not ids or any(type(x) is not int or x<0 for x in ids):raise ValueError('Invalid input token IDs')
    prior._observe_length(counts,len(ids))
    if len(ids)<=64:return
    counts['at_least_input_tokens']+=1
    request_id=str(request_id)
    if request_id in state['seen_ids']:
        counts['duplicate_source_ids']+=1;return
    state['seen_ids'].add(request_id)
    sha=prior._ids_sha(ids)
    if sha in state['seen_inputs']:
        counts['duplicate_truncated_input_ids']+=1;return
    state['seen_inputs'].add(sha);counts['eligible_after_dedup']+=1
    row={'id':request_id,'dataset':'gsm8k','input_ids':ids,'original_token_length':len(ids),
         'truncated_token_length':len(ids),'truncated':False,'text_sha256':prior._sha_text(text),
         'input_ids_sha256':sha,'source':source,'_text':text}
    if len(state['sample'])<number:state['sample'].append(row)
    else:
        slot=state['rng'].randrange(counts['eligible_after_dedup'])
        if slot<number:state['sample'][slot]=row


def accept_c4(state,text,source,request_id,tokenizer,excluded_ids,excluded_inputs,lease_path):
    """Apply the prior 256-token rule while excluding all v1 C4 requests."""
    check_lease(lease_path);c=state['counts'];c['candidate_rows']+=1
    if not isinstance(text,str):raise ValueError('Source document is not text')
    if not text.strip():c['empty_rows']+=1;return
    c['nonempty_rows']+=1
    ids=list(tokenizer.encode(text,add_special_tokens=True,truncation=False))
    if not ids or any(type(x) is not int or x<0 for x in ids):raise ValueError('Invalid input token IDs')
    prior._observe_length(c,len(ids))
    if len(ids)<256:return
    c['at_least_input_tokens']+=1;request_id=str(request_id);prefix=ids[:256];prefix_sha=prior._ids_sha(prefix)
    if request_id in excluded_ids:
        c['excluded_previous_source_ids']=c.get('excluded_previous_source_ids',0)+1;return
    if prefix_sha in excluded_inputs:
        c['excluded_previous_input_ids']=c.get('excluded_previous_input_ids',0)+1;return
    if request_id in state['seen_ids']:
        c['duplicate_source_ids']+=1;return
    state['seen_ids'].add(request_id)
    if prefix_sha in state['seen_inputs']:
        c['duplicate_truncated_input_ids']+=1;return
    state['seen_inputs'].add(prefix_sha);c['eligible_after_dedup']+=1
    row={'id':request_id,'dataset':'c4','input_ids':prefix,'original_token_length':len(ids),
         'truncated_token_length':256,'truncated':len(ids)>256,'text_sha256':prior._sha_text(text),
         'input_ids_sha256':prefix_sha,'source':source,'_text':text}
    if len(state['sample'])<COUNTS['c4']:state['sample'].append(row)
    else:
        slot=state['rng'].randrange(c['eligible_after_dedup'])
        if slot<COUNTS['c4']:state['sample'][slot]=row


def previous_c4(previous_root):
    root=Path(previous_root);path=root/'requests.jsonl';audit=read_json(root/'sampling_audit.json')
    sha=sha_file(path)
    if audit.get('passed') is not True or audit.get('requests_sha256')!=sha:
        raise ValueError('Prior input receipt or request SHA differs')
    rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    rows=[r for r in rows if r.get('dataset')=='c4']
    if (len(rows)!=32 or len({r.get('id') for r in rows})!=32
            or any(not isinstance(r.get('input_ids'),list) or len(r['input_ids'])!=256
                   or prior._ids_sha(r['input_ids'])!=r.get('input_ids_sha256') for r in rows)):
        raise ValueError('Prior C4 request identity or token hash differs')
    return ({r['id'] for r in rows},{r['input_ids_sha256'] for r in rows},sha)


def validate(record,dataset,config_sha):
    n=COUNTS[dataset];rows=record.get('rows');count=record.get('eligible_count')
    if (record.get('passed') is not True or record.get('dataset')!=dataset
            or record.get('configuration_sha256')!=config_sha or record.get('requested')!=n
            or type(count) is not int or count<n or not isinstance(rows,list) or len(rows)!=n
            or record.get('selected_ids')!=[r.get('id') for r in rows]
            or count!=record.get('counts',{}).get('eligible_after_dedup')):
        raise ValueError('Selected dataset receipt identity or sample count differs')
    if len({r['id'] for r in rows})!=n or len({r['input_ids_sha256'] for r in rows})!=n:
        raise ValueError('Selected request identities or input IDs repeat')
    for row in rows:
        ids=row.get('input_ids');original=row.get('original_token_length')
        if (row.get('dataset')!=dataset or not isinstance(row.get('id'),str)
                or not isinstance(ids,list) or any(type(x) is not int or x<0 for x in ids)
                or type(original) is not int or not isinstance(row.get('source'),dict)
                or prior._ids_sha(ids)!=row.get('input_ids_sha256')
                or row.get('truncated_token_length')!=len(ids)
                or not isinstance(row.get('document_group'),str) or not row['document_group']
                or row.get('group_id')!=row['document_group']):
            raise ValueError('Selected request IDs, group or token hash differs')
        if dataset=='gsm8k' and (len(ids)<=64 or original!=len(ids) or row.get('truncated') is not False):
            raise ValueError('GSM8K must use its complete question of >64 tokens')
        if dataset=='c4' and (len(ids)!=256 or original<256 or row.get('truncated') is not (original>256)):
            raise ValueError('C4 must use its first 256 original encoded tokens')


def summarize(dataset,state,config_sha):
    n=COUNTS[dataset];counts=dict(state['counts'])
    if counts['eligible_after_dedup']<n:
        raise ValueError(f'{dataset}: only {counts["eligible_after_dedup"]} qualifying unique inputs, require {n}')
    counts['length_mean']=counts['length_sum']/counts['nonempty_rows'] if counts['nonempty_rows'] else None
    rows=prior.assign_document_groups(sorted(state['sample'],key=lambda r:(r['source']['filename'],r['source']['row_index'],r['id'])))
    record={'passed':True,'dataset':dataset,'dataset_spec':DATASETS[dataset],'status':'eligible',
            'configuration_sha256':config_sha,'requested':n,'eligible_count':counts['eligible_after_dedup'],
            'selected_count':len(rows),'counts':counts,'source_files':state['source_files'],
            'selected_ids':[r['id'] for r in rows],'rows':rows,
            'sampling':'seed-17 reservoir Algorithm R over source-order qualifying unique encoded inputs',
            'grouping':'source URL or normalized text, word-level 5-gram Jaccard >=0.90, transitive'}
    validate(record,dataset,config_sha);return record


def read_checkpoint(path,config_sha,seed):
    if not path.exists():return prior._empty_state(seed),0
    wrapped=read_json(path);p=wrapped.get('payload')
    if (not isinstance(p,dict) or wrapped.get('sha256')!=digest(p) or p.get('protocol')!=PROTOCOL
            or p.get('configuration_sha256')!=config_sha or type(p.get('next_shard')) is not int
            or not 0<=p['next_shard']<=len(prior.legacy.C4_SHARDS)
            or [r['filename'] for r in p.get('source_files',[])]!=list(prior.legacy.C4_SHARDS[:p['next_shard']])):
        raise ValueError('C4 v2 checkpoint changed or has inconsistent shard position')
    state=prior._empty_state(seed);state.update(counts=p['counts'],seen_inputs=set(p['seen_inputs']),
        seen_ids=set(p['seen_ids']),sample=p['sample'],source_files=p['source_files'])
    if (len(state['seen_inputs'])!=state['counts']['eligible_after_dedup']
            or len(state['sample'])!=min(COUNTS['c4'],state['counts']['eligible_after_dedup'])):
        raise ValueError('C4 checkpoint reservoir size differs')
    state['rng'].setstate(prior._tuple_tree(p['rng_state']))
    return state,p['next_shard']


def write_checkpoint(path,state,config_sha,next_shard,lease_path,budget_root):
    check_lease(lease_path);p=prior._state_payload(state,config_sha,next_shard);p['protocol']=PROTOCOL
    data=(json.dumps({'payload':p,'sha256':digest(p)},ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode()
    prior._budget(budget_root,len(data)+(1<<20));prior._atomic_bytes(path,data);prior._budget(budget_root)


def prepare(output_dir,model_path=None,seed=17,lease_path=None,budget_root=prior.RESULTS_ROOT,previous_root=PREVIOUS_ROOT):
    if seed!=17:raise ValueError('Protocol seed is fixed to 17')
    root=Path(budget_root).resolve();output=Path(output_dir).resolve()
    if output.parent!=root or output.name!='deepseek_history_prediction_v2':
        raise ValueError('v2 inputs require the dedicated new experiment directory')
    model_path=Path(model_path or prior.MODEL['path']).resolve()
    if output.is_relative_to(model_path) or model_path.is_relative_to(output):raise ValueError('Output overlaps model assets')
    output.mkdir(parents=True,exist_ok=True);staging=output/'sampling_checkpoint';staging.mkdir(exist_ok=True)
    check_lease(lease_path);excluded_ids,excluded_inputs,previous_sha=previous_c4(previous_root)
    tokenizer,fingerprint=prior._tokenizer(model_path)
    config={'protocol':PROTOCOL,'model':prior.MODEL,'tokenizer':fingerprint,'seed':seed,
        'dataset_specs':{k:DATASETS[k] for k in ORDER},'requested':COUNTS,
        'gsm8k_rule':'full encoded input with special tokens, length >64, no truncation',
        'c4_rule':'length >=256, retain first 256 original input IDs',
        'c4_exclusion':'exclude all prior 32 C4 source IDs and encoded 256-token input IDs',
        'previous_c4_requests_sha256':previous_sha,
        'template':'{text}','special_tokens':'add_special_tokens=True',
        'source_sha256':sha_file(__file__),'shared_reader_sha256':sha_file(prior.__file__),
        'source_reader_sha256':sha_file(prior.legacy.__file__),
        'transformers_version':prior._version('transformers'),'tokenizers_version':prior._version('tokenizers'),
        'pyarrow_version':prior._version('pyarrow')}
    config_sha=digest(config);summaries={}
    for dataset in ORDER:
        check_lease(lease_path);done=staging/(dataset+'.complete.json')
        if done.is_file():
            wrap=read_json(done);record=wrap.get('payload')
            if not isinstance(record,dict) or wrap.get('sha256')!=digest(record):raise ValueError('Input receipt hash differs')
            validate(record,dataset,config_sha)
            if dataset=='c4' and any(r['id'] in excluded_ids or r['input_ids_sha256'] in excluded_inputs for r in record['rows']):
                raise ValueError('Reused C4 request overlaps prior C4 input')
            summaries[dataset]=record;continue
        state=prior._empty_state(seed)
        if dataset=='gsm8k':
            records,receipt=prior._task_records(dataset,lease_path);state['source_files'].append(receipt)
            for text,source,identity in records:accept_gsm(state,text,source,identity,tokenizer,COUNTS[dataset],lease_path)
        else:
            checkpoint=staging/'c4.checkpoint.json';state,start=read_checkpoint(checkpoint,config_sha,seed)
            for i in range(start,len(prior.legacy.C4_SHARDS)):
                check_lease(lease_path);prior._budget(root,256<<20)
                for text,source,identity in prior._iter_c4_shard(prior.legacy.C4_SHARDS[i],lease_path,state['source_files']):
                    accept_c4(state,text,source,identity,tokenizer,excluded_ids,excluded_inputs,lease_path)
                write_checkpoint(checkpoint,state,config_sha,i+1,lease_path,root)
                print(json.dumps({'phase':'v2_c4_shard','completed_shards':i+1,'eligible':state['counts']['eligible_after_dedup']}),flush=True)
        record=summarize(dataset,state,config_sha)
        if dataset=='c4' and any(r['id'] in excluded_ids or r['input_ids_sha256'] in excluded_inputs for r in record['rows']):
            raise ValueError('Selected C4 request overlaps prior C4 input')
        check_lease(lease_path);prior._budget(root,16<<20)
        atomic_json(done,{'payload':record,'sha256':digest(record)});summaries[dataset]=record
        if dataset=='c4':checkpoint.unlink(missing_ok=True)
        print(json.dumps({'phase':'v2_preflight_dataset_complete','dataset':dataset,'eligible_count':record['eligible_count'],
                          'selected_count':record['selected_count']}),flush=True)
    rows=[row for dataset in ORDER for row in summaries[dataset]['rows']]
    payload=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n' for r in rows).encode()
    path=output/'requests.jsonl';audit_path=output/'sampling_audit.json';check_lease(lease_path);prior._budget(root,len(payload)+(16<<20))
    if path.exists() and path.read_bytes()!=payload:raise ValueError('Existing request input differs')
    if not path.exists():prior._atomic_bytes(path,payload)
    audit={'passed':True,'created_at':now(),'configuration':config,'configuration_sha256':config_sha,'seed':seed,
        'selection_precedes_any_routing':True,'requests_path':str(path),'requests_sha256':hashlib.sha256(payload).hexdigest(),
        'request_count':len(rows),'datasets':{d:{k:v for k,v in summaries[d].items() if k!='rows'} for d in ORDER}}
    if audit_path.exists():
        previous=read_json(audit_path)
        for key in ('configuration_sha256','requests_sha256','request_count','datasets'):
            if previous.get(key)!=audit[key]:raise ValueError('Existing audit differs')
        audit=previous
    else:atomic_json(audit_path,audit)
    print(json.dumps({'phase':'v2_preflight_complete','request_count':len(rows),'requests_sha256':audit['requests_sha256']}),flush=True)
    return audit


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',required=True)
    p.add_argument('--model-path',default=prior.MODEL['path']);p.add_argument('--seed',type=int,default=17)
    p.add_argument('--lease-path');p.add_argument('--budget-root',default=str(prior.RESULTS_ROOT))
    p.add_argument('--previous-root',default=str(PREVIOUS_ROOT));args=p.parse_args()
    try:prepare(args.output_dir,args.model_path,args.seed,args.lease_path,args.budget_root,args.previous_root)
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
