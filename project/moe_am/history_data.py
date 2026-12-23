"""Pinned, resumable length preflight for DeepSeek history prediction."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import unicodedata
import urllib.parse

from . import prompts as legacy
from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from .spec import DATASETS, MODELS

DATASET_ORDER = ('c4', 'gsm8k', 'mbpp')
PREPARATION_ORDER = ('gsm8k', 'mbpp', 'c4')
MODEL = MODELS['deepseek']
RESULTS_ROOT = Path('/opt/moe/data/results')
RESULT_LIMIT = 16 << 30
DISK_RESERVE = 20 << 30
PROTOCOL = 'deepseek-history-prediction-long-input-v1'


def _sha_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _ids_sha(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _tokenizer(model_path):
    from transformers import AutoTokenizer
    path = Path(model_path).resolve()
    proof = read_json(path / '.moe_am_verified.json')
    if proof.get('repo') != MODEL['repo'] or proof.get('revision') != MODEL['revision']:
        raise ValueError('Tokenizer checkpoint has wrong official repository or revision')
    files = {}
    for name in legacy.TOKENIZER_FILES:
        file = path / name
        if file.is_file():
            record = proof.get('files', {}).get(name, {})
            value = sha_file(file)
            if record.get('sha256') != value or record.get('size') != file.stat().st_size:
                raise ValueError('Tokenizer metadata differs from official receipt: ' + name)
            files[name] = value
    if not {'config.json', 'tokenizer_config.json'} <= set(files) or not ({'tokenizer.json', 'tokenizer.model'} & set(files)):
        raise ValueError('Verified tokenizer metadata is incomplete')
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
    return tokenizer, {'path': str(path), 'repo': MODEL['repo'], 'revision': MODEL['revision'],
                       'class': type(tokenizer).__module__ + '.' + type(tokenizer).__name__,
                       'files_sha256': files, 'receipt_sha256': sha_file(path / '.moe_am_verified.json'),
                       'add_special_tokens': True, 'truncation': False}


def _empty_counts():
    return {'candidate_rows': 0, 'empty_rows': 0, 'nonempty_rows': 0,
            'at_least_input_tokens': 0, 'duplicate_source_ids': 0,
            'duplicate_truncated_input_ids': 0, 'eligible_after_dedup': 0,
            'length_sum': 0, 'length_min': None, 'length_max': None,
            'length_bins': {'0-127': 0, '128-255': 0, '256-511': 0,
                            '512-1023': 0, '1024-2047': 0, '2048+': 0}}


def _observe_length(counts, length):
    counts['length_sum'] += length
    counts['length_min'] = length if counts['length_min'] is None else min(counts['length_min'], length)
    counts['length_max'] = length if counts['length_max'] is None else max(counts['length_max'], length)
    label = ('0-127' if length < 128 else '128-255' if length < 256 else
             '256-511' if length < 512 else '512-1023' if length < 1024 else
             '1024-2047' if length < 2048 else '2048+')
    counts['length_bins'][label] += 1


def _empty_state(seed):
    return {'counts': _empty_counts(), 'seen_inputs': set(), 'seen_ids': set(),
            'sample': [], 'rng': random.Random(seed), 'source_files': []}


def _accept(state, text, source, request_id, dataset, tokenizer, number, input_tokens, lease_path):
    check_lease(lease_path)
    c = state['counts']; c['candidate_rows'] += 1
    if not isinstance(text, str):
        raise ValueError('Source text must be a string')
    if not text.strip():
        c['empty_rows'] += 1
        return
    c['nonempty_rows'] += 1
    ids = list(tokenizer.encode(text, add_special_tokens=True, truncation=False))
    if not ids or any(not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in ids):
        raise ValueError('Tokenizer produced invalid token IDs')
    _observe_length(c, len(ids))
    if len(ids) < input_tokens:
        return
    c['at_least_input_tokens'] += 1
    request_id = str(request_id)
    if request_id in state['seen_ids']:
        c['duplicate_source_ids'] += 1
        return
    state['seen_ids'].add(request_id)
    prefix = ids[:input_tokens]
    input_hash = _ids_sha(prefix)
    if input_hash in state['seen_inputs']:
        c['duplicate_truncated_input_ids'] += 1
        return
    state['seen_inputs'].add(input_hash)
    c['eligible_after_dedup'] += 1
    item = {'id': request_id, 'dataset': dataset, 'input_ids': prefix,
            'original_token_length': len(ids), 'truncated_token_length': len(prefix),
            'text_sha256': _sha_text(text), 'input_ids_sha256': input_hash,
            'truncated': len(ids) > input_tokens, 'source': source, '_text': text}
    if len(state['sample']) < number:
        state['sample'].append(item)
    else:
        slot = state['rng'].randrange(c['eligible_after_dedup'])
        if slot < number:
            state['sample'][slot] = item


def _normal_text(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def _url_key(url):
    if not isinstance(url, str) or not url.strip():
        return None
    try:
        value = urllib.parse.urlsplit(url.strip())
        if value.scheme.casefold() not in ('http', 'https') or not value.hostname:
            return None
        host = value.hostname.casefold()
        if value.port is not None:
            host += ':' + str(value.port)
        return urllib.parse.urlunsplit((value.scheme.casefold(), host, value.path or '/', value.query, ''))
    except ValueError:
        return None


def _word_shingles(text):
    words = re.findall(r'\w+', _normal_text(text), flags=re.UNICODE)
    return {tuple(words[i:i+5]) for i in range(max(0, len(words)-4))}


def assign_document_groups(sample):
    """Connected groups over selected source texts; no model output is read."""
    count = len(sample); parent = list(range(count))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(x, y):
        a, b = find(x), find(y)
        if a != b:
            parent[max(a,b)] = min(a,b)
    normalized = [_normal_text(row['_text']) for row in sample]
    shingles = [_word_shingles(row['_text']) for row in sample]
    urls = [_url_key(row['source'].get('url')) if row['dataset'] == 'c4' else None for row in sample]
    for i in range(count):
        for j in range(i):
            if (normalized[i] == normalized[j] or (urls[i] is not None and urls[i] == urls[j])
                    or (shingles[i] and shingles[j]
                        and len(shingles[i] & shingles[j]) / len(shingles[i] | shingles[j]) >= .90)):
                union(i,j)
    groups = {}
    for i,row in enumerate(sample):
        groups.setdefault(find(i), []).append(row['id'])
    names = {key: 'docgroup-' + hashlib.sha256(json.dumps(sorted(ids), ensure_ascii=False,
               separators=(',', ':')).encode()).hexdigest()[:24] for key,ids in groups.items()}
    result=[]
    for i,row in enumerate(sample):
        item = {k:v for k,v in row.items() if k != '_text'}
        item['document_group'] = names[find(i)]
        item['group_id'] = item['document_group']
        result.append(item)
    return result


def _iter_c4_shard(filename, lease_path, receipts):
    spec = DATASETS['c4']; url = legacy._source_url(spec, filename); rows = 0
    with legacy._open_url(url) as response:
        raw = legacy.RateLimitedReader(response, lease_path)
        with io.TextIOWrapper(gzip.GzipFile(fileobj=io.BufferedReader(raw)), encoding='utf-8') as stream:
            for row_index,line in enumerate(stream):
                if not line.strip():
                    raise ValueError('Empty C4 source record')
                record = json.loads(line)
                text = record.get('text')
                if not isinstance(text,str):
                    raise ValueError('C4 source record has no text')
                rows += 1
                source = {'filename': filename, 'row_index': row_index,
                          'original_id':f'{Path(filename).name}:{row_index}', 'url': record.get('url'),
                          'timestamp': record.get('timestamp'), 'input_field': 'text'}
                yield text, source, f"c4:en:validation:{Path(filename).name}:{row_index}"
        receipts.append({'filename':filename, 'url':url, 'rows':rows,
                         'compressed_bytes':raw.bytes_read, 'compressed_sha256':raw.hasher.hexdigest()})


def _state_payload(state, config_sha, next_shard):
    return {'protocol': PROTOCOL, 'configuration_sha256': config_sha, 'next_shard': next_shard,
            'counts': state['counts'], 'seen_inputs': sorted(state['seen_inputs']),
            'seen_ids': sorted(state['seen_ids']), 'sample': state['sample'],
            'rng_state': state['rng'].getstate(), 'source_files': state['source_files']}


def _tuple_tree(value):
    return tuple(_tuple_tree(x) for x in value) if isinstance(value, list) else value


def _read_checkpoint(path, config_sha, seed, number):
    state = _empty_state(seed)
    if not path.exists():
        return state, 0
    wrapped = read_json(path); payload = wrapped.get('payload')
    if not isinstance(payload,dict) or wrapped.get('sha256') != digest(payload):
        raise ValueError('C4 checkpoint hash mismatch')
    next_shard = payload.get('next_shard')
    if (payload.get('protocol') != PROTOCOL or payload.get('configuration_sha256') != config_sha
            or type(next_shard) is not int or not 0 <= next_shard <= len(legacy.C4_SHARDS)
            or len(payload.get('source_files',[])) != next_shard):
        raise ValueError('C4 checkpoint identity or shard position differs')
    if [r['filename'] for r in payload['source_files']] != list(legacy.C4_SHARDS[:next_shard]):
        raise ValueError('C4 checkpoint source order differs')
    state.update(counts=payload['counts'], seen_inputs=set(payload['seen_inputs']),
                 seen_ids=set(payload['seen_ids']), sample=payload['sample'], source_files=payload['source_files'])
    if (len(state['seen_inputs']) != state['counts']['eligible_after_dedup']
            or len(state['sample']) != min(number,state['counts']['eligible_after_dedup'])):
        raise ValueError('C4 checkpoint seen-input or reservoir count differs')
    state['rng'].setstate(_tuple_tree(payload['rng_state']))
    return state, next_shard


def _write_checkpoint(path, state, config_sha, next_shard, lease_path, budget_root):
    check_lease(lease_path)
    payload = _state_payload(state, config_sha, next_shard)
    wrapped = {'payload':payload, 'sha256':digest(payload)}
    encoded = (json.dumps(wrapped, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
    _budget(budget_root,len(encoded)+(1 << 20))
    _atomic_bytes(path,encoded)
    _budget(budget_root)


def _task_records(dataset, lease_path):
    rows, receipt = legacy._task_source_rows(dataset, lease_path)
    field = 'question' if dataset == 'gsm8k' else 'text'
    filename = DATASETS[dataset]['config'] + '/test-00000-of-00001.parquet'
    def records():
        for row_index,row in enumerate(rows):
            task_id = row_index if dataset == 'gsm8k' else row.get('task_id')
            if task_id is None:
                raise ValueError('Task source row has no original ID')
            source = {'filename':filename, 'row_index':row_index, 'original_id':task_id, 'input_field':field}
            yield row.get(field), source, f'{dataset}:test:{task_id}'
    return records(), receipt


def _summary(dataset, state, number, input_tokens, config_sha):
    c = dict(state['counts'])
    c['length_mean'] = c['length_sum'] / c['nonempty_rows'] if c['nonempty_rows'] else None
    eligible = c['eligible_after_dedup'] >= number
    # Reservoir entries are emitted in stable source order after unbiased sampling.
    sample = sorted(state['sample'], key=lambda x:(x['source']['filename'],x['source']['row_index'],x['id']))
    rows = assign_document_groups(sample) if eligible else []
    return {'passed':True, 'dataset':dataset, 'dataset_spec':DATASETS[dataset],
            'status':'eligible' if eligible else 'insufficient_length',
            'configuration_sha256':config_sha, 'requested':number, 'input_tokens':input_tokens,
            'counts':c, 'eligible_count':c['eligible_after_dedup'], 'selected_count':len(rows),
            'source_files':state['source_files'], 'selected_ids':[r['id'] for r in rows],
            'available_ids_when_insufficient':[r['id'] for r in sample] if not eligible else [],
            'rows':rows, 'sampling':'Algorithm R over source-order qualifying distinct input IDs',
            'grouping':'NFKC/casefold/whitespace-normalized text; C4 canonical URL; word 5-gram Jaccard >= 0.90, transitive'}


def _validate_summary(record, dataset, number, input_tokens, config_sha):
    if (record.get('dataset') != dataset or record.get('dataset_spec') != DATASETS[dataset]
            or record.get('passed') is not True or record.get('configuration_sha256') != config_sha
            or record.get('requested') != number or record.get('input_tokens') != input_tokens):
        raise ValueError('Committed dataset preflight identity differs')
    eligible=record.get('eligible_count');rows=record.get('rows')
    if type(eligible) is not int or eligible < 0 or eligible != record.get('counts',{}).get('eligible_after_dedup'):
        raise ValueError('Committed eligible count differs')
    status='eligible' if eligible >= number else 'insufficient_length'
    expected=number if status=='eligible' else 0
    if (record.get('status') != status or not isinstance(rows,list) or len(rows) != expected
            or record.get('selected_count') != expected or record.get('selected_ids') != [r.get('id') for r in rows]):
        raise ValueError('Committed selection does not match length eligibility')
    if len({r.get('id') for r in rows}) != expected or len({r.get('input_ids_sha256') for r in rows}) != expected:
        raise ValueError('Committed selection repeats an ID or token prefix')
    for row in rows:
        ids=row.get('input_ids');length=row.get('original_token_length')
        if (row.get('dataset') != dataset or not isinstance(row.get('id'),str)
                or not isinstance(ids,list) or len(ids)!=input_tokens
                or any(type(x) is not int or x < 0 for x in ids)
                or row.get('input_ids_sha256')!=_ids_sha(ids) or type(length) is not int or length<input_tokens
                or row.get('truncated_token_length')!=input_tokens or row.get('truncated') is not (length>input_tokens)
                or not isinstance(row.get('document_group'),str) or not row['document_group']
                or row.get('group_id')!=row['document_group'] or not isinstance(row.get('source'),dict)
                or not re.fullmatch('[0-9a-f]{64}',row.get('text_sha256',''))):
            raise ValueError('Committed request identity, token IDs or source group is invalid')


def _budget(root, additional=0):
    root=Path(root)
    used=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    if used+additional > RESULT_LIMIT or shutil.disk_usage(root).free < DISK_RESERVE+additional:
        raise RuntimeError('Global 16 GiB result budget or 20 GiB disk reserve reached')


def _atomic_bytes(path, payload):
    path = Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name, dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:
            stream.write(payload);stream.flush();os.fsync(stream.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def prepare_all(output_dir, model_path=None, num_requests=32, seed=17, input_tokens=256,
                lease_path=None, budget_root=RESULTS_ROOT):
    if num_requests < 1 or input_tokens < 1 or type(seed) is not int:
        raise ValueError('Request count, seed or input token limit is invalid')
    output=Path(output_dir).resolve(); budget_root=Path(budget_root).resolve()
    if output.parent != budget_root or output.name in ('run_20261028_v1','run_qwen3_20261029_v2'):
        raise ValueError('Preparation output must be a dedicated directory below the results budget root')
    model_path=Path(model_path or MODEL['path']).resolve()
    if output.is_relative_to(model_path) or model_path.is_relative_to(output):
        raise ValueError('Preparation output cannot overlap model assets')
    output.mkdir(parents=True, exist_ok=True);staging=output/'sampling_checkpoint';staging.mkdir(exist_ok=True)
    check_lease(lease_path)
    tokenizer,fingerprint=_tokenizer(model_path)
    config={'protocol':PROTOCOL, 'model':MODEL, 'tokenizer':fingerprint,
            'num_requests':num_requests, 'seed':seed, 'input_tokens':input_tokens,
            'template':'{text}', 'dataset_specs':DATASETS, 'special_tokens':'add_special_tokens=True',
            'sampling_source_sha256':sha_file(__file__), 'source_reader_sha256':sha_file(Path(legacy.__file__)),
            'transformers_version':_version('transformers'), 'tokenizers_version':_version('tokenizers'),
            'pyarrow_version':_version('pyarrow')}
    config_sha=digest(config);summaries={}
    for dataset in PREPARATION_ORDER:
        check_lease(lease_path)
        done=staging/(dataset+'.complete.json')
        if done.is_file():
            wrapped=read_json(done);record=wrapped.get('payload')
            if not isinstance(record,dict) or wrapped.get('sha256')!=digest(record) or record.get('configuration_sha256')!=config_sha or record.get('dataset')!=dataset:
                raise ValueError('Committed preflight task changed identity or hash: '+dataset)
            _validate_summary(record,dataset,num_requests,input_tokens,config_sha)
            summaries[dataset]=record
            if dataset == 'c4':(staging/'c4.checkpoint.json').unlink(missing_ok=True)
            print(json.dumps({'phase':'history_preflight_reused','dataset':dataset,'status':record['status'],
                              'eligible':record['counts']['eligible_after_dedup']}),flush=True)
            continue
        if dataset == 'c4':
            checkpoint=staging/'c4.checkpoint.json'
            state,start=_read_checkpoint(checkpoint,config_sha,seed,num_requests)
            for i in range(start,len(legacy.C4_SHARDS)):
                check_lease(lease_path)
                _budget(budget_root, 256 << 20)
                filename=legacy.C4_SHARDS[i]
                for text,source,identity in _iter_c4_shard(filename,lease_path,state['source_files']):
                    _accept(state,text,source,identity,dataset,tokenizer,num_requests,input_tokens,lease_path)
                _write_checkpoint(checkpoint,state,config_sha,i+1,lease_path,budget_root)
                print(json.dumps({'phase':'history_preflight_c4_shard','completed_shards':i+1,
                                  'candidate_rows':state['counts']['candidate_rows'],
                                  'eligible':state['counts']['eligible_after_dedup']}),flush=True)
        else:
            state=_empty_state(seed);records,receipt=_task_records(dataset,lease_path)
            state['source_files'].append(receipt)
            for text,source,identity in records:
                _accept(state,text,source,identity,dataset,tokenizer,num_requests,input_tokens,lease_path)
        record=_summary(dataset,state,num_requests,input_tokens,config_sha)
        _validate_summary(record,dataset,num_requests,input_tokens,config_sha)
        check_lease(lease_path);_budget(budget_root, 16 << 20)
        atomic_json(done,{'payload':record,'sha256':digest(record)})
        summaries[dataset]=record
        if dataset=='c4':checkpoint.unlink(missing_ok=True)
        print(json.dumps({'phase':'history_preflight_dataset_complete','dataset':dataset,
                          'status':record['status'],'counts':record['counts'],
                          'selected_ids':record['selected_ids']}),flush=True)
    rows=[row for d in DATASET_ORDER for row in summaries[d]['rows']]
    payload=''.join(json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n' for row in rows).encode('utf-8')
    path=output/'requests.jsonl'; audit_path=output/'sampling_audit.json'
    if path.exists() and path.read_bytes()!=payload:
        raise ValueError('Existing requests JSONL differs from frozen preflight')
    check_lease(lease_path);_budget(budget_root,len(payload)+(16 << 20))
    if not path.exists():_atomic_bytes(path,payload)
    audit={'passed':True,'created_at':now(),'configuration':config,'configuration_sha256':config_sha,
           'seed':seed,'input_tokens':input_tokens,
           'template':'{text}','selection_precedes_any_routing':True,'requests_path':str(path),
           'requests_sha256':hashlib.sha256(payload).hexdigest(),'request_count':len(rows),
           'datasets':{d:{k:v for k,v in summaries[d].items() if k!='rows'} for d in DATASET_ORDER}}
    if audit_path.exists():
        existing=read_json(audit_path)
        for key in ('configuration_sha256','requests_sha256','request_count','datasets'):
            if existing.get(key)!=audit[key]:raise ValueError('Existing sampling audit differs')
        audit=existing
    else:atomic_json(audit_path,audit)
    print(json.dumps({'phase':'history_preflight_complete','requests_path':str(path),
                      'sampling_audit_path':str(audit_path),'request_count':len(rows),
                      'dataset_status':{d:summaries[d]['status'] for d in DATASET_ORDER}}),flush=True)
    return audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',required=True);parser.add_argument('--model-path',default=MODEL['path'])
    parser.add_argument('--num-requests',type=int,default=32);parser.add_argument('--seed',type=int,default=17)
    parser.add_argument('--input-tokens',type=int,default=256);parser.add_argument('--lease-path')
    parser.add_argument('--budget-root',default=str(RESULTS_ROOT))
    args=parser.parse_args()
    try:
        prepare_all(args.output_dir,args.model_path,args.num_requests,args.seed,args.input_tokens,
                    args.lease_path,args.budget_root)
    except BusinessBusy:
        raise SystemExit(75)


if __name__=='__main__':main()
