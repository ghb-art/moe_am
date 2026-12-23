"""Bind five preselected true decode requests for a live cache comparison.

No model, CUDA, container or service is started here.  Sampling uses only the
sealed split, category, request ID and decode length, never a strategy result.
The caller owns request execution, resource admission and any output storage.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import random
import struct

from . import expert_trace_data as source

ROOT=Path('/opt/moe/data/results/deepseek_expert_cache_trace_v1')
MANIFEST=source.MANIFEST
SPLIT=ROOT/'split.json'
ROUTES=ROOT/'native_routes.jsonl.gz'
SPLIT_SHA256='3de40cf974d1c0f8a84bf790197e80da2b1e620c1faf389c7233d524aee930cf'
ROUTES_SHA256='3f24ade8e65c49e36e16afbe4353b2fd6f3ccdd8d903148e638cb987bc0ac37b'
SEED=17
COUNT=5
STEPS=64


def require(condition,message):
    if not condition:raise ValueError(message)


def select_confirm(split, *, seed=SEED, count=COUNT, steps=STEPS):
    """Five distinct classes, then one sorted-ID 64-step request per class."""
    require(type(seed) is int and type(count) is int and 0<count<=len(source.CATEGORIES)
            and type(steps) is int and steps>=0,'Invalid selection configuration')
    train,confirm=split.get('train'),split.get('confirm')
    require(isinstance(train,list) and len(train)==288 and isinstance(confirm,list) and len(confirm)==40,
            'The sealed 288/40 train/confirm split is required')
    for rows in (train,confirm):
        for key in ('request_id','document_group'):
            values=[r.get(key) for r in rows]
            require(all(isinstance(x,str) and x for x in values) and len(values)==len(set(values)),
                    'Missing or duplicate split '+key)
    require(not {x['request_id'] for x in train}&{x['request_id'] for x in confirm}
            and not {x['document_group'] for x in train}&{x['document_group'] for x in confirm},
            'Training and confirmation IDs/groups overlap')
    cats=sorted({r.get('category') for r in confirm})
    require(set(cats)==source.CATEGORIES,'Confirmation categories differ')
    rng=random.Random(seed);chosen=[]
    for category in rng.sample(cats,count):
        candidates=sorted((r for r in confirm if r['category']==category and r['n_decode']==steps),
                          key=lambda r:r['request_id'])
        require(bool(candidates),'No confirmation candidate with the required decode length: '+category)
        chosen.append(rng.choice(candidates))
    return chosen


def _next_tokens(path,n):
    """Read next-token IDs from the small prefix, without materializing a/m."""
    path=Path(path);opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rb') as f:
        prefix=f.read(8);require(len(prefix)==8,'Truncated trace header')
        length=struct.unpack('<Q',prefix)[0]
        require(2<=length<=source.MAX_HEADER,'Invalid trace header length')
        value=f.read(length);require(len(value)==length,'Truncated trace header')
        header=json.loads(value);begin,end=source._array_info(header,'next_token_ids',[n])
        f.seek(8+length+begin);raw=f.read(end-begin)
        require(len(raw)==end-begin,'Truncated next-token IDs')
    return [item[0] for item in struct.iter_unpack('<q',raw)]


def bind_record(row, thin, metadata, raw, next_tokens):
    """Check real IDs, full route and observed generation independently of timing."""
    require(all(thin.get(k)==row.get(k) for k in
            ('category','document_group','analysis_split','n_decode','trace_sha256','metadata_sha256'))
            and thin.get('id')==row.get('id') and thin.get('model_revision')==source.REVISION,
            'Thin record source identity differs')
    require(metadata.get('id')==row['id'] and metadata.get('document_group')==row['document_group']
            and metadata.get('category')==row['category'] and metadata.get('n_decode')==row['n_decode']
            and metadata.get('input_ids')==row['input_ids'] and metadata.get('passed') is True,
            'Generation metadata does not match sealed input')
    prompt=row.get('prompt');require(isinstance(prompt,str) and prompt.strip(),'Missing full text input')
    n=row['n_decode']; generated=metadata.get('generated_token_ids');stop=metadata.get('stop_reason')
    require(isinstance(generated,list) and len(generated)==n+1 and
            all(type(x) is int and x>=0 for x in generated) and isinstance(stop,str) and stop,
            'Invalid generation tokens or stop reason')
    require(all(thin.get(k)==raw.get(k) for k in ('decode_steps','input_token_ids','expert_ids'))
            and thin['decode_steps']==list(range(n)) and thin['input_token_ids']==generated[:-1]
            and next_tokens==generated[1:], 'Native trajectory differs from generation')
    return {'id':row['id'],'category':row['category'],'document_group':row['document_group'],
            'prompt':prompt,'input_ids':list(row['input_ids']), 'n_decode':n,
            'generated_token_ids':list(generated),'stop_reason':stop,
            'decode_steps':list(thin['decode_steps']),'input_token_ids':list(thin['input_token_ids']),
            'native_expert_ids':thin['expert_ids'], 'trace_path':row['trace_path'],
            'trace_sha256':row['trace_sha256'],'metadata_path':row['metadata_path'],
            'metadata_sha256':row['metadata_sha256']}


def load(*, guard=lambda:None, rate=source.HASH_RATE_BYTES_PER_SECOND):
    """Verify the three sealed files and return five native-request bindings."""
    guard();rows=source.load_manifest(guard=guard)
    require(source.stable_hash(SPLIT,guard=guard,rate=rate)==SPLIT_SHA256,'Sealed split SHA changed')
    require(source.stable_hash(ROUTES,guard=guard,rate=rate)==ROUTES_SHA256,'Sealed thin routes SHA changed')
    split=json.loads(SPLIT.read_text(encoding='utf-8'))
    require(split.get('route_sha256')==ROUTES_SHA256 and
            split.get('route_manifest_sha256')==source.MANIFEST_SHA256,'Split source binding differs')
    selected=select_confirm(split);by_id={r['id']:r for r in rows}
    require(len(by_id)==len(rows),'Manifest request IDs duplicated')
    selected_ids={r['request_id'] for r in selected};thin={}
    with gzip.open(ROUTES,'rt',encoding='utf-8') as f:
        for line in f:
            guard();item=json.loads(line);rid=item['id']
            if rid in selected_ids:
                require(rid not in thin,'Duplicate selected thin route');thin[rid]=item
    require(set(thin)==selected_ids,'A selected thin route is missing')
    results=[]
    for item in selected:
        row=by_id[item['request_id']]
        require(row['analysis_split']=='confirm_fresh40' and all(
                row[k]==item[k] for k in ('category','document_group','n_decode')),
                'Selected request differs from source manifest')
        raw=source.extract_record(row,guard=guard,rate=rate)
        path=source._source(row['metadata_path'],row['collection_root'])
        metadata=json.loads(path.read_text(encoding='utf-8'))
        trace=source._source(row['trace_path'],row['collection_root'])
        before=trace.stat();next_tokens=_next_tokens(trace,row['n_decode']);after=trace.stat()
        require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==
                (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),
                'Trace changed while reading next tokens')
        results.append(bind_record(row,thin[row['id']],metadata,raw,next_tokens))
    identity={'model_revision':source.REVISION,'manifest_sha256':source.MANIFEST_SHA256,
              'split_sha256':SPLIT_SHA256,'routes_sha256':ROUTES_SHA256,
              'seed':SEED,'sample_count':COUNT,'required_decode_steps':STEPS,
              'selection':'sample five sorted category names, then one sorted-ID 64-step request per category',
              'selected_ids':[r['id'] for r in results],
              'training_group_isolation':True,'uses_quality_or_timing_results':False}
    return results,identity
