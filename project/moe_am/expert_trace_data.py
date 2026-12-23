"""Extract verified native DeepSeek decode routes without loading a/m.

Inputs are the already sealed 400-request WildChat manifest and its original
trace files. Output is a bounded, per-request JSONL.gz with *only* native
decode steps, consumed token IDs and expert IDs. There are no prefill routes,
predicted experts or transfer timestamps in this data. No model, NumPy,
PyTorch, CUDA, network, or platform service is touched.

The CLI requires an externally managed CPU resource lease; importing or
calling validation helpers does not create a process or run an experiment.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time

from .common import check_lease

MANIFEST = Path('/opt/moe/data/results/deepseek_coarse2500_fifo500_v1/request_manifest.json')
MANIFEST_SHA256 = 'f7f1cac32d4213b309a4f15e35b85b054000045b50d8eea4d68a6abf962390dc'
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
OUTPUT_ROOT = Path('/opt/moe/data/results/deepseek_expert_cache_trace_v1')
CATEGORIES = frozenset(('chat','code','knowledge','math','planning','summary','translation','writing'))
FORMATS = frozenset(('coarse_validation','fine_test','new_compact','oneahead'))
MAX_HEADER = 1 << 20
MAX_ROUTE_DATA = 128 << 10
MAX_OUTPUT = 24 << 20
MIN_FREE = 20 << 30
HASH_RATE_BYTES_PER_SECOND = 96 << 20


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stable_hash(path, *, guard=lambda:None, rate=HASH_RATE_BYTES_PER_SECOND):
    """Hash a nonsymlink regular file, checking identity and bounding read rate."""
    path=Path(path)
    require(not path.is_symlink() and path.is_file(), 'Missing or symlinked source: '+str(path))
    before=path.stat(); started=time.monotonic(); total=0; h=hashlib.sha256()
    with path.open('rb') as stream:
        while True:
            guard(); data=stream.read(1 << 20)
            if not data:break
            h.update(data);total+=len(data)
            if rate:
                remaining=total/rate-(time.monotonic()-started)
                if remaining>0:time.sleep(remaining)
    after=path.stat();guard()
    require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==
            (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),
            'Source changed during read: '+str(path))
    return h.hexdigest()


def validate_manifest(document, *, expected_count=400, per_category=50):
    require(document.get('schema')=='wildchat-400-real-trace-manifest-v1'
            and document.get('passed') is True and document.get('model_revision')==REVISION,
            'Unverified manifest, schema or model revision')
    require(document.get('internal_identity_audit',{}).get('passed') is True,
            'The source identity/group audit did not pass')
    rows=document.get('requests')
    require(isinstance(rows,list) and len(rows)==expected_count
            and document.get('request_count')==expected_count,'Wrong manifest request count')
    require(Counter(r.get('category') for r in rows)=={c:per_category for c in CATEGORIES},
            'Category count or labels changed')
    for key in ('id','document_group','input_ids_sha256','normalized_text_sha256'):
        values=[r.get(key) for r in rows]
        require(all(isinstance(x,str) and x for x in values) and len(set(values))==len(values),
                'Missing or duplicate '+key)
    require(all(r.get('trace_format') in FORMATS and
                r.get('analysis_split') in ('explore_previously_used360','confirm_fresh40')
                for r in rows),'Invalid source format or split')
    return rows


def load_manifest(path=MANIFEST, *, guard=lambda:None):
    path=Path(path)
    require(path.resolve()==MANIFEST.resolve() and stable_hash(path,guard=guard)==MANIFEST_SHA256,
            'The sealed original 400-request manifest changed')
    return validate_manifest(json.loads(path.read_text(encoding='utf-8')))


def _source(path, root):
    root=Path(root).resolve(strict=True);path=Path(os.path.abspath(path))
    require(path.is_relative_to(root) and not path.is_symlink() and path.is_file(),
            'Missing source or source escapes collection root')
    current=path.parent
    while current!=root:
        require(current!=current.parent and not current.is_symlink(), 'Symlinked source ancestor')
        current=current.parent
    resolved=path.resolve(strict=True)
    require(resolved.is_relative_to(root), 'Source resolves outside collection root')
    return resolved


def _array_info(header,name,shape):
    value=header.get(name)
    require(isinstance(value,dict) and value.get('dtype')=='I64' and value.get('shape')==shape,
            'Unexpected safetensors dtype or shape: '+name)
    offsets=value.get('data_offsets')
    require(isinstance(offsets,list) and len(offsets)==2 and all(type(x) is int for x in offsets)
            and 0<=offsets[0]<=offsets[1]<=MAX_ROUTE_DATA, 'Invalid tensor bounds: '+name)
    size=8
    for n in shape:size*=n
    require(offsets[1]-offsets[0]==size, 'Invalid tensor byte count: '+name)
    return offsets


def read_routes(path, n_decode):
    """Request only the small I64 prefix; do not load a/m tensors into memory.

    A gzip decoder can internally buffer bytes beyond the requested prefix.
    """
    require(type(n_decode) is int and 0<=n_decode<=64, 'Invalid decode length')
    path=Path(path);opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rb') as f:
        prefix=f.read(8);require(len(prefix)==8,'Truncated safetensors prefix')
        n=struct.unpack('<Q',prefix)[0];require(2<=n<=MAX_HEADER,'Invalid safetensors header length')
        raw=f.read(n);require(len(raw)==n,'Truncated safetensors header')
        header=json.loads(raw)
        require(isinstance(header,dict),'Invalid safetensors header')
        entries={name:_array_info(header,name,shape) for name,shape in (
            ('decode_steps',[n_decode]),('input_token_ids',[n_decode]),
            ('expert_ids',[n_decode,26,6]))}
        occupied=sorted((a,b,name) for name,(a,b) in entries.items() if a!=b)
        require(all(occupied[i][1]<=occupied[i+1][0] for i in range(len(occupied)-1)),
                'Required tensors overlap')
        values={}
        for name,(start,end) in sorted(entries.items(),key=lambda item:item[1][0]):
            f.seek(8+n+start);data=f.read(end-start)
            require(len(data)==end-start,'Truncated tensor payload: '+name)
            values[name]=[x[0] for x in struct.iter_unpack('<q',data)]
    steps,tokens,flat=values['decode_steps'],values['input_token_ids'],values['expert_ids']
    require(steps==list(range(n_decode)), 'Decode steps missing, duplicated or out of order')
    require(all(x>=0 for x in tokens), 'Negative consumed token ID')
    routes=[]
    for t in range(n_decode):
        layers=[]
        for layer in range(26):
            start=(t*26+layer)*6;experts=flat[start:start+6]
            require(len(experts)==6 and len(set(experts))==6 and all(0<=x<64 for x in experts),
                    'Invalid native Top-6 experts')
            layers.append(experts)
        routes.append(layers)
    return {'decode_steps':steps,'input_token_ids':tokens,'expert_ids':routes}


def extract_record(row, *, guard=lambda:None, rate=HASH_RATE_BYTES_PER_SECOND):
    """Verify a manifest row and retain only true native route observations."""
    root=row['collection_root'];trace=_source(row['trace_path'],root);metadata=_source(row['metadata_path'],root)
    meta_before=metadata.stat()
    require(stable_hash(metadata,guard=guard,rate=rate)==row['metadata_sha256'], 'Metadata SHA mismatch')
    meta=json.loads(metadata.read_text(encoding='utf-8'))
    meta_after=metadata.stat()
    require((meta_before.st_dev,meta_before.st_ino,meta_before.st_size,meta_before.st_mtime_ns)==
            (meta_after.st_dev,meta_after.st_ino,meta_after.st_size,meta_after.st_mtime_ns),
            'Metadata changed after hashing')
    require(meta.get('passed') is True and meta.get('actual_cuda') is True and
            all(meta.get(k)==row[k] for k in ('id','category','document_group','n_decode')),
            'Native metadata does not match request')
    require(meta.get('input_ids')==row.get('input_ids'), 'Native inputs changed')
    n=row['n_decode'];kind=row['trace_format'];identity=meta.get('identity')
    if kind in ('coarse_validation','fine_test'):
        require(isinstance(identity,dict) and identity.get('binding',{}).get('model_revision')==REVISION
                and meta.get('route_checks')==26*n and meta.get('native_router_expert_arguments_equal') is True,
                'Unverified native expert route or model revision')
    else:
        require(identity==row.get('identity') and meta.get('native_route_argument_checks')==26*n
                and meta.get('axes',{}).get('expert_ids')==list(range(1,27)),
                'Unverified native route identity or physical layer mapping')
    before=trace.stat()
    require(stable_hash(trace,guard=guard,rate=rate)==row['trace_sha256'], 'Native trace SHA mismatch')
    guard();route=read_routes(trace,n);guard()
    after=trace.stat()
    require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==
            (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),
            'Native trace changed after hashing')
    return {'id':row['id'],'category':row['category'],'document_group':row['document_group'],
            'analysis_split':row['analysis_split'],'trace_format':kind,'n_decode':n,
            'trace_sha256':row['trace_sha256'],'metadata_sha256':row['metadata_sha256'],
            'model_revision':REVISION,'physical_layers':list(range(1,27)),**route}


def write_routes(rows, output, *, guard=lambda:None, rate=HASH_RATE_BYTES_PER_SECOND):
    """Atomically publish a bounded new file; never overwrite a previous artifact."""
    output=Path(output)
    require(output.suffix=='.gz' and not output.exists() and not output.is_symlink(),
            'Output must be a new .gz file')
    require(shutil.disk_usage(output.parent).free>=MIN_FREE+MAX_OUTPUT,
            'The 20 GiB disk reserve would be exceeded')
    fd,tmp=tempfile.mkstemp(prefix='.routes-',dir=output.parent); path=Path(tmp)
    try:
        with os.fdopen(fd,'wb') as raw:
            with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as zipped:
                for i,row in enumerate(rows):
                    guard();record=extract_record(row,guard=guard,rate=rate)
                    zipped.write((json.dumps(record,separators=(',',':'),ensure_ascii=False)+'\n').encode())
                    if i%10==9:print(json.dumps({'requests':i+1,'total':len(rows)}),flush=True)
                    require(raw.tell()<=MAX_OUTPUT,'Thin route data exceeds output allowance')
            raw.flush();os.fsync(raw.fileno())
        require(path.stat().st_size<=MAX_OUTPUT and shutil.disk_usage(output.parent).free>=MIN_FREE,
                'Output or disk reserve exceeded')
        guard();os.link(path,output)
    finally:path.unlink(missing_ok=True)
    return {'passed':True,'requests':len(rows),'compressed_bytes':output.stat().st_size,
            'sha256':stable_hash(output,guard=guard,rate=rate),'manifest_sha256':MANIFEST_SHA256,
            'includes_prefill':False,'includes_predictions':False,'model_revision':REVISION}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--lease',type=Path,required=True)
    args=parser.parse_args()
    root=OUTPUT_ROOT.resolve();output=args.output.resolve()
    require(output.parent==root and output.name=='native_routes.jsonl.gz', 'Output outside new experiment root')
    require(root.is_dir() and not OUTPUT_ROOT.is_symlink(), 'New output directory must be created by controller')
    guard=lambda:check_lease(args.lease)
    rows=load_manifest(guard=guard)
    print(json.dumps(write_routes(rows,output,guard=guard),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
