"""Read-only, CPU-only streaming validation for the 1000-row layer1 bank.

This module does not run a model or initialize CUDA. Its caller supplies the
resource lease and fixed, previously committed first-layer sidecars. Four
independent histories see the exact same original validation request order;
each FIFO retains only completed true Tokens across request boundaries.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import gzip
import hashlib
import io
import json
import os
import random
import re
import socket
import stat
import struct
import tempfile
from pathlib import Path

from .common import check_lease, digest, read_json, sha_file
from . import coarse1000_layer1_eval as core

STUDY_ROOT=Path('/opt/moe/data/results/deepseek_coarse1000_layer1_v1')
SOURCE_ROOT=Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1')
CATEGORIES=('knowledge','math','code','writing','summary','translation','planning','chat')
ARMS=('baseline_coarse_only','candidate_coarse_only','baseline_fifo64','candidate_fifo64')


def _need(value, message):
    if not value: raise ValueError(message)


def order_validation(items, *, seed=17):
    """One category per turn, fixed random order inside each category."""
    buckets=defaultdict(list)
    for row in items:
        _need(row.get('category') in CATEGORIES and row.get('id'), 'Invalid validation category/ID')
        buckets[row['category']].append(row)
    _need(Counter({k:len(v) for k,v in buckets.items()})==Counter({k:10 for k in CATEGORIES}),
          'Original validation requires ten requests from each category')
    _need(len({r['id'] for r in items})==80, 'Duplicate validation request ID')
    rng=random.Random(seed)
    for category in CATEGORIES:
        buckets[category].sort(key=lambda row:row['id']);rng.shuffle(buckets[category])
    return [buckets[category][i] for i in range(10) for category in CATEGORIES]


def _checked_file(path, expected, root, guard):
    guard();path=Path(path);root=Path(root).resolve(strict=True)
    _need(not path.is_symlink() and path.is_file() and path.resolve(strict=True).is_relative_to(root),
          'Input file is missing, symlinked, or outside its sealed root')
    _need(isinstance(expected,str) and len(expected)==64 and sha_file(path)==expected,
          'Input file SHA differs')
    return path


def read_sidecar(directory, request_id, identity, *, fields, guard=lambda:None):
    """Read the exact `commit_request` receipt/data pair and bound identity."""
    import torch
    from safetensors import safe_open
    directory=Path(directory)
    _need(not directory.is_symlink() and directory.resolve(strict=True).is_relative_to(STUDY_ROOT.resolve()),
          'Sidecar directory outside the independent study')
    _need(isinstance(identity,dict) and identity.get('model_revision')==core.REVISION,
          'A fixed sidecar identity including model revision is required')
    stem=hashlib.sha256(request_id.encode()).hexdigest()[:24]
    receipt_path=directory/(stem+'.json');data_path=directory/(stem+'.safetensors')
    _need(not receipt_path.is_symlink() and receipt_path.is_file(), 'Missing committed sidecar receipt')
    receipt=read_json(receipt_path)
    _need(receipt.get('passed') is True and receipt.get('request_id')==request_id
          and receipt.get('identity')==digest(identity)
          and receipt.get('path')==str(data_path) and set(fields).issubset(receipt.get('fields',[])),
          'Sidecar receipt identity or required fields differ')
    _checked_file(data_path,receipt.get('sha256'),directory,guard)
    _need(receipt.get('bytes')==data_path.stat().st_size, 'Sidecar length changed')
    with safe_open(str(data_path),framework='pt',device='cpu') as f:
        names=set(f.keys())
        _need(names==set(receipt['fields']) and set(fields).issubset(names), 'Sidecar tensor inventory differs')
        result={k:f.get_tensor(k) for k in fields}
    return result,receipt


def read_validation_trace(row, *, guard=lambda:None):
    """Verify native WildChat validation trace and metadata without decoding IDs."""
    from safetensors import safe_open
    rid=row['id']; root=SOURCE_ROOT/'collection/validation'
    path=_checked_file(row['trace_path'],row['trace_sha256'],root/'traces',guard)
    meta_path=_checked_file(row['metadata_path'],row['metadata_sha256'],root/'trace_metadata',guard)
    metadata=read_json(meta_path)
    _need(metadata.get('passed') is True and metadata.get('id')==rid
          and metadata.get('document_group')==row['document_group']
          and metadata.get('n_decode')==row['n_decode']
          and metadata.get('trace_sha256')==row['trace_sha256'], 'Validation metadata identity differs')
    names=('a','ffn','dense_m0','router_residual','expert_ids',
           'decode_steps','input_token_ids','next_token_ids','absolute_positions')
    with safe_open(str(path),framework='pt',device='cpu') as f:
        _need(set(names).issubset(f.keys()), 'Validation archive lacks required native fields')
        trace={name:f.get_tensor(name) for name in names}
    from .coarse1000_layer1_supplement import validate_coordinates
    validate_coordinates(trace,metadata,'wildchat_validation')
    return trace,metadata


@contextmanager
def embedding_table(model_path, expected_receipt_sha256, *, guard=lambda:None):
    """Use the fixed verified BF16 checkpoint table as a CPU read-only mmap."""
    import torch
    from safetensors import safe_open
    model_path=Path(model_path)
    _need(not model_path.is_symlink() and model_path.is_dir(), 'Expected fixed model directory')
    receipt_path=model_path/'.moe_am_verified.json'
    _need(not receipt_path.is_symlink() and receipt_path.is_file()
          and sha_file(receipt_path)==expected_receipt_sha256,'Model receipt SHA differs')
    receipt=read_json(receipt_path)
    _need(receipt.get('repo')=='deepseek-ai/DeepSeek-V2-Lite'
          and receipt.get('revision')==core.REVISION, 'Model revision differs')
    for name in ('config.json','model.safetensors.index.json'):
        _checked_file(model_path/name,receipt['files'][name]['sha256'],model_path,guard)
    config=read_json(model_path/'config.json');index=read_json(model_path/'model.safetensors.index.json')
    _need(config.get('hidden_size')==2048 and config.get('num_hidden_layers')==27
          and config.get('n_routed_experts')==64 and config.get('num_experts_per_tok')==6
          and config.get('first_k_dense_replace')==1,'Native model architecture differs')
    name=index.get('weight_map',{}).get('model.embed_tokens.weight')
    _need(isinstance(name,str) and Path(name).name==name,'Unsafe embedding shard')
    shard=model_path/name;proof=receipt['files'][name]
    _need(not shard.is_symlink() and shard.is_file() and shard.stat().st_size==proof.get('size')
          and shard.stat().st_mtime_ns==proof.get('mtime_ns'),'Embedding shard stat identity changed')
    guard()
    with safe_open(str(shard),framework='pt',device='cpu') as f:
        weight=f.get_tensor('model.embed_tokens.weight')
        _need(weight.dtype==torch.bfloat16 and tuple(weight.shape)==(config['vocab_size'],2048),
              'Checkpoint embedding dtype/shape differs')
        yield weight, {'model_receipt_sha256':expected_receipt_sha256,'embedding_shard':str(shard),
                       'embedding_shard_sha256':proof.get('sha256'),'storage':'CPU mmap; per-request gather'}


def validate_token_key_dictionary(tokens, keys):
    import torch
    _need(isinstance(tokens,torch.Tensor) and tokens.device.type=='cpu' and tokens.dtype==torch.int64
          and tokens.ndim==1 and isinstance(keys,torch.Tensor) and keys.device.type=='cpu'
          and keys.dtype==torch.float32 and tuple(keys.shape)==(len(tokens),64),
          'Token-key dictionary geometry/dtype mismatch')
    ids=tokens.tolist();_need(ids==sorted(set(ids)) and all(v>=0 for v in ids),
                              'Token-key dictionary must use sorted unique token IDs')
    _need(bool(torch.isfinite(keys).all()), 'Nonfinite token key dictionary')
    return {token:i for i,token in enumerate(ids)}


def _step_map(data, *, expected_steps=None):
    import torch
    steps,tokens=data['decode_steps'],data['input_token_ids']
    _need(steps.dtype==torch.int64 and tokens.dtype==torch.int64 and steps.ndim==1
          and tokens.shape==steps.shape and steps.device.type==tokens.device.type=='cpu',
          'Sidecar step/token tensor mismatch')
    values=steps.tolist();_need(values==sorted(set(values)) and all(0<=x<64 for x in values),
                                'Sidecar decode steps must be unique and sorted')
    if expected_steps is not None:
        _need(values==list(expected_steps), 'Sidecar missing or adds decode positions')
    return {int(step):i for i,step in enumerate(values)}


def build_supplement(coordinates, *, key_dir, key_identity, m0_dir, m0_identity,
                     token_ids, token_keys, guard=lambda:None):
    """Gather selected rows from verified per-request sidecars and token map."""
    import numpy as np
    import torch
    from safetensors import safe_open
    lookup=validate_token_key_dictionary(token_ids,token_keys)
    n=len(coordinates);_need(1<=n<=1000,'Invalid representative count')
    ka=np.empty((n,64),np.float32);ke=np.empty_like(ka)
    dense=np.empty((n,2048),np.uint16);flags=np.empty(n,np.uint8)
    groups=defaultdict(list)
    for i,row in enumerate(coordinates):groups[row['request_id']].append((i,row))
    for rid,entries in groups.items():
        guard();sample=entries[0][1]
        _need(all(x['trace_path']==sample['trace_path'] and x['trace_sha256']==sample['trace_sha256']
                  for _,x in entries),'One request cannot map to multiple source traces')
        original=_checked_file(sample['trace_path'],sample['trace_sha256'],SOURCE_ROOT/'collection/build/traces',guard)
        with safe_open(str(original),framework='pt',device='cpu') as f: true_ids=f.get_tensor('input_token_ids')
        key,_=read_sidecar(key_dir,rid,key_identity,
            fields=('keys_a1','flags_1','decode_steps','input_token_ids'),guard=guard)
        values,_=read_sidecar(m0_dir,rid,m0_identity,
            fields=('dense_m0','decode_steps','input_token_ids'),guard=guard)
        km=_step_map(key,expected_steps=range(len(true_ids)));vm=_step_map(values)
        _need(key['keys_a1'].dtype==torch.float32 and tuple(key['keys_a1'].shape)==(len(km),64)
              and key['flags_1'].dtype==torch.uint8 and tuple(key['flags_1'].shape)==(len(km),)
              and values['dense_m0'].dtype==torch.bfloat16 and tuple(values['dense_m0'].shape)==(len(vm),2048),
              'Supplement key/value geometry differs')
        _need(torch.equal(key['input_token_ids'],true_ids), 'Key sidecar input IDs differ from source')
        for out,row in entries:
            step=row['decode_step'];_need(step in km and step in vm,'Selected coordinate missing in sidecar')
            ki,vi=km[step],vm[step];token=int(true_ids[step])
            _need(int(values['input_token_ids'][vi])==token and token in lookup,
                  'Dense m0 or token dictionary identity differs')
            ka[out]=key['keys_a1'][ki].numpy();ke[out]=token_keys[lookup[token]].numpy()
            dense[out]=values['dense_m0'][vi].view(torch.uint16).numpy()
            flags[out]=int(key['flags_1'][ki])
    return dict(coordinates=tuple(coordinates),attention_values_axis=core.ATTENTION_VALUES,
                legacy_ffn_values_axis=tuple(range(1,27)),target_key_axis=core.TARGETS,
                keys_a1=ka,keys_e1=ke,dense_m0=dense,flags_1=flags)


def validation_supplement(row, trace, embedding, *, attention_a0, proof):
    """Combine one transient native a0 with the old trace and embedding mmap."""
    import torch
    count=int(row['n_decode']);a0=attention_a0
    _need(isinstance(proof,dict) and proof.get('request_id')==row['id']
          and proof.get('source_trace_sha256')==row['trace_sha256']
          and proof.get('model_revision')==core.REVISION and proof.get('native_checks_passed') is True,
          'Transient native a0 provenance differs')
    _need(isinstance(a0,torch.Tensor) and a0.device.type=='cpu' and a0.dtype==torch.bfloat16
          and tuple(a0.shape)==(count,2048), 'Validation a0 geometry/dtype differs')
    ids=trace['input_token_ids'];_need(bool(((ids>=0)&(ids<embedding.shape[0])).all()),'Invalid embedding Token ID')
    e=embedding.index_select(0,ids);z0=e+a0
    return dict(embedding=e,attention_a0=a0,dense_m0=trace['dense_m0'],residual_z0=z0,
                attention_a1=trace['a'][:,0].contiguous(),residual_z1=trace['router_residual'][:,0].contiguous(),
                decode_steps=trace['decode_steps'],input_token_ids=trace['input_token_ids'])


def _token_hash(tensor):
    ids=tensor.tolist()
    _need(all(type(x) is int and x>=0 for x in ids),'Invalid consumed token IDs')
    return hashlib.sha256(b''.join(struct.pack('<q',x) for x in ids)).hexdigest()


def _recv_exact(sock, count, guard):
    data=bytearray()
    while len(data)<count:
        guard()
        try: block=sock.recv(min(65536,count-len(data)))
        except socket.timeout: continue
        if not block: raise EOFError('Transient IPC peer closed a partial frame')
        data.extend(block)
    return data


def _send_all(sock, data, guard):
    view=memoryview(data);pos=0
    while pos<len(view):
        guard()
        try:n=sock.send(view[pos:pos+65536])
        except socket.timeout:continue
        if not n:raise EOFError('Transient IPC peer closed during frame send')
        pos+=n


def transient_send(sock, row, trace, replayed, *, identity, secret, guard=lambda:None):
    """GPU producer: send a0 in memory only, then wait until request is sealed.

    Caller must run `supplement.replay_request` successfully first, under the
    native GPU guard, and keep the original trace and identity verified.
    """
    import torch
    _need(isinstance(secret,str) and len(secret)>=32 and isinstance(identity,str) and len(identity)==64,
          'Transient IPC requires a fixed identity SHA and private nonce')
    a0=replayed['attention_a0'];n=int(row['n_decode'])
    _need(isinstance(a0,torch.Tensor) and a0.device.type=='cpu' and a0.dtype==torch.bfloat16
          and tuple(a0.shape)==(n,2048), 'Invalid produced a0')
    _need(torch.equal(replayed['decode_steps'],trace['decode_steps']) and
          torch.equal(replayed['input_token_ids'],trace['input_token_ids']),
          'GPU replay coordinates differ')
    for name in ('embedding','attention_a0','dense_m0','residual_z0','attention_a1','residual_z1'):
        value=replayed[name]
        _need(isinstance(value,torch.Tensor) and value.device.type=='cpu' and value.dtype==torch.bfloat16
              and tuple(value.shape)==(n,2048),'Invalid native replay field '+name)
    equal=lambda x,y:torch.equal(x.contiguous().view(torch.uint16),y.contiguous().view(torch.uint16))
    _need(equal(replayed['dense_m0'],trace['dense_m0']) and equal(replayed['attention_a1'],trace['a'][:,0])
          and equal(replayed['residual_z1'],trace['router_residual'][:,0]),'Native replay differs from source')
    _need(equal(replayed['embedding']+a0,replayed['residual_z0'])
          and equal((replayed['residual_z0']+replayed['dense_m0'])+replayed['attention_a1'],replayed['residual_z1']),
          'Native BF16 residual relation differs')
    payload=a0.contiguous().view(torch.uint8).numpy().tobytes()
    header=dict(schema='coarse1000-validation-a0-ipc-v1',request_id=row['id'],
        source_trace_sha256=row['trace_sha256'],model_revision=core.REVISION,
        native_checks_passed=True,identity=identity,nonce=secret,decode_steps=n,
        input_token_sha256=_token_hash(trace['input_token_ids']),
        a0_bytes=len(payload),a0_sha256=hashlib.sha256(payload).hexdigest())
    encoded=json.dumps(header,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    _need(len(encoded)<=8192,'Transient IPC header too large')
    sock.settimeout(1.0)
    _send_all(sock,struct.pack('!I',len(encoded))+encoded,guard)
    _send_all(sock,payload,guard)
    _need(bytes(_recv_exact(sock,2,guard))==b'OK','CPU consumer did not seal request')


def transient_receive(sock, row, trace, *, identity, secret, guard=lambda:None):
    """CPU consumer: authenticate and reconstruct exactly one BF16 a0 frame."""
    import torch
    _need(isinstance(secret,str) and len(secret)>=32 and isinstance(identity,str) and len(identity)==64,
          'Transient IPC requires a fixed identity SHA and private nonce')
    sock.settimeout(1.0);size=struct.unpack('!I',_recv_exact(sock,4,guard))[0]
    _need(0<size<=8192,'Invalid transient IPC header size')
    header=json.loads(_recv_exact(sock,size,guard))
    n=int(row['n_decode']);expected=n*2048*2
    _need(0<=n<=64 and header.get('schema')=='coarse1000-validation-a0-ipc-v1'
          and header.get('request_id')==row['id'] and header.get('source_trace_sha256')==row['trace_sha256']
          and header.get('model_revision')==core.REVISION and header.get('identity')==identity
          and header.get('nonce')==secret and header.get('decode_steps')==n
          and header.get('native_checks_passed') is True and header.get('a0_bytes')==expected
          and header.get('input_token_sha256')==_token_hash(trace['input_token_ids']),
          'Transient GPU frame identity or Token sequence differs')
    raw=_recv_exact(sock,expected,guard)
    _need(hashlib.sha256(raw).hexdigest()==header.get('a0_sha256'),'Transient a0 checksum mismatch')
    # bytearray owns storage; clone severs the IPC buffer before ACK/reuse.
    a0=(torch.frombuffer(raw,dtype=torch.uint16).view(torch.bfloat16).reshape(n,2048).clone()
        if expected else torch.empty((0,2048),dtype=torch.bfloat16))
    proof={k:header[k] for k in ('request_id','source_trace_sha256','model_revision',
                                  'native_checks_passed','a0_sha256','input_token_sha256')}
    return a0,proof


def selection_coordinates(selection_path, build, source_sha, *, old_prefix=False):
    """Resolve immutable original source rows before aligned sidecar loading."""
    from .coarse_frequency_eval import validate_selection
    selection=read_json(selection_path);records=selection.get('representatives')
    _need(isinstance(records,list) and selection.get('selected_count')==len(records), 'Invalid bank index')
    if old_prefix:
        _need(len(records)==2500 and all(type(r.get('selection_rank')) is int for r in records),
              'Baseline must be the original ranked 2500-row bank')
        records=sorted(records,key=lambda r:r['selection_rank'])
        _need([r['selection_rank'] for r in records]==list(range(2500)), 'Baseline ranks differ')
        selection=dict(selection,representatives=records[:1000],selected_count=1000)
    else:_need(1<=len(records)<=1000, 'Candidate must contain 1..1000 records')
    return validate_selection(selection,build,source_sha=source_sha)


def load_token_dictionary(spec, *, guard=lambda:None):
    from safetensors import safe_open
    path=_checked_file(spec['path'],spec['sha256'],STUDY_ROOT,guard)
    with safe_open(str(path),framework='pt',device='cpu') as f:
        _need(set(f.keys())=={'token_ids','keys_e1'}, 'Unexpected token dictionary fields')
        ids,keys=f.get_tensor('token_ids'),f.get_tensor('keys_e1')
    validate_token_key_dictionary(ids,keys)
    return ids,keys


def _load_selection_bank(selection_spec, build, source_sha, token_ids, token_keys,
                         key_spec, m0_spec, *, old_prefix, guard):
    source_root=(Path('/opt/moe/data/results/deepseek_coarse2500_fifo500_v1')
                 if old_prefix else STUDY_ROOT)
    path=_checked_file(selection_spec['path'],selection_spec['sha256'],source_root,guard)
    coords=selection_coordinates(path,build,source_sha,old_prefix=old_prefix)
    side=build_supplement(coords,key_dir=key_spec['directory'],key_identity=key_spec['identity'],
                          m0_dir=m0_spec['directory'],m0_identity=m0_spec['identity'],
                          token_ids=token_ids,token_keys=token_keys,guard=guard)
    arrays,loaded,audit=core.load_reference_bank(path,side,old_prefix=old_prefix,guard=guard)
    _need(coords==loaded,'Bank/source coordinate order differs')
    return arrays,loaded,audit


def _source_descriptor(spec, root, guard):
    path=_checked_file(spec['path'],spec['sha256'],root,guard)
    return path,read_json(path)


def run_evaluation(job, *, guard, request_sink, transient_receiver):
    """Run four isolated histories over the original 80 requests, CPU only.

    The sink receives compact per-request results after all four methods have
    committed that request. A caller may make it an atomic receipt writer; on
    restart replay previous requests to restore FIFO and verify old receipts.
    Outputs are not wall-time benchmarks and no GPU/model forward is invoked.
    """
    import torch
    from .coarse_replay import context
    _need(callable(guard) and callable(request_sink) and callable(transient_receiver),
          'Guard, request sink, and transient GPU-a0 receiver are mandatory')
    _need(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1
          and not torch.cuda.is_initialized(),'Use the frozen one-thread CPU-only image')
    guard()
    build_path,build=_source_descriptor(job['build_manifest'],SOURCE_ROOT/'collection/build',guard)
    validation_path,validation=_source_descriptor(job['validation_manifest'],SOURCE_ROOT/'collection/validation',guard)
    core.validate_disjoint(build,validation)
    _need(build_path.resolve()==Path(core.SOURCE_MANIFEST).resolve(), 'Unexpected build manifest')
    _need(validation_path.resolve()==(SOURCE_ROOT/'collection/validation/trace_manifest.json').resolve(),
          'Expected the original 80-request WildChat validation split')
    token_ids,token_keys=load_token_dictionary(job['token_dictionary'],guard=guard)
    banks={}
    for name in ('baseline','candidate'):
        banks[name]=_load_selection_bank(job[name+'_selection'],build,sha_file(build_path),token_ids,token_keys,
            job['build_keys'],job['selected_m0'],old_prefix=(name=='baseline'),guard=guard)
    gate,module,provider=context(job['model_path'])
    histories={}
    for arm in ARMS:
        bank='baseline' if arm.startswith('baseline') else 'candidate'
        mode='coarse_recent' if arm.endswith('fifo64') else 'coarse_only'
        arrays,coordinates,_=banks[bank]
        state=core.make_state(arrays,coordinates,mode=mode)
        histories[arm]=(state,core.Predictor26(state,gate,module,provider))
    layer_rows={arm:[] for arm in ARMS};span_rows={arm:[] for arm in ARMS}
    order=order_validation(validation['traces'],seed=17)
    with embedding_table(job['model_path'],job['model_receipt_sha256'],guard=guard) as (embedding,embedding_audit):
        for number,row in enumerate(order,1):
            guard();trace,_=read_validation_trace(row,guard=guard)
            # Receiver returns (BF16 a0, validated proof, ack callable). Its
            # producer must not overwrite the frame until ack succeeds.
            a0,proof,ack=transient_receiver(row,trace,guard)
            _need(callable(ack),'Transient receiver must expose an ACK callback')
            supplemental=validation_supplement(row,trace,embedding,attention_a0=a0,proof=proof)
            compact={'request_id':row['id'],'category':row['category'],
                     'source_trace_sha256':row['trace_sha256'],
                     'transient_a0_sha256':proof['a0_sha256'],'arms':{}}
            for arm in ARMS:
                guard();state,predictor=histories[arm]
                result=core.replay_request(state,predictor,row,trace,supplemental,guard=guard)
                layer,span=core.summarize_request(row,result['events'])
                _need(len(result['events'])==26*row['n_decode'],'Incomplete request event set')
                compact['arms'][arm]={'by_layer':layer,'by_span':span,
                    'decode_steps':result['decode_steps'],'empty':result['empty']}
                layer_rows[arm].extend(layer);span_rows[arm].extend(span)
                del result
            request_sink(compact)
            # No second request enters IPC until all four scores and its
            # compact receipt are sealed and raw a0 references are released.
            del supplemental,a0,trace,compact
            guard();ack()
            print('completed validation requests:',number,'/',len(order),flush=True)
    paired={}
    for mode in ('coarse_only','fifo64'):
        paired[mode]=core.paired_bootstrap(span_rows['baseline_'+mode],span_rows['candidate_'+mode],
                                           CATEGORIES,draws=2000,seed=17)
    _need(not torch.cuda.is_initialized(),'CPU evaluation unexpectedly initialized CUDA')
    return {'passed':True,'n_requests':len(order),'ordered_ids':[r['id'] for r in order],
            'sources':{'build_manifest_sha256':sha_file(build_path),
                       'validation_manifest_sha256':sha_file(validation_path),
                       'baseline_selection_sha256':job['baseline_selection']['sha256'],
                       'candidate_selection_sha256':job['candidate_selection']['sha256'],
                       'token_dictionary_sha256':job['token_dictionary']['sha256']},
            'banks':{k:v[2] for k,v in banks.items()},'embedding':embedding_audit,
            'by_layer':layer_rows,'by_span':span_rows,'paired':paired,
            'cuda_initialized':False,'model_forward':False,
            'scope':'original WildChat validation, labels scored after prediction; not a timing benchmark'}


def make_eval_job(job, config, *, controller, gpu_worker):
    """Derive immutable paths from the frozen controller and stage markers."""
    _need(job.get('stage')=='validation_evaluate' and job.get('identity')==config.get('identity')
          and job.get('protocol')==controller.protocol()
          and Path(job.get('output_dir','')).resolve()==STUDY_ROOT.resolve()
          and Path(job.get('execution_dir','')).resolve()==controller.EX.resolve()
          and isinstance(job.get('lease_path'),str) and job['lease_path'],
          'CPU validation job is not the frozen combined phase')
    guard=lambda:check_lease(job['lease_path'])
    for stage in ('contracts','smoke','supplement','select','values'):
        guard();_need(controller.completed(stage,config), 'Missing verified prerequisite '+stage)
    _,supplement=controller.verify_marker('supplement',job['identity'])
    _,selection=controller.verify_marker('select',job['identity'])
    smoke_setup=STUDY_ROOT/'phases/smoke/setup.json'
    _,smoke=controller.verify_marker('smoke',job['identity'])
    _need(smoke['outputs'].get('phases/smoke/setup.json')==sha_file(smoke_setup),
          'GPU smoke model proof was not bound by its stage')
    proof=read_json(smoke_setup)['official_proof']
    _need(proof.get('revision')==core.REVISION and proof.get('repo')=='deepseek-ai/DeepSeek-V2-Lite'
          and Path(proof['receipt_path']).resolve()==(controller.MODEL/'.moe_am_verified.json').resolve(),
          'GPU smoke checkpoint proof differs')
    hashes=config['input_manifest_sha256'];dictionary=STUDY_ROOT/'supplement/embedding_keys.safetensors'
    dictionary_sha=supplement['outputs'].get('supplement/embedding_keys.safetensors')
    candidate_sha=selection['outputs'].get('selection.json')
    _need(isinstance(dictionary_sha,str) and isinstance(candidate_sha,str),
          'Frozen supplement dictionary or selection output is missing')
    return {'build_manifest':{'path':str(controller.preflight.BUILD),
                              'sha256':hashes[str(controller.preflight.BUILD)]},
        'validation_manifest':{'path':str(controller.preflight.VALIDATION),
                               'sha256':hashes[str(controller.preflight.VALIDATION)]},
        'baseline_selection':{'path':str(controller.BASELINE),'sha256':hashes[str(controller.BASELINE)]},
        'candidate_selection':{'path':str(STUDY_ROOT/'selection.json'),'sha256':candidate_sha},
        'token_dictionary':{'path':str(dictionary),'sha256':dictionary_sha},
        'build_keys':{'directory':str(STUDY_ROOT/'supplement/build_keys'),
                      'identity':gpu_worker.identity(job,'build_keys')},
        'selected_m0':{'directory':str(STUDY_ROOT/'supplement/selected_m0'),
                       'identity':gpu_worker.identity(job,'selected_m0')},
        'model_path':str(controller.MODEL),'model_receipt_sha256':proof['receipt_sha256'],
        'lease_path':job['lease_path'],'identity':job['identity']}


def _canonical(value):
    return (json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n').encode()


def _publish_once(path, data, *, guard, budget):
    """Atomically publish immutable compact bytes; retry only byte-identically."""
    path=Path(path);guard();budget(len(data)+(64<<10));path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        _need(not path.is_symlink() and path.is_file() and path.read_bytes()==data,
              'Existing output differs; preserve it for diagnosis')
        return sha_file(path)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.'+path.name+'.',delete=False) as f:
        temp=Path(f.name)
        try:
            f.write(data);f.flush();os.fsync(f.fileno())
        except BaseException:
            temp.unlink(missing_ok=True);raise
    try:
        guard();budget(64<<10);os.link(temp,path)
    finally:temp.unlink(missing_ok=True)
    return sha_file(path)


class RequestSink:
    """Seal compact per-request stats, and verify deterministic resume."""
    def __init__(self, root, identity, expected_rows, *, guard, budget):
        self.root=Path(root);self.identity=identity;self.rows=list(expected_rows)
        self.guard,self.budget=guard,budget;self.index=0;self.sealed=[]

    def __call__(self, compact):
        _need(self.index<len(self.rows),'Too many request results')
        row=self.rows[self.index]
        _need(set(compact)=={'request_id','category','source_trace_sha256','transient_a0_sha256','arms'}
              and compact['request_id']==row['id'] and compact['category']==row['category']
              and compact['source_trace_sha256']==row['trace_sha256']
              and isinstance(compact['transient_a0_sha256'],str)
              and re.fullmatch('[0-9a-f]{64}',compact['transient_a0_sha256']) is not None
              and set(compact['arms'])==set(ARMS), 'Request result identity differs')
        for value in compact['arms'].values():
            _need(set(value)=={'by_layer','by_span','decode_steps','empty'}
                  and value['decode_steps']==row['n_decode'] and len(value['by_layer'])==52
                  and len(value['by_span'])==6 and value['empty'] is (row['n_decode']==0),
                  'Incomplete compact accuracy summary')
            layer_fields={'request_id','category','scope','target_layer','n_events',
                          'recall_at_6','exact_match','fallback_rate'}
            span_fields={'request_id','category','scope','layer_span','n_events','valid_layers',
                         'recall_at_6','exact_match','fallback_rate'}
            layers=set();spans=set()
            for kind,entries,fields in (('layer',value['by_layer'],layer_fields),
                                        ('span',value['by_span'],span_fields)):
                for entry in entries:
                    _need(isinstance(entry,dict) and set(entry)==fields and entry['request_id']==row['id']
                          and entry['category']==row['category'] and entry['scope'] in ('main','first_decode'),
                          'Unexpected compact summary fields, request or category')
                    n=max(row['n_decode']-1,0) if entry['scope']=='main' else min(row['n_decode'],1)
                    if kind=='layer':
                        layer=entry['target_layer']
                        _need(type(layer) is int and 1<=layer<=26 and entry['n_events']==n,
                              'Invalid layer event count')
                        layers.add((entry['scope'],layer))
                    else:
                        span=entry['layer_span'];width={'layer1':1,'layers2_26':25,'layers1_26':26}.get(span)
                        _need(width is not None and entry['n_events']==n*width
                              and entry['valid_layers']==(width if n else 0),'Invalid span event count')
                        spans.add((entry['scope'],span))
                    for metric in ('recall_at_6','exact_match','fallback_rate'):
                        x=entry[metric]
                        _need((x is None if not n else type(x) in (int,float) and 0<=x<=1),
                              'Invalid or missing compact metric')
            _need(len(layers)==52 and len(spans)==6,'Duplicate layer or span summary')
        record={'schema':'coarse1000-validation-request-v1','identity':self.identity,
                'stream_index':self.index,'summary':compact}
        filename=hashlib.sha256(row['id'].encode()).hexdigest()[:24]+'.json.gz'
        path=self.root/filename
        data=gzip.compress(_canonical(record),compresslevel=6,mtime=0)
        checksum=_publish_once(path,data,guard=self.guard,budget=self.budget)
        self.sealed.append({'request_id':row['id'],'path':str(path),'sha256':checksum,
                            'a0_sha256':compact['transient_a0_sha256']})
        self.index+=1

    def verify_last(self, row, proof):
        _need(self.index>0 and self.sealed[-1]['request_id']==row['id']
              and self.sealed[-1]['a0_sha256']==proof['a0_sha256'],
              'Cannot ACK before exact request statistics are sealed')
        self.guard()


def summarize_stream(span_rows, categories=CATEGORIES):
    """Aggregate request means equally within category, then categories equally."""
    import statistics
    out=[]
    for arm in ARMS:
        for scope in ('main','first_decode'):
            for span in ('layer1','layers2_26','layers1_26'):
                classes=[]
                for category in categories:
                    rows=[r for r in span_rows[arm] if r['scope']==scope and r['layer_span']==span
                          and r['category']==category and r['n_events']]
                    one={'arm':arm,'scope':scope,'layer_span':span,'category':category,
                         'requests':len(rows),'n_events':sum(r['n_events'] for r in rows)}
                    for field in ('recall_at_6','exact_match','fallback_rate'):
                        one[field]=statistics.mean(r[field] for r in rows) if rows else None
                    out.append(one)
                    if rows:classes.append(one)
                total={'arm':arm,'scope':scope,'layer_span':span,'category':'all',
                       'requests':sum(r['requests'] for r in classes),
                       'n_events':sum(r['n_events'] for r in classes)}
                for field in ('recall_at_6','exact_match','fallback_rate'):
                    total[field]=statistics.mean(r[field] for r in classes) if classes else None
                out.append(total)
    return out


def _csv_bytes(rows):
    _need(isinstance(rows,list) and bool(rows),'Cannot publish empty CSV')
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def _private_ipc_directory(directory):
    """Verify supervisor-provided private bind mount; never create it here."""
    directory=Path(directory)
    _need(directory==Path('/run/moe-am-ipc') and not directory.is_symlink() and directory.is_dir(),
          'Only the private supervisor IPC mount is accepted')
    info=directory.stat()
    _need(stat.S_IMODE(info.st_mode)==0o700 and info.st_uid==os.getuid(),
          'IPC mount must be owned by this user and mode0700')
    mounts=[]
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        left,sep,right=line.partition(' - ');fields=left.split();after=right.split()
        if sep and len(fields)>4 and fields[4]==str(directory) and after:mounts.append(after[0])
    _need(mounts==['tmpfs'],'IPC mount is not an independently verified tmpfs')
    return directory


def _nonce(directory):
    path=directory/'nonce';_need(not path.is_symlink() and path.is_file(), 'Missing IPC nonce')
    info=path.stat();_need(stat.S_IMODE(info.st_mode)==0o600 and info.st_uid==os.getuid(),
                           'Nonce must be owner-only mode0600')
    value=path.read_bytes();_need(32<=len(value)<=128,'Nonce must contain at least 32 random bytes')
    return value.hex(),hashlib.sha256(value).hexdigest()


class SocketReceiver:
    """One identity-bound producer connection, 80 ordered frames, seal then ACK."""
    def __init__(self, listener, identity, secret, sink):
        self.listener,self.identity,self.secret,self.sink=listener,identity,secret,sink
        self.peer=None;self.pending=None;self.acked=[]

    def __call__(self,row,trace,guard):
        _need(self.pending is None,'Previous request was not ACKed')
        if self.peer is None:
            self.listener.settimeout(1.0)
            while self.peer is None:
                guard()
                try:self.peer,_=self.listener.accept()
                except socket.timeout:continue
        a0,proof=transient_receive(self.peer,row,trace,identity=self.identity,secret=self.secret,guard=guard)
        self.pending=(row['id'],proof['a0_sha256'])
        def ack():
            _need(self.pending==(row['id'],proof['a0_sha256']),'ACK does not match current frame')
            self.sink.verify_last(row,proof)
            _send_all(self.peer,b'OK',guard);self.acked.append(row['id']);self.pending=None
        return a0,proof,ack

    def close(self):
        if self.peer is not None:self.peer.close();self.peer=None


def run_cpu_phase(job, *, ipc_dir='/run/moe-am-ipc'):
    """Bound CPU peer; the supervisor alone may publish the final stage marker."""
    from . import coarse_1000_layer1 as controller
    from . import coarse1000_layer1_worker as gpu_worker
    gpu_worker.validate_job(job)
    config=controller.verify_config();prepared=make_eval_job(job,config,controller=controller,gpu_worker=gpu_worker)
    guard=lambda:check_lease(job['lease_path']);budget=controller.budget
    guard();budget(2<<20)
    ipc=_private_ipc_directory(ipc_dir);secret,nonce_sha=_nonce(ipc)
    sock_path=ipc/'channel.sock';ready_path=ipc/'cpu_ready.json'
    _need(not sock_path.exists() and not sock_path.is_symlink()
          and not ready_path.exists() and not ready_path.is_symlink(),
          'IPC endpoint already exists; inspect stale owner before retry')
    phase=STUDY_ROOT/'phases/validation_evaluate';complete=phase/'cpu_complete.json'
    _need(not complete.exists(), 'Previously completed CPU phase requires supervisor recovery')
    validation=read_json(prepared['validation_manifest']['path'])
    order=order_validation(validation['traces'],seed=17)
    sink=RequestSink(phase/'requests',job['identity'],order,guard=guard,budget=budget)
    listener=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);receiver=None
    try:
        listener.bind(str(sock_path));os.chmod(sock_path,0o600);listener.listen(1)
        ready={'ready':True,'identity_bound':True,'private_socket_verified':True,
               'identity':job['identity'],'nonce_sha256':nonce_sha,'socket':str(sock_path),'pid':os.getpid()}
        # This marker is written to tmpfs, never to results or model storage.
        fd=os.open(ready_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'wb') as f:f.write(_canonical(ready));f.flush()
        receiver=SocketReceiver(listener,job['identity'],secret,sink)
        result=run_evaluation(prepared,guard=guard,request_sink=sink,transient_receiver=receiver)
        _need(sink.index==80 and len(receiver.acked)==80 and receiver.pending is None
              and receiver.acked==[r['id'] for r in order] and len(set(receiver.acked))==80,
              'Eighty unique in-order request ACKs are required')
        by_layer=[dict(arm=arm,**r) for arm in ARMS for r in result['by_layer'][arm]]
        by_span=[dict(arm=arm,**r) for arm in ARMS for r in result['by_span'][arm]]
        paired=[dict(mode=mode,**r) for mode in ('coarse_only','fifo64') for r in result['paired'][mode]]
        outputs={}
        for name,data in (('by_request_layer.csv.gz',gzip.compress(_csv_bytes(by_layer),mtime=0)),
                          ('by_request.csv.gz',gzip.compress(_csv_bytes(by_span),mtime=0)),
                          ('summary.csv',_csv_bytes(summarize_stream(result['by_span']))),
                          ('paired.csv',_csv_bytes(paired))):
            path=phase/name;outputs[str(path.relative_to(STUDY_ROOT))]=_publish_once(path,data,guard=guard,budget=budget)
        for record in sink.sealed:
            path=Path(record['path']);outputs[str(path.relative_to(STUDY_ROOT))]=record['sha256']
        cpu_proof={'passed':True,'stage':'validation_evaluate_cpu','identity':job['identity'],
            'requests':80,'ordered_ids':result['ordered_ids'],'ack_count':len(receiver.acked),
            'unique_acked':len(set(receiver.acked)),'pending':0,'source_hashes':result['sources'],
            'banks':result['banks'],'embedding':result['embedding'],'outputs':outputs,
            'raw_validation_a0_persisted':False,'cuda_initialized':False,'model_forward':False,
            'bootstrap':'2000 request-level draws, stratified by category; seed17',
            'caveat':'Development evaluation on previously used validation requests'}
        _publish_once(complete,_canonical(cpu_proof),guard=guard,budget=budget)
        return cpu_proof
    finally:
        if receiver is not None:receiver.close()
        listener.close()
        # The supervisor owns the private directory and its teardown. Do not
        # unlink a possibly replaced socket or alter any other IPC paths.


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',required=True)
    parser.add_argument('--ipc-dir',default='/run/moe-am-ipc')
    args=parser.parse_args();run_cpu_phase(read_json(args.job),ipc_dir=args.ipc_dir)


if __name__=='__main__':main()
