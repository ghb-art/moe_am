"""CPU-only L1 slices of the sealed old/new DeepSeek GSM8K trajectories."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json

REVISION='604d5664dddd88a0433dbae533b7fe9472482de0'
TEMPORAL_ROOT=Path('/opt/moe/data/results/deepseek_temporal_similarity_100_v1')
SPLIT_ROOT=Path('/opt/moe/data/results/deepseek_local_split_v1')
SIDE_ROOT=Path('/opt/moe/data/results/deepseek_five_core_comparison_v1')
MODEL=Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
COHORT_COUNT=50


def _json(path):return json.loads(Path(path).read_text())


def _sha(path,guard):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):
            guard();value.update(block)
    return value.hexdigest()


def _checked(path,want,guard):
    path=Path(path)
    if (not isinstance(want,str) or len(want)!=64 or path.is_symlink() or not path.is_file()
            or _sha(path,guard)!=want):raise ValueError('Sealed source SHA differs: '+str(path))
    return path


def _manifests(guard):
    path=TEMPORAL_ROOT/'trace_manifest.json';seal_path=TEMPORAL_ROOT/'collect_complete.json'
    seal=_json(seal_path)
    if seal.get('passed') is not True:raise ValueError('Temporal collection must already be complete')
    _checked(path,seal.get('manifest_sha256'),guard);manifest=_json(path)
    if (manifest.get('passed') is not True or manifest.get('model_key')!='deepseek'
            or manifest.get('model_revision')!=REVISION):raise ValueError('Pinned original DeepSeek trajectories required')
    rows=sorted(manifest.get('traces',[]),key=lambda x:str(x['id']))
    if len(rows)!=2*COHORT_COUNT or len({str(r['id']) for r in rows})!=len(rows):raise ValueError('Expected two distinct complete request cohorts')
    old=[r for r in rows if r.get('origin')=='old50'];new=[r for r in rows if r.get('origin')=='new50']
    if len(old)!=COHORT_COUNT or len(new)!=COHORT_COUNT:raise ValueError('Old/new cohort membership differs')
    if any(not isinstance(r.get('document_group'),str) or not r['document_group'] for r in rows):raise ValueError('Original document group missing')
    if {r['document_group'] for r in old}&{r['document_group'] for r in new}:raise ValueError('Exploration and confirmation document groups overlap')
    original_path=SIDE_ROOT/'source_manifest.json';original=_json(original_path)
    if (original.get('passed') is not True or original.get('model_revision')!=REVISION
            or original.get('request_count')!=COHORT_COUNT):raise ValueError('Original fifty-request identity differs')
    originals={str(r['id']):r for r in original.get('traces',[])}
    if set(originals)!={str(r['id']) for r in old}:raise ValueError('Old cohort is not the original fixed history')
    for row in old:
        if originals[str(row['id'])].get('trace_sha256')!=row.get('trace_sha256'):
            raise ValueError('Old source trace changed between manifests')
    stage_path=SPLIT_ROOT/'prepare'/'complete.json';stage=_json(stage_path)
    if stage.get('passed') is not True:raise ValueError('Original L1 reconstruction audit missing')
    names=[name for name in stage.get('outputs',{}) if name.endswith('/data_audit.json')]
    if len(names)!=1:raise ValueError('Original L1 data audit is ambiguous')
    audit_path=_checked(SPLIT_ROOT/names[0],stage['outputs'][names[0]],guard);audit=_json(audit_path)
    sidecars={str(r['request_id']):r for r in audit.get('requests',[])}
    if set(sidecars)!=set(originals):raise ValueError('Embedding sidecar request identities differ')
    side_seal_path=SIDE_ROOT/'sidecars.complete.json'
    _checked(side_seal_path,audit.get('binding',{}).get('sidecars_sha256'),guard)
    side_seal=_json(side_seal_path)
    if (side_seal.get('passed') is not True or side_seal.get('requests')!=COHORT_COUNT
            or side_seal.get('source_manifest_sha256')!=_sha(original_path,guard)):
        raise ValueError('Embedding sidecar index is not bound to the original source')
    for row in old:
        rid=str(row['id']);side=sidecars[rid];data_path=Path(side['embedding_sidecar'])
        receipt_path=data_path.with_suffix('.json')
        _checked(receipt_path,side_seal.get('receipts',{}).get(data_path.stem),guard)
        receipt=_json(receipt_path)
        if (receipt.get('passed') is not True or receipt.get('request_id')!=rid
                or receipt.get('trace_sha256')!=row['trace_sha256']
                or side.get('trace_sha256')!=row['trace_sha256']
                or receipt.get('sha256')!=side.get('sidecar_sha256')
                or receipt.get('embedding_checkpoint_key')!='model.embed_tokens.weight'):
            raise ValueError('Embedding sidecar provenance differs: '+rid)
    binding={'model_revision':REVISION,'temporal_manifest_path':str(path),'temporal_manifest_sha256':_sha(path,guard),
        'temporal_collect_complete_sha256':_sha(seal_path,guard),'old_source_manifest_sha256':_sha(original_path,guard),
        'old_l1_prepare_complete_sha256':_sha(stage_path,guard),'old_l1_data_audit_sha256':_sha(audit_path,guard),
        'embedding_sidecars_complete_sha256':_sha(side_seal_path,guard)}
    return rows,sidecars,original,binding


@contextmanager
def _embedding_weight(original,guard):
    import torch
    from safetensors import safe_open
    root=MODEL.resolve();receipt_path=root/'.moe_am_verified.json';receipt=_json(receipt_path)
    if receipt.get('repo')!='deepseek-ai/DeepSeek-V2-Lite' or receipt.get('revision')!=REVISION:
        raise ValueError('Checkpoint official revision differs')
    proof=original.get('model_proof',{})
    if proof.get('revision')!=REVISION or _sha(receipt_path,guard)!=proof.get('receipt_sha256'):
        raise ValueError('Checkpoint receipt differs from the original collection')
    for name in ('config.json','model.safetensors.index.json'):
        _checked(root/name,receipt.get('files',{}).get(name,{}).get('sha256'),guard)
    config=_json(root/'config.json')
    if (config.get('hidden_size')!=2048 or config.get('num_hidden_layers')!=27
            or config.get('n_routed_experts')!=64 or config.get('num_experts_per_tok')!=6
            or config.get('first_k_dense_replace')!=1):raise ValueError('DeepSeek architecture differs')
    index_path=root/'model.safetensors.index.json';index=_json(index_path)
    key='model.embed_tokens.weight';name=index.get('weight_map',{}).get(key)
    if not isinstance(name,str) or Path(name).name!=name:raise ValueError('Embedding shard index is unsafe or absent')
    shard=root/name;known=receipt.get('files',{}).get(name,{})
    if shard.is_symlink() or not shard.is_file():raise ValueError('Original embedding shard missing')
    stat=shard.stat()
    if stat.st_size!=known.get('size') or stat.st_mtime_ns!=known.get('mtime_ns'):
        raise ValueError('Embedding shard stat identity changed; full checkpoint reverification required')
    guard()
    with safe_open(str(shard),framework='pt',device='cpu') as fp:
        weight=fp.get_tensor(key) # Read-only checkpoint mapping, never a full weight clone.
        if weight.dtype!=torch.bfloat16 or tuple(weight.shape)!=(config['vocab_size'],2048):
            raise ValueError('Original embedding table dtype/shape differs')
        yield weight,{'model_path':str(root),'checkpoint_receipt_sha256':_sha(receipt_path,guard),
            'checkpoint_index_sha256':_sha(index_path,guard),'embedding_shard':str(shard),
            'embedding_shard_sha256':known.get('sha256'),
            'embedding_identity':'Existing official full-SHA receipt plus unchanged size/mtime; no new full-shard hash.',
            'embedding_read':'safe_open CPU mmap and per-request index_select; full table not copied'}
        del weight


def _read_record(item,sidecar,weight,guard):
    import torch
    from safetensors import safe_open
    rid=str(item['id']);n=item.get('n_decode')
    if type(n) is not int or not 0<=n<=64:raise ValueError('Invalid real decode count')
    trace=_checked(item['trace_path'],item.get('trace_sha256'),guard)
    metadata_path=_checked(item['metadata_path'],item.get('metadata_sha256'),guard);metadata=_json(metadata_path)
    if (metadata.get('id')!=rid or metadata.get('passed') is not True or metadata.get('n_decode')!=n
            or metadata.get('trace_sha256')!=item['trace_sha256']
            or metadata.get('document_group')!=item['document_group']):raise ValueError('Original trace metadata identity differs')
    with safe_open(str(trace),framework='pt',device='cpu') as fp:
        values={}
        for name,layer,out in (('a',0,'a0'),('a',1,'a1'),('ffn',0,'m0'),('router_residual',0,'z1')):
            tensor=fp.get_tensor(name)
            expected=(n,26 if name=='router_residual' else 27,2048)
            if tensor.dtype!=torch.bfloat16 or tuple(tensor.shape)!=expected:raise ValueError('Original BF16 physical layer shape differs: '+name)
            # clone is deliberate: contiguous() alone can retain full storage
            # for D=0/1, even when the selected layer appears contiguous.
            values[out]=tensor[:,layer,:].clone(memory_format=torch.contiguous_format)
            del tensor
        truth=fp.get_tensor('expert_ids')
        if truth.dtype!=torch.int64 or tuple(truth.shape)!=(n,26,6):raise ValueError('Native label geometry differs')
        values['truth']=truth[:,0,:].clone(memory_format=torch.contiguous_format);del truth
        for name in ('input_token_ids','decode_steps','absolute_positions'):
            tensor=fp.get_tensor(name)
            if tensor.dtype!=torch.int64 or tuple(tensor.shape)!=(n,):raise ValueError('Original Token/position geometry differs')
            values[name]=tensor.clone();del tensor
    ids=values['input_token_ids'];steps=values['decode_steps'];positions=values['absolute_positions']
    if not torch.equal(steps,torch.arange(n,dtype=torch.int64)):
        raise ValueError('Decode rows are not the actual continuous single-Token positions')
    if not torch.equal(positions,steps+metadata['prompt_length']):raise ValueError('Absolute positions differ from prompt plus decode step')
    if bool(((ids<0)|(ids>=weight.shape[0])).any()):raise ValueError('Consumed Token ID outside the checkpoint vocabulary')
    values['e']=weight.index_select(0,ids).contiguous()
    if sidecar is not None:
        path=_checked(sidecar['embedding_sidecar'],sidecar['sidecar_sha256'],guard)
        with safe_open(str(path),framework='pt',device='cpu') as fp:
            expected=fp.get_tensor('embeddings')
            if expected.dtype!=torch.bfloat16 or tuple(expected.shape)!=(n,2048) or not torch.equal(values['e'],expected):
                raise ValueError('Old embedding sidecar and consumed-Token checkpoint rows differ: '+rid)
            del expected
    values['z0']=values['e']+values['a0']
    if not torch.equal((values['z0']+values['m0'])+values['a1'],values['z1']):
        raise ValueError('Sequential BF16 layer0-to-layer1 residual reconstruction differs: '+rid)
    if any(not bool(torch.isfinite(values[k]).all()) for k in ('e','a0','m0','a1','z0','z1')):
        raise ValueError('Nonfinite L1 true vector: '+rid)
    truth=values['truth']
    if (bool(((truth<0)|(truth>=64)).any()) or
            bool((torch.sort(truth,dim=-1).values[:,1:]==torch.sort(truth,dim=-1).values[:,:-1]).any())):
        raise ValueError('Native Top-6 must contain six distinct legal expert IDs')
    values.update(id=rid,document_group=item['document_group'],origin=item['origin'],n_decode=n,
        trace_path=str(trace),trace_sha256=item['trace_sha256'],metadata_path=str(metadata_path),
        metadata_sha256=item['metadata_sha256'],embedding_sidecar=None if sidecar is None else sidecar['embedding_sidecar'],
        embedding_sidecar_sha256=None if sidecar is None else sidecar['sidecar_sha256'])
    return values


def load_cohorts(guard=lambda:None):
    """Return shared old50 history/exploration plus disjoint new50 confirmation."""
    import torch
    if torch.cuda.is_initialized():raise ValueError('The existing-data L1 loader is CPU-only')
    guard();rows,sidecars,original,binding=_manifests(guard);old=[];new=[];sources=[]
    with torch.inference_mode(),_embedding_weight(original,guard) as (weight,model_binding):
        for item in rows:
            guard();side=sidecars[str(item['id'])] if item['origin']=='old50' else None
            record=_read_record(item,side,weight,guard)
            (old if item['origin']=='old50' else new).append(record)
            sources.append({key:record[key] for key in ('id','origin','n_decode','trace_path','trace_sha256',
                'metadata_path','metadata_sha256','embedding_sidecar','embedding_sidecar_sha256')})
    del weight
    binding.update(model_binding,requests={'history':len(old),'exploration':len(old),'confirmation':len(new)},
        decode_steps=sum(r['n_decode'] for r in old+new),sources=sources,
        old_embedding_rows_bitwise_equal=True,sequential_bf16_residual_rows_bitwise_equal=True,
        vectors='Owned CPU BF16 L1 slices; no full-trajectory tensor or embedding table retained',
        current_token='input_token_ids[d] consumed by decode d; no next-token or prompt embedding substitution',
        candidate_policy='History endpoints u>=1; evaluation must exclude same request/group and permit online rows only after a complete Token commit',
        tensor_storage_bytes=sum(v.untyped_storage().nbytes() for r in old+new for v in r.values() if isinstance(v,torch.Tensor)),
        cuda_initialized=torch.cuda.is_initialized())
    if binding['cuda_initialized']:raise ValueError('CPU source loading initialized CUDA')
    return {'history':old,'exploration':old,'confirmation':new,'binding':binding}
