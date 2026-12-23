"""Extend the sealed 1,000 training representatives by 24 ranks on their original GPU objective."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

from .common import atomic_json, digest, read_json, sha_file
from . import paper1600_sealed_bank as sealed

PARENT = sealed.SAMPLED / 'selection'
CHECKPOINT_SHA = '5846d49710d3b9bad6934781fbefbdcd3b81f2481ee1a5d0ca98ae6e1599e6c0'
SAMPLE_SHA = 'f48d9d012a0cc271fb80b494d21dc97214a11b1e95b37c6158d082abe8c50aaa'
PARENT_SELECTION_SHA = '8d1e57457d0f22f7fdd9490c58e37ff6bf0e948e08410094a308274342f4dd89'


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _source_rows(items, population):
    """Expand the verified parent population in its original global row order."""
    rows = []
    _require([i['id'] for i in items] == sorted({i['id'] for i in items}),
             'Training order or unique request IDs differ')
    _require(len(population) == len(items), 'Training population count differs')
    for src, p in zip(items, population, strict=True):
        n = src['n_decode']
        _require(0 <= n <= 64 and p['request_id'] == src['id'] and
                 p['recorded_decode'] == n and p['document_group'] == src['document_group'] and
                 p['category'] == src['category'] and p['eligible_candidates'] ==
                 p['final_eligible_candidates'] == max(0, n - 1),
                 'Cannot reconstruct complete original training coordinates')
        rows.extend({'request_id':src['id'], 'category':src['category'],
                     'document_group':src['document_group'], 'trace_path':src['trace_path'],
                     'trace_sha256':src['trace_sha256'], 'source_metadata_path':src['metadata_path'],
                     'decode_step':u} for u in range(1, n))
    return rows


def _compact(sample, source_rows):
    all_rows = sorted(set(sample['candidate_indices']) | set(sample['query_indices']))
    _require(all(type(i) is int and 0 <= i < len(source_rows) for i in all_rows),
             'Invalid frozen sampled coordinate')
    lookup = {i:j for j,i in enumerate(all_rows)}
    return (all_rows, lookup, [source_rows[i] for i in all_rows],
            dict(sample, candidate_indices=[lookup[i] for i in sample['candidate_indices']],
                 query_indices=[lookup[i] for i in sample['query_indices']]))


def _restore_steps(state, prefix, full_rows, sample, lookup):
    """Check every external coordinate before remapping source rows into the compact tensor."""
    original = state['steps']
    _require(len(original) == len(prefix) and len(state['active']) == len(sample['candidate_indices']),
             'Original checkpoint length differs')
    out = []
    for rank,(choice,step) in enumerate(zip(prefix, original, strict=True)):
        i = step['source_row']
        _require(rank == choice['selection_rank'] == step['selection_rank'] and
                 i == choice['source_pool_row'] == sample['candidate_indices'][step['candidate_local']]
                 and choice['selection_gain'] == step['gain'] and
                 step['coordinate'] == [choice['request_id'],choice['decode_step']] and
                 all(choice[k] == value for k,value in full_rows[i].items()),
                 'Checkpoint and sealed representative disagree')
        out.append(dict(step, source_row=lookup[i]))
    return dict(state, steps=out)


def _extend(engine, target):
    """Original SampledGreedy.run free-selection rounds after all category quotas are met."""
    while len(engine.steps) < target:
        engine.guard()
        # Python ascending integer iteration is the same draw population as np.flatnonzero.
        eligible = [i for i,active in enumerate(engine.active) if active]
        if not eligible:
            raise ValueError('Coverage exhausted before requested capacity')
        batch = sorted(engine.rng.sample(eligible, min(engine.batch_size,len(eligible))),
                       key=engine.coords.__getitem__)
        gains = engine.gains(batch)
        zeros = [i for i,gain in zip(batch,gains,strict=True) if gain == 0]
        for i in zeros:
            engine.active[i] = False
        engine.zero_discarded += len(zeros)
        if len(zeros) == len(batch):
            engine.zero_batches += 1
            continue
        winner = min(range(len(batch)), key=lambda j: (-float(gains[j]), engine.coords[batch[j]]))
        i = batch[winner]
        engine.apply(i)
        engine.active[i] = False
        engine.steps.append({'selection_rank':len(engine.steps), 'candidate_local':i,
                             'source_row':engine.candidate_indices[i], 'coordinate':list(engine.coords[i]),
                             'category':engine.categories[i], 'gain':float(gains[winner])})


def _sample_keys(chain, rows, guard):
    """Gather just the union of frozen training coordinates, including per-position late embedding keys."""
    import numpy as np
    import torch
    from safetensors import safe_open
    from . import coarse_1000_layer1 as study
    from .coarse1000_layer1_eval_worker import embedding_table, read_sidecar
    from .fine_sim_lru_state import _flags_valid
    from coarse1000_resume_v2 import runner as continuation

    items = chain['build']['traces']
    old_ident = {'model_revision':sealed.REVISION, 'run_identity':sealed.LEGACY_ID, 'phase':'build_keys'}
    prior, owner = chain['continuation'], chain['continuation_owner']
    proof = continuation.RESULT / ('worker_complete_'+prior['identity']+'_'+owner['attempt_id']+'.json')
    result = read_json(proof)['result']
    late_receipts = {rec['id']:rec for rec in result['receipt_index']}
    keys = {k:np.empty((26,len(rows),64),np.float32) for k in ('a','m')}
    flag = np.empty(len(rows), np.uint8)
    coords = {}
    for i,row in enumerate(rows):
        coords.setdefault(row['request_id'], []).append((i,row['decode_step']))
    n_loaded = 0
    catalog = {}
    with embedding_table(str(Path(study.MODEL).resolve()),chain['model_receipt_sha256'],guard=guard) as (embedding,_):
        for request_index,src in enumerate(items):
            guard()
            rid, n = src['id'], src['n_decode']
            raw = Path(src['trace_path'])
            _require(not raw.is_symlink() and raw.is_file() and sha_file(raw)==src['trace_sha256'],
                     'Original training trace SHA differs')
            directory = sealed.LEGACY / 'supplement'
            fields = ['decode_steps','input_token_ids','keys_a1','flags_1']
            legacy = request_index < prior['prefix_count']
            if legacy:
                directory /= 'build_keys'
                ident = old_ident
                fields.extend(['embedding_new_ids','embedding_new_keys','embedding_sha256'])
            else:
                directory /= 'build_keys_v2'
                rec = late_receipts[rid]
                receipt = directory / (hashlib.sha256(rid.encode()).hexdigest()[:24]+'.json')
                _require(rec['source_sha256']==src['trace_sha256'] and
                         sha_file(receipt)==rec['receipt_sha256'], 'Continued layer 1 source differs')
                ident = dict(result['binding'], request_id=rid, source_trace_sha256=src['trace_sha256'])
                fields.append('keys_e1')
            side, _ = read_sidecar(directory,rid,ident,fields=fields,guard=guard)
            with safe_open(str(raw), framework='np') as f:
                ids, steps = f.get_tensor('input_token_ids'), f.get_tensor('decode_steps')
                _require(np.array_equal(steps,np.arange(n)) and np.array_equal(steps,side['decode_steps'].numpy())
                         and np.array_equal(ids,side['input_token_ids'].numpy()), 'Trace and layer 1 coordinate differ')
                if legacy:
                    for tid,k,h in zip(side['embedding_new_ids'].tolist(),side['embedding_new_keys'],
                                       side['embedding_sha256'],strict=True):
                        _require(tid not in catalog and tid in ids and 0<=tid<len(embedding) and
                                 k.dtype==torch.float32 and tuple(k.shape)==(64,) and
                                 hashlib.sha256(embedding[tid].view(torch.uint8).numpy().tobytes()).digest()
                                 ==h.numpy().tobytes(), 'Legacy embedding dictionary identity differs')
                        catalog[tid] = k.numpy().copy()
                slots = coords.get(rid,[])
                if not slots:
                    continue
                loc, u = (np.asarray(v,np.int64) for v in zip(*slots))
                keys['a'][0,loc] = side['keys_a1'].numpy()[u]
                if legacy:
                    keys['m'][0,loc] = np.stack([catalog[int(ids[s])] for s in u])
                else:
                    keys['m'][0,loc] = side['keys_e1'].numpy()[u]
                flag[loc] = side['flags_1'].numpy()[u]
                _require(_flags_valid(flag[loc]).all() and _flags_valid(f.get_tensor('flags')[u]).all(),
                         'Sampled training key invalid')
                for branch,field in (('a','keys_a'),('m','keys_m')):
                    t = f.get_tensor(field)
                    _require(t.dtype==np.float32 and t.shape==(n,25,64), 'Training key geometry differs')
                    keys[branch][1:,loc] = t[u].transpose(1,0,2)
                n_loaded += len(loc)
    _require(n_loaded==len(rows), 'Some sampled coordinates have no source')
    return keys,flag


def select(root, *, lease, guard, budget):
    """An admitted worker extends only the training bank and returns the sealed delta path."""
    import numpy as np
    import torch
    from safetensors import safe_open
    from coarse1000_sampled_v1 import runtime
    from coarse1000_sampled_v1.selector import SampledGreedy

    folder = Path(root)/'extension'
    output = folder/'selection.json'
    guard()
    budget(1<<20)
    folder.mkdir(exist_ok=True, parents=True)
    if output.exists():
        doc=read_json(output)
        _require(doc['passed'] is True and doc['parent_selection_sha256']==PARENT_SELECTION_SHA
                 and doc['checkpoint_sha256']==CHECKPOINT_SHA and doc['sample_file_sha256']==SAMPLE_SHA
                 and len(doc['additions'])==24 and sha_file(folder/'layer1_keys.npz')==doc['layer1_keys_sha256']
                 and digest({k:v for k,v in doc.items() if k!='identity'})==doc['identity'],
                 'Saved extension is incomplete or differs')
        return output
    chain = sealed.sealed_identities(guard=guard)
    _require(chain['selection_sha256']==PARENT_SELECTION_SHA and sha_file(PARENT/'sample.json')==SAMPLE_SHA
             and sha_file(PARENT/'checkpoint.safetensors')==CHECKPOINT_SHA,'Frozen selection source SHA differs')
    prior = read_json(chain['selection_path'])
    full_rows = _source_rows(chain['build']['traces'],prior['population']['requests'])
    sample_doc = read_json(PARENT/'sample.json')
    sample = sample_doc['sample']
    _require(sample_doc['source_manifest_sha256']==prior['source_manifest_sha256'] and
             digest(sample_doc)==prior['sample_sha256'] and sample['seed']==17 and sample['layers']==26
             and len(full_rows)==prior['valid_count']==prior['source_count']==50076 and
             len(sample['candidate_indices'])==6385 and len(sample['query_indices'])==3193,
             'Original sample does not match training population')
    full_indices, lookup, rows, compact = _compact(sample,full_rows)
    with safe_open(str(PARENT/'checkpoint.safetensors'),framework='pt',device='cpu') as sf:
        meta=sf.metadata()
        _require(meta['run_identity']==sealed.SAMPLED_ID and meta['sample_sha256']==digest(sample_doc),
                 'Checkpoint provenance differs')
        state=json.loads(meta['state'])
        state['best']=sf.get_tensor('best')
    state = _restore_steps(state,prior['representatives'],full_rows,sample,lookup)
    _require(all(n>=25 for n in Counter(s['category'] for s in state['steps']).values())
             and len(prior['selected_by_category'])==8, 'Original class quotas incomplete')
    keys,flags = _sample_keys(chain,rows,guard)
    monitor = runtime.memory_guard(lease,root=folder)
    try:
        def watched():
            guard()
            monitor()
        watched()
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.,(3<<30)/total))
        engine = SampledGreedy(keys,rows,compact,device='cuda',guard=watched)
        engine.restore(state)
        start = len(engine.steps)
        _require(start==1000,'Expected complete 1000-row reference')
        _extend(engine,1024)
        additions=[]
        compact_ids=[]
        for s in engine.steps[start:]:
            j=s['source_row']
            compact_ids.append(j)
            additions.append(dict(rows[j],selection_rank=s['selection_rank'],
                                  source_pool_row=full_indices[j],selection_gain=s['gain']))
        torch.cuda.synchronize()
        watched()
    finally:
        monitor.stop()
    budget(1<<20)
    guard()
    with tempfile.NamedTemporaryFile(dir=folder, prefix='.keys-', delete=False) as tmp:
        temp=Path(tmp.name)
        try:
            np.savez(tmp, keys_a1=keys['a'][0,compact_ids], keys_e1=keys['m'][0,compact_ids],
                     flags_1=flags[compact_ids], request_ids=np.array([s['request_id'] for s in additions]),
                     decode_steps=np.array([s['decode_step'] for s in additions],dtype=np.int64))
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(temp,folder/'layer1_keys.npz')
        finally:
            temp.unlink(missing_ok=True)
    doc={'schema':'capacity-grid-1024-extension-v1','passed':True,'base_count':start,
         'total_count':1024,'parent_selection_sha256':PARENT_SELECTION_SHA,'checkpoint_sha256':CHECKPOINT_SHA,
         'sample_file_sha256':SAMPLE_SHA,'sample_sha256':digest(sample_doc),
         'build_manifest_sha256':prior['source_manifest_sha256'],'training_request_count':len(chain['build']['traces']),
         'candidate_count':len(sample['candidate_indices']),'gain_query_count':len(sample['query_indices']),
         'selection_rank_base':0,'source':'unchanged 1000 selection plus next 24 sampled greedy winners',
         'additions':additions,'layer1_keys_sha256':sha_file(folder/'layer1_keys.npz')}
    guard()
    atomic_json(output,dict(doc,identity=digest(doc)))
    return output
