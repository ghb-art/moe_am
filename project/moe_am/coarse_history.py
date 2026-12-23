"""Streaming 8/32 histories and an offline-only adapter to the frozen matcher.

This module does not load the language model or start collection.  Both the
full history and its representative subset use this same routing code.  The
old fifty-request leave-one-out benchmark is deliberately left unchanged.
"""
from pathlib import Path
import json
import os

import numpy as np

from .common import atomic_json, sha_file
from .history_bitwidth_codec import (raw_bf16, bf16_float, symmetric_encode,
                                    row_states)

LAYERS = tuple(range(2, 27))
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'


def valid_flags(flags):
    """Two valid keys and two finite values; a finite zero value is legal."""
    return np.asarray(flags, np.uint8) == np.uint8(0x55)


def _manifest_items(manifest):
    if manifest.get('model_revision') != REVISION or not manifest.get('passed'):
        raise ValueError('Expected committed pinned DeepSeek native trajectories')
    items = sorted(manifest['traces'], key=lambda x: str(x['id']))
    if len({str(x['id']) for x in items}) != len(items):
        raise ValueError('Duplicate source request')
    for item in items:
        if (not isinstance(item.get('domain'), str) or not item['domain']
                or not isinstance(item.get('document_group'), str)
                or not item['document_group']
                or type(item.get('n_decode')) is not int
                or not 0 <= item['n_decode'] <= 64):
            raise ValueError('Missing source domain/group or invalid decode count')
    return items


def build_full(manifest_path, folder, gate, *, budget, guard=lambda: None):
    """Read one native request at a time; never concatenate all BF16 traces.

    Keys retain FP32, native CPU projection followed by the existing NumPy
    center/L2 function. Projection shape is one complete request D x H, with
    decode zero removed *after* projection. Both banks share these exact keys.
    """
    import torch
    from .coarse_layout import write_bank
    from .history_evaluation import _normalized_projected

    manifest_path, folder = Path(manifest_path), Path(folder)
    manifest = json.loads(manifest_path.read_text())
    items = _manifest_items(manifest)
    count = sum(max(0, x['n_decode'] - 1) for x in items)
    if count < 1:
        raise ValueError('No legal history endpoint u>=1')
    # Work files are the full bank itself, not a second in-memory source copy.
    work = folder.parent / (folder.name + '.building')
    if work.exists():
        raise ValueError('Unsealed build directory exists; inspect before rebuilding')
    work.mkdir(parents=True)
    shapes = {'values_a': ((count,27,2048),np.int8),
              'values_m': ((count,27,2048),np.int8),
              'scales': ((count,2,27),np.float32),
              'keys_a': ((25,count,64),np.float32),
              'keys_m': ((25,count,64),np.float32),
              'flags': ((25,count),np.uint8)}
    arrays = {name: np.lib.format.open_memmap(work/(name+'.npy'), mode='w+',
                  shape=shape, dtype=dtype) for name,(shape,dtype) in shapes.items()}
    coordinates, offset = [], 0
    source_proofs = []
    for item in items:
        guard()
        path = Path(item['trace_path'])
        if sha_file(path) != item['trace_sha256']:
            raise ValueError('Native source trace SHA differs: '+item['id'])
        d = item['n_decode']; n = max(0,d-1)
        raw = {branch:raw_bf16(path,branch) for branch in ('a','ffn')}
        if any(x.shape != (d,27,2048) for x in raw.values()):
            raise ValueError('Native source a/m geometry differs')
        finite_values = {}
        for bi, (name, branch) in enumerate((('values_a','a'),('values_m','ffn'))):
            finite = np.empty((n,27),bool)
            for u in range(1,d):
                guard()
                values = bf16_float(raw[branch][u])
                codes, scales, good = symmetric_encode(values,8)
                arrays[name][offset+u-1] = codes
                arrays['scales'][offset+u-1,bi] = scales
                finite[u-1] = good
            finite_values[branch] = finite
        for li, target in enumerate(LAYERS):
            guard(); parts = []
            for keyname,branch,source in (('keys_a','a',target-1),('keys_m','ffn',target-2)):
                # Original BF16 rows, not INT8 reconstructions, define keys.
                matrix = torch.from_numpy(bf16_float(raw[branch][:,source])).to(torch.bfloat16)
                keys, valid, zero = _normalized_projected(gate,target,matrix,64)
                arrays[keyname][li,offset:offset+n] = keys[1:]
                parts.append((valid[1:],zero[1:]))
            arrays['flags'][li,offset:offset+n] = row_states(
                *parts[0],*parts[1],finite_values['a'][:,target],
                finite_values['ffn'][:,target-1])
        coordinates.extend({'request_id':str(item['id']),'decode_step':u,
                            'domain':item['domain'],'document_group':item['document_group']}
                           for u in range(1,d))
        source_proofs.append({k:item[k] for k in ('id','n_decode','trace_sha256')})
        offset += n
        del raw, finite_values
        print(json.dumps({'phase':'full_bank_build','requests':len(source_proofs),
                          'total_requests':len(items),'candidate_rows':offset}),flush=True)
    for array in arrays.values():
        array.flush()
    # Adopt the existing payload files rather than copying their 2+ GB again.
    # write_bank has an explicit in-place sealing path for these exact arrays.
    provenance = {'source_manifest_sha256':sha_file(manifest_path),
                  'model_revision':REVISION,'source_proofs':source_proofs,
                  'projection_geometry':'per-request complete D rows, remove decode0 after projection',
                  'online_history':False,'query_rule':'joint paired a[l-1], m[l-2]',
                  'key_source':'native BF16 a/m before INT8 quantization'}
    proof = write_bank(work, arrays['values_a'],arrays['values_m'],arrays['scales'],
                      {'a':arrays['keys_a'],'m':arrays['keys_m']},arrays['flags'],
                      coordinates,provenance=provenance,budget=budget,guard=guard,
                      adopt_existing=True)
    if folder.exists():
        raise ValueError('Destination already exists; never replace a committed bank')
    os.rename(work,folder)
    return proof


class OfflineHistory:
    """Borrow a self-contained bank; no online or dynamic fine bank is created."""
    def __init__(self, bank, gate, module, provider):
        self.bank, self.gate, self.module, self.provider = bank, gate, module, provider
        self.coordinates = bank['coordinates']
        self.layers = LAYERS

    def for_request(self, rid, document_group):
        return OfflineRequest(self,str(rid),str(document_group))


class OfflineRequest:
    def __init__(self, history, rid, group):
        self.history = history
        self.predicted = set()
        self.step = None
        bank = history.bank
        self.allowed = np.packbits(np.asarray([
            c['request_id'] != rid and c['document_group'] != group
            for c in bank['coordinates']],np.uint8),bitorder='little')
        self.raw_count = sum(c['request_id'] != rid and c['document_group'] != group
                             for c in bank['coordinates'])
        self.matcher = history.module.Matcher(*history.provider,32)
        empty_key = np.empty((0,64),np.float32)
        empty_factor = np.empty(0,np.float32)
        empty_flag = np.empty(0,np.uint8)
        empty = (empty_key,empty_key,empty_factor,empty_factor,empty_flag,empty_flag)
        for li,layer in enumerate(LAYERS):
            gamma,weight = history.gate.layers[layer]
            self.matcher.add_layer(layer,gamma,weight,
                (bank['keys']['a'][li],bank['keys']['m'][li],empty_factor,
                 empty_factor,bank['flags'][li],self.allowed),empty)

    def begin_token(self, step):
        if type(step) is not int or step < 0 or self.step is not None:
            raise ValueError('Expected next real token')
        self.step = step
        self.predicted.clear()

    def predict(self, target, z, query_a, query_m):
        if self.step is None or target not in LAYERS or target in self.predicted:
            raise ValueError('One prediction per target and token')
        matched = self.matcher.match(target,query_a,query_m,0)  # no online rows
        reason = None
        for i in range(2):
            if not matched.valid[i]:
                reason = 'zero_query' if matched.zero[i] else 'nonfinite_query'
                break
        winner = matched.winners[0]
        index = int(winner.index) if reason is None else -1
        bank = self.history.bank
        if index < 0:
            reason = reason or ('no_history' if not self.raw_count else 'no_valid_candidate')
            state,ids,finite = self.matcher.route(target,z,z,z,False)
            coordinate = None
        else:
            state,ids,finite = self.matcher.route_packed(target,z,
                bank['values_m'][index,target-1],bank['values_a'][index,target],
                float(bank['scales'][index,1,target-1]),
                float(bank['scales'][index,0,target]),8,True)
            coordinate = bank['coordinates'][index]
        if not finite:
            reason, coordinate = 'nonfinite_composed_state', None
        self.predicted.add(target)
        return {'ids':ids.tolist(),'state':state,'candidate':coordinate,
                'fallback_reason':reason,'valid_candidates':int(matched.valid_candidates),
                'raw_candidates':self.raw_count,'score':float(winner.score) if index>=0 else None}

    def finish_token(self):
        if self.step is None or self.predicted != set(LAYERS):
            raise ValueError('Missing target predictions')
        self.step = None

    def close(self):
        if self.step is not None:
            raise ValueError('Incomplete token at request close')
        self.matcher = None
