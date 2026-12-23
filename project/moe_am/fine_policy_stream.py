"""Causal 2500-coarse/500-fine policy comparison on real compact decode traces.

This module does not collect data or modify old experiments.  The caller owns
resource admission, supplies a sealed request manifest and a verified bank,
and invokes one policy/phase at a time.  Both FIFO and candidate policies use
the same existing BF16 residual, CPU query, paired-value, gamma-only Gate and
real native Top-6 paths.  No model GPU forward is executed here.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import csv
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import tempfile
import time

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from . import wildchat_oneahead_replay as replay

POLICIES = ('fifo', 'lru', 'clock')
CATEGORIES = ('knowledge','math','code','writing','summary','translation','planning','chat')
SCHEMA = 'wildchat-fine500-policy-stream-v1'
LOCK_SCHEMA = 'wildchat-fine500-policy-lock-v1'
COARSE_CAPACITY = 2500
FINE_CAPACITY = 500
MODEL_REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
EXPERIMENT_ROOT = Path('/opt/moe/data/results/deepseek_coarse2500_fifo500_v1')
COORDINATES = ('decode_steps','input_token_ids','next_token_ids','absolute_positions')
QUALITY_METRICS = ('recall_at_6','exact_match','fine_selected_rate','fallback_rate',
                   'mean_raw_candidates','mean_valid_candidates')
EXPLORATION = 'explore_previously_used360'
CONFIRMATION = 'confirm_fresh40'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ordered_rows(rows, *, seed=17, categories=CATEGORIES, per_category=50):
    """Seed-shuffle classes, with explicit exploration preceding confirmation.

    When the two fixed analysis_split labels are present, both must be complete
    and class-balanced.  The production 400 stream must be 45+5 per category.
    Otherwise retain the original one-stage interleaving.  This ordering does
    not itself select or lock any policy, nor does it reset fine history.
    """
    categories=tuple(categories); rows=list(rows)
    require(len(categories)>1 and len(set(categories))==len(categories)
            and type(per_category) is int and per_category>0, 'Invalid category quota')
    groups={c:[] for c in categories}; ids=set(); source_groups=set()
    for row in rows:
        replay._row(row)
        require(row['id'] not in ids and row['document_group'] not in source_groups,
                'Duplicate request or document group in evaluation')
        require(row['category'] in groups, 'Unrecognized evaluation category')
        ids.add(row['id']);source_groups.add(row['document_group'])
        groups[row['category']].append(dict(row))
    require(all(len(x)==per_category for x in groups.values()), 'Evaluation category quota differs')
    stage_values={row.get('analysis_split') for row in rows}
    staged=bool(stage_values & {EXPLORATION,CONFIRMATION})
    if staged:
        require(stage_values=={EXPLORATION,CONFIRMATION},
                'Staged evaluation requires explicit exploration and confirmation labels on every row')
        staged_groups={split:{c:[row for row in groups[c] if row['analysis_split']==split]
                              for c in categories} for split in (EXPLORATION,CONFIRMATION)}
        quotas={split:{len(staged_groups[split][c]) for c in categories} for split in staged_groups}
        require(all(len(counts)==1 and next(iter(counts))>0 for counts in quotas.values()),
                'Each analysis stage must have a positive, equal count per category')
        if set(categories)==set(CATEGORIES) and per_category==50:
            require(quotas[EXPLORATION]=={45} and quotas[CONFIRMATION]=={5},
                    'The 400-request stream must contain 45 exploration and 5 fresh confirmation per category')
        stages=[staged_groups[EXPLORATION],staged_groups[CONFIRMATION]]
    else:
        stages=[groups]
    rng=random.Random(seed);result=[]
    for stage in stages:
        cycle=list(sorted(categories));rng.shuffle(cycle)
        if result and cycle[0]==result[-1]['category']:
            cycle=cycle[1:]+cycle[:1]
        for category in sorted(categories):
            stage[category].sort(key=lambda r:r['id']);rng.shuffle(stage[category])
        size=len(stage[cycle[0]])
        result.extend(stage[category][position] for position in range(size) for category in cycle)
    require(len(result)==len(rows) and all(result[i]['category']!=result[i-1]['category']
            for i in range(1,len(result))), 'Interleaving did not preserve unique alternating categories')
    return result


def validate_disjoint(rows, coordinates):
    ids={r['id'] for r in rows};groups={r['document_group'] for r in rows}
    require(not any(c['request_id'] in ids or c['document_group'] in groups for c in coordinates),
            'Evaluation request or document group overlaps the fixed coarse bank')


def native_to_compact(raw, row, *, guard=lambda:None):
    """Convert a sealed native a1..26/m1..26/dense0 trace after exact z audit."""
    import torch
    from .wildchat_oneahead_collect import reconstruct_residuals, validate_compact
    guard();count=int(row['n_decode'])
    require(0<=count<=64, 'Invalid real decode length')
    expected={'a':(count,26,2048),'ffn':(count,26,2048),'dense_m0':(count,2048),
              'router_residual':(count,26,2048),'expert_ids':(count,26,6)}
    for name, shape in expected.items():
        require(name in raw and isinstance(raw[name],torch.Tensor)
                and tuple(raw[name].shape)==shape and raw[name].device.type=='cpu',
                'Missing native source tensor or invalid shape: '+name)
    require(all(raw[k].dtype==torch.bfloat16 for k in ('a','ffn','dense_m0','router_residual')),
            'Native residual/source dtype is not BF16')
    compact={'a':raw['a'].contiguous(),
             'ffn':torch.cat((raw['dense_m0'][:,None,:],raw['ffn'][:,:25,:]),dim=1).contiguous(),
             'source_z1':raw['router_residual'][:,0,:].contiguous(),
             'expert_ids':raw['expert_ids'].contiguous()}
    for name in COORDINATES:
        require(name in raw, 'Native source lacks actual decode coordinate: '+name)
        compact[name]=raw[name].contiguous()
    validate_compact(compact,count)
    rebuilt=reconstruct_residuals(compact)
    require(torch.equal(rebuilt.contiguous().view(torch.uint8),
                        raw['router_residual'].contiguous().view(torch.uint8)),
            'Native 26-layer BF16 residual replay differs bitwise')
    guard();return compact


def load_trace(row, *, guard=lambda:None, loaders=None):
    """Load one real request from a pluggable cohort, validating its identity.

    Built-ins: oneahead/new_compact committed packets; coarse_validation native
    safetensors; fine_test sealed gzip-native. A caller may register other
    trusted ``loader(row)`` functions by exact ``trace_format`` string.
    """
    guard();kind=row.get('trace_format')
    if loaders and kind in loaders:
        arrays=loaders[kind](row)
    elif kind in ('oneahead','new_compact'):
        require(isinstance(row.get('collection_root'),str), 'Compact trace needs collection_root')
        arrays=replay.load_request(row,row['collection_root'])
    elif kind=='coarse_validation':
        from .fine_sim_lru_replay import load_trace as load_native
        arrays=native_to_compact(load_native(row),row,guard=guard)
    elif kind=='fine_test':
        from .fine_lossless_store import decode_trace
        arrays=native_to_compact(decode_trace(row),row,guard=guard)
    else:
        raise ValueError('Unknown or unregistered trace format: '+str(kind))
    count=replay.validate_arrays(arrays)
    require(type(row.get('n_decode')) is int and row['n_decode']==count,
            'Loader returned different actual decode steps')
    guard();return arrays


class PolicyHistory(replay.StreamHistory):
    """Reuse original live actor with the same 2500 bank and 500 fine slots."""
    def __init__(self, arrays, coordinates, context, *, policy, lease=None,
                 coarse_capacity=COARSE_CAPACITY, fine_capacity=FINE_CAPACITY):
        from .fifo_capacity_core import _bank_arrays
        require(policy in POLICIES and coarse_capacity==COARSE_CAPACITY
                and fine_capacity==FINE_CAPACITY, 'Policy comparison needs the fixed 2500/500 geometry')
        self.arrays,self.coordinates,self.context=_bank_arrays(arrays),tuple(coordinates),context
        require(len(self.coordinates)==coarse_capacity, 'Expected exactly 2500 fixed coarse rows')
        self.policy,self.lease=policy,lease
        # The unchanged live actor checks only coarse_fifo64 vs coarse_only;
        # this historical arm name means dynamic fine history is enabled.
        self.arm='coarse_fifo64'
        self.coarse_ids=frozenset(str(c['request_id']) for c in coordinates)
        self._request=None;self.reset_stream()

    def reset_stream(self):
        from .fine_replacement_policy import make_fine_state
        replay.require(self._request is None or self._request.closed, 'Cannot reset an unfinished request')
        self._request=None
        self.state=make_fine_state(self.arrays,self.coordinates,policy=self.policy,capacity=FINE_CAPACITY)
        self.completed_requests,self.completed_groups={},{}


def state_signature(history):
    """Hash causal resident identity and policy state after a complete request."""
    state=history.state
    slots=[]
    for slot in state.lru_slots:
        slots.append({'slot':int(slot),'coordinate':state.coordinates[slot],
            'published':int(state._published[slot]),'generation':int(state._generation[slot]),
            'prediction_uses':int(state._prediction_uses[slot]),
            'similarity_refreshes':int(state._similarity_refreshes[slot]),
            'clock_seen':int(state._clock_seen_uses[slot]) if history.policy=='clock' else None})
    return digest({'policy':history.policy,'capacity':state.capacity,'sequence':state.sequence,
        'last_seen':state._last_seen,'counters':dict(state.counters),'slots':slots,
        'completed_requests':history.completed_requests,'completed_groups':history.completed_groups,
        'policy_scans':getattr(state,'policy_scans',0),
        'policy_second_chances':getattr(state,'policy_second_chances',0)})


def semantic_signature(result):
    """Quality audit is out-of-timing; bind both predictions and publications."""
    return digest({'events':result['events'],'updates':result['lifecycle']['updates']})


def _mean(values):
    values=[v for v in values if v is not None]
    return statistics.mean(values) if values else None


def quality_statistics(result, row, policy):
    grouped=defaultdict(list)
    for event in result['events']:
        grouped[event['scope'],event['target_layer']].append(event)
    layers=[];requests=[]
    for scope in replay.SCOPES:
        for layer in replay.TARGETS:
            part=grouped[scope,layer]
            layers.append(dict(request_id=row['id'],category=row['category'],policy=policy,
                analysis_split=row.get('analysis_split','unspecified'),scope=scope,target_layer=layer,n_events=len(part),
                recall_at_6=_mean([x['recall_at_6'] for x in part]),
                exact_match=_mean([x['exact_match'] for x in part]),
                fine_selected_rate=_mean([int(x.get('candidate_source')=='fine') for x in part]),
                fallback_rate=_mean([int(x.get('fallback_reason') is not None) for x in part]),
                mean_raw_candidates=_mean([x['raw_candidates'] for x in part]),
                mean_valid_candidates=_mean([x['valid_candidates'] for x in part])))
        active=[x for x in layers if x['scope']==scope and x['n_events']]
        requests.append(dict(request_id=row['id'],category=row['category'],policy=policy,scope=scope,
            analysis_split=row.get('analysis_split','unspecified'),n_events=sum(x['n_events'] for x in active),valid_layers=len(active),
            **{name:_mean([x[name] for x in active]) for name in QUALITY_METRICS}))
    return layers,requests


def _file_token(row):
    return hashlib.sha256(str(row['id']).encode('utf-8')).hexdigest()[:24]


def _binding(history, rows, *, phase, seed, model_identity, bank_identity, timing=None):
    require(isinstance(model_identity,str) and model_identity and isinstance(bank_identity,str) and bank_identity,
            'Explicit frozen model and coarse-bank identities are required')
    return {'schema':SCHEMA,'phase':phase,'policy':history.policy,'coarse_capacity':COARSE_CAPACITY,
            'fine_capacity':FINE_CAPACITY,'model_revision':MODEL_REVISION,
            'model_identity':model_identity,'bank_identity':bank_identity,'seed':seed,
            'rows_sha256':digest(rows),'ordered_ids':[r['id'] for r in rows],
            'timing':timing}


def _prepare_output(output, binding):
    output=Path(output).resolve()
    root=EXPERIMENT_ROOT.resolve()
    require(output!=root and output.is_relative_to(root),
            'Output must be in the independent fine500 experiment directory')
    output.mkdir(parents=True,exist_ok=True)
    path=output/'binding.json'
    if path.exists():
        require(read_json(path)==binding, 'Existing output binding changed')
    else:
        require(not any(output.iterdir()), 'Refusing to claim a nonempty unbound directory')
        atomic_json(path,binding)
    (output/'requests').mkdir(exist_ok=True)
    return output


def _csv_once(path, rows):
    """Publish a deterministic aggregate without overwriting another result."""
    path=Path(path);rows=list(rows);require(bool(rows), 'No aggregate rows')
    fields=list(rows[0]);require(all(list(x)==fields for x in rows), 'CSV row schema changed')
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',newline='',prefix='.aggregate-',
                                     dir=path.parent,delete=False) as stream:
        temp=Path(stream.name)
        try:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
            stream.flush();os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True);raise
    try:
        if path.exists():
            require(sha_file(path)==sha_file(temp), 'Existing aggregate differs')
        else:
            os.link(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def _quality_aggregate(output, records):
    by_request=[r for rec in records for r in rec['requests']]
    by_request_layer=[r for rec in records for r in rec['layers']]
    _csv_once(output/'accuracy_by_request.csv',by_request)
    _csv_once(output/'accuracy_by_request_layer.csv',by_request_layer)
    by_layer=[]
    for scope in replay.SCOPES:
        for layer in replay.TARGETS:
            part=[x for x in by_request_layer if x['scope']==scope and x['target_layer']==layer and x['n_events']]
            by_layer.append({'policy':records[0]['policy'],'scope':scope,'target_layer':layer,
                'requests':len(part),'n_events':sum(x['n_events'] for x in part),
                **{name:_mean([x[name] for x in part]) for name in QUALITY_METRICS}})
    _csv_once(output/'accuracy_by_layer.csv',by_layer)
    return {name:sha_file(output/name) for name in
            ('accuracy_by_request.csv','accuracy_by_request_layer.csv','accuracy_by_layer.csv')}


def run_quality(history, rows, loader, output, *, model_identity, bank_identity, seed=17,
                categories=CATEGORIES, per_category=50, lease=None):
    """Replay one full causal stream and seal a recoverable receipt per request.

    On restart sealed earlier requests are replayed without overwriting their
    output, reconstructing the fine state and verifying event+state digests.
    This avoids persisting any fine payload copies or trusting a partial state.
    """
    rows=ordered_rows(rows,seed=seed,categories=categories,per_category=per_category)
    validate_disjoint(rows,history.coordinates)
    binding=_binding(history,rows,phase='quality',seed=seed,model_identity=model_identity,
                     bank_identity=bank_identity)
    output=_prepare_output(output,binding);complete=output/'complete.json'
    if complete.exists():
        receipt=read_json(complete)
        require(receipt.get('passed') and receipt.get('binding_sha256')==digest(binding),
                'Completed quality identity differs')
        for name,expected in receipt['outputs'].items():
            require(sha_file(output/name)==expected, 'Completed aggregate changed: '+name)
        return receipt
    history.reset_stream();records=[];gap=False
    for position,row in enumerate(rows):
        check_lease(lease)
        path=output/'requests'/f'{position:04d}_{_file_token(row)}.json'
        existing=path.exists()
        if gap and existing:raise ValueError('Non-contiguous committed request receipts')
        if not existing:gap=True
        prior=read_json(path) if existing else None
        before=state_signature(history)
        arrays=loader(row)
        result=replay.replay(history,row,arrays,audit=True,lease=lease)
        layers,requests=quality_statistics(result,row,history.policy)
        record={'schema':SCHEMA,'passed':True,'phase':'quality','policy':history.policy,
            'position':position,'request_id':row['id'],'category':row['category'],
            'source_sha256':digest(row),'decode_steps':result['decode_steps'],
            'binding_sha256':digest(binding),'state_before_sha256':before,
            'state_after_sha256':state_signature(history),'semantic_sha256':semantic_signature(result),
            'layers':layers,'requests':requests}
        if existing:
            require(prior==record,'Replayed completed request differs from its sealed receipt')
        else:
            check_lease(lease);atomic_json(path,record)
        records.append(record)
        del arrays,result
        if (position+1)%10==0:
            print(json.dumps({'phase':'quality','policy':history.policy,'requests':position+1,
                              'total':len(rows),'reconstructed':existing}),flush=True)
    check_lease(lease);outputs=_quality_aggregate(output,records)
    receipt={'passed':True,'schema':SCHEMA,'phase':'quality','policy':history.policy,
        'binding_sha256':digest(binding),'request_count':len(records),
        'request_receipts':{f'{i:04d}_{_file_token(row)}.json':sha_file(output/'requests'/f'{i:04d}_{_file_token(row)}.json')
                            for i,row in enumerate(rows)},
        'outputs':outputs,'main_excludes_decode0':True,'first_decode_separate':True,
        'cold_start':'empty fine history before full stream','fine_publication':'completed true Tokens only',
        'accuracy_timing':'not a performance measurement','at':now()}
    atomic_json(complete,receipt);return receipt


def policy_order(position, *, seed=17, round_index=0):
    """Rotate a frozen seeded base so each policy occupies each position."""
    require(type(position) is int and position>=0 and type(round_index) is int and round_index>=0,
            'Policy-order coordinates must be nonnegative integers')
    base=list(POLICIES);random.Random(seed).shuffle(base)
    k=(position+round_index)%len(base)
    return tuple(base[k:]+base[:k])


def create_histories(arrays, coordinates, context, residual_module, *, lease=None):
    """Borrow the same coarse payload and allocate one independent 500-slot state each."""
    histories={policy:PolicyHistory(arrays,coordinates,context,policy=policy,lease=lease)
               for policy in POLICIES}
    for history in histories.values():history._wildchat_residual_module=residual_module
    return histories


def _validate_histories(histories):
    require(set(histories)==set(POLICIES), 'Exactly FIFO, LRU and CLOCK histories are required')
    first=histories[POLICIES[0]]
    for name in POLICIES:
        history=histories[name]
        require(history.policy==name and history.state.capacity==FINE_CAPACITY
                and len(history.coordinates)==COARSE_CAPACITY, 'Policy or fixed geometry differs')
        require(history.coordinates==first.coordinates, 'Coarse candidate identities differ')
        for key in ('keys_a','keys_m','values_a','values_m','flags'):
            import numpy as np
            require(np.shares_memory(history.arrays[key],first.arrays[key]),
                    'Policies must share exactly one read-only coarse backing')
        require(history.context is first.context, 'Policies must share the same CPU Gate/context')
    return first


def _shared_binding(histories, rows, *, phase, seed, model_identity, bank_identity, timing=None):
    _validate_histories(histories)
    require(isinstance(model_identity,str) and model_identity and isinstance(bank_identity,str) and bank_identity,
            'Explicit frozen model and coarse-bank identities are required')
    staged=any(row.get('analysis_split') in (EXPLORATION,CONFIRMATION) for row in rows)
    return {'schema':SCHEMA,'phase':phase,'policies':list(POLICIES),'coarse_capacity':COARSE_CAPACITY,
            'fine_capacity':FINE_CAPACITY,'model_revision':MODEL_REVISION,
            'model_identity':model_identity,'bank_identity':bank_identity,'seed':seed,
            'rows_sha256':digest(rows),'ordered_ids':[r['id'] for r in rows],'timing':timing,
            'policy_schedule':'seeded base rotated by request position and timing round',
            'request_order':('exploration then fresh confirmation; seeded category alternation in each stage'
                             if staged else 'seeded category alternation'),
            'exploration_count':sum(r.get('analysis_split')==EXPLORATION for r in rows) if staged else None,
            'fine_history_between_analysis_stages':'continues without reset' if staged else 'not applicable'}


def _quality_aggregate_paired(output, records, categories, *, prefix=''):
    by_request=[entry for rec in records for name in POLICIES for entry in rec['policies'][name]['requests']]
    by_request_layer=[entry for rec in records for name in POLICIES for entry in rec['policies'][name]['layers']]
    _csv_once(output/(prefix+'accuracy_by_request.csv'),by_request)
    _csv_once(output/(prefix+'accuracy_by_request_layer.csv'),by_request_layer)
    by_layer=[]
    for policy in POLICIES:
        for scope in replay.SCOPES:
            for layer in replay.TARGETS:
                class_rows=[]
                for category in categories:
                    part=[x for x in by_request_layer if x['policy']==policy and x['scope']==scope
                          and x['target_layer']==layer and x['category']==category and x['n_events']]
                    item={'policy':policy,'scope':scope,'target_layer':layer,'category':category,
                        'requests':len(part),'n_events':sum(x['n_events'] for x in part),
                        **{name:_mean([x[name] for x in part]) for name in QUALITY_METRICS}}
                    by_layer.append(item);class_rows.append(item)
                active=[x for x in class_rows if x['requests']]
                by_layer.append({'policy':policy,'scope':scope,'target_layer':layer,'category':'all',
                    'requests':sum(x['requests'] for x in active),'n_events':sum(x['n_events'] for x in active),
                    **{name:_mean([x[name] for x in active]) for name in QUALITY_METRICS}})
    _csv_once(output/(prefix+'accuracy_by_layer.csv'),by_layer)
    return {prefix+name:sha_file(output/(prefix+name)) for name in
            ('accuracy_by_request.csv','accuracy_by_request_layer.csv','accuracy_by_layer.csv')}


def _completed(output,binding):
    path=output/'complete.json'
    if not path.exists():return None
    receipt=read_json(path)
    require(receipt.get('passed') and receipt.get('binding_sha256')==digest(binding),
            'Completed stream binding changed')
    for name,expected in receipt['outputs'].items():
        require(sha_file(output/name)==expected,'Completed aggregate changed: '+name)
    for name,expected in receipt['request_receipts'].items():
        require(sha_file(output/'requests'/name)==expected,'Completed request receipt changed: '+name)
    return receipt


def _stage_boundary(rows, stop_after, lock_path, binding):
    staged=any(r.get('analysis_split') in (EXPLORATION,CONFIRMATION) for r in rows)
    if not staged:
        require(stop_after is None and lock_path is None, 'Stage controls require explicit staged data')
        return len(rows),False
    boundary=sum(r.get('analysis_split')==EXPLORATION for r in rows)
    require(0<boundary<len(rows)
            and all(r.get('analysis_split')==EXPLORATION for r in rows[:boundary])
            and all(r.get('analysis_split')==CONFIRMATION for r in rows[boundary:]),
            'Exploration must precede every confirmation request')
    if stop_after is not None:
        require(type(stop_after) is int and stop_after==boundary and lock_path is None,
                'Exploration-only stop must be exactly the stage boundary')
        return boundary,True
    require(lock_path is not None,'Policy lock is required before consuming confirmation requests')
    _verify_policy_lock(lock_path,binding)
    return len(rows),False


def _partial_completed(output,binding,limit):
    path=output/'exploration_complete.json'
    if not path.exists():return None
    receipt=read_json(path)
    require(receipt.get('passed') and receipt.get('binding_sha256')==digest(binding)
            and receipt.get('request_count')==limit and receipt.get('confirmation_seen') is False,
            'Exploration receipt binding or boundary differs')
    for name,expected in receipt['outputs'].items():
        require(sha_file(output/name)==expected,'Exploration aggregate changed: '+name)
    for name,expected in receipt['request_receipts'].items():
        require(sha_file(output/'requests'/name)==expected,'Exploration request receipt changed: '+name)
    return receipt


def run_quality_paired(histories, rows, loader, output, *, model_identity, bank_identity, seed=17,
                       categories=CATEGORIES, per_category=50, lease=None,
                       stop_after=None, lock_path=None):
    """Use one shared bank/trace, rotating independent policies once per request.

    Request publication is atomic only after all three complete. On recovery,
    replay each sealed prefix request to reconstruct each policy's exact state;
    verify its event and final-state digests, then continue at the first gap.
    """
    first=_validate_histories(histories)
    rows=ordered_rows(rows,seed=seed,categories=categories,per_category=per_category)
    validate_disjoint(rows,first.coordinates)
    binding=_shared_binding(histories,rows,phase='quality',seed=seed,model_identity=model_identity,
                            bank_identity=bank_identity)
    output=_prepare_output(output,binding)
    limit,partial=_stage_boundary(rows,stop_after,lock_path,binding)
    if partial:
        saved=_partial_completed(output,binding,limit)
        if saved is not None:return saved
    complete=_completed(output,binding)
    if complete is not None:return complete
    for history in histories.values():history.reset_stream()
    records=[];gap=False
    for position,row in enumerate(rows):
        if position>=limit:break
        check_lease(lease)
        path=output/'requests'/f'{position:04d}_{_file_token(row)}.json'
        existing=path.exists()
        if gap and existing:raise ValueError('Non-contiguous committed request receipts')
        if not existing:gap=True
        prior=read_json(path) if existing else None
        arrays=loader(row);policies={};order=policy_order(position,seed=seed)
        for name in order:
            check_lease(lease);history=histories[name];before=state_signature(history)
            result=replay.replay(history,row,arrays,audit=True,lease=lease)
            layers,requests=quality_statistics(result,row,name)
            policies[name]={'state_before_sha256':before,'state_after_sha256':state_signature(history),
                'semantic_sha256':semantic_signature(result),'decode_steps':result['decode_steps'],
                'layers':layers,'requests':requests}
            del result
        record={'schema':SCHEMA,'passed':True,'phase':'quality','position':position,
            'request_id':row['id'],'category':row['category'],'source_sha256':digest(row),
            'binding_sha256':digest(binding),'policy_order':list(order),'policies':policies}
        if existing:require(prior==record,'Replayed request differs from its sealed three-policy receipt')
        else:check_lease(lease);atomic_json(path,record)
        records.append(record);del arrays
        if (position+1)%10==0:
            print(json.dumps({'phase':'quality','requests':position+1,'total':len(rows),
                              'reconstructed':existing}),flush=True)
    check_lease(lease);outputs=_quality_aggregate_paired(output,records,categories,
                                                         prefix='exploration_' if partial else '')
    receipt={'passed':True,'schema':SCHEMA,'phase':'quality','policies':list(POLICIES),
        'binding_sha256':digest(binding),'request_count':len(records),
        'request_receipts':{f'{i:04d}_{_file_token(row)}.json':sha_file(output/'requests'/f'{i:04d}_{_file_token(row)}.json')
                            for i,row in enumerate(rows[:limit])},'outputs':outputs,
        'main_excludes_decode0':True,'first_decode_separate':True,
        'cold_start':'each fine history empty before full stream; persists across requests',
        'policy_order':'per-request rotation of seeded base',
        'confirmation_limit':'fresh confirmation follows exploration in the same continuous fine-history stream; not an independent empty-cache run'
            if binding['request_order'].startswith('exploration') else 'not applicable',
        'fine_publication':'completed true Tokens only','accuracy_timing':'not a timing measurement',
        'confirmation_seen':False if partial else bool(binding['request_order'].startswith('exploration')),
        'stage':'exploration_only' if partial else 'full_stream','at':now()}
    atomic_json(output/('exploration_complete.json' if partial else 'complete.json'),receipt);return receipt


def _quantile(values,q):
    values=sorted(values)
    if not values:return None
    index=(len(values)-1)*q;left=int(index);right=min(left+1,len(values)-1)
    return values[left]+(index-left)*(values[right]-values[left])


def _timed_episode(history, row, arrays, count, *, lease=None):
    """Lightweight CPU replay with independent prediction and Token clocks.

    ``core`` starts at the original CPU predictor entry and ends when its ID
    list is returned. ``ready`` starts when the current CPU a/m inputs are
    available to the replay driver and ends at that same ID return; it also
    includes input reads, real residual reconstruction and branch reveals.
    Token wall includes the full real-token commit and replacement maintenance.
    Tensor loading, truth scoring, hashing and output formatting are outside.
    """
    descriptor=replay._row(row);check_lease(lease)
    setup_start=time.perf_counter_ns()
    request=history.for_request(descriptor,audit=False);residual=replay._residual()
    setup_ns=time.perf_counter_ns()-setup_start
    original=request.predictor.predict
    event_start=0;current_step=0;current_layer=0;events=[];tokens=[]

    def timed_predict(*args,**kwargs):
        start=time.perf_counter_ns()
        value=original(*args,**kwargs)
        end=time.perf_counter_ns()
        # IDs are already a CPU-readable list in the predictor's result here.
        events.append((current_step,current_layer,end-start,end-event_start))
        return value

    request.predictor.predict=timed_predict
    started=time.perf_counter_ns()
    try:
        for step in range(count):
            check_lease(lease);token_started=time.perf_counter_ns()
            request.begin_token(step);residual.begin_token(step)
            for target in replay.TARGETS:
                current_step,current_layer=step,target
                event_start=time.perf_counter_ns()
                m,a=arrays['ffn'][step,target-2],arrays['a'][step,target-2]
                z=residual.accept(target,m,a,arrays['source_z1'][step] if target==2 else None)
                request.reveal('m',target-2,m);request.reveal('a',target-1,a)
                request.first(target,z)
            request.reveal('m',25,arrays['ffn'][step,25])
            request.reveal('a',26,arrays['a'][step,25])
            request.finish_token();residual.finish_token()
            tokens.append((step,time.perf_counter_ns()-token_started))
        loop_ns=time.perf_counter_ns()-started
        retire_start=time.perf_counter_ns()
        request.end_request();history.retire_request(descriptor,count)
        retire_ns=time.perf_counter_ns()-retire_start
    finally:
        request.predictor.predict=original
    require(len(events)==count*len(replay.TARGETS) and len(tokens)==count,
            'Timed prediction or complete-token count differs')
    return {'events':events,'tokens':tokens,'setup_ns':setup_ns,'loop_ns':loop_ns,
            'retire_ns':retire_ns,'decode_steps':count}


def _timing_statistics(result, row, policy, round_index):
    scope_records=[];layer_records=[]
    for scope in replay.SCOPES:
        is_main=scope=='main'
        events=[x for x in result['events'] if (x[0]>0)==is_main]
        tokens=[x for x in result['tokens'] if (x[0]>0)==is_main]
        for layer in replay.TARGETS:
            part=[x for x in events if x[1]==layer]
            core=[x[2]/1000 for x in part];ready=[x[3]/1000 for x in part]
            layer_records.append({'request_id':row['id'],'category':row['category'],'policy':policy,
                'analysis_split':row.get('analysis_split','unspecified'),
                'round':round_index,'scope':scope,'target_layer':layer,'n_events':len(part),
                'core_mean_us':_mean(core),'core_p50_us':_quantile(core,.5),
                'core_p95_us':_quantile(core,.95),'ready_mean_us':_mean(ready),
                'ready_p50_us':_quantile(ready,.5),'ready_p95_us':_quantile(ready,.95)})
        core=[x[2]/1000 for x in events];ready=[x[3]/1000 for x in events]
        token=[x[1]/1e6 for x in tokens]
        scope_records.append({'request_id':row['id'],'category':row['category'],'policy':policy,
            'analysis_split':row.get('analysis_split','unspecified'),
            'round':round_index,'scope':scope,'n_events':len(events),'decode_tokens':len(tokens),
            'core_mean_us':_mean(core),'core_p50_us':_quantile(core,.5),'core_p95_us':_quantile(core,.95),
            'ready_mean_us':_mean(ready),'ready_p50_us':_quantile(ready,.5),'ready_p95_us':_quantile(ready,.95),
            'token_mean_ms':_mean(token),'token_p50_ms':_quantile(token,.5),
            'token_p95_ms':_quantile(token,.95),'token_sum_ms':sum(token) if token else None,
            'request_setup_ms':result['setup_ns']/1e6,'request_retire_ms':result['retire_ns']/1e6})
    return layer_records,scope_records


def _timing_aggregate_paired(output, records, *, prefix=''):
    by_request=[r for rec in records if rec['measured']
                for name in POLICIES for r in rec['policies'][name]['requests']]
    by_layer=[r for rec in records if rec['measured']
              for name in POLICIES for r in rec['policies'][name]['layers']]
    require(bool(by_request),'Timing sample has no measured requests')
    _csv_once(output/(prefix+'timing_by_request.csv'),by_request)
    _csv_once(output/(prefix+'timing_by_request_layer.csv'),by_layer)
    return {prefix+name:sha_file(output/(prefix+name)) for name in ('timing_by_request.csv','timing_by_request_layer.csv')}


def run_timing_paired(histories, rows, loader, output, *, model_identity, bank_identity, seed=17,
                      categories=CATEGORIES, per_category=50, round_index=0,
                      timing_request_ids=None, warmup_steps=8, lease=None,
                      stop_after=None, lock_path=None):
    """Measure rotating policies in one worker; rebuild prefix after interrupts.

    All request histories advance in the same original interleaved order. If a
    sample is supplied, other requests still advance all histories unmeasured.
    Run each round into a distinct directory, then aggregate rounds by request.
    """
    first=_validate_histories(histories)
    rows=ordered_rows(rows,seed=seed,categories=categories,per_category=per_category)
    validate_disjoint(rows,first.coordinates)
    require(type(round_index) is int and round_index>=0 and type(warmup_steps) is int and warmup_steps>=0,
            'Invalid timing round or warmup count')
    available={row['id'] for row in rows}
    measured=available if timing_request_ids is None else set(timing_request_ids)
    require(bool(measured) and measured.issubset(available), 'Timing request sample is empty or unknown')
    timing={'round':round_index,'request_ids':sorted(measured),'warmup_steps':warmup_steps,
            'clock':'time.perf_counter_ns; CPU ID available at original predictor return'}
    binding=_shared_binding(histories,rows,phase='timing',seed=seed,model_identity=model_identity,
                            bank_identity=bank_identity,timing=timing)
    output=_prepare_output(output,binding)
    limit,partial=_stage_boundary(rows,stop_after,lock_path,binding)
    if partial:
        saved=_partial_completed(output,binding,limit)
        if saved is not None:return saved
    complete=_completed(output,binding)
    if complete is not None:return complete
    for history in histories.values():history.reset_stream()
    records=[];gap=False
    # One native residual installation is shared by all three identical contexts.
    with replay._scope(first):
        staged=binding['request_order'].startswith('exploration')
        warm=next((r for r in rows if r.get('n_decode',0)>0
                   and (not staged or r.get('analysis_split')==EXPLORATION)),None)
        actual_warm=0
        if warm is not None and warmup_steps:
            arrays=loader(warm);actual_warm=min(warmup_steps,replay.validate_arrays(arrays))
            for name in policy_order(0,seed=seed,round_index=round_index):
                replay._episode(histories[name],warm,arrays,actual_warm,lease=lease)
            del arrays
        for history in histories.values():history.reset_stream()
        for position,row in enumerate(rows):
            if position>=limit:break
            check_lease(lease)
            path=output/'requests'/f'{position:04d}_{_file_token(row)}.json'
            existing=path.exists()
            if gap and existing:raise ValueError('Non-contiguous committed request receipts')
            if not existing:gap=True
            prior=read_json(path) if existing else None
            arrays=loader(row);count=replay.validate_arrays(arrays)
            order=policy_order(position,seed=seed,round_index=round_index)
            should_measure=row['id'] in measured
            results={}
            for name in order:
                check_lease(lease);history=histories[name];before=state_signature(history)
                if should_measure and not existing:
                    result=_timed_episode(history,row,arrays,count,lease=lease)
                    layers,requests=_timing_statistics(result,row,name,round_index)
                else:
                    replay._episode(history,row,arrays,count,lease=lease)
                    layers,requests=None,None
                after=state_signature(history)
                if existing:
                    old=prior['policies'][name]
                    require(old['state_before_sha256']==before and old['state_after_sha256']==after,
                            'Timing prefix reconstruction changed the causal policy state')
                    results[name]=old
                else:
                    results[name]={'state_before_sha256':before,'state_after_sha256':after,
                                   'decode_steps':count,'layers':layers,'requests':requests}
            record={'schema':SCHEMA,'passed':True,'phase':'timing','position':position,
                'request_id':row['id'],'category':row['category'],'source_sha256':digest(row),
                'binding_sha256':digest(binding),'policy_order':list(order),
                'round':round_index,'measured':should_measure,'policies':results}
            if existing:require(prior==record,'Reconstructed timing receipt metadata changed')
            else:check_lease(lease);atomic_json(path,record)
            records.append(record);del arrays
            if (position+1)%10==0:
                print(json.dumps({'phase':'timing','round':round_index,'requests':position+1,
                                  'total':len(rows),'reconstructed':existing}),flush=True)
    check_lease(lease);outputs=_timing_aggregate_paired(output,records,prefix='exploration_' if partial else '')
    receipt={'passed':True,'schema':SCHEMA,'phase':'timing','policies':list(POLICIES),
        'binding_sha256':digest(binding),'request_count':len(records),
        'measured_requests':sum(r['id'] in measured for r in rows[:limit]),
        'request_receipts':{f'{i:04d}_{_file_token(row)}.json':sha_file(output/'requests'/f'{i:04d}_{_file_token(row)}.json')
                            for i,row in enumerate(rows[:limit])},'outputs':outputs,'round':round_index,
        'warmup_decode_steps_per_policy':actual_warm,'first_decode_separate':True,
        'policy_order':'per-request and per-round rotation of seeded base',
        'confirmation_limit':'fresh confirmation follows exploration in the same continuous fine-history stream; not an independent empty-cache run'
            if binding['request_order'].startswith('exploration') else 'not applicable',
        'core_boundary':'CPU predictor call entry to returned CPU-readable expert ID list',
        'ready_boundary':'real CPU a/m available; read, true z rebuild, reveal and predict until CPU IDs returned',
        'token_boundary':'begin true Token through all predictions and true complete-Token commit',
        'excluded':'trace load/decompression, scoring native labels, audit hashing and output writing',
        'instrumentation':'two monotonic timestamps inside predictor and one at event start; equally applied',
        'actual_model_decode_overhead_measured':False,'confirmation_seen':False if partial else staged,
        'stage':'exploration_only' if partial else 'full_stream','at':now()}
    atomic_json(output/('exploration_complete.json' if partial else 'complete.json'),receipt);return receipt


def _paired_bootstrap(pairs, *, seed=17, draws=2000, ratio=False):
    """Category-stratified whole-request paired bootstrap; no Token resampling."""
    require(type(draws) is int and draws>0 and bool(pairs), 'A positive number of paired requests is required')
    grouped=defaultdict(list)
    for category,left,right in pairs:
        require(all(isinstance(x,(int,float)) and math.isfinite(x) for x in (left,right)),
                'Paired metrics must be finite')
        grouped[category].append((float(left),float(right)))
    def aggregate(groups):
        base=statistics.mean(statistics.mean(a for a,_ in values) for values in groups.values())
        cand=statistics.mean(statistics.mean(b for _,b in values) for values in groups.values())
        if ratio:
            require(base>0,'A time-ratio baseline must be positive')
            return base,cand,cand/base-1
        return base,cand,cand-base
    base,cand,observed=aggregate(grouped)
    rng=random.Random(seed);samples=[]
    for _ in range(draws):
        sampled={c:[values[rng.randrange(len(values))] for _ in values]
                 for c,values in sorted(grouped.items())}
        samples.append(aggregate(sampled)[2])
    return {'baseline':base,'candidate':cand,'difference':observed,
            'ci95_low':_quantile(samples,.025),'ci95_high':_quantile(samples,.975),
            'paired_requests':len(pairs),'categories':len(grouped),'draws':draws,
            'bootstrap_seed':seed,'units':'fractional change' if ratio else 'difference'}


def compare_policies(quality_rows, timing_rows, *, split=None, seed=17, draws=2000,
                     required_rounds=3):
    """Compare each policy with FIFO without using a label to alter any policy.

    Rows are the numeric per-request output entries from the paired quality and
    timing jobs. Timing rows from separate full-stream rounds are averaged per
    request first. A predeclared ``split`` may select exploration or independent
    confirmation; omitting it describes the whole supplied stream.
    """
    def include(row):
        return row.get('scope')=='main' and (split is None or row.get('analysis_split')==split)
    quality={};times=defaultdict(dict)
    for row in quality_rows:
        if not include(row):continue
        key=(row['policy'],row['request_id'])
        require(row['policy'] in POLICIES and key not in quality,'Duplicate or unknown quality policy/request')
        quality[key]=row
    for row in timing_rows:
        if not include(row):continue
        key=(row['policy'],row['request_id']);r=row['round']
        require(row['policy'] in POLICIES and type(r) is int and r not in times[key],
                'Duplicate or unknown timing policy/request/round')
        times[key][r]=row
    quality_ids={p:{rid for policy,rid in quality if policy==p} for p in POLICIES}
    timing_ids={p:{rid for policy,rid in times if policy==p} for p in POLICIES}
    require(quality_ids['fifo']==quality_ids['lru']==quality_ids['clock'] and quality_ids['fifo'],
            'All policies require the same quality requests')
    require(timing_ids['fifo']==timing_ids['lru']==timing_ids['clock'] and timing_ids['fifo'],
            'All policies require the same timing requests')
    timing_means={}
    for key,rounds in times.items():
        require(len(rounds)==required_rounds and set(rounds)==set(range(required_rounds)),
                'Every timed request needs the same configured rounds')
        records=[rounds[r] for r in range(required_rounds)]
        require(len({x['category'] for x in records})==1 and len({x['n_events'] for x in records})==1,
                'Timed request category or event count changed across rounds')
        timing_means[key]={'category':records[0]['category'],'n_events':records[0]['n_events'],
            **{name:_mean([x[name] for x in records]) for name in ('core_mean_us','ready_mean_us','token_mean_ms')}}
    results={}
    for candidate in ('lru','clock'):
        result={}
        for metric in ('recall_at_6','exact_match','fine_selected_rate','fallback_rate'):
            pairs=[]
            for rid in sorted(quality_ids['fifo']):
                a,b=quality['fifo',rid],quality[candidate,rid]
                require(a['category']==b['category'] and a['n_events']==b['n_events'],
                        'Quality request category or event count differs')
                if not a['n_events']:continue
                pairs.append((a['category'],a[metric],b[metric]))
            result[metric]=_paired_bootstrap(pairs,seed=seed,draws=draws)
        for metric in ('core_mean_us','ready_mean_us','token_mean_ms'):
            pairs=[]
            for rid in sorted(timing_ids['fifo']):
                a,b=timing_means['fifo',rid],timing_means[candidate,rid]
                require(a['category']==b['category'] and a['n_events']==b['n_events'],
                        'Timing request category or event count differs')
                if not a['n_events']:continue
                pairs.append((a['category'],a[metric],b[metric]))
            result[metric]=_paired_bootstrap(pairs,seed=seed,draws=draws,ratio=True)
        result['point_criteria']={
            'recall_improved':result['recall_at_6']['difference']>0,
            'cpu_ready_increase_below_10_percent':result['ready_mean_us']['difference']<.10,
            'token_total_increase_below_10_percent':result['token_mean_ms']['difference']<.10}
        result['conservative_interval_criteria']={
            'recall_lower_95_above_zero':result['recall_at_6']['ci95_low']>0,
            'cpu_ready_upper_95_below_10_percent':result['ready_mean_us']['ci95_high']<.10,
            'token_total_upper_95_below_10_percent':result['token_mean_ms']['ci95_high']<.10}
        results[candidate]=result
    return {'scope':'main: decode0 excluded','split':split,'policies':results,
            'quality_weighting':'within request layers equal; requests equal within category; categories equal',
            'time_weighting':'three rounds within request, then requests and categories equal',
            'independence':'request-level bootstrap; shared causal history limits independent-stream inference',
            'selection':'all fixed policies reported; no automatic choice from labels',
            'actual_model_decode_overhead_measured':False}


def _lock_binding_fields(binding):
    return {key:binding[key] for key in ('rows_sha256','ordered_ids','model_identity',
            'bank_identity','seed','policies','request_order','exploration_count','fine_history_between_analysis_stages')}


def _verify_policy_lock(path, binding):
    path=Path(path).resolve(strict=True)
    require(path.is_relative_to(EXPERIMENT_ROOT.resolve()),'Policy lock must be in experiment directory')
    lock=read_json(path)
    require(lock.get('schema')==LOCK_SCHEMA and lock.get('passed') is True
            and lock.get('selected_policy') in POLICIES
            and lock.get('binding')==_lock_binding_fields(binding), 'Policy lock does not match this stream')
    require(len(lock.get('evidence',[]))==4,'Policy lock must bind quality and three timing phases')
    for item in lock['evidence']:
        file=Path(item['path']).resolve(strict=True)
        require(file.is_relative_to(EXPERIMENT_ROOT.resolve()) and sha_file(file)==item['sha256'],
                'Policy lock evidence changed or left experiment directory')
        source_binding=read_json(file.parent/'binding.json')
        require(_lock_binding_fields(source_binding)==lock['binding'], 'Locked stage binding changed')
        _partial_completed(file.parent,source_binding,lock['binding']['exploration_count'])
    return lock


def create_policy_lock(lock_path, quality_output, timing_outputs, *, draws=2000, seed=17):
    """Select from exploration alone; bind immutable partial receipts before confirmation.

    Select the highest point Recall gain meeting both <10% CPU-ready and Token
    time increases, else FIFO.  Confidence intervals are reported, not used to
    claim independent confirmation.  All three timing rounds must be present.
    """
    require(type(draws) is int and draws>0 and len(timing_outputs)==3,'Need three timing rounds')
    root=EXPERIMENT_ROOT.resolve();lock_path=Path(lock_path).resolve()
    require(lock_path.is_relative_to(root) and lock_path!=root and not lock_path.exists(),
            'A new experiment-local policy lock is required')
    phases=[('quality',Path(quality_output))]+[('timing',Path(p)) for p in timing_outputs]
    evidence=[];quality=[];timing=[];reference=None;rounds=set()
    for expected_phase,folder in phases:
        folder=folder.resolve(strict=True)
        require(folder.is_relative_to(root),'Stage output must remain in experiment directory')
        binding=read_json(folder/'binding.json');receipt_path=folder/'exploration_complete.json'
        receipt=read_json(receipt_path)
        require(binding['phase']==expected_phase and receipt['phase']==expected_phase
                and receipt.get('stage')=='exploration_only' and receipt.get('confirmation_seen') is False,
                'Only sealed exploration stages can select a policy')
        invariants=_lock_binding_fields(binding)
        require(invariants['request_order'].startswith('exploration') and invariants['seed']==seed,
                'Exploration ordering or seed differs')
        require(receipt['request_count']==invariants['exploration_count'],
                'Exploration receipt does not cover the entire frozen exploration stage')
        if reference is None:reference=invariants
        require(invariants==reference,'Exploration stages use different model, bank or request stream')
        _partial_completed(folder,binding,receipt['request_count'])
        expected_names=set(receipt['request_receipts'])
        require({p.name for p in (folder/'requests').glob('*.json')}==expected_names,
                'Unexpected request receipt exists beyond the exploration boundary')
        if expected_phase=='timing':
            round_index=binding['timing']['round']
            require(round_index not in rounds,'Duplicate timing round');rounds.add(round_index)
        for name in sorted(expected_names):
            rec=read_json(folder/'requests'/name)
            require(rec['binding_sha256']==digest(binding),'Exploration request binding changed')
            for policy in POLICIES:
                if expected_phase=='timing' and not rec['measured']:continue
                entries=rec['policies'][policy]['requests']
                require(all(row.get('analysis_split')==EXPLORATION for row in entries),
                        'Non-exploration information present in strategy selection')
                (quality if expected_phase=='quality' else timing).extend(entries)
        evidence.append({'path':str(receipt_path),'sha256':sha_file(receipt_path)})
    require(rounds=={0,1,2},'Timing rounds must be 0, 1 and 2')
    qcats={r['category'] for r in quality if r['scope']=='main' and r['n_events']}
    tcats={r['category'] for r in timing if r['scope']=='main' and r['n_events']}
    require(qcats and qcats==tcats,'Timing exploration must cover every usable quality category')
    comparison=compare_policies(quality,timing,split=EXPLORATION,seed=seed,draws=draws)
    eligible=[]
    for name in ('lru','clock'):
        item=comparison['policies'][name]
        if all(item['point_criteria'].values()):
            eligible.append((-item['recall_at_6']['difference'],-item['exact_match']['difference'],
                             item['ready_mean_us']['difference'],name))
    chosen=min(eligible)[-1] if eligible else 'fifo'
    lock={'schema':LOCK_SCHEMA,'passed':True,'selected_policy':chosen,'binding':reference,
          'evidence':evidence,'comparison':comparison,'created_at':now(),
          'rule':'positive Recall gain; both ready and Token time increases below 10%; highest Recall then exact then lowest ready time; else FIFO',
          'confirmation_limit':'fresh requests follow exploration without resetting fine history; not an independent empty-cache run'}
    lock_path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp_name=tempfile.mkstemp(prefix='.policy-lock-',dir=lock_path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(lock,f,ensure_ascii=False,sort_keys=True,indent=2);f.write('\n')
            f.flush();os.fsync(f.fileno())
        # Same-directory hard-link publishes a complete file exclusively;
        # a competing writer cannot replace an already locked decision.
        os.link(temp_name,lock_path)
        directory=os.open(lock_path.parent,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
        try:os.fsync(directory)
        finally:os.close(directory)
    finally:
        Path(temp_name).unlink(missing_ok=True)
    return lock


def _read_manifest(path):
    path=Path(path)
    if path.suffix=='.jsonl':
        with path.open(encoding='utf-8') as stream:
            rows=[json.loads(line) for line in stream if line.strip()]
    else:
        value=read_json(path)
        rows=value if isinstance(value,list) else value.get('requests',value.get('rows',value.get('traces')))
    require(isinstance(rows,list) and all(isinstance(row,dict) for row in rows),
            'Request manifest must contain a list of real trace rows')
    return rows


def _resolve_callable(spec):
    require(isinstance(spec,str) and spec.count(':')==1, 'Bank loader must use module:function syntax')
    module,name=spec.split(':')
    require(module.startswith('moe_am.') and name.isidentifier(), 'Only project bank loaders are supported')
    value=getattr(importlib.import_module(module),name)
    require(callable(value), 'Configured bank loader is not callable')
    return value


def execute_job(job, *, lease=None):
    """CLI adapter; job binds all data paths and hashes before real replay."""
    import torch
    from .coarse_replay import context
    from .prefetch_residual_native import load as load_residual
    require(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1
            and not torch.cuda.is_initialized(), 'Use the fixed one-thread CPU-only environment')
    require(job.get('schema')==SCHEMA and job.get('phase') in ('quality','timing')
            and job.get('model_revision')==MODEL_REVISION, 'Unknown job schema, phase or model revision')
    manifest=Path(job['request_manifest']).resolve(strict=True)
    require(sha_file(manifest)==job['request_manifest_sha256'], 'Frozen request manifest changed')
    bank=Path(job['bank_path']).resolve(strict=True);bank_manifest=bank/'manifest.json'
    require(sha_file(bank_manifest)==job['bank_manifest_sha256'], 'Frozen coarse-bank manifest changed')
    model=Path(job['model_path']).resolve(strict=True)
    require(sha_file(model/'config.json')==job['model_config_sha256'], 'Model configuration changed')
    require(isinstance(job.get('model_identity'),str) and job['model_identity'], 'Frozen model identity required')
    check_lease(lease)
    arrays,coordinates,bank_audit=_resolve_callable(job['bank_loader'])(bank,guard=lambda:check_lease(lease))
    require(len(coordinates)==COARSE_CAPACITY, 'Loaded coarse-bank count differs')
    model_context=context(model);residual=load_residual()
    histories=create_histories(arrays,coordinates,model_context,residual,lease=lease)
    rows=_read_manifest(manifest)
    loader=lambda row:load_trace(row,guard=lambda:check_lease(lease))
    common={'model_identity':job['model_identity'],'bank_identity':job['bank_manifest_sha256'],
            'seed':int(job.get('seed',17)),'lease':lease,
            'stop_after':job.get('stop_after'),'lock_path':job.get('policy_lock')}
    if job['phase']=='quality':
        result=run_quality_paired(histories,rows,loader,job['output'],**common)
    else:
        result=run_timing_paired(histories,rows,loader,job['output'],
            round_index=job['round'],timing_request_ids=job.get('timing_request_ids'),
            warmup_steps=job.get('warmup_steps',8),**common)
    require(not torch.cuda.is_initialized(), 'CPU replay unexpectedly initialized CUDA')
    return {'passed':True,'phase':job['phase'],'output':str(Path(job['output']).resolve()),
            'receipt_sha256':sha_file(Path(job['output'])/('exploration_complete.json'
                                      if result.get('stage')=='exploration_only' else 'complete.json')),
            'bank_records':len(coordinates),'bank_audit':bank_audit,'receipt':result,
            'cuda_initialized':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',type=Path,required=True)
    parser.add_argument('--lease',type=Path,required=True)
    args=parser.parse_args();result=execute_job(read_json(args.job),lease=args.lease)
    print(json.dumps({'passed':result['passed'],'phase':result['phase'],
                      'output':result['output'],'receipt_sha256':result['receipt_sha256']}),flush=True)


if __name__=='__main__':main()
