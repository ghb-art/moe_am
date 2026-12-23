"""Strict, resumable A-versus-candidate history-predictor audit.

Only a single request view exists at a time. Baseline diagnostic arrays are
spooled per request to disk and removed after comparison; the production
history, keys, online capacity and GPU model are never copied for comparison.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import pickle
import time
from pathlib import Path

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from .history_v2_budget import v2_budget
from . import history_full_accuracy as prior
from . import local_opt_accuracy as stats

ROOT = Path('/opt/moe/data/results/local_cross_layer_noextra_v1')
PREVIOUS = Path('/opt/moe/data/results/local_cross_layer_optimized_v1')
LAYERS = tuple(range(2, 27))
LIMIT = 24 << 30


def _tensor_hash(value):
    if value is None:
        return None
    import torch
    t = value.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode())
    h.update(memoryview(t.view(torch.uint8).numpy()))
    return h.hexdigest()


def _history_hash(records):
    h = hashlib.sha256()
    for rec in sorted(records, key=lambda r: str(r['id'])):
        h.update(str(rec['id']).encode())
        for key in ('a', 'ffn', 'router_residual', 'expert_ids', 'expert_weights', 'router_logits'):
            if key in rec:
                h.update(key.encode()); h.update(_tensor_hash(rec[key]).encode())
    return h.hexdigest()


def _keys_hash(bank):
    import numpy as np
    h = hashlib.sha256()
    for layer in sorted(bank.keys):
        for name, value in sorted(bank.keys[layer].items()):
            h.update(str((layer, name)).encode())
            for array in value if isinstance(value, tuple) else (value,):
                a = np.asarray(array)
                h.update(str((a.dtype.str, a.shape)).encode())
                h.update(memoryview(np.ascontiguousarray(a)).cast('B'))
    return h.hexdigest()


def _snapshot(result):
    """Own only current event diagnostics; no references to mutable history."""
    import numpy as np
    parts = {}
    for area in ('offline', 'online'):
        p = result['audit'][area]
        parts[area] = {
            'coordinates_sha256': digest([list(x) for x in p['row_coordinates']]),
            'coordinate_count': len(p['row_coordinates']),
            'valid': np.asarray(p['valid_mask'], dtype=bool).copy(),
            'attention': None if p['attention_scores'] is None else np.asarray(p['attention_scores'], dtype=np.float32).copy(),
            'moe': None if p['moe_scores'] is None else np.asarray(p['moe_scores'], dtype=np.float32).copy(),
        }
    state = result['state']
    return {'candidate': result['candidate'], 'fallback_reason': result['fallback_reason'],
            'ids': [int(i) for i in result['ids']], 'raw_candidates': int(result['raw_candidates']),
            'valid_candidates': int(result['valid_candidates']), 'state_dtype': str(state.dtype),
            'state_sha256': _tensor_hash(state), 'selected_a_sha256': _tensor_hash(result['selected_a']),
            'selected_m_sha256': _tensor_hash(result['selected_m']),
            'score': result.get('score'), 'parts': parts}


def _margin(snapshot):
    import numpy as np
    values = []
    for p in snapshot['parts'].values():
        if p['attention'] is None or p['moe'] is None:
            continue
        scores = np.float32(.5) * (p['attention'] + p['moe'])
        values.extend(float(x) for x in scores[p['valid']] if np.isfinite(x))
    if len(values) < 2:
        return None
    values.sort(reverse=True)
    return values[0] - values[1]


def _mask_summary(snapshot):
    import numpy as np
    return {area:{'coordinates_sha256':part['coordinates_sha256'],
                  'coordinate_count':part['coordinate_count'],
                  'mask_sha256':hashlib.sha256(np.packbits(part['valid']).tobytes()).hexdigest(),
                  'valid_count':int(part['valid'].sum())}
            for area,part in snapshot['parts'].items()}


def _compare(a, b):
    """Strict semantic equality; score drift is reported, not masked."""
    import numpy as np
    differences = []
    for key in ('candidate', 'fallback_reason', 'raw_candidates', 'valid_candidates',
                'state_dtype', 'state_sha256', 'selected_a_sha256', 'selected_m_sha256'):
        if a[key] != b[key]: differences.append(key)
    if len(set(b['ids'])) != 6 or set(a['ids']) != set(b['ids']): differences.append('top6_set')
    maxima = {}
    for area in ('offline', 'online'):
        x, y = a['parts'][area], b['parts'][area]
        if (x['coordinate_count'],x['coordinates_sha256']) != (y['coordinate_count'],y['coordinates_sha256']):
            differences.append(area + '_coordinates')
        if not np.array_equal(x['valid'], y['valid']): differences.append(area + '_valid_mask')
        for name in ('attention', 'moe'):
            u, v = x[name], y[name]
            if (u is None) != (v is None):
                differences.append(area + '_' + name + '_availability'); continue
            if u is None: continue
            if u.shape != v.shape:
                differences.append(area + '_' + name + '_shape'); continue
            same_finite = np.array_equal(np.isfinite(u), np.isfinite(v))
            if not same_finite:
                differences.append(area + '_' + name + '_finite_mask'); continue
            finite = np.isfinite(u) & np.isfinite(v)
            maxima[area + '_' + name] = float(np.max(np.abs(u[finite] - v[finite]))) if finite.any() else 0.0
    return differences, maxima, {'A': _margin(a), 'candidate': _margin(b)}, a['ids'] != b['ids']


def _reference_event(root, index, rec):
    folder = PREVIOUS / 'equivalence' / 'requests' / prior._folder(index, rec['id'])
    receipt = read_json(folder/'complete.json'); path = folder/'events.jsonl.gz'
    complete = read_json(PREVIOUS/'equivalence'/'complete.json')
    if (not complete.get('passed') or complete.get('requests') != 50
            or complete['request_receipts'].get(folder.name) != sha_file(folder/'complete.json')
            or receipt.get('request_id') != str(rec['id']) or not receipt.get('passed')
            or receipt['events_sha256'] != sha_file(path)):
        raise ValueError('Previous A event receipt differs')
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def _events(runtime, rec):
    """Reveal the same current Token branches in true decoder order."""
    device = runtime.bank.gate.device
    for step in range(int(rec['a'].shape[0])):
        runtime.begin_token(step)
        runtime.reveal('ffn', 0, rec['ffn'][step, 0].to(device))
        for layer in LAYERS:
            runtime.reveal('a', layer-1, rec['a'][step, layer-1].to(device))
            z = rec['router_residual'][step, layer-2].to(device)
            first = runtime.first(layer, z)
            yield step, layer, 'first', first
            true_m = rec['ffn'][step, layer-1].to(device)
            runtime.reveal('ffn', layer-1, true_m)
            corrected = runtime.correct(layer, z, true_m)
            yield step, layer, 'corrected', corrected
        runtime.reveal('a', 26, rec['a'][step, 26].to(device)); runtime.finish_token()


def _check_old(snapshot, previous, stage):
    ref = previous['stages'][stage]['optimized']
    if (snapshot['candidate'] != ref['candidate'] or snapshot['fallback_reason'] != ref['fallback_reason']
            or set(snapshot['ids']) != set(ref['predicted_experts'])
            or snapshot['raw_candidates'] != ref['raw_candidates']
            or snapshot['valid_candidates'] != ref['valid_candidates']):
        raise ValueError('Fresh A differs from the previous verified A event')


def equivalence(job):
    import torch
    from .local_cross_layer_index import SharedLocalIndex
    from .noextra_candidates import candidate_for_request
    from . import noextra_candidates
    from . import local_cross_layer_index
    import gc
    version = job.get('version'); mode = job.get('mode')
    if version not in ('A','B','C','D') or mode not in ('smoke','equivalence'):
        raise ValueError('Unknown version or equivalence mode')
    output = Path(job['output_dir']).resolve(); lease = job['lease_path']
    limit = job.get('result_limit_bytes', LIMIT)
    if output != ROOT.resolve() or limit != LIMIT:
        raise ValueError('Dedicated output root and 24 GiB budget are required')
    check_lease(lease); v2_budget(256 << 20, limit_bytes=limit)
    source, records, gate, invalid, binding = prior._source(job)
    if invalid: raise ValueError('Unexpected invalid router states in the fixed GSM8K sample')
    config = read_json(PREVIOUS/'run_config.json')
    if sha_file(local_cross_layer_index.__file__) != config['sources']['local_cross_layer_index.py']:
        raise ValueError('Frozen A index implementation changed')
    enabled = job.get('enabled')
    if enabled is not None and (not isinstance(enabled,list) or len(enabled)!=len(set(enabled)) or any(x not in ('B','C','D') for x in enabled)):
        raise ValueError('Enabled candidate features must be a unique B/C/D list')
    identity = digest({'version':version,'enabled':enabled,'binding':binding,'prior_complete_sha256':sha_file(PREVIOUS/'equivalence'/'complete.json'),
                       'A_index_sha256':sha_file(local_cross_layer_index.__file__),
                       'candidate_sha256':sha_file(noextra_candidates.__file__),'audit_sha256':sha_file(__file__)})
    base = output/'equivalence'/version/('smoke' if mode=='smoke' else 'full')
    base.mkdir(parents=True, exist_ok=True)
    if mode=='equivalence':
        smoke_path = output/'equivalence'/version/'smoke'/'complete.json'
        smoke = read_json(smoke_path)
        if not smoke.get('passed') or smoke.get('identity') != identity or smoke.get('requests') != 1:
            raise ValueError('Exact matching smoke receipt required')
    path = base/'complete.json'
    if path.is_file():
        result = read_json(path)
        if result.get('identity') != identity or not result.get('passed'): raise ValueError('Receipt identity mismatch')
        for name, expected in result['request_receipts'].items():
            if sha_file(base/'requests'/name/'complete.json') != expected: raise ValueError('Request receipt changed')
        return result
    if (base/'mismatch.json').exists(): raise ValueError('Prior mismatch requires diagnosis before retry')
    with torch.inference_mode(): bank = SharedLocalIndex(records, gate, lease_path=lease)
    records_by_id = {str(r['id']):r for r in records}
    key_hash = _keys_hash(bank); history_hash = _history_hash(records)
    inventory = {}; total = 0; score_max = {}; order_diff = 0
    selected = records[:1] if mode=='smoke' else records
    for index, rec in enumerate(selected):
        check_lease(lease); v2_budget(256 << 20,limit_bytes=limit)
        rid = str(rec['id']); name = prior._folder(index,rid)
        folder = base/'requests'/name; folder.mkdir(parents=True,exist_ok=True)
        receipt_path = folder/'complete.json'; event_path = folder/'events.jsonl.gz'
        if receipt_path.exists():
            receipt = read_json(receipt_path)
            if (not receipt.get('passed') or receipt.get('identity')!=identity or receipt.get('request_id')!=rid
                    or sha_file(event_path)!=receipt.get('events_sha256')):
                raise ValueError('Existing request audit changed')
        else:
            spool = folder/'.a_scores.partial'; tmp = folder/'.events.jsonl.gz.partial'
            count = 0; max_score = {}; order = 0
            try:
                with spool.open('wb') as stream, torch.inference_mode():
                    runtime = candidate_for_request(bank,rec,version='A',capacity=64,audit=True)
                    previous = iter(_reference_event(output,index,rec)); current_ref = None
                    for step,layer,stage,result in _events(runtime,rec):
                        check_lease(lease)
                        if stage == 'first':
                            current_ref = next(previous,None)
                            if current_ref is None or current_ref['decode_step']!=step or current_ref['target_layer']!=layer:
                                raise ValueError('Previous A event order differs')
                        snap = _snapshot(result); _check_old(snap,current_ref,stage)
                        if stats._check_values(result,current_ref['stages'][stage]['optimized'],
                                               records_by_id,rec,step,layer,stage,gate):
                            raise ValueError('Fresh A selected values or BF16 residual differ from source')
                        if snap['state_dtype']!='torch.bfloat16': raise ValueError('A prediction state is not native BF16')
                        pickle.dump((step,layer,stage,snap,current_ref if stage=='first' else None),stream,protocol=5)
                    if next(previous,None) is not None: raise ValueError('Extra previous A events')
                    del runtime; gc.collect()
                with spool.open('rb') as reference, gzip.open(tmp,'wt',encoding='utf-8') as output_stream, torch.inference_mode():
                    runtime = candidate_for_request(bank,rec,version=version,capacity=64,audit=True,enabled=enabled)
                    event = None
                    for step,layer,stage,result in _events(runtime,rec):
                        check_lease(lease)
                        old_step,old_layer,old_stage,a,prev = pickle.load(reference)
                        if (step,layer,stage)!=(old_step,old_layer,old_stage):raise ValueError('Replay event order differs')
                        b = _snapshot(result); differences, maxima, margins, order_changed = _compare(a,b)
                        for key,value in maxima.items():max_score[key] = max(max_score.get(key,0.0),value)
                        order += int(order_changed)
                        if differences:
                            mismatch={'passed':False,'version':version,'identity':identity,'request_id':rid,
                                      'step':step,'layer':layer,'stage':stage,'differences':differences,
                                      'A_candidate':a['candidate'],'candidate':b['candidate'],
                                      'score_abs_max':maxima,'ranking_margin':margins,'recorded_at':now()}
                            atomic_json(base/'mismatch.json',mismatch)
                            raise ValueError('Actual event mismatch; see mismatch.json')
                        if stage=='first':
                            truth=prev['native_selected_experts']
                            event={'request_id':rid,'decode_step':step,'target_layer':layer,
                                   'scope':prev['scope'],'evaluable':True,'native_selected_experts':truth,'stages':{}}
                        else:
                            # The reference event is kept only until its correction.
                            prev = current_previous
                        if stage=='first':current_previous=prev
                        baseline=prev['stages'][stage]['baseline']
                        event['stages'][stage]={'baseline':baseline,
                            'old_local':{'predicted_experts':a['ids'],'fallback_reason':a['fallback_reason'],
                                         'raw_candidates':a['raw_candidates'],'valid_candidates':a['valid_candidates'],
                                         'candidate':a['candidate']},
                            'optimized':{'predicted_experts':b['ids'],'fallback_reason':b['fallback_reason'],
                                         'raw_candidates':b['raw_candidates'],'valid_candidates':b['valid_candidates'],
                                         'candidate':b['candidate']}}
                        event.setdefault('audit',{})[stage]={'score_abs_max':maxima,'ranking_margin':margins,
                            'A_state_sha256':a['state_sha256'],'A_selected_a_sha256':a['selected_a_sha256'],
                            'A_selected_m_sha256':a['selected_m_sha256'],
                            'state_sha256':b['state_sha256'],'selected_a_sha256':b['selected_a_sha256'],
                            'selected_m_sha256':b['selected_m_sha256'],'A_mask':_mask_summary(a),
                            'candidate_mask':_mask_summary(b)}
                        if stage=='corrected':
                            output_stream.write(json.dumps(event,separators=(',', ':'),allow_nan=False)+'\n'); count+=1
                    try: pickle.load(reference); raise ValueError('Extra A baseline diagnostics')
                    except EOFError: pass
                    del runtime; gc.collect()
                check_lease(lease);v2_budget(16<<20,limit_bytes=limit);tmp.replace(event_path)
                receipt={'passed':True,'identity':identity,'version':version,'request_id':rid,'events':count,
                         'events_sha256':sha_file(event_path),'max_score_abs_error':max_score,
                         'top6_order_differences':order,'completed_at':now()}
                atomic_json(receipt_path,receipt)
            except BusinessBusy:
                # A revoked lease is a resumable operational interruption,
                # never a scientific mismatch.
                raise
            except Exception as error:
                mismatch_path=base/'mismatch.json'
                if not mismatch_path.exists():
                    atomic_json(mismatch_path,{'passed':False,'version':version,'identity':identity,
                        'request_id':rid,'differences':['audit_execution_or_A_reference'],
                        'error':repr(error),'recorded_at':now()})
                raise
            finally:
                if spool.exists():spool.unlink()
                if tmp.exists():tmp.unlink()
        inventory[name]=sha_file(receipt_path);total+=receipt['events'];order_diff+=receipt.get('top6_order_differences',0)
        for k,v in receipt.get('max_score_abs_error',{}).items():score_max[k]=max(score_max.get(k,0),v)
        print(json.dumps({'stage':'equivalence','version':version,'request_id':rid,'events':receipt['events']}),flush=True)
    if len(inventory)!=(1 if mode=='smoke' else 50):raise ValueError('Incomplete request count')
    if _keys_hash(bank)!=key_hash or _history_hash(records)!=history_hash:
        atomic_json(base/'mismatch.json',{'passed':False,'version':version,'differences':['shared_history_or_key_mutated']})
        raise ValueError('Shared key or original history was modified')
    result={'passed':True,'version':version,'enabled':enabled,'identity':identity,'mode':'smoke' if mode=='smoke' else 'full',
            'requests':len(inventory),'events':total,'request_receipts':inventory,
            'max_score_abs_error':score_max,'top6_order_differences':order_diff,
            'key_sha256':key_hash,'history_sha256':history_hash,'binding':binding,'completed_at':now()}
    check_lease(lease);atomic_json(path,result);return result


def accuracy(job):
    from . import noextra_candidates, local_cross_layer_index
    version=job.get('version');output=Path(job['output_dir']).resolve();lease=job['lease_path']
    if version not in ('A','B','C','D') or output!=ROOT.resolve() or job.get('result_limit_bytes',LIMIT)!=LIMIT:
        raise ValueError('Invalid accuracy job')
    check_lease(lease)
    base=output/'equivalence'/version/'full'; receipt=read_json(base/'complete.json')
    if not receipt.get('passed') or receipt.get('requests')!=50 or receipt.get('events')!=80000:
        raise ValueError('Full 50-request equivalence must pass before accuracy')
    identity=digest({'version':version,'enabled':job.get('enabled'),'binding':receipt['binding'],
        'prior_complete_sha256':sha_file(PREVIOUS/'equivalence'/'complete.json'),
        'A_index_sha256':sha_file(local_cross_layer_index.__file__),
        'candidate_sha256':sha_file(noextra_candidates.__file__),'audit_sha256':sha_file(__file__)})
    if receipt.get('identity')!=identity:
        raise ValueError('Candidate, source or enabled features changed after equivalence')
    rows=[];request_ids=[];events_count=0
    for name,wanted in sorted(receipt['request_receipts'].items()):
        check_lease(lease);folder=base/'requests'/name
        if sha_file(folder/'complete.json')!=wanted:raise ValueError('Changed request receipt')
        entry=read_json(folder/'complete.json');path=folder/'events.jsonl.gz'
        if sha_file(path)!=entry['events_sha256']:raise ValueError('Changed request events')
        with gzip.open(path,'rt',encoding='utf-8') as stream:events=[json.loads(s) for s in stream]
        if len(events)!=entry['events']:raise ValueError('Event count differs')
        rows.extend(stats.summarize(events,entry['request_id']));request_ids.append(entry['request_id']);events_count+=len(events)
    if len(set(request_ids))!=50 or events_count!=80000:raise ValueError('Accuracy input incomplete')
    layers,overall,paired=stats.bootstrap(rows,request_ids,seed=17,repetitions=2000)
    # Preserve legacy method names in computed tables, while recording explicit labels.
    dest=output/'accuracy'/version;dest.mkdir(parents=True,exist_ok=True)
    files={'accuracy_by_request.csv':rows,'accuracy_by_layer.csv':layers,'accuracy_overall.csv':overall,
           'paired_comparisons.csv':paired}
    for name,items in files.items():
        check_lease(lease);stats._write_csv(dest/name,items)
    result={'passed':True,'version':version,'requests':50,'events':events_count,'bootstrap_repetitions':2000,
            'method_labels':{'baseline':'no_unknown','old_local':'A','optimized':version},
            'equivalence_sha256':sha_file(base/'complete.json'),
            'outputs':{name:sha_file(dest/name) for name in files},'completed_at':now()}
    check_lease(lease);v2_budget(limit_bytes=LIMIT);atomic_json(dest/'complete.json',result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True)
    job=read_json(parser.parse_args().job)
    try:
        if job.get('mode') in ('smoke','equivalence'):result=equivalence(job)
        elif job.get('mode')=='accuracy':result=accuracy(job)
        else:raise ValueError('mode must be smoke, equivalence, or accuracy')
    except BusinessBusy:
        raise SystemExit(75)
    print(json.dumps(result,ensure_ascii=False,sort_keys=True),flush=True)


if __name__=='__main__':main()
