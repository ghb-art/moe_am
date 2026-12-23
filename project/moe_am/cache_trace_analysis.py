"""CPU-only, no-prefetch LRU characterization of sealed DeepSeek GSM8K traces.

This is a counterfactual reference stream, not inference, a prefetch policy or
latency prediction. Cache keys include the physical layer. Predictions for l
are triggered before native demand for l-1, so their cache snapshot is taken
before that demand, not at the later target-layer demand boundary.
"""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import struct
import sys


ROOT = Path('/opt/moe/data/results/deepseek_history_prediction_v2')
LAYERS = tuple(range(2, 27))
NATIVE_LAYERS = tuple(range(1, 27))
EXPERTS, K = 64, 6
EXPERT_BYTES_BF16 = 3 * 2048 * 1408 * 2


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def checked_relative(root, rel):
    root = Path(root).resolve()
    p = Path(rel)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('Unsafe relative source path')
    result = root / p
    if not result.resolve().is_relative_to(root) or result.is_symlink():
        raise ValueError('Source path escapes root or is symlink')
    return result


def parse_top6(value):
    if (not isinstance(value, list) or len(value) != K or
            any(type(v) is not int or not 0 <= v < EXPERTS for v in value) or
            len(set(value)) != K):
        raise ValueError('Expected six unique in-range native/predicted expert IDs')
    return frozenset(value)


def read_trace(path, expected_digest):
    """Read only fixed I64 metadata arrays; no Torch or model weights needed."""
    if sha(path) != expected_digest:
        raise ValueError('Trace SHA differs from metadata')
    size = Path(path).stat().st_size
    with open(path, 'rb') as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError('Truncated safetensors prefix')
        n = struct.unpack('<Q', raw)[0]
        if not 2 <= n <= min(size - 8, 8 << 20):
            raise ValueError('Unreasonable safetensors header')
        header = json.loads(f.read(n)); base = 8 + n
        ids = header.get('expert_ids', {})
        shape = ids.get('shape')
        if (ids.get('dtype') != 'I64' or not isinstance(shape, list) or len(shape) != 3
                or shape[1:] != [26, K] or type(shape[0]) is not int or not 1 <= shape[0] <= 64):
            raise ValueError('Unexpected native expert trace geometry')
        steps = shape[0]
        fields = {'expert_ids': steps * 26 * K, 'input_token_ids': steps,
                  'next_token_ids': steps, 'absolute_positions': steps, 'decode_steps': steps}
        values = {}
        for name, count in fields.items():
            h = header.get(name, {}); offsets = h.get('data_offsets')
            expected_shape = shape if name == 'expert_ids' else [steps]
            if (h.get('dtype') != 'I64' or h.get('shape') != expected_shape or
                    not isinstance(offsets, list) or len(offsets) != 2 or
                    any(type(x) is not int for x in offsets) or offsets[0] < 0 or
                    offsets[1] - offsets[0] != count * 8 or base + offsets[1] > size):
                raise ValueError('Invalid trace field: ' + name)
            f.seek(base + offsets[0]); data = f.read(count * 8)
            if len(data) != count * 8:
                raise ValueError('Truncated trace field: ' + name)
            values[name] = struct.unpack('<' + str(count) + 'q', data)
    if values['decode_steps'] != tuple(range(steps)):
        raise ValueError('Nonconsecutive native decode steps')
    return steps, values


def load_sources(root=ROOT):
    """Verify prediction-index chain, request receipts and native trace hashes."""
    root = Path(root).resolve(); base = root / 'evaluation/gsm8k'
    complete = read_json(base / 'complete.json'); collect = read_json(root / 'collect/complete.json')
    index = base / 'events_index.jsonl'; requests = root / 'requests.jsonl'
    if (complete.get('passed') is not True or complete.get('dataset') != 'gsm8k' or
            complete.get('output_sha256', {}).get('events_index.jsonl') != sha(index) or
            collect.get('passed') is not True or collect.get('requests_sha256') != sha(requests)):
        raise ValueError('Source collection or event index receipt failed')
    record_by_id = {}
    with open(requests, encoding='utf-8') as f:
        for line in f:
            x = json.loads(line)
            if x.get('dataset') == 'gsm8k':
                if x['id'] in record_by_id: raise ValueError('Duplicate request ID')
                record_by_id[x['id']] = x
    metadata = {}
    for p in sorted((root / 'trace_metadata').glob('gsm8k_*.json')):
        m = read_json(p); rid = m.get('id')
        if (rid in metadata or m.get('dataset') != 'gsm8k' or m.get('passed') is not True or
                m.get('identity', {}).get('sha256') != collect['identity']['sha256']):
            raise ValueError('Native trace metadata identity invalid')
        metadata[rid] = m
    with open(index, encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    if (len(rows) != 50 or len(record_by_id) != 50 or len(metadata) != 50 or
            {x.get('request_id') for x in rows} != set(record_by_id) or set(metadata) != set(record_by_id)):
        raise ValueError('Expected exactly the same 50 GSM8K requests')
    identity = complete['identity']; out = []
    for row in rows:
        rid = row['request_id']; p = checked_relative(base, row['file']); m = metadata[rid]
        receipt_path = p.parent / 'complete.json'; receipt = read_json(receipt_path)
        if (row.get('dataset') != 'gsm8k' or row.get('encoding') != 'gzip JSONL' or
                complete.get('request_commit_sha256', {}).get(p.parent.name) != sha(receipt_path) or
                receipt.get('passed') is not True or receipt.get('identity') != identity or
                receipt.get('request_id') != rid or receipt.get('events_sha256') != row.get('sha256') or
                sha(p) != row['sha256'] or row.get('event_count') != receipt.get('event_count')):
            raise ValueError('Prediction request receipt or events SHA failed: ' + rid)
        trace = checked_relative(root, m['trace_path']); steps, fields = read_trace(trace, m['trace_sha256'])
        if (steps != m.get('n_decode') or row['event_count'] != steps * len(LAYERS) or
                m.get('document_group') != record_by_id[rid].get('document_group')):
            raise ValueError('Prediction/native request metadata differs: ' + rid)
        out.append({'rid': rid, 'event_path': p, 'event_sha256': row['sha256'],
                    'trace_path': trace, 'trace_sha256': m['trace_sha256'],
                    'document_group': m['document_group'], 'steps': steps, 'fields': fields})
    return out, {'prediction_index_sha256': sha(index), 'prediction_complete_sha256': sha(base/'complete.json'),
                 'collection_complete_sha256': sha(root/'collect/complete.json'),
                 'requests_sha256': sha(requests), 'prediction_identity': identity,
                 'collection_identity': collect['identity']['sha256'],
                 'trace_hash_note': 'Trace SHA is authenticated against collection metadata; collection receipt does not independently enumerate metadata SHA.'}


class GlobalLRU:
    def __init__(self, capacity):
        if type(capacity) is not int or capacity < K:
            raise ValueError('Global LRU capacity must be at least native Top-6')
        self.capacity, self.entries = capacity, OrderedDict()

    def snapshot(self): return frozenset(self.entries)

    def demand(self, layer, ids):
        """Atomic Top-6 demand, canonical tie order, all current experts pinned."""
        keys = {(layer, x) for x in ids}
        if len(keys) != K: raise ValueError('Native demand must contain six experts')
        before = set(self.entries); hits = keys & before
        for key in sorted(hits): self.entries.move_to_end(key)
        for key in sorted(keys - before):
            if len(self.entries) == self.capacity:
                victim = next((x for x in self.entries if x not in keys), None)
                if victim is None: raise RuntimeError('No evictable non-demanded expert')
                del self.entries[victim]
            self.entries[key] = None
        return len(hits), K - len(hits)


def read_events(item):
    rid, steps, fields = item['rid'], item['steps'], item['fields']
    by_coord = {}
    with gzip.open(item['event_path'], 'rt', encoding='utf-8') as f:
        for line in f:
            e = json.loads(line); step, layer = e.get('decode_step'), e.get('target_layer')
            if (e.get('request_id') != rid or e.get('dataset') != 'gsm8k' or
                    type(step) is not int or not 0 <= step < steps or layer not in LAYERS or
                    (step, layer) in by_coord or e.get('evaluable') is not True or
                    e.get('input_token_id') != fields['input_token_ids'][step] or
                    e.get('next_token_id') != fields['next_token_ids'][step] or
                    e.get('absolute_position') != fields['absolute_positions'][step] or
                    e.get('scope') != ('cold_start' if step == 0 else 'main')):
                raise ValueError('Prediction event identity or token metadata mismatch')
            a = (step * 26 + layer - 1) * K
            native = frozenset(fields['expert_ids'][a:a+K]); predicted = parse_top6(e['stages']['first']['space']['predicted_experts'])
            if len(native) != K or any(not 0 <= x < EXPERTS for x in native) or parse_top6(e['native_selected_experts']) != native:
                raise ValueError('Native Top-6 differs between trace and prediction')
            by_coord[(step, layer)] = (native, predicted, e['stages']['first']['space'].get('fallback_reason'))
    if set(by_coord) != {(s,l) for s in range(steps) for l in LAYERS}:
        raise ValueError('Missing or duplicate prediction events')
    for step in range(steps):
        a = step * 26 * K
        layer1 = frozenset(fields['expert_ids'][a:a+K])
        if len(layer1) != K or any(not 0 <= x < EXPERTS for x in layer1):
            raise ValueError('Invalid native Top-6 in layer 1')
    return by_coord


METRICS = ('events', 'temporal_pairs', 'temporal_overlap', 'demand_hits', 'demand_misses',
           'predicted_correct_trigger_resident', 'predicted_correct_trigger_absent',
           'unpredicted_demand_trigger_resident', 'unpredicted_demand_trigger_absent',
           'predicted_wrong_trigger_resident', 'predicted_wrong_trigger_absent', 'fallbacks')


def simulate_request(rid, steps, fields, events, slots):
    """Reset global cache per request; use step 0 to warm but not in main stats."""
    cache = GlobalLRU(slots); previous = {}; layers = defaultdict(Counter); experts = defaultdict(Counter)
    for step in range(steps):
        trigger_cache = {}
        for layer in NATIVE_LAYERS:
            if layer < 26: trigger_cache[layer + 1] = cache.snapshot()
            if layer == 1:
                i = step * 26 * K; native = frozenset(fields['expert_ids'][i:i+K]); pred = None
            else: native, pred, fallback = events[(step, layer)]
            if layer > 1 and step > 0:
                c = layers[layer]; c['events'] += 1
                c['temporal_pairs'] += 1; c['temporal_overlap'] += len(native & previous[layer])
                resident_at_trigger = {x for x in range(EXPERTS) if (layer, x) in trigger_cache[layer]}
                correct, wrong = pred & native, pred - native
                for prefix, ids in (('predicted_correct',correct), ('unpredicted_demand',native-pred), ('predicted_wrong',wrong)):
                    c[prefix+'_trigger_resident'] += len(ids & resident_at_trigger)
                    c[prefix+'_trigger_absent'] += len(ids - resident_at_trigger)
                c['fallbacks'] += int(fallback is not None)
                for x in native: experts[(layer,x)]['native_activations'] += 1
                for x in pred: experts[(layer,x)]['predicted_activations'] += 1
                for x in correct: experts[(layer,x)]['correct_predictions'] += 1
            hits, misses = cache.demand(layer, native)
            if layer > 1:
                if step > 0: layers[layer]['demand_hits'] += hits; layers[layer]['demand_misses'] += misses
                previous[layer] = native
    return layers, experts


def write_csv(path, fieldnames, rows):
    with open(path, 'x', encoding='utf-8', newline='') as f:
        w=csv.DictWriter(f, fieldnames=fieldnames); w.writeheader(); w.writerows(rows)


def run(root, output, slots):
    from .history_v2_budget import v2_budget
    if type(slots) is not int or slots < K: raise ValueError('expert slots must be >= 6')
    output=Path(output)
    if not output.is_absolute() or not output.resolve().is_relative_to(Path('/opt/moe/data/results').resolve()):
        raise ValueError('Output must be an absolute path under results')
    if output.exists(): raise FileExistsError('Refusing to overwrite any result')
    v2_budget(16 << 20, limit_bytes=24 << 30)
    items, identity = load_sources(root)
    layer_rows=[]; expert_rows=[]; per_layer=defaultdict(list); totals=Counter()
    for item in items:
        events=read_events(item); layers, experts=simulate_request(item['rid'],item['steps'],item['fields'],events,slots)
        for layer in LAYERS:
            c=layers[layer]
            if c['events'] != item['steps']-1: raise ValueError('Unexpected main event coverage')
            if c['demand_hits']+c['demand_misses'] != K*c['events']: raise ValueError('Demand hit partition mismatch')
            if sum(c[x] for x in ('predicted_correct_trigger_resident','predicted_correct_trigger_absent',
                                  'unpredicted_demand_trigger_resident','unpredicted_demand_trigger_absent')) != K*c['events']:
                raise ValueError('Predicted demand partition mismatch')
            row={'request_id':item['rid'],'layer':layer, **{k:c[k] for k in METRICS}}
            layer_rows.append(row);per_layer[layer].append(c);totals.update(c)
            for expert in range(EXPERTS):
                expert_rows.append({'request_id':item['rid'],'layer':layer,'expert_id':expert,
                    **{k:experts[(layer,expert)][k] for k in ('native_activations','predicted_activations','correct_predictions')}})
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output/'request_layer.csv',['request_id','layer',*METRICS],layer_rows)
    write_csv(output/'expert_by_request_layer.csv',['request_id','layer','expert_id','native_activations','predicted_activations','correct_predictions'],expert_rows)
    rows=[]
    for layer in LAYERS:
        rs=per_layer[layer]; rows.append({'layer':layer,'requests':len(rs),
            'demand_hit_rate_request_equal':sum(x['demand_hits']/(K*x['events']) for x in rs)/len(rs),
            'same_layer_previous_token_overlap_request_equal':sum(x['temporal_overlap']/(K*x['temporal_pairs']) for x in rs)/len(rs),
            'correct_predicted_missing_at_trigger_per_event_request_equal':sum(x['predicted_correct_trigger_absent']/x['events'] for x in rs)/len(rs),
            'wrong_predicted_missing_at_trigger_per_event_request_equal':sum(x['predicted_wrong_trigger_absent']/x['events'] for x in rs)/len(rs)})
    write_csv(output/'layer_summary.csv',list(rows[0]),rows)
    summary={'passed':True,'source':identity,'dataset':'gsm8k','requests':len(items),
        'native_decode_steps':sum(x['steps'] for x in items),'target_layers':list(LAYERS),'native_layers_with_cache_demand':list(NATIVE_LAYERS),
        'scope':'main excludes first decode; first decode still warms cache',
        'policy':'single shared global demand-only LRU; cache resets each request; no prefetch',
        'layer_demand_order':'physical layers 1..26; Top-6 atomic pin with deterministic ascending expert ID within the set; approximation to unspecified within-layer schedule',
        'prediction_snapshot':'before previous physical layer native MoE demand; offline predictions only, no readiness or latency claim',
        'expert_slots':slots,'expert_weight_bytes_each':EXPERT_BYTES_BF16,'expert_cache_payload_bytes':slots*EXPERT_BYTES_BF16,
        'capacity_note':'expert payload only; KV, nonexpert weights, memory allocator, model, transfer buffers and prediction are excluded; this is not a 13G feasibility assertion',
        'aggregate_counts':dict(totals),'per_request_trace_refs':[{'id':x['rid'],'trace_sha256':x['trace_sha256'],'event_sha256':x['event_sha256']} for x in items],
        'limitations':['saved-trajectory counterfactual, not real inference or throughput','cold cache reset per request','sealed predictions may not be available before routing','GSM8K only; overlapping leave-one-out predictor histories']}
    with open(output/'summary.json','x',encoding='utf-8') as f: json.dump(summary,f,indent=2,ensure_ascii=False);f.write('\n')
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--expert-slots',type=int,required=True)
    a=p.parse_args();s=run(a.source,a.output,a.expert_slots)
    print(json.dumps({'passed':s['passed'],'requests':s['requests'],'events':s['aggregate_counts']['events'],'output':str(a.output)}))


if __name__ == '__main__': main()
