"""Exploration-only, CPU previous-native-ID preflight over sealed old A events.

This never loads a model or reads confirmation-request traces. It does not
select a winner or claim new GPU performance. Each request is committed only
after all its actual decode positions and all 25 target layers are verified.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from .common import BusinessBusy, atomic_json, check_lease, digest, read_json, sha_file
from .history_v2_budget import v2_budget

PROTOCOL_SHA256 = '7eba52ebcae6b537f4ac1ccad154527f397b1e2bb49e766f9e475e8aef2341c6'
PROTOCOL_PATH = Path('/opt/moe/data/results/simple_early_routing_v1/protocol.json')
PARENT_ROOT = Path('/opt/moe/data/results/local_cross_layer_noextra_v1')
OUTPUT_ROOT = Path('/opt/moe/data/results/simple_early_routing_v1')
LIMIT = 24 << 30
LAYERS = tuple(range(2, 27))
METHODS = ('zero', 'A', 'previous_ids')
STAGES = ('first', 'corrected')


def _ids(value, label):
    if (not isinstance(value, (list, tuple)) or len(value) != 6
            or any(type(x) is not int or not 0 <= x < 64 for x in value)
            or len(set(value)) != 6):
        raise ValueError(label + ' must contain six unique native expert IDs in 0..63')
    return tuple(value)


class PreviousNative:
    """A single-request history: only a complete previous Token is visible."""
    def __init__(self, layers=LAYERS):
        self.layers = tuple(layers)
        self.next_step = 0
        self.previous = None
        self.pending = {}

    def predict(self, step, layer, zero_first):
        """Return a sealed tuple without access to the current true experts."""
        if step != self.next_step or layer not in self.layers or layer in self.pending:
            raise ValueError('Invalid or repeated first-stage prediction coordinate')
        if layer != self.layers[len(self.pending)]:
            raise ValueError('Physical target layers must be visited in order')
        if step == 0:
            return _ids(zero_first, 'cold-start zero prediction'), 'cold_start'
        if self.previous is None or set(self.previous) != set(self.layers):
            raise ValueError('Previous Token has not fully completed')
        return self.previous[layer], None

    def reveal_native(self, step, layer, native):
        if step != self.next_step or layer != self.layers[len(self.pending)]:
            raise ValueError('Invalid native reveal coordinate')
        self.pending[layer] = _ids(native, 'native target')
        if len(self.pending) == len(self.layers):
            self.previous = self.pending
            self.pending = {}
            self.next_step += 1

    def finish(self, expected_steps):
        if self.pending or self.next_step != expected_steps:
            raise ValueError('Request ended with an incomplete Token')


def _sealed_first(state, step, layer, first_stage):
    """Only already-available baseline and previous-step history are passed in."""
    zero = _ids(first_stage['baseline']['predicted_experts'], 'first zero')
    local = _ids(first_stage['old_local']['predicted_experts'], 'first A')
    previous, fallback = state.predict(step, layer, zero)
    return (('zero', zero, first_stage['baseline'].get('fallback_reason')),
            ('A', local, first_stage['old_local'].get('fallback_reason')),
            ('previous_ids', previous, fallback))


def _row(rid, step, layer, stage, method, prediction, truth, fallback, source):
    overlap = len(set(prediction) & set(truth))
    if fallback is not None and (not isinstance(fallback, str) or not fallback):
        raise ValueError('Fallback reason must be null or a nonempty string')
    return {'dataset':'gsm8k', 'request_id':rid, 'decode_step':step, 'layer':layer,
            'scope':'cold_start' if step == 0 else 'main', 'stage':stage, 'method':method,
            'predicted_experts':list(prediction), 'recall_at_6':overlap/6,
            'exact_match':int(overlap == 6), 'fallback':fallback or False,
            'prediction_source':source}


def evaluate_request(events, rid, expected_steps, *, emit):
    """Evaluate only one request; seal predictions before revealing its truth.

    ``events`` contains evaluator-owned complete records. The predictor receives
    only prior completed native IDs and the existing zero result at cold start.
    No current native IDs or corrected-stage data is sent to predict().
    """
    if type(expected_steps) is not int or not 1 <= expected_steps <= 64:
        raise ValueError('Expected decode steps must be 1..64')
    state = PreviousNative()
    aggregates = {}
    count = 0
    for event in events:
        if not isinstance(event, dict) or event.get('request_id') != rid or event.get('evaluable') is not True:
            raise ValueError('Wrong request or non-evaluable source event')
        step, index = divmod(count, len(LAYERS))
        layer = LAYERS[index]
        if (step >= expected_steps or event.get('decode_step') != step or event.get('target_layer') != layer
                or event.get('scope') != ('cold_start' if step == 0 else 'main')):
            raise ValueError('Missing, reordered, duplicated or out-of-scope Token/layer event')
        # Freeze before the evaluator reads the current native expert IDs.
        sealed = _sealed_first(state, step, layer, event['stages']['first'])
        corrected = event['stages']['corrected']
        zero_corrected = _ids(corrected['baseline']['predicted_experts'], 'corrected zero')
        a_corrected = _ids(corrected['old_local']['predicted_experts'], 'corrected A')
        corrected_sealed = (('zero', zero_corrected, corrected['baseline'].get('fallback_reason')),
                            ('A', a_corrected, corrected['old_local'].get('fallback_reason')),
                            ('previous_ids', zero_corrected, corrected['baseline'].get('fallback_reason')))
        truth = _ids(event['native_selected_experts'], 'native target')
        for stage, predictions in (('first', sealed), ('corrected', corrected_sealed)):
            for method, prediction, fallback in predictions:
                source = ('previous_completed_native_top6' if method == 'previous_ids' and stage == 'first' and step > 0
                          else 'reused_corrected_zero_reference_no_new_gate' if method == 'previous_ids' and stage == 'corrected'
                          else 'reused_cold_zero_reference_no_new_gate' if method == 'previous_ids'
                          else 'reused_old_A_sealed_reference')
                row = _row(rid, step, layer, stage, method, prediction, truth, fallback, source)
                emit(row)
                key = (row['scope'], stage, layer, method)
                b = aggregates.setdefault(key, [0, 0, 0, 0])
                b[0] += 1; b[1] += len(set(prediction) & set(truth)); b[2] += row['exact_match']
                b[3] += bool(row['fallback'])
        # Nothing from this Token becomes available until all layers are seen.
        state.reveal_native(step, layer, truth)
        count += 1
    if count != expected_steps * len(LAYERS):
        raise ValueError('Request has incomplete Token/layer coverage')
    state.finish(expected_steps)
    return [{'request_id':rid, 'scope':scope, 'stage':stage, 'layer':layer, 'method':method,
             'n_events':n, 'overlap_sum':overlap, 'exact_sum':exact, 'fallback_sum':fallback}
            for (scope,stage,layer,method),(n,overlap,exact,fallback) in sorted(aggregates.items())]


def _safe(folder, relative, wanted):
    folder = Path(folder).resolve(); raw = folder / relative; path = raw.resolve()
    if raw.is_symlink() or not path.is_relative_to(folder) or not path.is_file() or sha_file(path) != wanted:
        raise ValueError('Missing, unsafe or changed evidence: '+str(raw))
    return path


def _protocol(path, expected_sha):
    if sha_file(path) != expected_sha:
        raise ValueError('Protocol SHA differs from registered protocol')
    protocol = read_json(path)
    split = protocol['split']
    ids = split['exploration_ids']  # Never inspect confirmation outcomes or IDs.
    if (protocol.get('schema') != 'simple-early-routing-v1' or protocol.get('seed') != 17
            or protocol.get('layers') != list(LAYERS) or protocol.get('route_mode') != 'native'
            or not isinstance(ids, list) or len(ids) != 25 or len(set(ids)) != 25
            or any(not isinstance(rid, str) or not rid for rid in ids)):
        raise ValueError('Registered exploration protocol differs')
    return protocol, tuple(ids)


def _sources(protocol, parent):
    final_path = parent/'complete.json'
    if sha_file(final_path) != protocol['parent_complete_sha256']:
        raise ValueError('Parent completion SHA differs from protocol')
    final = read_json(final_path)
    if (final.get('passed') is not True or final.get('version') != 'A'
            or final.get('requests_accuracy') != 50):
        raise ValueError('Original A completion is not valid')
    supp = _safe(parent, 'summary_supplement.complete.json', protocol['parent_supplement_complete_sha256'])
    supplement = read_json(supp)
    if (supplement.get('passed') is not True
            or supplement.get('parent_complete_sha256') != protocol['parent_complete_sha256']
            or supplement.get('selection_sha256') != final.get('selection_sha256')):
        raise ValueError('Parent supplement is incomplete')
    config = read_json(_safe(parent, 'run_config.json', supplement['run_config_sha256']))
    if (config.get('revision') != protocol.get('revision')
            or config.get('model_path') != protocol.get('model_path')
            or config.get('base_image') != protocol.get('base_image')
            or config.get('precision_settings_sha256') != protocol.get('precision_settings_sha256')
            or Path(protocol['precision_settings_path']).resolve() != (parent/'precision_settings.json').resolve()):
        raise ValueError('Protocol model or precision source differs from parent')
    _safe(parent, 'precision_settings.json', config['precision_settings_sha256'])
    selection = read_json(_safe(parent, 'selection.json', final['selection_sha256']))
    expected = selection['evidence_sha256']['equivalence/A/full/complete.json']
    full_path = _safe(parent, 'equivalence/A/full/complete.json', expected)
    full = read_json(full_path)
    if (selection.get('passed') is not True or selection.get('version') != 'A'
            or full.get('passed') is not True or full.get('version') != 'A'
            or full.get('requests') != 50 or full.get('mode') != 'full'
            or full.get('binding', {}).get('mode') != 'native'
            or full.get('binding', {}).get('requests_sha256') != protocol['requests_sha256']
            or not isinstance(full.get('request_receipts'), dict) or len(full['request_receipts']) != 50):
        raise ValueError('Old A event source identity differs')
    return full_path.parent, full


def _folder_for(rid, inventory):
    suffix = '_'+hashlib.sha256(rid.encode()).hexdigest()[:12]
    names = [x for x in inventory if len(x) == 17 and x[:4].isdigit() and x.endswith(suffix)]
    if len(names) != 1:
        raise ValueError('Exploration request has no unique source folder')
    return names[0]


def _aggregate(requests):
    grouped = {}
    for request in requests:
        for row in request:
            key=(row['scope'],row['stage'],row['layer'],row['method'])
            n=row['n_events']
            if n:
                bucket=grouped.setdefault(key,[])
                bucket.append((row['overlap_sum']/(6*n),row['exact_sum']/n,row['fallback_sum']/n))
    layers=[]; overall=[]
    for scope in ('cold_start','main'):
        for stage in STAGES:
            for method in METHODS:
                present=[]
                for layer in LAYERS:
                    vals=grouped.get((scope,stage,layer,method),[])
                    mean=lambda i: math.fsum(x[i] for x in vals)/len(vals) if vals else None
                    item={'scope':scope,'stage':stage,'layer':layer,'method':method,
                          'n_requests':len(vals),'recall_at_6':mean(0),
                          'exact_match':mean(1),'fallback_rate':mean(2)}
                    layers.append(item)
                    if vals:present.append(item)
                overall.append({'scope':scope,'stage':stage,'method':method,'n_layers':len(present),
                    **{key:math.fsum(x[key] for x in present)/len(present) if present else None
                       for key in ('recall_at_6','exact_match','fallback_rate')}})
    return {'request_layer_rows':[row for request in requests for row in request],
            'layer_rows':layers,'overall_rows':overall,
            'aggregation':'request/layer means, requests equally within each layer, then layers equally',
            'note':'Exploration only; corrected previous_ids is reused baseline reference, no new Gate execution.'}


def run(protocol_path, parent_root, output_root, *, lease_path, expected_protocol_sha=PROTOCOL_SHA256,
        budget=v2_budget):
    protocol_path=Path(protocol_path);parent=Path(parent_root).resolve();output=Path(output_root).resolve()
    check_lease(lease_path);budget(16 << 20, limit_bytes=LIMIT)
    protocol, ids = _protocol(protocol_path, expected_protocol_sha)
    source, full = _sources(protocol, parent)
    root=output/'cpu_persistence'/'exploration';root.mkdir(parents=True,exist_ok=True)
    identity=digest({'schema':'simple-early-cpu-persistence-v1','protocol_sha256':expected_protocol_sha,
                     'parent_complete_sha256':protocol['parent_complete_sha256'],
                     'A_complete_sha256':sha_file(source/'complete.json'),'source_sha256':sha_file(__file__)})
    inventory={}; all_summary=[]
    for rid in ids:
        check_lease(lease_path);budget(4 << 20, limit_bytes=LIMIT)
        name=_folder_for(rid,full['request_receipts']); old=source/'requests'/name
        receipt_path=_safe(old,'complete.json',full['request_receipts'][name]);receipt=read_json(receipt_path)
        if (receipt.get('passed') is not True or receipt.get('version') != 'A'
                or receipt.get('identity') != full.get('identity')
                or receipt.get('request_id') != rid or type(receipt.get('events')) is not int
                or receipt['events'] % len(LAYERS) or not 1 <= receipt['events']//len(LAYERS) <= 64):
            raise ValueError('Exploration source request receipt differs')
        event_path=_safe(old,'events.jsonl.gz',receipt['events_sha256'])
        folder=root/'requests'/name;folder.mkdir(parents=True,exist_ok=True);marker=folder/'complete.json'
        expected={'identity':identity,'request_id':rid,'source_receipt_sha256':sha_file(receipt_path),
                  'source_events_sha256':sha_file(event_path)}
        if marker.exists():
            saved=read_json(marker)
            if not saved.get('passed') or any(saved.get(k)!=v for k,v in expected.items()):
                raise ValueError('Committed exploration request identity changed')
            _safe(folder,'events.jsonl.gz',saved['events_sha256']);_safe(folder,'summary.json',saved['summary_sha256'])
        else:
            fd,tmp=tempfile.mkstemp(prefix='.events.',suffix='.partial',dir=folder);os.close(fd)
            try:
                with gzip.open(event_path,'rt',encoding='utf-8') as stream, open(tmp,'wb') as raw:
                    with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as compressed:
                        def emit(row):
                            compressed.write((json.dumps(row,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode())
                        summary=evaluate_request((json.loads(line) for line in stream),rid,
                                                 receipt['events']//len(LAYERS),emit=emit)
                    raw.flush();os.fsync(raw.fileno())
                check_lease(lease_path);budget(Path(tmp).stat().st_size+(1 << 20),limit_bytes=LIMIT)
                if sha_file(event_path)!=expected['source_events_sha256']:
                    raise ValueError('Source event file changed during evaluation')
                os.replace(tmp,folder/'events.jsonl.gz');atomic_json(folder/'summary.json',summary)
                saved={'passed':True,**expected,'source_events':receipt['events'],
                       'events_sha256':sha_file(folder/'events.jsonl.gz'),'summary_sha256':sha_file(folder/'summary.json')}
                check_lease(lease_path);atomic_json(marker,saved)
            finally:
                if os.path.exists(tmp):os.unlink(tmp)
        inventory[name]=sha_file(marker);all_summary.append(read_json(folder/'summary.json'))
    if len(inventory)!=25:
        raise ValueError('Exploration request coverage incomplete')
    summary=_aggregate(all_summary);summary['request_ids']=list(ids)
    summary['limitations']=['CPU-only persistence preflight; no model forward or GPU timing',
        'GSM8K reused data; no confirmation events read',
        'previous_ids corrected is reused native baseline, not a new Gate calculation']
    check_lease(lease_path);budget(4 << 20,limit_bytes=LIMIT);atomic_json(root/'summary.json',summary)
    result={'passed':True,'identity':identity,'scope':'exploration_only','requests':25,
            'methods':list(METHODS),'stages':list(STAGES),'protocol_sha256':expected_protocol_sha,
            'parent_complete_sha256':protocol['parent_complete_sha256'],
            'A_complete_sha256':sha_file(source/'complete.json'),'request_receipts':inventory,
            'summary_sha256':sha_file(root/'summary.json'),'cpu_only':True,'gpu_performance_measured':False,
            'selection_or_confirmation_performed':False}
    check_lease(lease_path);atomic_json(root/'complete.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',type=Path,default=PROTOCOL_PATH)
    p.add_argument('--parent-root',type=Path,default=PARENT_ROOT)
    p.add_argument('--output-root',type=Path,default=OUTPUT_ROOT)
    p.add_argument('--lease',type=Path,required=True)
    args=p.parse_args()
    if (args.protocol.resolve()!=PROTOCOL_PATH.resolve() or args.parent_root.resolve()!=PARENT_ROOT.resolve()
            or args.output_root.resolve()!=OUTPUT_ROOT.resolve()):
        raise ValueError('CLI requires the registered production paths')
    try:
        print(json.dumps(run(args.protocol,args.parent_root,args.output_root,lease_path=args.lease),ensure_ascii=False))
    except BusinessBusy:
        raise SystemExit(75)


if __name__=='__main__':main()
