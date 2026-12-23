"""Native, single-event replay for simple one-layer-ahead routing rules.

Only the evaluator owns complete traces. The methods receive a frozen view
of legally revealed branches. Existing experimental results are read-only.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .history_v2_budget import v2_budget

ROOT = Path('/opt/moe/data/results/simple_early_routing_v1')
PARENT = Path('/opt/moe/data/results/local_cross_layer_noextra_v1')
LAYERS = tuple(range(2, 27))
LIMIT = 24 << 30
SOURCE_NAMES = (
    'simple_early_experiment.py', 'simple_early_methods.py', 'simple_early_stats.py',
    'history_full_accuracy.py', 'history_evaluation.py', 'history_capture_v2.py',
    'history_v2_finalize.py', 'history_common.py', 'common.py',
    'history_v2_budget.py', 'noextra_precision.py', 'adapters.py', 'collector.py',
    'joint_adapters.py', 'joint_collector.py', 'joint_spec.py', 'history_v2_contract.py')


def _folder(request_id):
    return hashlib.sha256(str(request_id).encode()).hexdigest()[:24]


def configuration(job):
    root = Path(job['output_dir']).resolve()
    if root != ROOT:
        raise ValueError('This campaign has a separate, fixed result identity')
    protocol = read_json(root/'protocol.json')
    if sha_file(root/'protocol.json') != job['protocol_sha256']:
        raise ValueError('Registered protocol changed')
    if (job.get('revision') != protocol['revision'] or job.get('model_key') != 'deepseek'
            or str(Path(job['model_path']).resolve()) != protocol['model_path']
            or str(Path(job['source_dir']).resolve()) != protocol['source_dir']
            or job.get('result_limit_bytes') != LIMIT):
        raise ValueError('Model identity or result budget differs')
    parent = read_json(PARENT/'complete.json')
    supplement = read_json(PARENT/'summary_supplement.complete.json')
    if (parent.get('passed') is not True or parent.get('requests_accuracy') != 50
            or parent.get('trials') != 80 or supplement.get('passed') is not True
            or sha_file(PARENT/'complete.json') != protocol['parent_complete_sha256']
            or sha_file(PARENT/'summary_supplement.complete.json') != protocol['parent_supplement_complete_sha256']):
        raise ValueError('Prior experiment is not the verified completed parent')
    manifest = read_json(root/'event_manifest.json')
    if (sha_file(root/'event_manifest.json') != job['event_manifest_sha256']
            or manifest.get('protocol_sha256') != job['protocol_sha256']
            or manifest.get('layers') != list(LAYERS)
            or manifest.get('stages') != ['first', 'corrected']):
        raise ValueError('Independent event manifest differs')
    sources = {}
    for name in SOURCE_NAMES:
        path = Path(__file__).parent/name
        sources[name] = sha_file(path)
    if sources != job['source_sha256']:
        raise ValueError('Frozen new implementation changed')
    return root, protocol, manifest, sources


def reference_events(record):
    """Verify the A request receipt before reading its frozen comparisons."""
    rid = str(record['id'])
    protocol = read_json(ROOT/'protocol.json')
    if sha_file(PARENT/'complete.json') != protocol['parent_complete_sha256']:
        raise ValueError('Parent identity changed before reading the A reference')
    parent = read_json(PARENT/'complete.json')
    if sha_file(PARENT/'selection.json') != parent['selection_sha256']:
        raise ValueError('Parent selection SHA changed')
    selection = read_json(PARENT/'selection.json')
    complete_path = PARENT/'equivalence/A/full/complete.json'
    if sha_file(complete_path) != selection['evidence_sha256']['equivalence/A/full/complete.json']:
        raise ValueError('A reference inventory is not bound to the completed parent')
    complete = read_json(complete_path)
    if (complete.get('passed') is not True or complete.get('requests') != 50
            or complete.get('version') != 'A'):
        raise ValueError('A reference inventory incomplete')
    all_ids = sorted(protocol['split']['exploration_ids']+protocol['split']['confirmation_ids'])
    index = all_ids.index(rid)
    name = f'{index:04d}_{hashlib.sha256(rid.encode()).hexdigest()[:12]}'
    folder = PARENT/'equivalence/A/full/requests'/name
    receipt = read_json(folder/'complete.json')
    if (sha_file(folder/'complete.json') != complete['request_receipts'][name]
            or receipt.get('passed') is not True or receipt.get('request_id') != rid
            or receipt.get('version') != 'A' or receipt.get('identity') != complete['identity']):
        raise ValueError('A reference request receipt changed')
    path = folder/'events.jsonl.gz'
    if sha_file(path) != receipt['events_sha256']:
        raise ValueError('A reference event SHA changed')
    result = {}
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            event = json.loads(line)
            key = event['decode_step'], event['target_layer']
            if key in result or event['request_id'] != rid:
                raise ValueError('Duplicate A event or request boundary mismatch')
            result[key] = event
    expected = {(t, l) for t in range(record['a'].shape[0]) for l in LAYERS}
    if set(result) != expected:
        raise ValueError('A reference does not cover the independent trace coordinates')
    return result, sha_file(folder/'complete.json')


def source_subset(job, ids, manifest):
    """Load only authorized request traces; never open the other half's files."""
    import torch
    from safetensors.torch import load_file
    from .history_capture_v2 import (GateBank, checked_trace, load_rows,
                                    runtime_precision, verify_official_assets)
    from .history_evaluation import _validate_records
    source = Path(job['source_dir']).resolve()
    pre_path = Path('/opt/moe/data/results/gsm8k_full_trace_timing_v1/precheck.json')
    if sha_file(pre_path) != manifest['source_precheck_sha256']:
        raise ValueError('Frozen independent source precheck changed')
    pre = read_json(pre_path)
    if pre.get('passed') is not True or pre.get('source_dir') != str(source):
        raise ValueError('Original source precheck identity differs')
    for filename, field in (('requests.jsonl','requests_sha256'),
                            ('collect/complete.json','collect_sha256'),
                            ('route_replay_audit.json','calibration_sha256'),
                            ('sampling_audit.json','sampling_sha256')):
        if sha_file(source/filename) != pre[field]:
            raise ValueError('Original source evidence changed: '+filename)
    collect = read_json(source/'collect/complete.json')
    audit = read_json(source/'route_replay_audit.json')
    if (collect.get('passed') is not True or collect.get('actual_cuda') is not True
            or collect.get('actual_official_checkpoint') is not True
            or audit.get('passed') is not True or audit.get('route_mode') != 'native'
            or audit.get('global_mode_applies_to_all_datasets_and_methods') is not True
            or audit.get('collection_complete_sha256') != pre['collect_sha256']
            or audit.get('requests_sha256') != pre['requests_sha256']):
        raise ValueError('Original native collection/calibration contract differs')
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != 'NVIDIA L20':
        raise ValueError('The original native CUDA execution device is required')
    proof = verify_official_assets(job)
    if proof != audit.get('official_asset_verification') or audit.get('precision') != runtime_precision():
        raise ValueError('Checkpoint or native precision differs from the calibration')
    wanted = set(ids)
    rows = sorted((r for r in load_rows(source/'requests.jsonl')
                   if r['dataset'] == 'gsm8k' and str(r['id']) in wanted), key=lambda r:str(r['id']))
    if len(rows) != len(ids) or {str(r['id']) for r in rows} != wanted:
        raise ValueError('Authorized request subset is missing or duplicated')
    trace_precheck = {r['id']:r for r in pre['traces']}
    records = []
    for row in rows:
        check_lease(job['lease_path'])
        meta = checked_trace(source, row, collect['identity'])
        bound = trace_precheck[str(row['id'])]
        if (meta is None or sha_file(bound['metadata_path']) != bound['metadata_sha256']
                or meta['trace_sha256'] != manifest['requests'][str(row['id'])]['trace_sha256']
                or (source/meta['trace_path']).resolve() != Path(bound['trace_path']).resolve()):
            raise ValueError('Authorized request metadata does not match the frozen manifest')
        values = load_file(str(source/meta['trace_path']), device='cpu')
        records.append(dict(row,**values,prompt_length=meta['prompt_length'],trace_sha256=meta['trace_sha256']))
    invalid = {}
    for row in audit.get('invalid_router_states', []):
        if row['dataset'] == 'gsm8k' and row['id'] in wanted:
            invalid.setdefault((row['id'],row['decode_step'],row['layer']),[]).append(row['reason'])
    _validate_records(records, LAYERS, 64, 6, invalid)
    gate = GateBank.from_checkpoint(job['model_path'], device='cuda:0')
    binding = {'mode':'native', 'requests_sha256':pre['requests_sha256'],
        'collection_complete_sha256':pre['collect_sha256'], 'calibration_sha256':pre['calibration_sha256'],
        'authorized_ids':sorted(ids), 'traces':{str(r['id']):r['trace_sha256'] for r in records},
        'confirmation_trace_files_opened':False if job['mode'] != 'confirm' else 'confirmation_phase_only'}
    return source, records, gate, invalid, binding


def _ids(gate, layer, prediction):
    from .history_evaluation import _native_ids
    if prediction.invalid_source:
        raise ValueError('Prediction encountered an invalid native source')
    if prediction.direct_ids is not None:
        if prediction.state is not None:
            raise ValueError('A prediction cannot have both direct IDs and state')
        return list(prediction.direct_ids)
    if prediction.state is None:
        raise ValueError('Prediction has neither state nor IDs')
    return _native_ids(gate, layer, prediction.state, 'native', 6, 64)


def _quality(ids, truth):
    if len(ids) != 6 or len(set(ids)) != 6 or any(type(i) is not int or i < 0 or i >= 64 for i in ids):
        raise ValueError('Prediction returned invalid native Top-6')
    overlap = len(set(ids) & set(truth))
    return overlap/6, overlap == 6


def _revealed(record, step, layer, device):
    from .simple_early_methods import BranchValue, PreviousToken, RevealedEvent
    rid = str(record['id'])
    previous = None
    if step:
        u = step-1
        previous = PreviousToken(
            request_id=rid, decode_step=u, target_layer=layer, completed=True,
            m_previous_layer=BranchValue(rid, u, layer-1, 'm', record['ffn'][u, layer-1]),
            a_target_layer=BranchValue(rid, u, layer, 'a', record['a'][u, layer]),
            m_two_layers_back=BranchValue(rid, u, layer-2, 'm', record['ffn'][u, layer-2]),
            a_previous_layer=BranchValue(rid, u, layer-1, 'a', record['a'][u, layer-1]),
            expert_ids=tuple(int(v) for v in record['expert_ids'][u, layer-1].tolist()))
    # These current branches already exist at the trigger. No current target
    # attention or previous-layer MoE can enter this interface.
    return RevealedEvent(
        request_id=rid, decode_step=step, target_layer=layer,
        z=record['router_residual'][step, layer-2].to(device),
        current_a=BranchValue(rid, step, layer-1, 'a', record['a'][step, layer-1].to(device)),
        current_m=BranchValue(rid, step, layer-2, 'm', record['ffn'][step, layer-2].to(device)),
        previous=previous)


def request_rows(record, gate, methods, *, lease, max_steps=None, native_smoke=False):
    """Seal first predictions before revealing true m; read truth after both."""
    import torch
    from .simple_early_methods import BranchValue, predict, predict_corrected
    references, reference_sha = reference_events(record)
    steps = record['a'].shape[0] if max_steps is None else min(max_steps, record['a'].shape[0])
    native_checks = 0
    for step in range(steps):
        check_lease(lease)
        for layer in LAYERS:
            event = _revealed(record, step, layer, gate.device)
            first = {}
            for method in methods:
                prediction = predict(method, event)
                first[method] = (_ids(gate, layer, prediction), prediction.fallback_reason)
            # The real previous-layer MoE is revealed only after all first
            # predictions have reached the CPU ID consumer.
            real_m = BranchValue(str(record['id']), step, layer-1, 'm',
                                 record['ffn'][step, layer-1].to(gate.device))
            corrected = {}
            for method in methods:
                prediction = predict_corrected(method, event, real_m)
                corrected[method] = (_ids(gate, layer, prediction), prediction.fallback_reason)
            truth = [int(v) for v in record['expert_ids'][step, layer-1].tolist()]
            ref = references[step, layer]
            if truth != ref['native_selected_experts']:
                raise ValueError('Trace native truth differs from the bound A events')
            if native_smoke:
                original = record['router_residual'][step, layer-1].to(gate.device)
                replay = (event.z+real_m.value)+record['a'][step, layer].to(gate.device)
                if not torch.equal(replay, original):
                    raise ValueError('Native BF16 residual replay differs')
                from .history_evaluation import _native_ids
                if _native_ids(gate, layer, original, 'native', 6, 64) != truth:
                    raise ValueError('Original native Gate replay differs')
                native_checks += 1
            for stage, predictions in (('first', first), ('corrected', corrected)):
                expected_zero = ref['stages'][stage]['baseline']['predicted_experts']
                if predictions['zero'][0] != expected_zero:
                    raise ValueError('Zero/native route differs from the identical-state reference')
                predictions = dict(predictions)
                a = ref['stages'][stage]['old_local']
                predictions['A'] = (a['predicted_experts'], a['fallback_reason'])
                for method, (ids, reason) in predictions.items():
                    recall, exact = _quality(ids, truth)
                    yield {'request_id':str(record['id']), 'document_group':record['document_group'],
                        'decode_step':step, 'input_token_id':int(record['input_token_ids'][step]),
                        'layer':layer, 'stage':stage, 'method':method,
                        'scope':'cold_start' if step == 0 else 'main',
                        'recall_at_6':recall, 'exact_match':exact, 'fallback':reason is not None,
                        'fallback_reason':reason, 'predicted_experts':list(ids),
                        'native_selected_experts':truth, 'previous_decode_step':step-1 if step else None,
                        'source_trace_sha256':record['trace_sha256'],
                        'A_request_reference_sha256':reference_sha,
                        'reference_role':'frozen_A' if method == 'A' else 'new_native_replay',
                        'native_smoke_checked':native_smoke}


def run(job):
    import torch
    lease = job['lease_path'];check_lease(lease)
    root, protocol, manifest, sources = configuration(job)
    mode = job['mode']
    if mode not in ('smoke', 'explore', 'confirm'):
        raise ValueError('Expected smoke, explore or confirm mode')
    if mode != 'smoke':
        smoke = read_json(root/'smoke/complete.json')
        if (smoke.get('passed') is not True or smoke.get('requests') != 2
                or smoke.get('source_sha256') != sources
                or smoke.get('protocol_sha256') != job['protocol_sha256']
                or smoke.get('native_source_smoke_checks') != 400):
            raise ValueError('Formal scoring requires this implementation\'s native smoke')
    ids = protocol['split']['exploration_ids']
    methods = list(protocol['methods'])
    selected_sha = None
    if mode == 'smoke':
        ids = ids[:2]
    elif mode == 'confirm':
        selection = read_json(root/'selection.json')
        exploration = read_json(root/'explore/complete.json')
        selected_sha = sha_file(root/'selection.json')
        if (selected_sha != job['selection_sha256'] or selection.get('passed') is not True
                or selection.get('protocol_sha256') != job['protocol_sha256']
                or exploration.get('passed') is not True or exploration.get('requests') != 25
                or exploration.get('source_sha256') != sources
                or selection.get('exploration_complete_sha256') != sha_file(root/'explore/complete.json')
                or selection.get('winner') not in protocol['candidate_complexity_order']):
            raise ValueError('Confirmation requires a bound, already locked exploration winner')
        ids = protocol['split']['confirmation_ids']
        methods = ['zero', selection['winner']]
    identity = digest({'protocol_sha256':job['protocol_sha256'], 'sources':sources,
        'mode':mode, 'ids':ids, 'methods':methods, 'manifest_sha256':job['event_manifest_sha256'],
        'selection_sha256':selected_sha})
    out = root/mode;out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    source, records, gate, invalid, binding = source_subset(job, ids, manifest)
    load_seconds = time.perf_counter()-started
    if invalid:
        raise ValueError('Invalid original native states require diagnosis before this campaign')
    byid = {str(r['id']):r for r in records}
    for rid in ids:
        if (byid[rid]['a'].shape[0] != manifest['requests'][rid]['n_decode']
                or byid[rid]['trace_sha256'] != manifest['requests'][rid]['trace_sha256']):
            raise ValueError('Raw trace dimensions differ from independent event manifest')
    complete_path = out/'complete.json'
    if complete_path.exists():
        previous = read_json(complete_path)
        expected_folders = {_folder(rid) for rid in ids}
        if (previous.get('passed') is not True or previous.get('identity') != identity
                or previous.get('request_ids') != ids or previous.get('methods') != [*methods,'A']
                or previous.get('original_binding') != binding
                or set(previous.get('request_receipts',{})) != expected_folders):
            raise ValueError('Existing phase completion differs from this frozen replay')
        total = 0
        for rid in ids:
            folder = out/'requests'/_folder(rid);marker = folder/'complete.json'
            if sha_file(marker) != previous['request_receipts'][folder.name]:
                raise ValueError('Committed phase request receipt changed')
            rec = read_json(marker)
            steps = min(8,byid[rid]['a'].shape[0]) if mode == 'smoke' else byid[rid]['a'].shape[0]
            if (rec.get('passed') is not True or rec.get('identity') != identity
                    or rec.get('request_id') != rid or rec.get('trace_sha256') != byid[rid]['trace_sha256']
                    or rec.get('rows') != steps*len(LAYERS)*2*(len(methods)+1)
                    or rec.get('events_sha256') != sha_file(folder/'events.jsonl.gz')):
                raise ValueError('Committed request event/source coverage changed')
            total += rec['rows']
        if previous.get('rows') != total:
            raise ValueError('Committed phase row count changed')
        return previous
    receipts = {}; total_rows = 0
    with torch.inference_mode():
        for rid in ids:
            check_lease(lease)
            record = byid[rid];folder = out/'requests'/_folder(rid);folder.mkdir(parents=True, exist_ok=True)
            marker = folder/'complete.json';path = folder/'events.jsonl.gz'
            expected_steps = min(8, record['a'].shape[0]) if mode == 'smoke' else record['a'].shape[0]
            expected_rows = expected_steps*len(LAYERS)*2*(len(methods)+1)
            if marker.exists():
                done = read_json(marker)
                if (done.get('passed') is not True or done.get('identity') != identity
                        or done.get('request_id') != rid or done.get('rows') != expected_rows
                        or done.get('events_sha256') != sha_file(path)):
                    raise ValueError('Committed simple-method request differs')
            else:
                v2_budget(16 << 20, limit_bytes=LIMIT)
                temp = folder/'.events.jsonl.gz.partial'
                count = 0;coordinates = set()
                with gzip.open(temp, 'wt', encoding='utf-8') as stream:
                    for row in request_rows(record, gate, methods, lease=lease,
                                            max_steps=8 if mode == 'smoke' else None,
                                            native_smoke=mode == 'smoke'):
                        coordinate = (row['decode_step'],row['layer'],row['stage'],row['method'])
                        if coordinate in coordinates:
                            raise ValueError('Duplicate newly scored event')
                        coordinates.add(coordinate);stream.write(json.dumps(row,separators=(',',':'))+'\n');count += 1
                expected = {(t,l,s,m) for t in range(expected_steps) for l in LAYERS
                            for s in ('first','corrected') for m in [*methods,'A']}
                if coordinates != expected or count != expected_rows:
                    raise ValueError('Independent event coverage is incomplete')
                check_lease(lease);os.replace(temp,path)
                done = {'passed':True, 'identity':identity, 'request_id':rid, 'rows':count,
                    'decode_steps':expected_steps, 'methods':[*methods,'A'],
                    'events_sha256':sha_file(path), 'trace_sha256':record['trace_sha256'],
                    'completed_at':now()}
                atomic_json(marker,done)
            total_rows += done['rows'];receipts[folder.name] = sha_file(marker)
            print(json.dumps({'phase':mode,'committed':len(receipts),'total':len(ids),'request_id':rid}),flush=True)
    complete = {'passed':True, 'identity':identity, 'mode':mode, 'requests':len(ids),
        'request_ids':ids, 'rows':total_rows, 'methods':[*methods,'A'],
        'request_receipts':receipts, 'protocol_sha256':job['protocol_sha256'],
        'event_manifest_sha256':job['event_manifest_sha256'], 'source_sha256':sources,
        'original_binding':binding, 'load_seconds':load_seconds,
        'native_source_smoke_checks':sum(min(8,byid[rid]['a'].shape[0])*len(LAYERS) for rid in ids) if mode == 'smoke' else None,
        'selection_sha256':selected_sha, 'completed_at':now(),
        'scope':'native single-event accuracy replay, not real-model request latency'}
    check_lease(lease);configuration(job);atomic_json(out/'complete.json',complete)
    return complete


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--job', required=True)
    args = parser.parse_args()
    print(json.dumps(run(read_json(args.job)), ensure_ascii=False))


if __name__ == '__main__':
    main()
