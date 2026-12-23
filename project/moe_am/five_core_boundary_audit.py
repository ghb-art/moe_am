"""CPU reconstruction of FineMoE/Infinity expert-score boundary ties.

This is a post-hoc audit of sealed predictions, not a prediction algorithm or
timing trial.  It reads historical probabilities and original native expert
IDs, never changes a candidate or a generated token, and never uses CUDA.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import time

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .five_core_evaluation import (ROOT, METHODS as ALL_METHODS, LAYERS, _budget,
    _checked, _csv, _experts, _folder, _mean, _quantile)

METHODS = ('finemoe', 'moe_infinity')
SCOPES = ('main', 'cold_start', 'main_route_prefix')


def boundary(scores, predicted):
    """Use the frozen CPU FP32 selector and inspect exact ranks six/seven."""
    import numpy as np
    import torch
    from .five_core_methods import _select_scores
    values = np.asarray(scores, dtype=np.float32)
    if (values.shape != (64,) or not np.isfinite(values).all()
            or (values < 0).any() or not np.isfinite(values.sum(dtype=np.float32))
            or values.sum(dtype=np.float32) <= 0):
        raise ValueError('Audit requires a finite nonnegative full 64-expert row')
    expected = _experts(predicted)
    replay = _select_scores(values, 6, 64)
    descending = np.sort(values)[::-1]
    sixth, seventh = descending[5], descending[6]
    above = int((values > sixth).sum())
    equal = int((values == sixth).sum())
    slots = 6 - above
    actual_set = set(expected)
    legal = ({int(i) for i in np.flatnonzero(values > sixth)}.issubset(actual_set)
             and all(values[i] >= sixth for i in actual_set))
    same = set(replay) == actual_set
    repeat = _select_scores(values, 6, 64) if not same else replay
    exact_tie = bool(sixth == seventh)
    return {'selection_device': 'cpu', 'selection_dtype': 'float32',
        'selector': 'frozen _select_scores -> torch.topk(k=6,sorted=False)',
        'score_sixth': float(sixth), 'score_seventh': float(seventh),
        'boundary_margin': float(np.subtract(sixth, seventh, dtype=np.float32)),
        'exact_boundary_tie': exact_tie, 'boundary_tie_group_size': equal,
        'strictly_above_boundary': above, 'boundary_remaining_slots': slots,
        'stored_selection_is_score_valid': bool(legal),
        'selection_replay_set_equal': same, 'selection_replay_order_equal': replay == expected,
        'replay_repeat_set_equal': set(replay) == set(repeat), 'replayed_experts': replay,
        'mismatch_kind': None if same else ('different_equal_score_boundary_choice'
            if exact_tie and legal else 'score_or_selection_reconstruction_mismatch'),
        'scores_sha256': hashlib.sha256(values.astype('<f4', copy=False).tobytes()).hexdigest()}


def request_counts(ids):
    """Match original FP32 np.add.at rEAM construction exactly."""
    import numpy as np
    if hasattr(ids, 'numpy'):
        ids = ids.numpy()
    ids = np.asarray(ids)
    if (ids.ndim != 3 or ids.shape[1:] != (26, 6)
            or not np.issubdtype(ids.dtype, np.integer) or (ids < 0).any() or (ids >= 64).any()
            or (np.diff(np.sort(ids, axis=-1), axis=-1) == 0).any()):
        raise ValueError('Original selections must be unique native [T,26,6] IDs')
    counts = np.zeros((26, 64), dtype=np.float32)
    for layer in range(26):
        np.add.at(counts[layer], ids[:, layer].reshape(-1), 1)
    return counts


def candidate_allowed(candidate, current_id, step, method, metadata):
    if not isinstance(candidate, dict) or set(candidate) != {'request_id', 'decode_step'}:
        raise ValueError('Selected candidate coordinate is missing or malformed')
    rid, u = candidate['request_id'], candidate['decode_step']
    if rid not in metadata or current_id not in metadata:
        raise ValueError('Candidate request is outside the fixed bank')
    same_group = metadata[rid]['document_group'] == metadata[current_id]['document_group']
    if method == 'moe_infinity':
        if u is not None or rid == current_id or same_group:
            raise ValueError('Infinity must select a complete independent request rEAM')
    elif method == 'finemoe':
        if type(u) is not int or not 0 <= u < metadata[rid]['n_decode']:
            raise ValueError('FineMoE historical iteration is outside its trace')
        if rid == current_id:
            if u >= step:
                raise ValueError('FineMoE selected an uncompleted current-request token')
        elif same_group:
            raise ValueError('FineMoE selected a same-document offline request')
    else:
        raise ValueError('Unsupported method')
    return rid, u


def historical_frequency(counts, request_ids, metadata, current_id, layer):
    import numpy as np
    if not 2 <= layer <= 26:
        raise ValueError('Target layer differs')
    # Use the original bank row order, FP32 reduction and pre-selection mask.
    matrix = np.stack([counts[rid][layer-1] for rid in request_ids], axis=0)
    allowed = np.asarray([rid != current_id and metadata[rid]['document_group']
                          != metadata[current_id]['document_group'] for rid in request_ids], dtype=bool)
    mask = allowed & np.isfinite(matrix).all(axis=1) & (matrix.sum(axis=1) > 0)
    value = matrix[mask].sum(axis=0, dtype=np.float32)
    mass = value.sum(dtype=np.float32)
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError('Sealed frequency fallback has no positive legal history')
    return value/mass, [rid for rid, valid in zip(request_ids, mask) if valid]


def score_row(event, probabilities, counts, metadata, request_ids):
    """Reconstruct only the already-selected value; do not rerun retrieval."""
    import numpy as np
    rid, step, layer, method = (event[k] for k in ('request_id', 'decode_step', 'target_layer', 'method'))
    candidate = event.get('candidate')
    if candidate is not None:
        source, u = candidate_allowed(candidate, rid, step, method, metadata)
        if event.get('fallback_reason') is not None:
            raise ValueError('Successful selected candidate is inconsistently marked fallback')
        if method == 'finemoe':
            values = probabilities[source][u, layer-1]
            return values, {'score_origin': 'selected_historical_full_probability',
                'selected_request_id': source, 'selected_decode_step': u}
        value = counts[source][layer-1]
        mass = value.sum(dtype=np.float32)
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError('Selected rEAM target row has no positive mass')
        return value/mass, {'score_origin': 'selected_request_rEAM_normalized_row',
            'selected_request_id': source, 'selected_decode_step': None}
    if method == 'moe_infinity' and event.get('mode') == 'historical_frequency':
        if event.get('fallback_reason') != 'zero_ieam_frequency':
            raise ValueError('Frequency mode lacks the sealed empty-iEAM reason')
        values, sources = historical_frequency(counts, request_ids, metadata, rid, layer)
        return values, {'score_origin': 'legal_history_frequency', 'frequency_requests': len(sources),
                        'frequency_request_ids_sha256': digest(sources)}
    if event.get('fallback_reason') is None:
        raise ValueError('Missing selected value and missing fallback reason')
    return None, {'score_origin': 'native_gate_fallback', 'unmeasured_reason':
        'Native prediction Gate logits were not stored in this CPU history-score audit; see independent gate_tie_audit.'}


def summarize_events(events):
    """Keep request/layer/mode strata; unmeasured fallbacks retain coverage."""
    buckets = {}
    for row in events:
        scopes = ['cold_start'] if row['decode_step'] == 0 else ['main']
        if row['decode_step'] > 0 and row['target_layer'] >= 3:
            scopes.append('main_route_prefix')
        for scope in scopes:
            for mode in ('all', row['mode']):
                key = row['request_id'], row['method'], scope, row['target_layer'], mode
                item = buckets.setdefault(key, {'n': 0, 'measured': 0, 'ties': 0, 'mismatch': 0,
                    'fallback': 0, 'margins': [], 'groups': [], 'origins': {}})
                item['n'] += 1
                item['fallback'] += int(row.get('fallback_reason') is not None)
                origin = row['score_origin']
                item['origins'][origin] = item['origins'].get(origin, 0)+1
                if row['boundary_measured']:
                    item['measured'] += 1
                    item['ties'] += int(row['exact_boundary_tie'])
                    item['mismatch'] += int(not row['selection_replay_set_equal'])
                    item['margins'].append(row['boundary_margin'])
                    item['groups'].append(row['boundary_tie_group_size'])
    output = []
    for (rid, method, scope, layer, mode), item in sorted(buckets.items()):
        measured = item['measured']
        output.append({'request_id': rid, 'method': method, 'scope': scope,
            'target_layer': layer, 'mode': mode, 'n_events': item['n'],
            'n_boundary_measured': measured, 'n_boundary_unmeasured': item['n']-measured,
            'boundary_coverage': measured/item['n'], 'exact_boundary_tie_count': item['ties'],
            'exact_boundary_tie_rate': item['ties']/measured if measured else None,
            'selection_replay_set_mismatch_count': item['mismatch'],
            'selection_replay_set_mismatch_rate': item['mismatch']/measured if measured else None,
            'fallback_rate': item['fallback']/item['n'],
            'mean_boundary_margin': _mean(item['margins']), 'p50_boundary_margin': _quantile(item['margins'], .5),
            'p05_boundary_margin': _quantile(item['margins'], .05),
            'mean_boundary_tie_group_size': _mean(item['groups']),
            'max_boundary_tie_group_size': max(item['groups']) if item['groups'] else None,
            'selection_device': 'cpu', 'selection_dtype': 'float32',
            'unmeasured_is_not_zero_tie_rate': True})
    return output


def aggregate(rows):
    layer_rows, overall = [], []
    metrics = ('boundary_coverage', 'exact_boundary_tie_rate', 'selection_replay_set_mismatch_rate',
               'fallback_rate', 'mean_boundary_margin', 'mean_boundary_tie_group_size')
    groups = {}
    for row in rows:
        groups.setdefault((row['method'], row['scope'], row['target_layer'], row['mode']), []).append(row)
    for (method, scope, layer, mode), items in sorted(groups.items()):
        out = {'method': method, 'scope': scope, 'target_layer': layer, 'mode': mode,
            'n_requests': len(items), 'n_events': sum(r['n_events'] for r in items),
            'n_boundary_measured': sum(r['n_boundary_measured'] for r in items),
            'n_boundary_unmeasured': sum(r['n_boundary_unmeasured'] for r in items),
            'exact_boundary_tie_count': sum(r['exact_boundary_tie_count'] for r in items),
            'selection_replay_set_mismatch_count': sum(r['selection_replay_set_mismatch_count'] for r in items),
            'weighting': 'request_equal', 'selection_device': 'cpu', 'selection_dtype': 'float32'}
        out.update({k: _mean(r[k] for r in items) for k in metrics})
        layer_rows.append(out)
    keys = sorted({(r['method'], r['scope'], r['mode']) for r in layer_rows})
    for method, scope, mode in keys:
        items = [r for r in layer_rows if (r['method'], r['scope'], r['mode']) == (method, scope, mode)]
        out = {'method': method, 'scope': scope, 'mode': mode, 'n_target_layers': len(items),
            'n_requests': len({r['request_id'] for r in rows if (r['method'], r['scope'], r['mode']) == (method, scope, mode)}),
            'n_events': sum(r['n_events'] for r in items),
            'n_boundary_measured': sum(r['n_boundary_measured'] for r in items),
            'n_boundary_unmeasured': sum(r['n_boundary_unmeasured'] for r in items),
            'exact_boundary_tie_count': sum(r['exact_boundary_tie_count'] for r in items),
            'selection_replay_set_mismatch_count': sum(r['selection_replay_set_mismatch_count'] for r in items),
            'weighting': 'request_equal_then_target_layer_equal', 'selection_device': 'cpu',
            'selection_dtype': 'float32'}
        out.update({k: _mean(r[k] for r in items) for k in metrics})
        overall.append(out)
    return layer_rows, overall


def _context(job):
    root = Path(job.get('output_dir', ROOT)).resolve()
    config_path = _checked(root/'run_config.json', job['run_config_sha256']); config = read_json(config_path)
    manifest_path = _checked(root/'source_manifest.json', job['source_manifest_sha256'])
    manifest = read_json(manifest_path)
    side_path = _checked(root/'sidecars.complete.json', job['sidecars_sha256']); side = read_json(side_path)
    acc_path = _checked(root/'accuracy.complete.json', job['accuracy_sha256']); accuracy = read_json(acc_path)
    evaluation_path = _checked(root/'evaluation/complete.json', accuracy.get('evaluation_sha256'))
    evaluation = read_json(evaluation_path)
    late_path = _checked(root/'late_source/boundary/manifest.json', job['late_source_manifest_sha256'])
    late = read_json(late_path)
    if (late.get('schema') != 'five-core-late-source-v1' or late.get('component') != 'boundary'
            or late.get('core_config_sha256') != sha_file(config_path)
            or late.get('source_name') != Path(__file__).name or late.get('source_sha256') != sha_file(__file__)):
        raise ValueError('Boundary audit late source identity differs')
    for kind, directory in (('source', 'moe_am'), ('test', 'tests')):
        name, expected = late[kind+'_name'], late[kind+'_sha256']
        if Path(name).name != name:
            raise ValueError('Unsafe late source filename')
        _checked(Path(__file__).parent.parent/directory/name, expected)
        _checked(late_path.parent/name, expected)
    method_path = Path(__file__).parent/'five_core_methods.py'
    _checked(method_path, config['sources']['five_core_methods.py'])
    if (job.get('seed') != 17 or job.get('result_limit_bytes') != 24 << 30
            or manifest.get('passed') is not True or manifest.get('request_count') != 50
            or side.get('passed') is not True or side.get('requests') != 50
            or side.get('source_manifest_sha256') != sha_file(manifest_path)
            or accuracy.get('passed') is not True or accuracy.get('requests') != 50
            or evaluation.get('passed') is not True or evaluation.get('requests_per_method') != 50
            or set(evaluation.get('methods', [])) != set(ALL_METHODS)
            or len(evaluation.get('request_receipts', {})) != 400):
        raise ValueError('All original fifty-request accuracy and sidecar contracts must pass')
    for name, expected in accuracy['outputs'].items():
        _checked(root/name, expected)
    binding = evaluation.get('binding', {})
    if any(binding.get(k) != job[k] for k in ('run_config_sha256', 'source_manifest_sha256', 'sidecars_sha256')):
        raise ValueError('Evaluation comes from another scientific identity')
    entries = {m: {} for m in METHODS}
    for relative, expected in evaluation['request_receipts'].items():
        marker = _checked(root/'evaluation'/relative, expected); receipt = read_json(marker)
        if receipt.get('passed') is not True or receipt.get('identity') != evaluation['identity']:
            raise ValueError('Request evaluation identity differs')
        data = _checked(marker.parent/'events.jsonl.gz', receipt['events_sha256'])
        method, rid = receipt['method'], receipt['request_id']
        if method in entries:
            if rid in entries[method]:
                raise ValueError('Duplicate sealed prediction request')
            entries[method][rid] = {'path': data, 'sha256': receipt['events_sha256'],
                'marker_sha256': sha_file(marker), 'rows': receipt['rows']}
    metadata = {str(item['id']): item for item in manifest['traces']}
    if len(metadata) != 50 or any(set(rows) != set(metadata) for rows in entries.values()):
        raise ValueError('FineMoE/Infinity sealed panels must equal the fixed fifty requests')
    identity_fields = {k: job[k] for k in ('run_config_sha256', 'source_manifest_sha256',
        'sidecars_sha256', 'accuracy_sha256', 'late_source_manifest_sha256')}
    identity_fields.update(evaluation_sha256=sha_file(evaluation_path), selector_source_sha256=sha_file(method_path))
    return root, manifest, side, metadata, entries, identity_fields


def _load_history(root, side, metadata, lease):
    import numpy as np
    import torch
    from safetensors import safe_open
    probabilities, counts, truths = {}, {}, {}
    for rid, item in sorted(metadata.items()):
        check_lease(lease)
        trace = _checked(item['trace_path'], item['trace_sha256'])
        meta = read_json(_checked(item['metadata_path'], item['metadata_sha256']))
        if meta.get('id') != rid or meta.get('n_decode') != item['n_decode'] or meta.get('document_group') != item['document_group']:
            raise ValueError('Original trace metadata differs')
        stem = _folder(rid)
        receipt = read_json(_checked(root/'sidecars'/(stem+'.json'), side['receipts'][stem]))
        data = _checked(root/'sidecars'/(stem+'.safetensors'), receipt['sha256'])
        if receipt.get('request_id') != rid or receipt.get('trace_sha256') != item['trace_sha256'] or receipt.get('passed') is not True:
            raise ValueError('Sidecar source differs')
        with safe_open(data, framework='pt', device='cpu') as stream:
            p = stream.get_tensor('probabilities')
        if p.dtype != torch.float32 or tuple(p.shape) != (item['n_decode'], 26, 64):
            raise ValueError('Historical full probabilities differ in shape/dtype')
        probabilities[rid] = p.numpy()
        with safe_open(trace, framework='pt', device='cpu') as stream:
            ids = stream.get_tensor('expert_ids')
            inputs = stream.get_tensor('input_token_ids')
            positions = stream.get_tensor('absolute_positions')
        if tuple(ids.shape) != (item['n_decode'], 26, 6):
            raise ValueError('Original native ID shape differs')
        counts[rid] = request_counts(ids)
        truths[rid] = {'expert_ids': ids.numpy(), 'input_token_ids': inputs.numpy(), 'absolute_positions': positions.numpy()}
    return probabilities, counts, truths


def run(job):
    import torch
    started = time.perf_counter()
    torch.set_num_threads(4)
    if torch.get_num_threads() != 4:
        raise ValueError('Frozen CPU selection path requires four Torch threads')
    root, manifest, side, metadata, entries, binding = _context(job)
    lease = job['lease_path']; check_lease(lease); _budget(root, 32 << 20)
    base = root/'tie_audit'; base.mkdir(parents=True, exist_ok=True)
    identity = digest({'schema': 'five-core-cpu-boundary-audit-v1', **binding})
    complete = base/'complete.json'
    if complete.exists():
        old = read_json(complete)
        if old.get('identity') != identity:
            raise ValueError('Existing CPU boundary identity changed')
        for name, expected in old['outputs'].items():
            _checked(base/name, expected)
        return old
    probabilities, counts, truths = _load_history(root, side, metadata, lease)
    request_ids = sorted(metadata)
    request_rows, receipts = [], {}
    total, mismatches = 0, 0
    for method in METHODS:
        for rid in request_ids:
            check_lease(lease); item = metadata[rid]; entry = entries[method][rid]
            folder = base/'requests'/(method+'_'+_folder(rid))
            marker = folder/'complete.json'
            if marker.exists():
                receipt = read_json(marker)
                if (receipt.get('identity') != identity or receipt.get('request_id') != rid
                        or receipt.get('method') != method or receipt.get('audit_complete') is not True):
                    raise ValueError('Resumed audit request changed')
                for name, expected in receipt['outputs'].items():
                    _checked(folder/name, expected)
                with (folder/'summary.csv').open() as stream:
                    for row in csv.DictReader(stream):
                        for field in ('target_layer', 'n_events', 'n_boundary_measured', 'n_boundary_unmeasured',
                                      'exact_boundary_tie_count', 'selection_replay_set_mismatch_count'):
                            row[field] = int(row[field])
                        for field in ('boundary_coverage', 'exact_boundary_tie_rate', 'selection_replay_set_mismatch_rate',
                            'fallback_rate', 'mean_boundary_margin', 'p50_boundary_margin', 'p05_boundary_margin',
                            'mean_boundary_tie_group_size', 'max_boundary_tie_group_size'):
                            row[field] = float(row[field]) if row[field] else None
                        request_rows.append(row)
            else:
                _budget(root, 4 << 20); folder.mkdir(parents=True, exist_ok=True)
                temporary = folder/'.events.jsonl.gz.partial'
                rows = []; count = different = 0
                with gzip.open(entry['path'], 'rt') as source, gzip.open(temporary, 'wt') as output:
                    for step in range(item['n_decode']):
                        check_lease(lease)
                        for layer in LAYERS:
                            line = source.readline()
                            if not line:
                                raise ValueError('Sealed event file is incomplete')
                            event = json.loads(line)
                            if (event.get('request_id') != rid or event.get('method') != method
                                    or event.get('decode_step') != step or event.get('target_layer') != layer
                                    or event.get('stage') != 'first' or event.get('trigger') != 'E0'
                                    or event.get('input_token_id') != int(truths[rid]['input_token_ids'][step])
                                    or event.get('absolute_position') != int(truths[rid]['absolute_positions'][step])
                                    or _experts(event['native_selected_experts']) != truths[rid]['expert_ids'][step, layer-1].tolist()):
                                raise ValueError('Sealed event coordinate/input/native truth differs')
                            predicted = _experts(event['predicted_experts'])
                            scores, provenance = score_row(event, probabilities, counts, metadata, request_ids)
                            row = {k: event[k] for k in ('request_id', 'method', 'decode_step', 'target_layer', 'mode', 'fallback_reason')}
                            row.update(provenance, stage='first', trigger='E0', boundary_measured=scores is not None,
                                stored_predicted_experts=predicted)
                            if scores is not None:
                                row.update(boundary(scores, predicted))
                                different += int(not row['selection_replay_set_equal'])
                                if method == 'finemoe' and event.get('candidate') is not None:
                                    c = event['candidate']
                                    native = truths[c['request_id']]['expert_ids'][c['decode_step'], layer-1].tolist()
                                    row['selected_source_native_top6_set_equal'] = set(native) == set(predicted)
                            else:
                                row.update(exact_boundary_tie=None, boundary_margin=None,
                                    boundary_tie_group_size=None, selection_device='native_gate_fallback_GPU',
                                    selection_dtype='native', selection_replay_set_equal=None)
                            output.write(json.dumps(row, allow_nan=False, separators=(',', ':'))+'\n')
                            rows.append(row); count += 1
                    if source.readline():
                        raise ValueError('Unexpected extra sealed prediction events')
                if count != entry['rows'] or count != item['n_decode']*25:
                    raise ValueError('Audit event coverage differs')
                summaries = summarize_events(rows)
                _csv(folder/'summary.csv', summaries)
                check_lease(lease); temporary.replace(folder/'events.jsonl.gz')
                receipt = {'audit_complete': True, 'passed': different == 0, 'identity': identity,
                    'request_id': rid, 'method': method, 'events': count, 'selection_set_mismatches': different,
                    'source_event_marker_sha256': entry['marker_sha256'], 'source_events_sha256': entry['sha256'],
                    'outputs': {name: sha_file(folder/name) for name in ('events.jsonl.gz', 'summary.csv')},
                    'completed_at': now()}
                atomic_json(marker, receipt); request_rows.extend(summaries)
            receipts[str(marker.relative_to(base))] = sha_file(marker)
            total += receipt['events']; mismatches += receipt['selection_set_mismatches']
    layer_rows, overall = aggregate(request_rows)
    for name, rows in (('by_request.csv', request_rows), ('by_layer.csv', layer_rows), ('overall.csv', overall)):
        check_lease(lease); _csv(base/name, rows)
    summary = ['# 历史概率/计数Top-6边界审计', '',
        'FineMoE和MoE-Infinity已选分数在CPU以FP32原选择路径重放；不重新选择历史候选，不修改已存专家ID。',
        '精确边界同分定义为排序第6、7名FP32分数相等；组大小记录等于第6名分数的专家数。',
        '首decode单列，主结果按请求和目标层等权，l≥3共同路由前缀另列。Gate回退保留在覆盖率中，同分率仅以已重构分数为分母。',
        f'原事件数{total}，重放集合差异{mismatches}。差异若存在保留其边界合法性和重复确定性审计，不改原预测。',
        '本CPU审计不覆盖Direct/Fate/Local预测Gate logits，相关边界由独立gate_tie_audit重放；过去未保存logits，不能据重放声称历史logits逐位相同。', '']
    (base/'summary.md').write_text('\n'.join(summary))
    names = ('by_request.csv', 'by_layer.csv', 'overall.csv', 'summary.md')
    result = {'passed': mismatches == 0, 'audit_complete': True, 'identity': identity,
        **binding, 'methods': list(METHODS), 'request_count': 50, 'requests_per_method': 50,
        'events': total, 'selection_set_mismatches': mismatches,
        'selection_device': 'cpu', 'selection_dtype': 'float32', 'cpu_threads': torch.get_num_threads(),
        'torch_version': torch.__version__, 'expert_boundary_definition': 'FP32 sorted score rank 6 equals rank 7',
        'not_a_timing_measurement': True, 'request_receipts': receipts,
        'outputs': {name: sha_file(base/name) for name in names},
        'wall_seconds': time.perf_counter()-started, 'completed_at': now()}
    check_lease(lease); _budget(root, 1 << 20); atomic_json(complete, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    args = parser.parse_args(); result = run(read_json(args.job))
    print(json.dumps({'passed': result['passed'], 'events': result['events'],
                      'selection_set_mismatches': result['selection_set_mismatches']}), flush=True)
    if not result['passed']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
