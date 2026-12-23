"""SHA-bound CPU-only reporting for the five DeepSeek prediction cores.

No missing measurement is replaced by a previous run, a paper number or zero.
Only an intact full set of accuracy/live/replay/native receipts can create the
root completion marker.  Missing stages may produce an explicitly partial view.
"""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime, timezone
import gzip
import itertools
import json
import math
from pathlib import Path
import statistics
import time

from .common import atomic_json, check_lease, now, read_json, sha_file
from .five_core_evaluation import ROOT, METHODS, DUAL, _csv, _mean, _quantile, _checked, _budget

LABELS = {'pure': 'Pure', 'direct': 'Direct-E0@6', 'fate_gpu': 'FateCore-GPU-E0@6',
          'fate_cpu': 'FateCore-CPU-E0@6', 'finemoe': 'FineMoECore-E0@6',
          'moe_infinity': 'MoEInfinityCore-E0@6', 'local_first': 'LocalFirst-E0@6',
          'direct_dual': 'DirectDual', 'local_dual': 'LocalDual'}
PHASE_PATHS = {'accuracy': 'accuracy.complete.json', 'evaluation': 'evaluation/complete.json',
    'replay': 'timing/replay/complete.json', 'live_validation': 'live_validation/complete.json',
    'requests': 'timing/requests/complete.json', 'native': 'timing/native/complete.json',
    'original_times': 'timing/original_times/complete.json', 'profile': 'timing/profile/complete.json',
    'cpu_boundary': 'tie_audit/complete.json', 'gate_boundary': 'gate_tie_audit/complete.json'}


def _number(value):
    if value is None or value == '':
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _bool(value):
    return value is True or value == 'True' or value == 'true'


def _rows(path):
    if not Path(path).exists():
        return []
    with Path(path).open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def _parse_object(value):
    if isinstance(value, dict):
        return value
    if not value:
        return {}
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        parsed = ast.literal_eval(value)
    if not isinstance(parsed, dict):
        raise ValueError('Memory diagnostic is not an object')
    return parsed


def _verify_outputs(folder, receipt):
    for name, wanted in receipt.get('outputs', {}).items():
        if not isinstance(name, str) or Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Unsafe evidence output name')
        _checked(folder / name, wanted)


def _late_source(root, component, expected):
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError('Component requires its separately frozen late-source manifest SHA')
    path = _checked(Path(root) / 'late_source' / component / 'manifest.json', expected)
    record = read_json(path)
    filename = {'boundary': 'five_core_boundary_audit.py'}.get(component, 'five_core_' + component + '.py')
    source = Path(__file__).parent / filename
    if (record.get('schema') != 'five-core-late-source-v1' or record.get('component') != component
            or record.get('core_config_sha256') != sha_file(Path(root) / 'run_config.json')
            or record.get('source_name') != source.name
            or record.get('source_sha256') != sha_file(source)):
        raise ValueError('Late source belongs to another implementation/configuration')
    _checked(path.parent / record['source_name'], record['source_sha256'])
    _checked(path.parent / record['test_name'], record['test_sha256'])
    _checked(Path(__file__).parent.parent / 'tests' / record['test_name'], record['test_sha256'])
    return record


def _late_report(root, expected):
    return _late_source(root, 'report', expected)


def inspect_phases(root, *, profile_receipt=None):
    root = Path(root).resolve()
    config = read_json(_checked(root / 'run_config.json'))
    manifest_sha = sha_file(_checked(root / 'source_manifest.json'))
    side_sha = sha_file(_checked(root / 'sidecars.complete.json'))
    config_sha = sha_file(root / 'run_config.json')
    phases, missing = {}, []
    for name, rel in PHASE_PATHS.items():
        path = Path(profile_receipt) if name == 'profile' and profile_receipt else root / rel
        if not path.exists():
            missing.append(name)
            continue
        path = _checked(path)
        receipt = read_json(path)
        if receipt.get('passed') is not True:
            raise ValueError('Present stage did not pass: ' + name)
        binding = receipt.get('binding', receipt)
        if name not in ('accuracy',):
            if (binding.get('source_manifest_sha256') != manifest_sha
                    or binding.get('sidecars_sha256') != side_sha
                    or binding.get('run_config_sha256') != config_sha):
                raise ValueError('Phase identity is not bound to this run: ' + name)
        _verify_outputs(path.parent, receipt)
        if name == 'replay':
            if (len(receipt.get('trial_receipts', {})) != 120
                    or receipt.get('rounds') != 3 or set(receipt.get('methods', [])) != set(METHODS)):
                raise ValueError('Replay must contain eight methods × five requests × three rounds')
        elif name == 'requests':
            if receipt.get('trials') != 135 or receipt.get('request_count') != 5:
                raise ValueError('Live requests must contain nine groups × five requests × three rounds')
        elif name == 'native':
            if receipt.get('trials') != 45 or receipt.get('request_count') != 5:
                raise ValueError('Native reference requires three scopes × five requests × three rounds')
        elif name == 'original_times':
            if receipt.get('trials') != 8 or receipt.get('request_count') != 2:
                raise ValueError('Original-time supplement requires four adaptations × two requests')
        elif name == 'live_validation':
            if receipt.get('trials') != 16 or receipt.get('request_count') != 2:
                raise ValueError('Live causal validation requires eight methods × two requests')
        elif name == 'accuracy':
            if receipt.get('requests') != 50 or receipt.get('bootstrap_repetitions') != 2000:
                raise ValueError('Accuracy requires all fifty requests and registered bootstrap')
            expected = root / 'evaluation/complete.json'
            if not expected.exists() or sha_file(expected) != receipt.get('evaluation_sha256'):
                raise ValueError('Accuracy receipt is not linked to its raw evaluations')
        elif name == 'evaluation':
            if (receipt.get('requests_per_method') != 50 or set(receipt.get('methods', [])) != set(METHODS)
                    or len(receipt.get('request_receipts', {})) != 400):
                raise ValueError('Evaluation must contain all eight cores and fifty requests')
            for relative, wanted in receipt['request_receipts'].items():
                marker = _checked(path.parent / relative, wanted)
                item = read_json(marker)
                if item.get('identity') != receipt.get('identity') or item.get('passed') is not True:
                    raise ValueError('Evaluation request belongs to another accuracy run')
                _checked(marker.parent / 'events.jsonl.gz', item['events_sha256'])
        elif name == 'profile':
            expected_methods = {'pure', *METHODS}
            if (set(receipt.get('methods', [])) != expected_methods
                    or set(receipt.get('trial_receipts', {})) != expected_methods
                    or receipt.get('diagnostic_only') is not True
                    or receipt.get('requests') != 1 or len(receipt.get('traces', [])) != 18):
                raise ValueError('Independent profile requires nine methods and two windows each')
            _late_source(root, 'profile', receipt.get('late_source_manifest_sha256'))
        elif name == 'cpu_boundary':
            if (receipt.get('audit_complete') is not True
                    or set(receipt.get('methods', [])) != {'finemoe', 'moe_infinity'}
                    or receipt.get('request_count') != 50 or receipt.get('requests_per_method') != 50
                    or len(receipt.get('request_receipts', {})) != 100
                    or receipt.get('events') != config.get('decode_tokens', 3200)*25*2
                    or receipt.get('selection_set_mismatches') != 0
                    or receipt.get('selection_device') != 'cpu' or receipt.get('selection_dtype') != 'float32'):
                raise ValueError('Complete sealed-history CPU boundary audit is required')
            _late_source(root, 'boundary', receipt.get('late_source_manifest_sha256'))
            for relative, wanted in receipt['request_receipts'].items():
                marker = _checked(path.parent/relative, wanted); item = read_json(marker)
                if (item.get('identity') != receipt['identity'] or item.get('passed') is not True
                        or item.get('selection_set_mismatches') != 0):
                    raise ValueError('Historical-score boundary request did not reproduce sealed predictions')
                _verify_outputs(marker.parent, item)
        elif name == 'gate_boundary':
            gate_methods = set(METHODS) - {'finemoe', 'moe_infinity'}
            if (receipt.get('requests_per_method') != 50 or set(receipt.get('methods', [])) != gate_methods
                    or len(receipt.get('trial_receipts', {})) != 300
                    or receipt.get('events') != config.get('decode_tokens', 3200)*25*8
                    or receipt.get('prediction_top6_sets_equal') is not True
                    or receipt.get('original_prediction_logits_saved') is not False
                    or receipt.get('accuracy_sha256') != sha_file(root/'accuracy.complete.json')
                    or receipt.get('evaluation_complete_sha256') != sha_file(root/'evaluation/complete.json')):
                raise ValueError('Complete same-device native-Gate prediction boundary audit is required')
            pairs = receipt.get('fate_pair_events')
            if type(pairs) is not int or not 0 <= pairs <= config.get('decode_tokens', 3200)*25:
                raise ValueError('Fate CPU/GPU replay pair coverage differs')
            _late_source(root, 'gate_boundary', receipt.get('late_source_manifest_sha256'))
        # Trial markers and their outputs are verified even when aggregated
        # CSVs happen to match a stale complete receipt.
        for rel_marker, wanted in receipt.get('trial_receipts', {}).items():
            # Live uses token->SHA, replay uses a relative marker path.
            trial = (path.parent / rel_marker / 'complete.json' if name == 'profile' else
                     path.parent / rel_marker if rel_marker.endswith('.json') else
                     path.parent / 'trials' / rel_marker / 'complete.json')
            marker = _checked(trial, wanted)
            item = read_json(marker)
            if item.get('passed') is not True:
                raise ValueError('Trial did not pass')
            _verify_outputs(marker.parent, item)
            if name == 'profile' and len(item.get('traces', [])) != 2:
                raise ValueError('Each method profile must retain both frozen windows')
            for trace in item.get('traces', []):
                trace_path = _checked(trace['path'], trace['sha256'])
                if not trace_path.resolve().is_relative_to(path.parent.resolve()):
                    raise ValueError('Profiler trace escapes its phase directory')
        if name == 'profile':
            for trace in receipt['traces']:
                _checked(trace['path'], trace['sha256'])
        phases[name] = {'path': str(path), 'sha256': sha_file(path), 'receipt': receipt}
    return config, phases, missing


def latency_summary(rows, *, metric='predict_call_wall_ms', source='replay'):
    """Request-equal mean; pooled P50/P95 remain descriptive, not extra n."""
    groups = {}
    for row in rows:
        value = _number(row.get(metric))
        if value is None:
            continue
        stage = row.get('stage', 'first')
        trigger = 'E3' if stage == 'corrected' else row.get('trigger', 'E0')
        for layer in ('all', row.get('target_layer')):
            if layer is None:
                continue
            key = row['method'], trigger, stage, str(layer)
            groups.setdefault(key, []).append((str(row['request_id']), value))
    out = []
    for (method, trigger, stage, layer), data in sorted(groups.items()):
        by_request = {}
        for rid, value in data:
            by_request.setdefault(rid, []).append(value)
        numbers = [x[1] for x in data]
        out.append({'source': source, 'method': method, 'trigger': trigger, 'stage': stage,
            'target_layer': layer, 'mean_ms': _mean(_mean(v) for v in by_request.values()),
            'p50_ms': _quantile(numbers, .5), 'p95_ms': _quantile(numbers, .95),
            'mean_us': 1000 * _mean(_mean(v) for v in by_request.values()),
            'p50_us': 1000 * _quantile(numbers, .5), 'p95_us': 1000 * _quantile(numbers, .95),
            'n_samples': len(numbers), 'n_distinct_requests': len(by_request),
            'weighting': 'request_equal_mean; pooled_descriptive_quantiles',
            'consumer': 'cpu', 'timing_endpoint': 'six expert IDs CPU readable',
            'includes_first_decode': True})
    return out


def request_summary(rows):
    groups = {}
    pure = {(r['request_id'], str(r['round'])): _number(r.get('request_wall_ms'))
            for r in rows if r['method'] == 'pure'}
    for r in rows:
        groups.setdefault((r['method'], r.get('trigger', 'E0')), []).append(r)
    out = []
    for (method, trigger), rr in sorted(groups.items()):
        by_request = {}
        differences = {}
        for r in rr:
            value = _number(r.get('request_wall_ms'))
            if value is None:
                raise ValueError('Complete live request lacks its independently measured wall time')
            rid = r['request_id']; by_request.setdefault(rid, []).append(value)
            baseline = pure.get((rid, str(r['round'])))
            if baseline is not None:
                differences.setdefault(rid, []).append(value - baseline)
        means = [_mean(v) for v in by_request.values()]
        out.append({'method': method, 'trigger': trigger, 'request_wall_mean_ms': _mean(means),
            'request_wall_p50_ms': _quantile(means, .5), 'request_wall_p95_ms': _quantile(means, .95),
            'increment_vs_pure_ms': _mean(_mean(v) for v in differences.values()),
            'n_distinct_requests': len(by_request), 'n_trials': len(rr),
            'prefill_mean_ms': _mean(_number(r.get('prefill_first_token_ready_wall_ms')) for r in rr),
            'decode_wall_mean_ms': _mean(_number(r.get('decode_wall_ms')) for r in rr),
            'decode_ms_per_token': _mean(_number(r.get('decode_ms_per_token')) for r in rr),
            'real_decode_forwards': sum(int(r.get('real_decode_forwards') or 0) for r in rr),
            'consumer': 'cpu', 'execution': 'serial',
            'timing_endpoint': 'tokenization start to GPU complete and CPU text ready'})
    return out


def token_summary(rows, *, source='replay'):
    groups = {}
    for r in rows:
        key = r['method'], r.get('trigger', 'E0')
        groups.setdefault(key, []).append(r)
    out = []
    for (method, trigger), rr in sorted(groups.items()):
        by_request = {}
        key = 'token_predictor_wall_ms'
        if any(r.get(key) not in (None, '') for r in rr):
            for r in rr:
                v = _number(r.get(key))
                if v is not None:
                    by_request.setdefault(r['request_id'], []).append(v)
        numbers = [v for values in by_request.values() for v in values]
        def request_mean(callback):
            grouped = {}
            for row in rr:
                value = callback(row)
                if value is not None:
                    grouped.setdefault(row['request_id'], []).append(value)
            return _mean(_mean(values) for values in grouped.values())
        def call_wall(row):
            for field in ('predict_call_wall_sum_ms', 'predict_calls_wall_ms', 'predict_call_wall_ms'):
                if row.get(field) not in (None, ''):
                    return _number(row[field])
            return None
        def maintenance_wall(row):
            for field in ('sum_maintenance_ms', 'maintenance_wall_sum_ms'):
                if row.get(field) not in (None, ''):
                    return _number(row[field])
            fields = ('begin_ms', 'branch_reveal_ms', 'embedding_capture_ms', 'gate_capture_ms', 'commit_ms')
            values = [_number(row.get(field)) for field in fields]
            return sum(v for v in values if v is not None) if any(v is not None for v in values) else None
        def calls(row):
            for field in ('predict_call_count', 'prediction_calls'):
                if row.get(field) not in (None, ''):
                    return _number(row[field])
            first, corrected = _number(row.get('first_calls')), _number(row.get('corrected_calls'))
            return (first or 0.) + (corrected or 0.) if first is not None or corrected is not None else None
        # Live method maintenance/call occupation sums are useful attribution,
        # but are never renamed an independently measured predictor wall.
        out.append({'source': source, 'method': method, 'trigger': trigger,
            'token_predictor_wall_mean_ms': _mean(_mean(v) for v in by_request.values()),
            'token_predictor_wall_p50_ms': _quantile(numbers, .5),
            'token_predictor_wall_p95_ms': _quantile(numbers, .95),
            'n_samples': len(numbers), 'n_distinct_requests': len({r['request_id'] for r in rr}),
            'includes_first_decode': True,
            'independent_predictor_wall_measured': bool(numbers),
            'reason_if_unmeasured': None if numbers else 'Live full-token wall includes real model; predictor occupation components are not an independent total.',
            'predict_calls_mean_ms': request_mean(call_wall),
            'maintenance_mean_ms': request_mean(maintenance_wall),
            'calls_per_token': request_mean(calls),
            'serial_occupation_sum_mean_ms': request_mean(lambda r: _number(r.get('token_predictor_active_wall_ms'))),
            'whole_live_token_host_forward_interval_mean_ms': request_mean(lambda r: _number(r.get('whole_token_wall_ms'))),
            'whole_live_token_host_interval_is_gpu_complete': False,
            'whole_live_token_host_interval_boundary': 'root forward pre/post host timestamps; no per-token GPU completion wait; excludes following generate token selection and EOS handling',
            'component_sum_is_independent_wall': False})
    return out


def _replay_rows(phase):
    base = Path(phase['path']).parent
    events, tokens = [], []
    for rel, wanted in phase['receipt']['trial_receipts'].items():
        marker = _checked(base / rel, wanted); done = read_json(marker)
        events.extend(_rows(_checked(marker.parent / 'events.csv', done['outputs']['events.csv'])))
        tokens.extend(_rows(_checked(marker.parent / 'tokens.csv', done['outputs']['tokens.csv'])))
    return events, tokens


def _format(value, digits=3, percent=False):
    number = _number(value)
    if number is None:
        return '未测'
    return f'{100*number:.2f}%' if percent else f'{number:.{digits}f}'


def _memory_rows(requests):
    rows = []
    for r in requests:
        values = _parse_object(r.get('memory'))
        rows.append({'request_id': r['request_id'], 'method': r['method'], 'round': r['round'],
                     'trigger': r.get('trigger', 'E0'), **values})
    return rows


def native_summary(rows):
    buckets = {}
    for row in rows:
        buckets.setdefault((str(row['target_layer']), row['scope']), []).append(row)
    out = []
    for (layer, scope), data in sorted(buckets.items()):
        out.append({'target_layer': layer, 'scope': scope,
            'gpu_event_us': _mean(_number(r.get('gpu_event_us')) for r in data),
            'gpu_complete_wall_us': _mean(_number(r.get('gpu_complete_wall_us')) for r in data),
            'n_samples': len(data), 'n_distinct_requests': len({r['request_id'] for r in data}),
            'includes_rmsnorm_scope_corrected': scope in ('moe', 'block'),
            'endpoint': 'real module output complete; boundary in raw native_moe_latency.csv'})
    return out


def corrected_native_metadata(rows):
    """Retain raw flags while explaining the complete block's actual scope."""
    return [dict(row, includes_rmsnorm_scope_corrected=row['scope'] in ('moe', 'block'),
                 includes_rmsnorm_interpretation=(
                     'Full decoder block contains input and pre-MoE normalization; raw includes_rmsnorm flag was scope==moe only.'
                     if row['scope'] == 'block' else
                     'Pre-MoE normalization is included.' if row['scope'] == 'moe' else
                     'Gate input is already normalized; RMSNorm is outside this boundary.'))
            for row in rows]


def fate_device_disagreement(root, evaluation):
    """Pair sealed CPU/GPU ID events; no unrecorded logit equality is inferred."""
    from .five_core_evaluation import _experts
    base = Path(root) / 'evaluation'
    entries = {'fate_gpu': {}, 'fate_cpu': {}}
    for relative, wanted in evaluation['request_receipts'].items():
        marker = _checked(base / relative, wanted)
        receipt = read_json(marker)
        method = receipt['method']
        if method not in entries:
            continue
        rid = receipt['request_id']
        if rid in entries[method] or receipt.get('passed') is not True:
            raise ValueError('Fate device receipt duplicate or incomplete')
        entries[method][rid] = _checked(marker.parent / 'events.jsonl.gz', receipt['events_sha256'])
    if set(entries['fate_gpu']) != set(entries['fate_cpu']):
        raise ValueError('Fate CPU/GPU request panels differ')
    request_rows = []
    for rid in sorted(entries['fate_gpu']):
        buckets = {}
        with gzip.open(entries['fate_gpu'][rid], 'rt') as gpu, gzip.open(entries['fate_cpu'][rid], 'rt') as cpu:
            for left, right in itertools.zip_longest(gpu, cpu):
                if left is None or right is None:
                    raise ValueError('Fate device event counts differ')
                a, b = json.loads(left), json.loads(right)
                keys = ('request_id', 'decode_step', 'target_layer', 'stage', 'input_token_id', 'absolute_position')
                if (any(a.get(k) != b.get(k) for k in keys) or a.get('request_id') != rid
                        or a.get('method') != 'fate_gpu' or b.get('method') != 'fate_cpu'
                        or a.get('stage') != 'first'):
                    raise ValueError('Fate device event coordinates differ')
                x, y = _experts(a['predicted_experts']), _experts(b['predicted_experts'])
                t, layer = a['decode_step'], a['target_layer']
                scopes = ['cold_start'] if t == 0 else ['main']
                if t > 0 and layer >= 3:
                    scopes.append('main_route_prefix')
                for scope in scopes:
                    k = scope, layer
                    n, different, overlap = buckets.get(k, (0, 0, 0))
                    buckets[k] = n+1, different+int(set(x) != set(y)), overlap+len(set(x) & set(y))
        for (scope, layer), (n, different, overlap) in sorted(buckets.items()):
            request_rows.append({'request_id': rid, 'scope': scope, 'target_layer': layer,
                'n_events': n, 'set_disagreement_rate': different/n, 'mean_overlap_fraction': overlap/(6*n),
                'logit_error_measured': False, 'logit_error_reason': 'Raw Fate CPU/GPU Gate logits were not retained; ID agreement does not establish bitwise logit equality.'})
    layer_rows = []
    for scope, layer in sorted({(r['scope'], r['target_layer']) for r in request_rows}):
        data = [r for r in request_rows if r['scope'] == scope and r['target_layer'] == layer]
        layer_rows.append({'scope': scope, 'target_layer': layer, 'n_requests': len(data),
            'n_events': sum(r['n_events'] for r in data),
            'set_disagreement_rate': _mean(r['set_disagreement_rate'] for r in data),
            'mean_overlap_fraction': _mean(r['mean_overlap_fraction'] for r in data),
            'weighting': 'request_equal', 'logit_error_measured': False})
    overall = []
    for scope in sorted({r['scope'] for r in layer_rows}):
        data = [r for r in layer_rows if r['scope'] == scope]
        overall.append({'scope': scope, 'n_target_layers': len(data),
            'n_requests': len({r['request_id'] for r in request_rows if r['scope'] == scope}),
            'n_events': sum(r['n_events'] for r in data),
            'set_disagreement_rate': _mean(r['set_disagreement_rate'] for r in data),
            'mean_overlap_fraction': _mean(r['mean_overlap_fraction'] for r in data),
            'weighting': 'request_equal_then_layer_equal', 'logit_error_measured': False})
    return request_rows, layer_rows, overall


def native_predictor_comparison(native_rows, predictor_rows):
    reference = {(r['target_layer'], r['scope']): r for r in native_summary(native_rows)}
    output = []
    for row in predictor_rows:
        layer = str(row['target_layer'])
        if layer not in ('2', '14', '26'):
            continue
        scopes = {s: reference.get((layer, s), {}) for s in ('gate', 'moe', 'block')}
        output.append({'target_layer': int(layer), 'method': row['method'],
            'stage': row['stage'], 'trigger': row['trigger'], 'predictor_source': row['source'],
            'predictor_CPU_ready_mean_us': row['mean_us'],
            'predictor_CPU_ready_p95_us': row['p95_us'], 'predictor_n_samples': row['n_samples'],
            'predictor_n_distinct_requests': row['n_distinct_requests'],
            **{s+'_GPU_complete_wall_us': scopes[s].get('gpu_complete_wall_us') for s in scopes},
            **{s+'_CUDA_events_us': scopes[s].get('gpu_event_us') for s in scopes},
            **{s+'_n_samples': scopes[s].get('n_samples') for s in scopes},
            'native_endpoint': 'real module output GPU complete, includes CPU completion wait',
            'predictor_endpoint': 'six IDs readable by CPU consumer',
            'ratio_interpretation': 'Different output duties; no pure-compute ratio inferred.',
            'block_includes_rmsnorm': True})
    return output


def profile_sections(rows):
    allowed = {'query_or_probability_D2H_conversion', 'whole_vector_cosine', 'CPU_topk_selection',
        'projection_D2H_CPU_center_norm', 'native_norm_gate_CPU_ID_delivery', 'GPU_gate_projection',
        'native_norm_and_gate', 'CPU_mask_match_argmax'}
    groups = {}
    for row in rows:
        if row.get('profile_record_type') != 'profiling_breakdown' or row.get('section') not in allowed:
            continue
        value = _number(row.get('cpu_wall_ms'))
        if value is not None:
            groups.setdefault((row['method'], row['section']), []).append(value)
    return [{'method': method, 'section': section, 'cpu_wall_mean_ms': _mean(values),
             'cpu_wall_p95_ms': _quantile(values, .95), 'n_diagnostic_samples': len(values),
             'nested_spans': True, 'additive_breakdown': False,
             'interpretation': 'Intrusive diagnostic CPU wall; contains nested calls and queued GPU waits.'}
            for (method, section), values in sorted(groups.items())]


def memory_history_summary(requests, setup, accuracy_requests, source_manifest=None):
    """Describe actual observations, not an invented per-method CPU peak.

    RSS/PSS are post-request process observations.  VmHWM is the process's
    cumulative high-water mark.  GPU peaks are the trial's actual reset-peak
    observations and include the resident real model.  Borrowed Local storage
    has no owned-byte inventory and remains explicitly uncounted here.
    """
    history = {r['method']: r.get('history_memory', {}) for r in setup.get('history_setup', [])}
    serial = setup.get('serial_method_setups', {}).get('requests', {})
    phases = serial.get('phases', [])
    output = []
    for method in ('pure', *METHODS):
        trials = [r for r in requests if r['method'] == method]
        observations = [(r['request_id'], _parse_object(r.get('memory'))) for r in trials]
        hp = history.get(method, {})
        borrowed = hp.get('local_index_borrowed') is True
        def observed_mean(field):
            by_request = {}
            for rid, values in observations:
                value = _number(values.get(field))
                if value is not None:
                    by_request.setdefault(rid, []).append(value)
            return _mean(_mean(values) for values in by_request.values())
        def observed_max(field):
            values = [_number(values.get(field)) for _, values in observations]
            values = [v for v in values if v is not None]
            return max(values) if values else None
        owned = None if borrowed else hp.get('owned_cpu_bytes')
        record_unit, record_count = hp.get('record_unit'), hp.get('records')
        raw_value_bytes = None
        if method.startswith('local'):
            record_unit = 'decode_iteration_u_ge_1'
            if source_manifest:
                trace_rows = source_manifest['traces']
                record_count = sum(max(0, int(r['n_decode'])-1) for r in trace_rows)
                config = setup.get('actual_config', {})
                raw_value_bytes = (sum(int(r['n_decode']) for r in trace_rows)
                    * int(config.get('physical_layers', 27)) * int(config.get('hidden_size', 2048)) * 2 * 2)
        elif method in ('direct', 'direct_dual', 'fate_gpu', 'fate_cpu', 'pure'):
            record_unit, record_count = 'none', 0
        candidates = [r for r in accuracy_requests if r['method'] == method and r['scope'] == 'main'
                      and r['stage'] == 'first']
        by_request_candidates = {}
        for row in candidates:
            by_request_candidates.setdefault(row['request_id'], []).append(row)
        def candidate_mean(field):
            return _mean(_mean(_number(row.get(field)) for row in values)
                         for values in by_request_candidates.values())
        builds = [r for r in phases if r.get('method') == method and 'history_build_seconds' in r]
        constructor = {}
        for row in trials:
            value = _number(row.get('request_constructor_ms'))
            if value is not None:
                constructor.setdefault(row['request_id'], []).append(value)
        output.append({'method': method, 'history_record_unit': record_unit,
            'history_base_records': record_count,
            'history_source_request_bank': hp.get('source_requests') if record_unit != 'none' else 0,
            'mean_raw_candidates_main_first': candidate_mean('mean_raw_candidates'),
            'mean_valid_candidates_main_first': candidate_mean('mean_valid_candidates'),
            'history_owned_CPU_bytes': owned,
            'history_owned_CPU_note': 'Borrowed shared Local index was not separately inventoried; owned=0 is not a zero-memory claim.' if borrowed else
                'Method-owned representation only; excludes common model, process and current-request truth.',
            'history_owned_GPU_bytes': hp.get('owned_gpu_bytes'),
            'local_raw_a_m_structure_bytes': raw_value_bytes,
            'local_structure_interpretation': 'Shape/dtype arithmetic for original referenced a/m only; excludes keys/request buffers and is not measured RSS.' if raw_value_bytes is not None else None,
            'RSS_post_request_mean_bytes': observed_mean('VmRSS_bytes'),
            'RSS_post_request_observed_max_bytes': observed_max('VmRSS_bytes'),
            'PSS_post_request_mean_bytes': observed_mean('Pss_bytes'),
            'PSS_post_request_observed_max_bytes': observed_max('Pss_bytes'),
            'process_HWM_observed_max_bytes': observed_max('VmHWM_bytes'),
            'process_HWM_is_method_isolated_peak': False,
            'GPU_allocated_post_request_mean_bytes': observed_mean('gpu_allocated'),
            'GPU_reserved_post_request_mean_bytes': observed_mean('gpu_reserved'),
            'GPU_trial_peak_allocated_max_bytes': observed_max('gpu_peak_allocated'),
            'GPU_trial_peak_reserved_max_bytes': observed_max('gpu_peak_reserved'),
            'GPU_memory_includes_real_model': True,
            'n_distinct_requests': len({r['request_id'] for r in trials}), 'n_trials': len(trials),
            'history_load_mean_ms': _mean(1000*_number(r['history_load_seconds']) for r in builds
                                          if _number(r.get('history_load_seconds')) is not None),
            'history_build_mean_ms': _mean(1000*_number(r['history_build_seconds']) for r in builds
                                           if _number(r.get('history_build_seconds')) is not None),
            'n_history_setups': len(builds),
            'request_constructor_mean_ms': _mean(_mean(v) for v in constructor.values()),
            'common_model_load_seconds': serial.get('model_load_seconds'),
            'setup_excluded_from_request_boundary': True,
            'memory_endpoint': 'process snapshot after request returns, before request object release'})
    return output


def boundary_tables(phases):
    output = {'by_request_layer': [], 'by_request': [], 'by_layer': [], 'overall': []}
    def normalized(row, phase, label):
        common = dict(row, audit_kind=label, past_logit_bitwise_equality_claimed=False,
            interpretation='Post-hoc score reconstruction; stored prediction set is checked, not past unrecorded logits.')
        if phase == 'cpu_boundary':
            common.update(stage='first', score_domain='historical_probability' if row['method'] == 'finemoe'
                          else 'normalized_activation_frequency')
            return [common]
        events = _number(row.get('events'))
        result = []
        for domain in ('logit', 'probability'):
            finite = _number(row.get(domain+'_finite_events'))
            result.append(dict(common, score_domain='native_replay_'+domain,
                n_events=events, n_boundary_measured=finite,
                n_boundary_unmeasured=_number(row.get(domain+'_nonfinite_events')),
                boundary_coverage=finite/events if finite is not None and events else None,
                exact_boundary_tie_count=_number(row.get(domain+'_exact_boundary_ties')),
                exact_boundary_tie_rate=_number(row.get(domain+'_tie_rate')),
                mean_boundary_margin=_number(row.get(domain+'_margin_mean')),
                min_boundary_margin=_number(row.get(domain+'_margin_min')),
                selection_device=row.get('gate_device'), selection_dtype='native_FP32_scores', mode='all'))
        return result
    for phase, label in (('cpu_boundary', 'historical_score_CPU_replay'),
                         ('gate_boundary', 'native_Gate_replay')):
        if phase not in phases:
            continue
        folder = Path(phases[phase]['path']).parent
        tables = ('by_request', 'by_layer', 'overall') if phase == 'cpu_boundary' else tuple(output)
        for table in tables:
            path = folder/(table+'.csv')
            if not path.is_file():
                raise ValueError('Boundary audit is missing its required ' + table + ' table')
            rows = _rows(path)
            if phase == 'cpu_boundary' and table == 'by_request':
                output['by_request_layer'].extend(x for row in rows for x in normalized(row, phase, label))
                grouped = {}
                for row in rows:
                    grouped.setdefault((row['request_id'], row['method'], row['scope'], row['mode']), []).append(row)
                for (rid, method, scope, mode), items in grouped.items():
                    out = {'request_id': rid, 'method': method, 'scope': scope, 'mode': mode,
                        'n_target_layers': len(items), 'selection_device': 'cpu', 'selection_dtype': 'float32'}
                    for field in ('n_events', 'n_boundary_measured', 'n_boundary_unmeasured',
                                  'exact_boundary_tie_count', 'selection_replay_set_mismatch_count'):
                        out[field] = sum(int(row[field]) for row in items)
                    for field in ('boundary_coverage', 'exact_boundary_tie_rate', 'selection_replay_set_mismatch_rate',
                                  'mean_boundary_margin', 'mean_boundary_tie_group_size'):
                        out[field] = _mean(_number(row.get(field)) for row in items)
                    output['by_request'].extend(normalized(out, phase, label))
            else:
                output[table].extend(x for row in rows for x in normalized(row, phase, label))
    return output


def run(job):
    started = time.perf_counter(); root = Path(job.get('output_dir', ROOT)).resolve()
    check_lease(job.get('lease_path'))
    late = _late_report(root, job.get('late_source_manifest_sha256'))
    config, phases, missing = inspect_phases(root, profile_receipt=job.get('profile_receipt'))
    _budget(root, 32 << 20)
    accuracy = _rows(root / 'accuracy_summary.csv') if 'accuracy' in phases else []
    comparisons = _rows(root / 'accuracy_comparisons.csv') if 'accuracy' in phases else []
    replay_events, replay_tokens = _replay_rows(phases['replay']) if 'replay' in phases else ([], [])
    request_folder = Path(phases['requests']['path']).parent if 'requests' in phases else None
    requests = _rows(request_folder / 'request_latency.csv') if request_folder else []
    live_events = _rows(request_folder / 'predictor_latency.csv') if request_folder else []
    live_tokens = _rows(request_folder / 'token_predictor_cost.csv') if request_folder else []
    if requests:
        expected = {(rid, method, round_index) for rid in config['timing_request_ids']
                    for method in ('pure', *METHODS) for round_index in range(3)}
        actual = {(r['request_id'], r['method'], int(r['round'])) for r in requests}
        if len(requests) != 135 or actual != expected:
            raise ValueError('Independent live request coordinates are incomplete or duplicated')
        if any(not _bool(r.get('token_ids_equal')) or not _bool(r.get('stop_reason_equal')) for r in requests):
            raise ValueError('Prediction changed real generation or stop reason')
    predictor = latency_summary(replay_events, source='replay') + latency_summary(live_events, source='live_serial')
    tokens = token_summary(replay_tokens, source='replay') + token_summary(live_tokens, source='live_serial')
    req_summary = request_summary(requests)
    native = []
    if 'native' in phases:
        native = _rows(Path(phases['native']['path']).parent / 'native_moe_latency.csv')
        if len(native) != 405:
            raise ValueError('Native reference must retain 45 × 9 sampled module events')
        native = corrected_native_metadata(native)
    original = []
    if 'original_times' in phases:
        original = _rows(Path(phases['original_times']['path']).parent / 'predictor_latency.csv')
    original_latency = latency_summary(original, source='original_trigger_supplement')
    profile = []
    if 'profile' in phases:
        folder = Path(phases['profile']['path']).parent
        for name in phases['profile']['receipt'].get('outputs', {}):
            if name.endswith('.csv'):
                profile.extend(dict(row, profile_record_type=Path(name).stem,
                                    profile_source_csv=name) for row in _rows(folder / name))
    memory = _memory_rows(requests)
    fate_requests, fate_layers, fate_overall = (fate_device_disagreement(root, phases['evaluation']['receipt'])
        if 'evaluation' in phases else ([], [], []))
    boundaries = boundary_tables(phases)
    for table in (fate_requests, fate_layers, fate_overall):
        for row in table:
            row['logit_error_scope'] = 'past_unrecorded_prediction_logits'
            row['independent_gate_replay_pair_audit_available'] = 'gate_boundary' in phases
    history = {'schema': 'five-core-history-manifest-v1', 'source_request_count': 50,
        'shared_source_does_not_imply_equal_record_count': True,
        'method_representations': phases.get('evaluation', {}).get('receipt', {}).get('history_build', []),
        'source_manifest_sha256': sha_file(root / 'source_manifest.json'),
        'sidecars_sha256': sha_file(root / 'sidecars.complete.json')}
    setup = {'schema': 'five-core-setup-and-memory-report-v1', 'actual_config': config,
        'phase_receipts': {k: {'path': v['path'], 'sha256': v['sha256']} for k, v in phases.items()},
        'missing_phases': missing, 'report_wall_seconds': time.perf_counter() - started,
        'late_source_manifest_sha256': job['late_source_manifest_sha256'], 'late_report_source': late,
        'history_setup': phases.get('evaluation', {}).get('receipt', {}).get('history_build', []),
        'replay_setup': phases.get('replay', {}).get('receipt', {}).get('history_build_and_warmup', []),
        'serial_method_setups': {}, 'live_memory_raw': memory,
        'memory_interpretation': 'Per-trial actual snapshots/peaks; no strict zero-extra-memory proof is inferred from model-scale percentages.',
        'total_experiment_wall_seconds': None,
        'total_experiment_wall_reason': 'Controller interval supplied separately; phase runtimes must not be blindly summed.'}
    setup['posthoc_boundary_audits'] = {name: {'receipt_sha256': phases[name]['sha256'],
        'late_source_manifest_sha256': phases[name]['receipt'].get('late_source_manifest_sha256'),
        'events': phases[name]['receipt'].get('events'),
        'interpretation': 'Independent audit after prediction recording; not part of measured prediction hot paths.'}
        for name in ('cpu_boundary', 'gate_boundary') if name in phases}
    environment = root / 'environment_actual.json'
    if environment.is_file():
        setup['actual_host_environment'] = read_json(environment)
        setup['actual_host_environment_sha256'] = sha_file(environment)
    elif not missing:
        raise ValueError('Complete report requires this run actual host/GPU/image environment audit')
    integration_path = root/'integration_test_audit.json'
    integration = None
    if integration_path.is_file():
        integration = read_json(integration_path)
        if integration.get('passed') is not True or integration.get('run_config_sha256') != sha_file(root/'run_config.json'):
            raise ValueError('Independent frozen-core integration test audit differs')
        test_file = Path(__file__).parent.parent/'tests/test_five_core_integration.py'
        _checked(test_file, integration['test_sha256'])
        marker = _checked(integration['receipt_path'], integration['receipt_sha256'])
        receipt = read_json(marker)
        if receipt.get('passed') is not True or receipt.get('test_sha256') != integration['test_sha256']:
            raise ValueError('Independent integration test receipt differs')
        _checked(Path(receipt['attempt'])/'worker.log', integration['log_sha256'])
        setup['integration_test_audit'] = integration
        setup['integration_test_audit_sha256'] = sha_file(integration_path)
    elif not missing:
        raise ValueError('Complete report requires the independent core integration audit')
    for name in ('requests', 'native', 'original_times', 'profile'):
        if name in phases:
            path = Path(phases[name]['path']).parent / 'setup_and_memory.json'
            if path.exists():
                setup['serial_method_setups'][name] = read_json(path)
    snapshot_path = root / 'preimplementation_snapshot.json'
    if snapshot_path.is_file():
        snapshot = read_json(snapshot_path)
        start_text = snapshot.get('created_at')
        if start_text:
            initial = datetime.fromisoformat(start_text.replace('Z', '+00:00'))
            if initial.tzinfo is None:
                raise ValueError('Snapshot start timestamp lacks a timezone')
            finish = datetime.now(timezone.utc)
            elapsed = (finish - initial).total_seconds()
            if elapsed < 0:
                raise ValueError('Snapshot campaign begins after the report timestamp')
            setup.update(total_experiment_wall_seconds=elapsed,
                total_experiment_wall_start=start_text, total_experiment_wall_end=finish.isoformat(),
                total_experiment_wall_method='wall-clock difference from frozen preimplementation snapshot',
                total_experiment_wall_reason='Includes code development, troubleshooting, tests, admitted measurements and GPU-priority waits; not pure model runtime.',
                preimplementation_snapshot_sha256=sha_file(snapshot_path))
    # Explain the old apparent gaps using the current run only.  The live minus
    # replay quantity is a non-additivity diagnostic, never a causal attribution.
    gaps = []
    for method in ('direct_dual', 'local_dual'):
        tt = [r for r in replay_tokens if r['method'] == method]
        for r in tt:
            wall = _number(r.get('token_predictor_wall_ms'))
            calls = _number(r.get('predict_call_wall_sum_ms'))
            maintenance = _number(r.get('sum_maintenance_ms'))
            gaps.append({'method': method, 'request_id': r['request_id'], 'round': r['round'],
                'decode_step': r['decode_step'], 'independent_token_wall_ms': wall,
                'prediction_call_sum_ms': calls, 'maintenance_sum_ms': maintenance,
                'token_minus_calls_ms': None if wall is None or calls is None else wall-calls,
                'unattributed_boundary_ms': None if wall is None or calls is None or maintenance is None else wall-calls-maintenance})
    nonadditivity = []
    pure_rows = {(r['request_id'], str(r['round'])): _number(r.get('request_wall_ms'))
                 for r in requests if r['method'] == 'pure'}
    replay_by_trial = {}
    for r in replay_tokens:
        key = r['request_id'], r['method'], str(r['round'])
        replay_by_trial[key] = replay_by_trial.get(key, 0.) + (_number(r.get('token_predictor_wall_ms')) or 0.)
    for r in requests:
        key = r['request_id'], r['method'], str(r['round'])
        pure = pure_rows.get((r['request_id'], str(r['round'])))
        replay = replay_by_trial.get(key)
        wall = _number(r.get('request_wall_ms'))
        if pure is not None and replay is not None and wall is not None:
            nonadditivity.append({'request_id': r['request_id'], 'method': r['method'], 'round': r['round'],
                'live_request_minus_pure_ms': wall-pure, 'replay_active_tokens_sum_ms': replay,
                'observed_nonadditivity_ms': wall-pure-replay,
                'interpretation': 'Independent runs and boundaries; difference is descriptive, not a synchronization or contention attribution.'})
    outputs = {'predictor_latency.csv': predictor, 'token_predictor_cost.csv': tokens,
        'request_latency.csv': requests, 'request_latency_summary.csv': req_summary,
        'native_moe_latency.csv': native, 'profiling_breakdown.csv': profile,
        'original_time_latency.csv': original_latency, 'memory_by_trial.csv': memory,
        'local_dual_gap_audit.csv': gaps, 'live_replay_gap_audit.csv': nonadditivity,
        'native_moe_summary.csv': native_summary(native),
        'fate_device_disagreement_by_request.csv': fate_requests,
        'fate_device_disagreement_by_layer.csv': fate_layers,
        'fate_device_disagreement_summary.csv': fate_overall,
        'native_predictor_comparison.csv': native_predictor_comparison(native, predictor),
        'profiling_sections_summary.csv': profile_sections(profile),
        'memory_history_summary.csv': memory_history_summary(requests, setup,
            _rows(root / 'accuracy_by_request.csv') if 'accuracy' in phases else [],
            read_json(root / 'source_manifest.json')),
        'expert_boundary_by_request.csv': boundaries['by_request'],
        'expert_boundary_by_request_layer.csv': boundaries['by_request_layer'],
        'expert_boundary_by_layer.csv': boundaries['by_layer'],
        'expert_boundary_summary.csv': boundaries['overall'],
        'fate_gate_replay_pair_summary.csv': [row for row in boundaries['overall']
            if row.get('method') == 'fate_cpu' and row.get('score_domain') == 'native_replay_probability']}
    for name, rows in outputs.items():
        check_lease(job.get('lease_path')); _csv(root / name, rows)
    atomic_json(root / 'setup_and_memory.json', setup)
    atomic_json(root / 'history_manifest.json', history)
    correctness = {'schema': 'five-core-correctness-report-v1',
        'passed': all(k in phases for k in ('accuracy', 'evaluation', 'live_validation', 'cpu_boundary', 'gate_boundary')) and integration is not None,
        'phase_receipts': {k: v['sha256'] for k, v in phases.items()
                           if k in ('accuracy', 'evaluation', 'live_validation', 'cpu_boundary', 'gate_boundary')},
        'integration_test_audit_sha256': sha_file(integration_path) if integration is not None else None,
        'main_excludes_decode_step_zero': True, 'target_layers': list(range(2, 27)),
        'methods': list(METHODS), 'no_literature_corrected_algorithms_invented': True,
        'local_direct_reference': 'Per-event candidate/mask/BF16-state/native-Top6 checks, enforced in evaluation',
        'missing_correctness_stages': [k for k in ('accuracy', 'evaluation', 'live_validation', 'cpu_boundary', 'gate_boundary') if k not in phases]}
    atomic_json(root / 'correctness_audit.json', correctness)
    lines = ['# DeepSeek 五类专家预测核心：准确率与耗时', '',
        '状态：' + ('全部预定阶段完成。' if not missing else '部分完成；缺少：' + '、'.join(missing) + '。'), '',
        '本轮重新实测；旧报告与文献耗时均不作为本表数据。DeepSeek-V2-Lite固定Top-6适配，CPU消费专家ID，真实接入为串行。', '',
        '## E0首次及双阶段对照', '',
        '| 方法/设备 | 阶段/触发 | 每Token调用 | Recall@6 | 完整命中率 | 单次均值/P95 μs（回放） | 每Token总ms（回放） | 完整请求ms | 相对Pure增量ms |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for method in ('pure', *METHODS):
        for stage in (('first', 'corrected') if method in DUAL else ('first',)):
            acc = next((r for r in accuracy if r['scope'] == 'main' and r['method'] == method and r['stage'] == stage), {})
            lat = next((r for r in predictor if r['source'] == 'replay' and r['method'] == method
                        and r['stage'] == stage and r['target_layer'] == 'all'), {})
            tok = next((r for r in tokens if r['source'] == 'replay' and r['method'] == method), {})
            req = next((r for r in req_summary if r['method'] == method and r['trigger'] == 'E0'), {})
            lines.append('| ' + ' | '.join((LABELS[method], stage + '/' + ('E3' if stage == 'corrected' else 'E0'),
                str(0 if method == 'pure' else 50 if method in DUAL else 25),
                _format(acc.get('recall_at_6'), percent=True), _format(acc.get('exact_match'), percent=True),
                _format(lat.get('mean_us')) + '/' + _format(lat.get('p95_us')),
                _format(tok.get('token_predictor_wall_mean_ms')), _format(req.get('request_wall_mean_ms')),
                _format(req.get('increment_vs_pure_ms')))) + ' |')
    lines += ['', '准确率使用50个不同请求，先请求内按目标层汇总，再请求和目标层等权；主表排除首decode，首步及l≥3共同路由前缀另见CSV。回退仍计入主指标。',
        '计时使用固定5个不同请求、每方法3轮；重复轮次不作为15个独立请求。每Token回放包含该方法真实必要维护；首次与修正的单次成本不可与完整双阶段成本混为一项。', '',
        '## 原生时点与真实MoE参照', '',
        'Fate-E1和FineMoE/MoE-Infinity-E2来自更晚触发点，在original_time_latency.csv单列。真实Gate、完整MoE和Transformer block的CUDA events与GPU完成墙钟均保留在native_moe_latency.csv。',
        'CPU-ready预测墙钟与纯GPU events边界不同，本报告不把二者相除称为纯计算倍数；1 ms = 1000 μs。', '',
        'Fate CPU/GPU同一事件的Top-6集合分歧率另按请求、目标层汇总。历史概率/频率选择与原生Gate边界由独立CPU/同设备Gate重放审计；原始预测logits过去未保存，不能据新重放或ID一致宣称过去logits逐位相同。', '',
        '完整block实际包含输入归一化与MoE前归一化。原始includes_rmsnorm字段保留，scope校正字段另列，避免把原始scope==moe标记误读成block不含归一化。', '',
        'native_predictor_comparison.csv按目标层2/14/26并列真实Gate、完整MoE、block的GPU完成墙钟/Events，以及各方法CPU-ready预测墙钟、实际样本数和端点。', '',
        '## 成本、内存和限制', '',
        'local_dual_gap_audit.csv逐Token列出独立总墙钟、调用和、维护和及未归因边界差额；有重叠的profiling分项不能相加替代独立墙钟。',
        'live_replay_gap_audit.csv列出真实请求相对Pure的增量与独立回放Token总成本之差；这些是不同运行与边界的差额，不直接归因为同步或设备争用。',
        '各方法历史单位和候选数不同：FineMoE为迭代map，MoE-Infinity为完成请求rEAM，Local为原局部轨迹。只保持离线源请求一致，不声称记录数N一致。',
        '必要方法表示、单独驻留、初始化、模型/历史加载、构建、预热及真实内存快照见setup_and_memory.json。留一历史库重叠；2000次配对请求bootstrap仅描述当前数据条件。',
        '本轮未实现预取、缓存替换或量化，串行结果不说明作者完整系统或异步卸载系统的速度，也不报告异步按时率。', '',
        '真实接入的whole_token_wall_ms仅为root forward前后CPU时间戳区间，未逐Token等待GPU完成，也不包含后续generate选Token和EOS处理，作为辅助host区间保留；完整request_wall和decode_wall另有GPU完成等待。', '',
        '## 可复现入口', '',
        '`python3 -m moe_am.five_core_comparison run`；各阶段通过其SHA收据恢复，旧C4控制器保持停止。', '']
    single = [r for r in predictor if r['source'] == 'replay' and r['target_layer'] == 'all'
              and r['stage'] == 'first' and r['method'] not in DUAL]
    if single:
        fastest = min(single, key=lambda x: x['mean_ms'])
        lines += ['实测E0单阶段预测核心中，' + LABELS[fastest['method']] + '的单次CPU-ready均值最低，为'
                  + _format(fastest['mean_us']) + ' μs；质量和整请求成本需同时看上表。', '']
    budget_rows = [r for r in outputs['native_predictor_comparison.csv'] if r['predictor_source'] == 'replay'
                   and ((r['method'] in ('direct', 'local_first') and r['stage'] == 'first')
                        or r['method'] == 'local_dual' and r['stage'] == 'corrected')]
    if budget_rows:
        lines += ['| 目标层 | 预测方法/阶段 | Gate μs | 完整MoE μs | block μs | 预测CPU-ready μs | 原生样本/预测样本 |',
                  '|---:|---|---:|---:|---:|---:|---:|']
        for row in budget_rows:
            lines.append('| ' + ' | '.join((str(row['target_layer']), LABELS[row['method']]+'/'+row['stage'],
                _format(row['gate_GPU_complete_wall_us']), _format(row['moe_GPU_complete_wall_us']),
                _format(row['block_GPU_complete_wall_us']), _format(row['predictor_CPU_ready_mean_us']),
                str(row['moe_n_samples'])+'/'+str(row['predictor_n_samples']))) + ' |')
        lines += ['', '上述原生列终点为模块输出GPU完成，预测列终点为CPU可读专家ID；并列用于预算量级，不作为严格纯计算倍数。', '']
    section_rows = outputs['profiling_sections_summary.csv']
    for method in METHODS:
        ranked = sorted((r for r in section_rows if r['method'] == method),
                        key=lambda x: -x['cpu_wall_mean_ms'])[:2]
        if ranked:
            lines += [LABELS[method] + '在短程诊断中单次CPU区间较大的类别为：'
                + '；'.join(r['section']+' '+_format(r['cpu_wall_mean_ms'])+' ms' for r in ranked)
                + '。这些区间包含嵌套调用或GPU排队等待，不是可相加的独占计算分解。', '']
    if requests:
        def mib(value):
            number = _number(value)
            return _format(number/(1<<20), 1) if number is not None else '未测'
        lines += ['| 方法 | 历史单位/库记录数 | 有效候选均值 | 请求后CPU RSS/PSS MiB | GPU alloc/reserved；峰值alloc/reserved MiB | 载入/构建 ms |',
                  '|---|---|---:|---:|---:|---:|']
        for row in outputs['memory_history_summary.csv']:
            lines.append('| ' + ' | '.join((LABELS[row['method']],
                str(row['history_record_unit'])+'/'+str(row['history_base_records']),
                _format(row['mean_valid_candidates_main_first'], 1),
                mib(row['RSS_post_request_mean_bytes'])+'/'+mib(row['PSS_post_request_mean_bytes']),
                mib(row['GPU_allocated_post_request_mean_bytes'])+'/'+mib(row['GPU_reserved_post_request_mean_bytes'])+'；'
                    +mib(row['GPU_trial_peak_allocated_max_bytes'])+'/'+mib(row['GPU_trial_peak_reserved_max_bytes']),
                _format(row['history_load_mean_ms'])+'/'+_format(row['history_build_mean_ms']))) + ' |')
        lines += ['', 'CPU列为请求返回后、请求对象释放前的进程观测均值，GPU峰值为各trial实测最大值且包含真实模型。进程VmHWM不视为某方法独占峰值。'
            'Local借用SharedLocalIndex的owned容量未单列，不能把manifest的owned=0解释成零内存；原a/m结构核算与候选、初始化/构建次数另见memory_history_summary.csv。', '']
    boundary_main = [r for r in boundaries['overall'] if r.get('scope') == 'main' and r.get('mode', 'all') == 'all']
    if boundary_main:
        lines += ['## 专家第6/7名边界审计', '',
            '| 方法 | 审计分数/阶段 | 精确边界同分率 | 可测覆盖 | 事件数 | 选择设备 |',
            '|---|---|---:|---:|---:|---|']
        for row in boundary_main:
            label = row.get('score_domain', row.get('score_kind', row['audit_kind']))
            stage = row.get('stage', 'first')
            lines.append('| ' + ' | '.join((LABELS.get(row.get('method'), row.get('method', '未标明')),
                str(label)+'/'+stage, _format(row.get('exact_boundary_tie_rate'), percent=True),
                _format(row.get('boundary_coverage'), percent=True), str(row.get('n_events', '未测')),
                str(row.get('selection_device', row.get('device', '见原审计'))))) + ' |')
        lines += ['', '同分定义为FP32排序第6和第7分数精确相等；分母为实际可重构分数事件，未测/原生Gate回退单独计覆盖，不当作零同分。'
            'CPU概率与频率审计保持原候选和CPU Top-6路径；Gate重放同设备、同精度核对封存集合/Local状态。'
            '新重放分数不证明过去未保存logits逐位相同，也不用于修改预测或准确率。', '']
    for dual, first in (('direct_dual', 'direct'), ('local_dual', 'local_first')):
        a = next((r for r in req_summary if r['method'] == dual), None)
        b = next((r for r in req_summary if r['method'] == first), None)
        first_acc = next((r for r in accuracy if r['scope'] == 'main' and r['method'] == dual and r['stage'] == 'first'), None)
        corrected_acc = next((r for r in accuracy if r['scope'] == 'main' and r['method'] == dual and r['stage'] == 'corrected'), None)
        if a and b and first_acc and corrected_acc:
            delta = float(corrected_acc['recall_at_6']) - float(first_acc['recall_at_6'])
            lines += [LABELS[dual] + '相对对应首次模式的完整请求额外成本为'
                      + _format(a['request_wall_mean_ms'] - b['request_wall_mean_ms']) + ' ms；'
                      + '同一双阶段方法修正Recall@6较首次变化' + f'{delta*100:+.2f}' + '个百分点。', '']
    summary = root / 'summary.md'
    temporary = summary.with_name('.summary.md.partial')
    temporary.write_text('\n'.join(lines), encoding='utf-8'); temporary.replace(summary)
    names = [*outputs, 'setup_and_memory.json', 'history_manifest.json', 'correctness_audit.json', 'summary.md']
    if environment.is_file():
        names.append('environment_actual.json')
    if integration_path.is_file():
        names.append('integration_test_audit.json')
    setup['report_wall_seconds'] = time.perf_counter() - started
    if setup.get('total_experiment_wall_start'):
        finish = datetime.now(timezone.utc)
        initial = datetime.fromisoformat(setup['total_experiment_wall_start'].replace('Z', '+00:00'))
        setup['total_experiment_wall_seconds'] = (finish - initial).total_seconds()
        setup['total_experiment_wall_end'] = finish.isoformat()
    atomic_json(root / 'setup_and_memory.json', setup)
    receipt = {'passed': not missing, 'partial': bool(missing), 'missing_phases': missing,
        'source_manifest_sha256': sha_file(root / 'source_manifest.json'),
        'sidecars_sha256': sha_file(root / 'sidecars.complete.json'),
        'run_config_sha256': sha_file(root / 'run_config.json'), 'report_source_sha256': sha_file(__file__),
        'late_source_manifest_sha256': job['late_source_manifest_sha256'],
        'phase_receipts': {k: v['sha256'] for k, v in phases.items()},
        'outputs': {name: sha_file(root / name) for name in names}, 'completed_at': now()}
    check_lease(job.get('lease_path')); _budget(root, 1 << 20)
    atomic_json(root / ('report.partial.json' if missing else 'complete.json'), receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    args = parser.parse_args(); result = run(read_json(args.job))
    print(json.dumps({'passed': result['passed'], 'partial': result['partial'],
                      'missing_phases': result['missing_phases']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
