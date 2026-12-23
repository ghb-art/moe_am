"""Causal CPU replay for the fixed coarse bank plus a bounded true-token bank.

Only the evaluator sees complete traces.  ``CausalLocalPredictor`` accepts one
legal E0 event at a time, and the state receives a complete true record only
after all target predictions for that token have returned CPU expert IDs.
This module does not load a language model, change routing, or start CUDA.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np

from .common import atomic_json, check_lease, digest, read_json, sha_file

LAYERS = tuple(range(2, 27))
MODES = ('coarse_only', 'coarse_recent', 'coarse_sim_lru')
MAX_EVENT_JSON_BYTES = 1024
MAX_UPDATE_JSON_BYTES = 2048


def _stamp():
    return datetime.now(timezone.utc).isoformat()


def _checked_guard(guard, lease):
    def check():
        check_lease(lease)
        guard()
    return check


def stable_coordinate(value):
    if value is None:
        return None
    return str(value['request_id']), int(value['decode_step'])


def compact_coordinate(value):
    if value is None:
        return None
    return {key: value[key] for key in ('request_id', 'decode_step', 'document_group', 'category')}


def _event_record(item, step, target, value, truth, hits, state_sha, cutoff):
    return {'request_id': str(item['id']), 'category': str(item['category']),
        'decode_step': step, 'target_layer': target, 'scope': 'cold' if step == 0 else 'main',
        'predicted_ids': value['ids'], 'truth_ids': truth,
        'recall_at6': hits / 6, 'exact_set': int(hits == 6),
        'fallback_reason': value['fallback_reason'], 'score': value['score'],
        'candidate_source': value['source'], 'candidate': compact_coordinate(value['candidate']),
        'candidate_row': value.get('candidate_row'), 'candidate_generation': value.get('candidate_generation'),
        'candidate_publish_seq': value['publish_seq'], 'legal_publish_cutoff': cutoff,
        'raw_candidates': value['raw_candidates'], 'valid_candidates': value['valid_candidates'],
        'predicted_state_sha256': state_sha, 'trace_sha256': item['trace_sha256'],
        'paired_values_same_record': True}


def serialized_schema_bounds():
    """Conservative bound for the already-frozen WildChat identifier widths."""
    coordinate = {'request_id': 'x'*33, 'decode_step': 63,
                  'document_group': 'g'*39, 'category': 'c'*11}
    value = dict(ids=[63]*6, fallback_reason='nonfinite_composed_state',
        score=-1.1754943508222875e-38, source='coarse', candidate=coordinate,
        candidate_row=1023, candidate_generation=12800, publish_seq=12800,
        raw_candidates=2048, valid_candidates=2048)
    event = _event_record({'id': 'x'*33, 'category': 'c'*11, 'trace_sha256': 'f'*64},
                         63, 26, value, [63]*6, 5, 'f'*64, 12800)
    counters = {name: 320000 for name in ('tokens_submitted', 'ineligible', 'eligible',
        'ineligible_first_decode_not_candidate', 'ineligible_missing_fields',
        'ineligible_invalid_flags', 'ineligible_invalid_keys', 'ineligible_nonfinite_value',
        'coarse_admission_hits', 'fine_similarity_hits', 'lru_refreshes', 'evictions',
        'insertions', 'prediction_fine', 'prediction_coarse')}
    update = dict(valid=False, reason='first_decode_not_candidate', sequence=12800,
        coordinate=coordinate, best_source='coarse', best_coordinate=coordinate,
        similarity=-1.1754943508222875e-38, slot=1023, evicted=coordinate,
        evicted_statistics=dict(prediction_uses=320000, similarity_refreshes=12800,
                                publish_seq=12800, generation=12800),
        action='ineligible', size=1024, counters=counters,
        request_id='x'*33, decode_step=63)
    token = dict(request_id='x'*33, decode_step=63, maintenance_us=1.7976931348623157e308,
        token_prediction_and_maintenance_us=1.7976931348623157e308,
        timing_mode='accuracy_with_audit', fine_records=1024)
    size = lambda row: len((json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False)+'\n').encode())
    return {'event_bytes': size(event), 'update_bytes': size({'timing': token, 'update': update}),
            'event_limit_bytes': MAX_EVENT_JSON_BYTES, 'update_limit_bytes': MAX_UPDATE_JSON_BYTES,
            'request_id_ASCII_chars': 33, 'document_group_ASCII_chars': 39, 'category_ASCII_chars': 11,
            'maximum_stream_tokens': 12800, 'maximum_experts': 64, 'event_keys': sorted(event)}


def _assert_metadata_widths(items, coordinates):
    for item in [*items, *coordinates]:
        for key, length in (('document_group', 39), ('category', 11)):
            value = str(item[key])
            if not value.isascii() or len(value) > length:
                raise ValueError('Identifier width exceeds the serialized storage bound: '+key)
        value = str(item.get('id', item.get('request_id', '')))
        if not value.isascii() or not value or len(value) > 33:
            raise ValueError('Request ID exceeds the serialized storage bound')


def as_numpy_bank(arrays):
    """Borrow original storage; no second key or BF16 value library."""
    import torch
    return {'keys_a': arrays['keys_a'].numpy(), 'keys_m': arrays['keys_m'].numpy(),
            'values_a': arrays['values_a'].view(torch.uint16).numpy(),
            'values_m': arrays['values_m'].view(torch.uint16).numpy(),
            'flags': arrays['flags'].numpy()}


def load_fixed_bank(folder):
    from safetensors.torch import load_file
    from .wildchat_bank import SCHEMA
    folder = Path(folder)
    manifest = read_json(folder / 'manifest.json')
    if not manifest.get('passed') or manifest.get('schema') != SCHEMA or manifest['records'] != 1024:
        raise ValueError('Expected the sealed 1024-row BF16 fixed coarse bank')
    for name, entry in manifest['files'].items():
        if sha_file(folder / name) != entry['sha256']:
            raise ValueError('Fixed coarse bank file changed: ' + name)
    arrays = load_file(str(folder / 'bank.safetensors'), device='cpu')
    coordinates = read_json(folder / 'coordinates.json')
    if len(coordinates) != 1024 or len({stable_coordinate(c) for c in coordinates}) != 1024:
        raise ValueError('Fixed coarse representatives must be distinct real records')
    return arrays, coordinates, sha_file(folder / 'bank.safetensors')


def load_trace(item, *, verify_sha=True):
    """Read one request, preserving actual decode indices and native labels."""
    import torch
    from safetensors import safe_open
    path = Path(item['trace_path'])
    if verify_sha and sha_file(path) != item['trace_sha256']:
        raise ValueError('Trace identity differs: ' + str(path))
    names = ('a', 'ffn', 'dense_m0', 'keys_a', 'keys_m', 'flags',
             'router_residual', 'expert_ids', 'decode_steps', 'input_token_ids',
             'next_token_ids', 'absolute_positions')
    with safe_open(str(path), framework='pt', device='cpu') as handle:
        result = {name: handle.get_tensor(name) for name in names}
    d = int(item['n_decode'])
    shapes = {'a': (d, 26, 2048), 'ffn': (d, 26, 2048), 'dense_m0': (d, 2048),
              'keys_a': (d, 25, 64), 'keys_m': (d, 25, 64), 'flags': (d, 25),
              'router_residual': (d, 26, 2048), 'expert_ids': (d, 26, 6)}
    for name, shape in shapes.items():
        if tuple(result[name].shape) != shape:
            raise ValueError('Trace field shape differs: ' + name)
    if not 0 <= d <= 64 or result['decode_steps'].tolist() != list(range(d)):
        raise ValueError('Only actual consecutive single-token decode is supported')
    if any(result[k].dtype != torch.bfloat16 for k in ('a', 'ffn', 'dense_m0', 'router_residual')):
        raise ValueError('True branch and residual bit patterns must remain BF16')
    if any(result[k].dtype != torch.float32 for k in ('keys_a', 'keys_m')) or result['flags'].dtype != torch.uint8:
        raise ValueError('Stored key or validity precision differs')
    if result['expert_ids'].dtype != torch.int64:
        raise ValueError('Native expert labels must be integer IDs')
    if result['next_token_ids'][:-1].tolist() != result['input_token_ids'][1:].tolist():
        raise ValueError('Decode consumed/next token correspondence differs')
    return result


def legal_event(record, step, target):
    """Physical layers: saved value index0 is layer1, residual index0 is z1."""
    if target not in LAYERS or not 0 <= step < record['a'].shape[0]:
        raise ValueError('Event is outside the actual token/target range')
    z = record['router_residual'][step, target - 2]
    a = record['a'][step, target - 2]
    m = record['dense_m0'][step] if target == 2 else record['ffn'][step, target - 3]
    return z, a, m


def true_record(record, step):
    import torch
    return {'a': record['a'][step].view(torch.uint16).numpy(),
            'm': record['ffn'][step].view(torch.uint16).numpy(),
            'keys_a': record['keys_a'][step].numpy(),
            'keys_m': record['keys_m'][step].numpy(),
            'flags': record['flags'][step].numpy()}


class CausalLocalPredictor:
    """Frozen native query arithmetic and gamma-only routing on CPU only."""
    def __init__(self, state, gate, module, provider):
        self.state, self.gate = state, gate
        self.native = module.Matcher(*provider, 32)
        # Empty areas use the existing implementation only for the frozen
        # two-row projection, centering/normalization and final native route.
        self.empty_key = np.empty((0, 64), np.float32)
        self.empty_factor = np.empty(0, np.float32)
        self.empty_flag = np.empty(0, np.uint8)
        empty = (self.empty_key, self.empty_key, self.empty_factor,
                 self.empty_factor, self.empty_flag, self.empty_flag)
        for layer in LAYERS:
            gamma, weight = gate.layers[layer]
            self.native.add_layer(layer, gamma, weight, empty, empty)

    def predict(self, target, z, query_a, query_m, *, request_id, group, step, cutoff):
        import torch
        if any(v.device.type != 'cpu' or v.dtype != torch.bfloat16 or v.numel() != 2048
               for v in (z, query_a, query_m)):
            raise ValueError('Predictor accepts only currently revealed CPU BF16 vectors')
        features = self.native.match(target, query_a, query_m, 0)
        keys = features.keys.numpy()
        matched = self.state.match(target - 2, keys[0], keys[1],
            request_id=str(request_id), group=str(group), step=int(step), cutoff=cutoff)
        reason = next(('zero_query' if features.zero[i] else 'nonfinite_query'
                       for i in range(2) if not features.valid[i]), None)
        reason = reason or matched.get('fallback_reason')
        selected = matched if reason is None and matched.get('coordinate') is not None else None
        if selected is None:
            predicted, ids, finite = self.native.route(target, z, z, z, False)
        else:
            mv, av = self.state.values(selected, target)
            m = torch.from_numpy(mv).view(torch.bfloat16)
            a = torch.from_numpy(av).view(torch.bfloat16)
            predicted, ids, finite = self.native.route(target, z, m, a, True)
        if not finite:
            reason, selected = 'nonfinite_composed_state', None
        return {'ids': ids.tolist(), 'state': predicted,
                'candidate': None if selected is None else selected['coordinate'],
                'source': None if selected is None else selected['source'],
                'publish_seq': None if selected is None else selected.get('publish_seq', 0),
                'candidate_row': None if selected is None else int(selected['row']),
                'candidate_generation': None if selected is None else selected.get('generation'),
                'score': None if selected is None else selected['score'],
                'raw_candidates': matched['raw_candidates'],
                'valid_candidates': matched['valid_candidates'],
                'fallback_reason': reason,
                'query_keys': features.keys}


def _json_line(stream, value, max_bytes=MAX_EVENT_JSON_BYTES):
    text = json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n'
    if len(text.encode('utf-8')) > max_bytes:
        raise ValueError('Serialized replay row exceeds the storage forecast; no fields were truncated')
    stream.write(text)


def _csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temporary = path.with_name('.' + path.name + '.partial')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, separators=(',', ':'))
                             if isinstance(v, (list, dict, tuple)) else v for k, v in row.items()})
    os.replace(temporary, path)


def ordered_items(items, seed):
    items = sorted(items, key=lambda x: str(x['id']))
    if len({str(x['id']) for x in items}) != len(items):
        raise ValueError('Stream request identities are not unique')
    random.Random(seed).shuffle(items)
    return items


def _coordinates(item, step):
    return {'request_id': str(item['id']), 'decode_step': int(step),
            'document_group': str(item['document_group']), 'category': str(item['category'])}


def replay_request(predictor, item, record, *, measure=False, event_sink=None,
                   token_sink=None, guard=lambda: None):
    """No write enters F until every prediction of the token has completed.

    ``measure=True`` omits SHA, reference reconstruction and accuracy formatting.
    Its independent token timer includes true-record preparation and commit;
    trace I/O and checkpoint/CSV costs are separately reported by the caller.
    """
    import torch
    accumulators = defaultdict(lambda: Counter())
    event_times, token_times, updates = [], [], []
    start = time.perf_counter_ns()
    with torch.inference_mode():
        for step in range(int(item['n_decode'])):
            guard()
            token_start = time.perf_counter_ns()
            cutoff = predictor.state.sequence
            for target in LAYERS:
                event_start = time.perf_counter_ns()
                z, qa, qm = legal_event(record, step, target)
                value = predictor.predict(target, z, qa, qm, request_id=item['id'],
                    group=item['document_group'], step=step, cutoff=cutoff)
                ready = time.perf_counter_ns()
                event_times.append({'request_id': item['id'], 'decode_step': step,
                    'target_layer': target, 'cpu_ready_us': (ready - event_start) / 1e3,
                    'raw_candidates': value['raw_candidates'], 'valid_candidates': value['valid_candidates']})
                if not measure:
                    # True target residual is consulted only after prediction.
                    rebuilt = (z + record['ffn'][step, target - 2]) + record['a'][step, target - 1]
                    if not torch.equal(rebuilt.view(torch.uint16),
                                       record['router_residual'][step, target - 1].view(torch.uint16)):
                        raise ValueError('True BF16 residual replay differs')
                    truth = record['expert_ids'][step, target - 1].tolist()
                    if len(set(truth)) != 6 or any(not 0 <= k < 64 for k in truth):
                        raise ValueError('Native Top6 label invalid')
                    hits = len(set(truth) & set(value['ids']))
                    scope = 'cold' if step == 0 else 'main'
                    counter = accumulators[scope, target]
                    counter.update(events=1, hits=hits, exact_set=int(hits == 6),
                        fallback=int(value['fallback_reason'] is not None),
                        raw_candidates=value['raw_candidates'], valid_candidates=value['valid_candidates'],
                        fine_selected=int(value['source'] == 'fine'), coarse_selected=int(value['source'] == 'coarse'))
                    if value['source'] == 'fine' and value['publish_seq'] > cutoff:
                        raise ValueError('A future unpublished fine record was selected')
                    row = _event_record(item, step, target, value, truth, hits,
                        hashlib.sha256(value['state'].view(torch.uint16).numpy().tobytes()).hexdigest(), cutoff)
                    if event_sink is not None:
                        event_sink(row)
            maintenance_start = time.perf_counter_ns()
            # Stored complete-request keys are already part of the true trace.
            # Read and copy only this newly completed token; no reprojection.
            update = predictor.state.commit(true_record(record, step), _coordinates(item, step),
                source_ref={'trace_path': str(item['trace_path']),
                            'trace_sha256': item['trace_sha256'], 'decode_step': step})
            completed = time.perf_counter_ns()
            update = dict(update, request_id=str(item['id']), decode_step=step)
            for name in ('best_coordinate', 'evicted'):
                if isinstance(update.get(name), dict):
                    update[name] = compact_coordinate(update[name])
            updates.append(update)
            token = {'request_id': str(item['id']), 'decode_step': step,
                     'maintenance_us': (completed - maintenance_start) / 1e3,
                     'token_prediction_and_maintenance_us': (completed - token_start) / 1e3,
                     'timing_mode': 'steady_replay' if measure else 'accuracy_with_audit',
                     'fine_records': update.get('size')}
            token_times.append(token)
            if token_sink is not None:
                token_sink(token, update)
    # Stop the independent request replay clock before accuracy-table formatting.
    # Per-token clocks already include the mandatory true-history transaction.
    replay_finished = time.perf_counter_ns()
    metrics = []
    for scope in ('main', 'cold'):
        for target in LAYERS:
            count = accumulators[scope, target]
            n = count['events']
            metrics.append({'request_id': str(item['id']), 'category': str(item['category']),
                'scope': scope, 'target_layer': target, 'events': n,
                'recall_at6': count['hits'] / (6 * n) if n else None,
                **{name: count[key] / n if n else None for name, key in (
                    ('exact_set', 'exact_set'), ('fallback_rate', 'fallback'),
                    ('mean_raw_candidates', 'raw_candidates'), ('mean_valid_candidates', 'valid_candidates'),
                    ('fine_selected_rate', 'fine_selected'), ('coarse_selected_rate', 'coarse_selected'))}})
    return {'metrics': metrics, 'events': event_times, 'tokens': token_times, 'updates': updates,
            'wall_ms': (replay_finished - start) / 1e6,
            'timing_mode': 'steady_replay' if measure else 'accuracy_with_audit'}


def summarize_metrics(rows):
    """Request and layer equal weights; missing requests are not zero-filled."""
    output = []
    groups = sorted({('all', r['scope']) for r in rows} |
                    {(r['category'], r['scope']) for r in rows})
    for category, scope in groups:
        part = [r for r in rows if r['scope'] == scope and
                (category == 'all' or r['category'] == category) and r['events']]
        per_request = defaultdict(list)
        for row in part:
            per_request[row['request_id']].append(row)
        values = []
        names = ('recall_at6', 'exact_set', 'fallback_rate', 'fine_selected_rate',
                 'coarse_selected_rate', 'mean_raw_candidates', 'mean_valid_candidates')
        for rid, request_rows in per_request.items():
            values.append({name: float(np.mean([x[name] for x in request_rows])) for name in names})
        output.append({'category': category, 'scope': scope, 'requests': len(values),
                       'events': sum(r['events'] for r in part),
                       **{name: float(np.mean([x[name] for x in values])) if values else None for name in names}})
    return output


def choose_tau(results):
    """Unrounded validation Recall, fewer insertions, then smaller threshold."""
    if not results or any(not np.isfinite(r['recall_at6']) for r in results):
        raise ValueError('Tau selection needs finite validation results')
    return min(results, key=lambda r: (-r['recall_at6'], r['insertions'], r['tau']))


def threshold_candidates(scores):
    values = np.asarray(scores, dtype=np.float32)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError('Threshold scores must be nonempty finite FP32')
    # NumPy quantile returns float64 thresholds; do not round them for selection.
    quantiles = np.quantile(values, [.5, .75, .9], method='linear')
    return sorted(set(map(float, quantiles)))


def _whole_record_scores(keys_a, keys_m, query_a, query_m):
    """CPU FP32 sum of 2M per-branch dot products, no concatenated library."""
    from .fine_sim_lru_state import whole_record_scores
    return whole_record_scores(keys_a, keys_m, query_a, query_m)


def _eligible_record(record):
    from .fine_sim_lru_state import valid_record
    return valid_record(record)


def calibration_scores(bank_arrays, validation_items, *, guard=lambda: None):
    """Only complete u>=1 validation records; no formal test reads."""
    result = []
    rejected = Counter()
    for item in sorted(validation_items, key=lambda x: str(x['id'])):
        guard()
        trace = load_trace(item)
        for step in range(1, int(item['n_decode'])):
            guard()
            record = true_record(trace, step)
            valid, reason = _eligible_record(record)
            if not valid:
                rejected[reason] += 1
                continue
            scores = _whole_record_scores(bank_arrays['keys_a'], bank_arrays['keys_m'],
                                          record['keys_a'], record['keys_m'])
            if not np.isfinite(scores).all():
                raise ValueError('Nonfinite coarse calibration similarity')
            result.append({'request_id': str(item['id']), 'decode_step': step,
                           'max_coarse_similarity': float(scores.max())})
        del trace
    return result, dict(rejected)


class TraceRowResolver:
    """Restore one row at a time, hashing each source once per restoration."""
    def __init__(self):
        self.verified = {}

    @staticmethod
    def _stat(path):
        info = Path(path).stat()
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns

    def verify_source(self, source_ref):
        path, expected = str(source_ref['trace_path']), source_ref['trace_sha256']
        current = self._stat(path)
        if path in self.verified:
            previous, previous_sha = self.verified[path]
            if current != previous or expected != previous_sha:
                raise ValueError('Referenced trajectory changed during restoration')
        else:
            if sha_file(path) != expected or self._stat(path) != current:
                raise ValueError('Referenced trajectory SHA/stat differs')
            self.verified[path] = current, expected
        return True

    def __call__(self, source_ref):
        path = str(source_ref['trace_path'])
        self.verify_source(source_ref)
        from safetensors import safe_open
        step = int(source_ref['decode_step'])
        with safe_open(path, framework='pt', device='cpu') as handle:
            row = {k: handle.get_slice(k)[step:step+1]
                   for k in ('a', 'ffn', 'keys_a', 'keys_m', 'flags')}
        if self._stat(path) != self.verified[path][0]:
            raise ValueError('Referenced trajectory changed while slicing a row')
        return true_record(row, 0)


def _new_state(bank_arrays, coordinates, mode, tau, bindings):
    from .fine_sim_lru_state import FineState
    return FineState(bank_arrays, coordinates, mode=mode, capacity=1024, tau=tau, bindings=bindings)


def semantic_state_digest(snapshot):
    """Prediction-use counters do not influence admission, contents or LRU."""
    kept = {k: snapshot[k] for k in ('mode', 'capacity', 'tau', 'target_layers',
        'value_layers', 'geometry', 'sequence', 'last_seen', 'lru_slots', 'stream_position')}
    kept['slots'] = [{k: v for k, v in row.items() if k != 'prediction_uses'}
                     for row in snapshot['slots']]
    return digest(kept)


def run_stream(bank_folder, items, output, context, *, mode, tau=None, seed=17,
               bindings=None, guard=lambda: None, lease=None, resume=True, measure=False):
    """One stateful full stream, request-atomic artifacts and two small checkpoints.

    The measured path excludes event formatting/SHA/correctness work.  It is a
    separate replay, never a model decode or end-to-end inference measurement.
    """
    from .wildchat_bank import memory_snapshot
    guard = _checked_guard(guard, lease)
    guard()
    if mode not in MODES:
        raise ValueError('Unknown fixed coarse/fine strategy')
    arrays, coordinates, coarse_sha = load_fixed_bank(bank_folder)
    _assert_metadata_widths(items, coordinates)
    bank = as_numpy_bank(arrays)
    gate, module, provider = context
    binding = dict(bindings or {}, coarse_sha256=coarse_sha, mode=mode, tau=tau,
        seed=seed, measure=bool(measure), ordered_inputs=[{'id': str(x['id']),
            'trace_sha256': x['trace_sha256']} for x in ordered_items(items, seed)])
    identity = digest(binding)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    stream = ordered_items(items, seed)
    state = _new_state(bank, coordinates, mode, tau, binding)
    completed, generation = [], 0
    checkpoints = [output / f'checkpoint_{i}.json' for i in (0, 1)]
    if resume:
        viable = []
        for path in checkpoints:
            if path.exists():
                value = read_json(path)
                if value.get('binding_id') != identity:
                    raise ValueError('Stream checkpoint identity differs')
                viable.append(value)
        if viable:
            checkpoint = max(viable, key=lambda x: x['generation'])
            state.restore(checkpoint['fine_state'], TraceRowResolver())
            completed, generation = checkpoint['completed'], checkpoint['generation']
            if completed != [str(x['id']) for x in stream[:len(completed)]]:
                raise ValueError('Checkpoint does not identify the exact stream prefix')
    completed_at_start = len(completed)
    predictor = CausalLocalPredictor(state, gate, module, provider)
    started = time.perf_counter_ns()
    input_read_s = checkpoint_s = result_write_s = 0.
    for position, item in enumerate(stream):
        if position < len(completed):
            continue
        guard()
        request_dir = output / 'requests' / hashlib.sha256(str(item['id']).encode()).hexdigest()[:24]
        request_dir.mkdir(parents=True, exist_ok=True)
        prefix = state.snapshot(stream_position=position, random_state=random.Random(seed).getstate())
        prefix_digest = semantic_state_digest(prefix)
        del prefix
        began = time.perf_counter()
        record = load_trace(item)
        input_read_s += time.perf_counter() - began
        events_tmp = request_dir / '.events.jsonl.gz.partial'
        tokens_tmp = request_dir / '.updates.jsonl.gz.partial'
        # Accuracy and steady timing are distinct runs, although both keep
        # per-request outputs for exact interruption recovery.
        with gzip.open(events_tmp, 'wt', encoding='utf-8') as events, \
             gzip.open(tokens_tmp, 'wt', encoding='utf-8') as updates:
            replayed = replay_request(predictor, item, record, measure=measure,
                event_sink=None if measure else lambda row: _json_line(events, row),
                token_sink=None if measure else lambda token, update: _json_line(updates, {'timing': token, 'update': update}, MAX_UPDATE_JSON_BYTES),
                guard=guard)
        began = time.perf_counter()
        os.replace(events_tmp, request_dir / 'events.jsonl.gz')
        os.replace(tokens_tmp, request_dir / 'updates.jsonl.gz')
        atomic_json(request_dir / 'metrics.json', replayed['metrics'])
        _csv(request_dir / 'timing_events.csv', replayed['events'])
        _csv(request_dir / 'timing_tokens.csv', replayed['tokens'])
        atomic_json(request_dir / 'request.json', {'passed': True, 'request_id': str(item['id']),
            'binding_id': identity, 'stream_position': position, 'n_decode': item['n_decode'],
            'prefix_semantic_sha256': prefix_digest,
            'replay_wall_ms': replayed['wall_ms'], 'timing_mode': replayed['timing_mode'],
            'memory': memory_snapshot(), 'state_storage': state.memory_bytes(),
            'outputs': {p.name: sha_file(p) for p in request_dir.iterdir() if p.is_file() and p.name != 'request.json'}})
        result_write_s += time.perf_counter() - began
        del record, replayed
        completed.append(str(item['id'])); generation += 1
        began = time.perf_counter()
        snapshot = state.snapshot(stream_position=len(completed), random_state=random.Random(seed).getstate())
        atomic_json(checkpoints[generation % 2], {'passed': True, 'binding_id': identity,
            'generation': generation, 'completed': completed, 'fine_state': snapshot})
        checkpoint_s += time.perf_counter() - began
        print(json.dumps({'phase': 'fine_stream', 'mode': mode, 'seed': seed,
                          'requests': len(completed), 'total': len(items)}), flush=True)
    metrics, request_rows, request_receipts = [], [], {}
    for item in stream:
        folder = output / 'requests' / hashlib.sha256(str(item['id']).encode()).hexdigest()[:24]
        receipt = read_json(folder / 'request.json')
        if receipt['binding_id'] != identity:
            raise ValueError('Completed request has a different stream binding')
        for name, expected in receipt['outputs'].items():
            if sha_file(folder / name) != expected:
                raise ValueError('Completed request artifact changed: ' + name)
        metrics.extend(read_json(folder / 'metrics.json'))
        request_rows.append({k: receipt[k] for k in ('request_id', 'stream_position', 'n_decode',
                                                    'replay_wall_ms', 'timing_mode')})
        request_receipts[str(item['id'])] = sha_file(folder / 'request.json')
        # Event/timing tables remain sharded on disk; global quantiles are
        # computed by a separate report, not copied into every stream state.
    _csv(output / 'accuracy_by_request_layer.csv', metrics)
    summary = summarize_metrics(metrics)
    _csv(output / 'quality_summary.csv', summary)
    _csv(output / 'requests.csv', request_rows)
    proof = {'passed': True, 'at': _stamp(), 'binding_id': identity, 'binding': binding,
        'requests': len(stream), 'events': sum(r['events'] for r in metrics),
        'main_events': sum(r['events'] for r in metrics if r['scope'] == 'main'),
        'cold_events': sum(r['events'] for r in metrics if r['scope'] == 'cold'),
        'request_receipts': request_receipts,
        'input_read_s': input_read_s, 'checkpoint_s': checkpoint_s, 'result_write_s': result_write_s,
        'wall_s_this_invocation': (time.perf_counter_ns() - started) / 1e9,
        'completed_requests_at_invocation_start': completed_at_start,
        'full_stream_wall_measured_this_invocation': completed_at_start == 0,
        'quality': summary, 'fine_counters': dict(state.counters), 'state_storage': state.memory_bytes(),
        'memory': memory_snapshot(), 'checkpoint_generation': generation,
        'timing_scope': 'CPU predictor replay; not real model decode or inference throughput',
        'accuracy_timers_include_diagnostics': not measure,
        'outputs': {name: sha_file(output / name) for name in (
            'accuracy_by_request_layer.csv', 'quality_summary.csv', 'requests.csv')}}
    atomic_json(output / 'complete.json', proof)
    return proof


def calibrate_tau(bank_folder, validation_items, output, context, *, bindings=None,
                  guard=lambda: None, lease=None, resume=True):
    """Freeze validation-only P50/P75/P90 thresholds before test evaluation."""
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    guard = _checked_guard(guard, lease)
    guard()
    arrays, coordinates, coarse_sha = load_fixed_bank(bank_folder)
    bank = as_numpy_bank(arrays)
    rows, rejected = calibration_scores(bank, validation_items, guard=guard)
    _csv(output / 'max_coarse_similarities.csv', rows)
    candidates = threshold_candidates([r['max_coarse_similarity'] for r in rows])
    del arrays, bank
    results = []
    for i, tau in enumerate(candidates):
        result = run_stream(bank_folder, validation_items, output / f'tau_{i}', context,
            mode='coarse_sim_lru', tau=tau, seed=17, bindings=bindings, guard=guard,
            resume=resume, measure=False)
        main = next(r for r in result['quality'] if r['scope'] == 'main' and r['category'] == 'all')
        counters = result['fine_counters']
        # FineState's insertion counter is part of the checkpointed state.
        inserts = counters.get('insertions', counters.get('insert', 0))
        results.append({'tau': tau, 'recall_at6': main['recall_at6'], 'insertions': int(inserts),
                        'result_path': str(output / f'tau_{i}' / 'complete.json'),
                        'result_sha256': sha_file(output / f'tau_{i}' / 'complete.json')})
    chosen = choose_tau(results)
    proof = {'passed': True, 'at': _stamp(), 'coarse_sha256': coarse_sha,
        'validation_requests': len(validation_items), 'validation_seed': 17,
        'quantiles': [.5, .75, .9], 'quantile_method': 'numpy.linear',
        'threshold_candidates': candidates, 'qualification_rejected': rejected,
        'valid_threshold_records': len(rows), 'results': results, 'chosen': chosen,
        'selection_rule': 'highest_unrounded_main_recall_then_fewer_insertions_then_smaller_tau',
        'test_traces_read': False, 'bindings': bindings or {}, 'selected_tau': chosen['tau'],
        'scores_sha256': sha_file(output / 'max_coarse_similarities.csv')}
    atomic_json(output / 'tau_frozen.json', proof)
    atomic_json(output / 'complete.json', proof)
    return proof


def coarse_reference_check(bank_folder, items, context, output, *, guard=lambda: None, lease=None):
    """All events against the sealed coarse-only native matcher, not old online M1."""
    import torch
    from .wildchat_bank import FixedBF16Request
    guard = _checked_guard(guard, lease)
    guard()
    arrays, coordinates, coarse_sha = load_fixed_bank(bank_folder)
    state = _new_state(as_numpy_bank(arrays), coordinates, 'coarse_only', None,
                       {'coarse_sha256': coarse_sha})
    gate, module, provider = context
    predictor = CausalLocalPredictor(state, gate, module, provider)
    events = score_nonbitwise = 0
    max_score_error = 0.
    for item in sorted(items, key=lambda x: str(x['id'])):
        guard()
        trace = load_trace(item)
        reference = FixedBF16Request(arrays, coordinates, gate, module, provider,
                                     str(item['id']), str(item['document_group']))
        with torch.inference_mode():
            for step in range(int(item['n_decode'])):
                for target in LAYERS:
                    z, a, m = legal_event(trace, step, target)
                    got = predictor.predict(target, z, a, m, request_id=item['id'],
                        group=item['document_group'], step=step, cutoff=state.sequence)
                    expected = reference.predict(target, z, a, m)
                    if (stable_coordinate(got['candidate']) != stable_coordinate(expected['candidate'])
                            or got['fallback_reason'] != expected['fallback_reason']
                            or set(got['ids']) != set(expected['ids'])
                            or not torch.equal(got['state'].view(torch.uint16), expected['state'].view(torch.uint16))
                            or got['raw_candidates'] != expected['raw_candidates']
                            or got['valid_candidates'] != expected['valid_candidates']
                            or not torch.equal(got['query_keys'].view(torch.uint32), expected['query_keys'].view(torch.uint32))):
                        raise ValueError(f'Coarse-only native reference differs at {item["id"]}/{step}/{target}')
                    if got['score'] is not None:
                        error = abs(got['score'] - expected['score'])
                        max_score_error = max(max_score_error, error)
                        score_nonbitwise += error != 0
                    events += 1
        del trace, reference
    # The identical SGEMV geometry/provider should give the same score bits;
    # diagnose any difference before a new official method comparison.
    if score_nonbitwise:
        raise ValueError(f'Coarse score arithmetic differs in {score_nonbitwise} events, max={max_score_error}')
    proof = {'passed': True, 'at': _stamp(), 'requests': len(items), 'events': events,
        'coarse_sha256': coarse_sha, 'candidate_state_fallback_Top6_query_keys_mismatches': 0,
        'score_nonbitwise': score_nonbitwise, 'max_score_error': max_score_error,
        'reference': 'Frozen FixedBF16Request; identical coarse candidates and no online third bank',
        'CUDA_initialized': torch.cuda.is_initialized()}
    if proof['CUDA_initialized']:
        raise ValueError('CPU-only correctness check initialized CUDA')
    output = Path(output)
    if output.suffix != '.json':
        output.mkdir(parents=True, exist_ok=True)
        output = output / 'complete.json'
    atomic_json(output, proof)
    return proof


def _reference_prefix(root, mode, stream, request_id):
    """Locate a sealed seed17 test stream, never a validation or old online run."""
    expected = [str(x['id']) for x in stream]
    found = []
    for path in Path(root).rglob('complete.json'):
        if 'benchmark' in path.parts:
            continue
        value = read_json(path)
        binding = value.get('binding', {})
        if (value.get('passed') is True and binding.get('mode') == mode
                and binding.get('seed') == 17 and binding.get('measure') is False
                and [x['id'] for x in binding.get('ordered_inputs', [])] == expected):
            found.append((path.parent, value))
    if len(found) != 1:
        raise ValueError(f'Need one sealed seed17 accuracy stream for {mode}; found {len(found)}')
    folder, complete = found[0]
    receipt = folder/'requests'/hashlib.sha256(str(request_id).encode()).hexdigest()[:24]/'request.json'
    if complete.get('request_receipts', {}).get(str(request_id)) != sha_file(receipt):
        raise ValueError('Benchmark prefix request receipt is not bound to the accuracy stream')
    value = read_json(receipt)
    return value['prefix_semantic_sha256'], str(receipt), sha_file(receipt)


def _load_with_resolver(item, resolver):
    resolver.verify_source(item)
    value = load_trace(item, verify_sha=False)
    resolver.verify_source(item)
    return value


def _build_true_prefix(state, prefix_items, resolver, guard):
    """Admission/LRU depends solely on completed truths, never prediction use."""
    started = time.perf_counter()
    for item in prefix_items:
        guard()
        record = _load_with_resolver(item, resolver)
        for step in range(int(item['n_decode'])):
            guard()
            state.commit(true_record(record, step), _coordinates(item, step),
                source_ref={'trace_path': item['trace_path'], 'trace_sha256': item['trace_sha256'],
                            'decode_step': step})
        del record
    return time.perf_counter() - started


def benchmark_prefixes(bank_folder, root, context, bindings, lease=None, *, items=None):
    """Five fixed requests, three rounds, method rotation and exact real prefixes.

    One physical fine payload is alive at a time.  At most three small JSON
    reference/mapping snapshots describe the current timed request's prefixes;
    no additional fine payloads or old online histories are saved.  Prefix
    rebuilding/restoration, loading and prewarm costs stay outside the hot path
    and are reported explicitly.  Prefix fingerprints must match the full
    accuracy stream before any timing trial can be accepted.
    """
    from .wildchat_bank import memory_snapshot
    root = Path(root)
    output = root/'benchmark'; output.mkdir(parents=True, exist_ok=True)
    guard = _checked_guard(lambda: None, lease)
    guard()
    if items is None:
        manifest = read_json(root/'collection/test/trace_manifest.json')
        if not manifest.get('passed'):
            raise ValueError('Benchmark needs the completed independent test capture')
        items = manifest['traces']
    if len(items) != 200:
        raise ValueError('Formal prefix benchmark uses the same200 test requests')
    frozen = read_json(root/'calibration/complete.json')
    if not frozen.get('passed') or frozen.get('test_traces_read') is not False:
        raise ValueError('Validation-only tau must be sealed before benchmarking')
    tau = float(frozen['selected_tau'])
    arrays, coordinates, coarse_sha = load_fixed_bank(bank_folder)
    _assert_metadata_widths(items, coordinates)
    bank = as_numpy_bank(arrays)
    stream = ordered_items(items, 17)
    ids = sorted(str(x['id']) for x in stream)
    chosen = random.Random(17).sample(ids, 5)
    positions = {str(item['id']): i for i, item in enumerate(stream)}
    selected = sorted(chosen, key=positions.get)
    base_order = list(MODES); random.Random(17).shuffle(base_order)
    setup = {'schema': 'fine-sim-prefix-benchmark-v1', 'coarse_sha256': coarse_sha,
        'tau': tau, 'model_revision': bindings['model_revision'], 'source_revision': bindings['source_revision'],
        'test_manifest': [{'id': str(x['id']), 'trace_sha256': x['trace_sha256']} for x in stream],
        'selected_requests': selected, 'selection_rule': 'Random17 sample5 from lexical test IDs, then causal stream order',
        'rounds': 3, 'prewarm_decode_tokens': 8, 'method_base_order': base_order,
        'consumer': 'CPU expert IDs ready', 'input_trace_sha256': sha_file(root/'collection/test/trace_manifest.json'),
        'tau_seal_sha256': sha_file(root/'calibration/complete.json')}
    identity = digest(setup)
    atomic_json(output/'config.json', dict(setup, binding_id=identity))
    resolver = TraceRowResolver()
    receipts, prefix_proofs = {}, []
    started = time.perf_counter()
    for request_number, rid in enumerate(selected):
        position = positions[rid]; item = stream[position]
        prefix_files = {}
        # Only references are kept between methods.  Payload storage is freed
        # before constructing the next strategy's independent state.
        for mode in MODES:
            guard()
            stage_tau = tau if mode == 'coarse_sim_lru' else None
            local_bindings = dict(bindings, coarse_sha256=coarse_sha, mode=mode, tau=stage_tau,
                                  benchmark_binding_id=identity)
            state = _new_state(bank, coordinates, mode, stage_tau, local_bindings)
            build_s = _build_true_prefix(state, stream[:position], resolver, guard)
            snapshot = state.snapshot(stream_position=position, random_state=random.Random(17).getstate())
            semantic = semantic_state_digest(snapshot)
            expected, reference_path, reference_sha = _reference_prefix(root, mode, stream, rid)
            if semantic != expected:
                raise ValueError('Rebuilt benchmark prefix differs from the sealed accuracy stream')
            path = output/('prefix_'+mode+'.json')
            atomic_json(path, snapshot)
            prefix_files[mode] = {'path': path, 'build_s': build_s, 'bindings': local_bindings,
                'semantic_sha256': semantic, 'reference_receipt': reference_path,
                'reference_receipt_sha256': reference_sha, 'snapshot_sha256': sha_file(path)}
            prefix_proofs.append({'request_id': rid, 'mode': mode, 'stream_position': position,
                'completed_prefix_requests': position, 'completed_prefix_tokens': state.sequence,
                'prefix_build_s': build_s, 'prefix_semantic_sha256': semantic,
                'reference_receipt': reference_path, 'reference_receipt_sha256': reference_sha,
                'same_as_actual_accuracy_prefix': True})
            del snapshot, state
        record = _load_with_resolver(item, resolver)
        for round_no in range(3):
            offset = (request_number+round_no) % len(base_order)
            order = base_order[offset:]+base_order[:offset]
            for execution_position, mode in enumerate(order):
                guard()
                trial = output/'trials'/f'{request_number}_{round_no}_{mode}'
                trial.mkdir(parents=True, exist_ok=True)
                seal = trial/'complete.json'
                key = f'{rid}/{round_no}/{mode}'
                prefix = prefix_files[mode]
                if seal.exists():
                    old = read_json(seal)
                    if old.get('binding_id') != identity or old.get('prefix_semantic_sha256') != prefix['semantic_sha256']:
                        raise ValueError('Completed benchmark trial identity differs')
                    for name, expected in old['outputs'].items():
                        if sha_file(trial/name) != expected:
                            raise ValueError('Completed benchmark trial output changed')
                    receipts[key] = sha_file(seal)
                    continue
                local_tau = tau if mode == 'coarse_sim_lru' else None
                init_start = time.perf_counter()
                state = _new_state(bank, coordinates, mode, local_tau, prefix['bindings'])
                snapshot = read_json(prefix['path'])
                restore_start = time.perf_counter()
                state.restore(snapshot, resolver)
                restore_s = time.perf_counter() - restore_start
                if semantic_state_digest(state.snapshot(stream_position=position,
                        random_state=random.Random(17).getstate())) != prefix['semantic_sha256']:
                    raise ValueError('Restored benchmark prefix differs before prewarm')
                predictor = CausalLocalPredictor(state, *context)
                initialization_s = time.perf_counter() - init_start
                warm_item = dict(item, n_decode=min(8, int(item['n_decode'])))
                warm_start = time.perf_counter()
                replay_request(predictor, warm_item, record, measure=True, guard=guard)
                prewarm_s = time.perf_counter() - warm_start
                reset_start = time.perf_counter()
                state.restore(snapshot, resolver)
                reset_s = time.perf_counter() - reset_start
                if semantic_state_digest(state.snapshot(stream_position=position,
                        random_state=random.Random(17).getstate())) != prefix['semantic_sha256']:
                    raise ValueError('Prewarm polluted the timed causal prefix')
                del snapshot
                before = memory_snapshot()
                measured = replay_request(predictor, item, record, measure=True, guard=guard)
                after = memory_snapshot()
                _csv(trial/'events.csv', measured['events'])
                _csv(trial/'tokens.csv', measured['tokens'])
                proof = {'passed': True, 'at': _stamp(), 'binding_id': identity,
                    'request_id': rid, 'mode': mode, 'round': round_no, 'execution_position': execution_position,
                    'n_decode': item['n_decode'], 'event_count': len(measured['events']),
                    'prefix_semantic_sha256': prefix['semantic_sha256'],
                    'completed_prefix_requests': position, 'prefix_build_s': prefix['build_s'],
                    'initialization_s': initialization_s, 'restore_s': restore_s,
                    'prewarm_s': prewarm_s, 'actual_prewarm_decode': warm_item['n_decode'],
                    'reset_after_prewarm_s': reset_s, 'replay_wall_ms': measured['wall_ms'],
                    'memory_before': before, 'memory_after': after, 'state_storage': state.memory_bytes(),
                    'timing_scope': 'Independent CPU predictor request replay with the exact nonempty causal prefix; not model inference',
                    'outputs': {name: sha_file(trial/name) for name in ('events.csv', 'tokens.csv')}}
                atomic_json(seal, proof); receipts[key] = sha_file(seal)
                del predictor, state, measured
                print(json.dumps({'phase': 'fine_prefix_benchmark', 'trials': len(receipts), 'total': 45}), flush=True)
        del record
        # These are this worker's temporary reference mappings, never old data
        # or physical bank copies.  At most one request's three mappings exist.
        for prefix in prefix_files.values():
            prefix['path'].unlink()
    _csv(output/'prefixes.csv', prefix_proofs)
    all_trials, summary = [], []
    for trial in sorted((output/'trials').glob('*/complete.json')):
        value = read_json(trial)
        if value.get('binding_id') == identity:
            all_trials.append(value)
    if len(all_trials) != 45 or len(receipts) != 45:
        raise ValueError('Formal benchmark requires all45 correctly prefixed trials')
    for mode in MODES:
        per_request, predictions, tokens = defaultdict(list), [], []
        for trial in all_trials:
            if trial['mode'] != mode:
                continue
            path = output/'trials'/f'{selected.index(trial["request_id"])}_{trial["round"]}_{mode}'
            with (path/'events.csv').open() as stream_in:
                events = [float(r['cpu_ready_us']) for r in csv.DictReader(stream_in)]
            with (path/'tokens.csv').open() as stream_in:
                token_rows = list(csv.DictReader(stream_in))
            token_values = [float(r['token_prediction_and_maintenance_us']) for r in token_rows]
            maintenance = [float(r['maintenance_us']) for r in token_rows]
            predictions.extend(events); tokens.extend(token_values)
            per_request[trial['request_id']].append({'request_replay_ms': trial['replay_wall_ms'],
                'prediction_us': float(np.mean(events)) if events else None,
                'token_us': float(np.mean(token_values)) if token_values else None,
                'maintenance_us': float(np.mean(maintenance)) if maintenance else None})
        aggregate = {}
        for name in ('request_replay_ms', 'prediction_us', 'token_us', 'maintenance_us'):
            request_means = [float(np.mean([r[name] for r in rows if r[name] is not None]))
                             for rows in per_request.values() if any(r[name] is not None for r in rows)]
            aggregate['mean_'+name] = float(np.mean(request_means)) if request_means else None
        for label, values in (('prediction', predictions), ('token', tokens)):
            q = np.quantile(values, [.5, .95]) if values else [None, None]
            aggregate[label+'_p50_us'], aggregate[label+'_p95_us'] = map(float, q) if values else q
        summary.append({'mode': mode, 'requests': len(per_request), 'rounds': 3,
                        'trials': 15, **aggregate})
    _csv(output/'timing_summary.csv', summary)
    proof = {'passed': True, 'at': _stamp(), 'binding_id': identity, 'config': setup,
        'trials': 45, 'requests': 5, 'rounds': 3, 'methods': list(MODES), 'summary': summary,
        'trial_receipts': receipts, 'prefixes_verified': len(prefix_proofs),
        'setup_and_prefix_costs_separately_in_trial_receipts': True,
        'warmup_reset_verified': True, 'one_physical_fine_bank_at_a_time': True,
        'no_predictor_bootstrap_or_model_throughput_claim': True,
        'wall_s_this_invocation': time.perf_counter() - started,
        'outputs': {name: sha_file(output/name) for name in ('config.json', 'prefixes.csv', 'timing_summary.csv')}}
    atomic_json(output/'complete.json', proof)
    return proof
