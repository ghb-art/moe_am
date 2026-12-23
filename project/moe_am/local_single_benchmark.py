"""Real-model and recorded-trajectory evaluation for local single prediction.

Run only through the platform-priority local_single_pipeline controller.
Methods are pure, the frozen CPU local-first implementation and DeviceHistory.
Each source token is predicted once per target; the true source FFN output is
revealed for subsequent layers, never used to re-predict that same target.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import time

from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file
from .five_core_live import (_cpu_ids, _csv, _load_diagnostic, _rss, assemble_input,
                             run_trial)
from .five_core_prepare import TIMING_IDS
from .local_single_pipeline import PRIOR, REVISION, budget, verify

LAYERS = tuple(range(2, 27))
METHODS = ('pure', 'local_first', 'device')


class RequestInsideTimer:
    """Create the per-request predictor after run_trial starts its wall clock.

    Current-token reveal/prediction follows immediately in the same stream.
    GPU work submitted by construction is included in the request endpoint's
    final GPU wait, while ``init_cpu_enqueue_ms`` is only a CPU interval.
    """
    def __init__(self, history, record):
        self.history, self.record = history, record
        self.inner = None
        self.init_cpu_enqueue_ms = None

    def begin_token(self, step):
        if self.inner is None:
            if step != 0:
                raise ValueError('Predictor construction must occur at first decode')
            started = time.perf_counter_ns()
            self.inner = self.history.for_request(self.record)
            self.init_cpu_enqueue_ms = (time.perf_counter_ns()-started)/1e6
        self.inner.begin_token(step)

    def __getattr__(self, name):
        if self.inner is None:
            raise RuntimeError('Request predictor used before first decode')
        return getattr(self.inner, name)


def _folder(rid):
    return hashlib.sha256(str(rid).encode()).hexdigest()[:24]


def _checked(path, expected):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or sha_file(path) != expected:
        raise ValueError('Source or committed output SHA mismatch: ' + str(path))
    return path


def _reference(rid, maximum=None):
    """SHA-checked frozen LocalFirst events; does not reveal future to method."""
    base = PRIOR / 'evaluation'
    top = read_json(PRIOR / 'complete.json')
    expected = top.get('phase_receipts', {}).get('evaluation')
    if top.get('passed') is not True or not expected:
        raise ValueError('Old completed experiment does not bind evaluation')
    done = read_json(_checked(base / 'complete.json', expected))
    marker = base / 'local_first' / 'requests' / _folder(rid) / 'complete.json'
    wanted = done.get('request_receipts', {}).get(str(marker.relative_to(base)))
    if done.get('passed') is not True or wanted is None:
        raise ValueError('Old LocalFirst reference receipt is missing')
    receipt = read_json(_checked(marker, wanted))
    if receipt.get('passed') is not True or receipt.get('request_id') != rid or receipt.get('method') != 'local_first':
        raise ValueError('Old LocalFirst request receipt identity differs')
    events = _checked(marker.parent / 'events.jsonl.gz', receipt.get('events_sha256'))
    reference = {}
    with gzip.open(events, 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if maximum is not None and row['decode_step'] >= maximum: continue
            key = (row['decode_step'], row['target_layer'])
            if (row.get('request_id') != rid or row.get('method') != 'local_first'
                    or row.get('stage') != 'first' or key in reference):
                raise ValueError('Invalid LocalFirst reference coordinate')
            reference[key] = row
    return reference, sha_file(events)


def compare_event(step, layer, result, reference):
    """Compare method behavior, with CPU endpoint and prediction BF16 state."""
    from .five_core_evaluation import _tensor_sha
    key = (step, layer)
    if key not in reference:
        raise ValueError('Prediction coordinate absent from frozen reference')
    old = reference[key]
    ids = list(_cpu_ids(result))
    diff = []
    for name in ('candidate', 'fallback_reason', 'raw_candidates', 'valid_candidates'):
        if result.get(name) != old.get(name): diff.append(name)
    if set(ids) != set(old['predicted_experts']): diff.append('top6_set')
    state = result.get('state')
    if state is None or _tensor_sha(state) != old.get('predicted_state_sha256'):
        diff.append('bf16_state')
    return old, ids, diff


def design(rounds=3):
    """Deterministic request/method rotation, no performance-driven choices."""
    if type(rounds) is not int or rounds < 3:
        raise ValueError('At least three timing rounds required')
    base = list(METHODS)
    random.Random(17).shuffle(base)
    rows = []
    for rnd in range(rounds):
        for i, rid in enumerate(TIMING_IDS):
            shift = (rnd + i) % len(base)
            for method in base[shift:] + base[:shift]: rows.append((rid, method, rnd))
    return rows


def _history(records, gate, method, lease):
    if method == 'pure': return None
    if method == 'local_first':
        from .five_core_methods import FiveCoreHistory
        return FiveCoreHistory(records, gate, 'local_first', layers=LAYERS,
                               capacity=64, lease_path=lease, trigger='E0')
    if method == 'device':
        from .local_single_adapter import DeviceHistory
        return DeviceHistory(records, gate, layers=LAYERS, capacity=64, lease_path=lease)
    raise ValueError('Unknown method')


def _receipt(path, identity):
    path = Path(path)
    if not path.is_file(): return None
    data = read_json(path)
    if data.get('passed') is not True or data.get('identity') != identity:
        raise ValueError('Committed request identity differs: ' + str(path))
    for rel, wanted in data.get('outputs', {}).items():
        if Path(rel).name != rel: raise ValueError('Unsafe request output path')
        _checked(path.parent / rel, wanted)
    if not data.get('outputs'): raise ValueError('Request output inventory missing')
    return data


def _commit(folder, identity, payload, names):
    marker = Path(folder) / 'complete.json'
    item = {'passed': True, 'identity': identity, **payload,
            'outputs': {name: sha_file(Path(folder) / name) for name in names}, 'completed_at': now()}
    atomic_json(marker, item)
    return item


def _stage_receipt(job, outputs, **fields):
    root = Path(job['output_dir'])
    result = {'passed': True, 'identity': job['identity'], 'stage': job['stage'],
              'outputs': {str(Path(p).relative_to(root)): sha_file(p) for p in outputs},
              'completed_at': now(), **fields}
    check_lease(job['lease_path']); budget(1 << 20)
    atomic_json(root / 'receipts' / (job['stage'] + '.json'), result)
    return result


def _inputs(job):
    """Revalidate the old native forward inputs and load their immutable a/m."""
    from .five_core_evaluation import load_context
    from .history_capture_v2 import runtime_precision
    from .noextra_precision import settings
    import torch
    if (job.get('model_revision') != REVISION or job.get('stage') not in ('smoke','accuracy','benchmark')
            or torch.__version__ != '2.11.0+cu130' or not torch.cuda.is_available()
            or torch.cuda.get_device_name(0) != 'NVIDIA L20' or torch.get_num_threads() != 4):
        raise ValueError('Unexpected model revision, stage or pinned runtime')
    config = read_json(job['run_config_path'])
    if config.get('identity') != job['identity']:
        raise ValueError('Worker config identity differs')
    verify(config, job['output_dir'])
    # The five-core loader checks all 50 original trace and sidecar hashes,
    # native calibration, installed precision, checkpoint proof and old source.
    context = {'output_dir': str(PRIOR), 'model_path': job['model_path'],
               'model_key': 'deepseek', 'revision': REVISION, 'lease_path': job['lease_path']}
    old_config = read_json(PRIOR / 'run_config.json')
    precision_path = Path(old_config['precision_settings_path'])
    _checked(precision_path, old_config['precision_settings_sha256'])
    if read_json(precision_path).get('settings') != settings():
        raise ValueError('BF16/reduction settings differ from fixed prior comparison')
    _, records, gate, invalid, binding = load_context(context, 'local_first')
    if invalid or len(records) != 50:
        raise ValueError('Frozen fifty-request truth has invalid native state')
    manifest = read_json(PRIOR / 'source_manifest.json')
    prompts = {str(x['id']): x for x in
               (json.loads(line) for line in Path(manifest['prompt_path']).read_text().splitlines() if line.strip())}
    items = {str(x['id']): x for x in manifest['traces']}
    if len(items) != 50 or set(items) != set(prompts) or any(x not in items for x in TIMING_IDS):
        raise ValueError('Frozen prompt/request manifest differs')
    return records, gate, manifest, prompts, items, binding, runtime_precision(), settings()


def _diagnostic_callback(rid, max_decode, differences, counts):
    reference, source_sha = _reference(rid, max_decode)
    seen = set()
    def check(step, layer, stage, result):
        if stage != 'first' or (step,layer) in seen:
            raise ValueError('Duplicate/non-first prediction')
        old, ids, diff = compare_event(step, layer, result, reference)
        seen.add((step,layer)); counts['events'] += 1
        if diff:
            counts['mismatches'] += 1
            for key in diff: counts[key] = counts.get(key, 0) + 1
            if len(differences) < 64:
                differences.append({'request_id': rid, 'decode_step': step, 'target_layer': layer,
                    'differences': diff, 'reference_candidate': old.get('candidate'),
                    'candidate': result.get('candidate'), 'reference_ids': old['predicted_experts'], 'ids': ids})
    check.reference = reference
    check.seen = seen
    check.source_sha = source_sha
    return check


def smoke(job, context):
    import torch
    from .history_capture_v2 import validate_architecture
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    records, gate, manifest, prompts, items, binding, precision, settings = context
    output = Path(job['output_dir']); base = output / 'smoke'
    model, tokenizer, _, proof = load_native({'model_key':'deepseek','model_path':job['model_path'],
        'revision':REVISION,'lease_path':job['lease_path']})
    if proof != manifest['model_proof']: raise ValueError('Real model proof differs')
    spec, modules = decoder_spec(model, 'deepseek'); validate_architecture(model, spec, modules)
    histories = {}
    rows, all_diffs = [], []
    for method in METHODS:
        check_lease(job['lease_path']); budget(4 << 20)
        history = _history(records, gate, method, job['lease_path'])
        for rid in TIMING_IDS[:2]:
            meta = read_json(items[rid]['metadata_path'])
            plain = assemble_input(prompts[rid], items[rid], meta)
            row, extra = _load_diagnostic(items[rid], plain, PRIOR)
            record = next(r for r in records if str(r['id']) == rid)
            predictor = history.for_request(record, audit=True) if history else None
            counts = {'events': 0, 'mismatches': 0}; differences = []
            callback = _diagnostic_callback(rid, 8, differences, counts) if predictor else None
            kwargs = {'prediction_reference': callback} if callback else {}
            summary, _, _ = run_trial(model, tokenizer, spec, modules, predictor, row,
                prompts[rid]['prompt'], meta, 'pure' if method == 'pure' else 'local_first',
                job['lease_path'], maximum=9, verify=True, probabilities=extra['probabilities'],
                embeddings=extra['embeddings'], probability_probe=True, **kwargs)
            if summary['real_decode_forwards'] != 8 or (callback and callback.seen != set(callback.reference)):
                raise ValueError('Real smoke did not cover both requests and all expected events')
            rows.append({'request_id': rid, 'method': method, 'native_checks': summary['bitwise_native_checks'],
                'token_ids_equal': summary['token_ids_equal'], 'event_counts': counts})
            all_diffs.extend(dict(method=method, **x) for x in differences)
            predictor = None
        histories[method] = history.memory_manifest() if history is not None and hasattr(history, 'memory_manifest') else None
        del history; gc.collect()
    base.mkdir(parents=True, exist_ok=True)
    report = {'passed': True, 'trials': len(rows), 'native_token_and_branch_checks_passed': True,
        'prediction_differences': all_diffs, 'rows': rows, 'history_memory': histories,
        'precision': precision, 'precision_settings': settings,
        'note': 'Prediction differences are recorded, not concealed; execution and native model checks are independent.'}
    path = base / 'smoke.json'; atomic_json(path, report)
    return _stage_receipt(job, [path], trials=len(rows), native_checks_passed=True,
                          prediction_mismatches=sum(r['event_counts']['mismatches'] for r in rows))


def accuracy(job, context):
    """All 50 original real-decode traces, one causal first event per layer."""
    import torch
    from .five_core_evaluation import causal_token, load_request_record, stage_token
    records, gate, manifest, prompts, items, binding, precision, settings = context
    output = Path(job['output_dir']); base = output / 'accuracy'
    history = _history(records, gate, 'device', job['lease_path'])
    rows, files, total, total_differences = [], [], 0, 0
    for descriptor in sorted(records, key=lambda x: str(x['id'])):
        check_lease(job['lease_path']); budget(2 << 20)
        rid = str(descriptor['id']); folder = base / 'requests' / _folder(rid)
        marker = folder / 'complete.json'
        trial_id = hashlib.sha256((job['identity'] + ':accuracy:' + rid).encode()).hexdigest()
        done = _receipt(marker, trial_id)
        if done is None:
            record = load_request_record(descriptor)
            runtime = history.for_request(record, audit=True)
            reference, reference_sha = _reference(rid)
            seen, diffs, totals = set(), [], {}
            with torch.inference_mode():
                for step in range(descriptor['n_decode']):
                    check_lease(job['lease_path'])
                    values = stage_token(record, step, gate.device)
                    def on_prediction(layer, stage, result, elapsed):
                        if stage != 'first' or (step, layer) in seen:
                            raise ValueError('Accuracy must predict exactly once')
                        old, ids, diff = compare_event(step, layer, result, reference)
                        seen.add((step,layer))
                        target = set(old['native_selected_experts'])
                        native = set(int(x) for x in record['expert_ids'][step,layer-1].tolist())
                        if native != target:
                            raise ValueError('Reference experts differ from native trace')
                        cell = totals.setdefault(layer, {'events': 0, 'recall_sum': 0.0,
                            'exact_sum': 0, 'fallbacks': 0, 'mismatches': 0})
                        if step > 0:
                            cell['events'] += 1
                            cell['recall_sum'] += len(set(ids) & target) / 6.0
                            cell['exact_sum'] += int(set(ids) == target)
                            cell['fallbacks'] += int(result.get('fallback_reason') is not None)
                            cell['mismatches'] += int(bool(diff))
                        if diff:
                            diffs.append({'decode_step': step, 'target_layer': layer,
                                'differences': diff, 'reference_candidate': old.get('candidate'),
                                'candidate': result.get('candidate'),
                                'reference_ids': old['predicted_experts'], 'ids': ids})
                    causal_token(runtime, record, step, 'local_first', values=values, on_prediction=on_prediction)
                    del values
            if seen != set(reference) or len(seen) != descriptor['n_decode'] * len(LAYERS):
                raise ValueError('Full accuracy event coverage differs')
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / 'mismatches.json.gz'
            tmp = folder / '.mismatches.json.gz.partial'
            with gzip.open(tmp, 'wt', encoding='utf-8') as stream:
                json.dump(diffs, stream, ensure_ascii=False, separators=(',', ':'))
            check_lease(job['lease_path']); tmp.replace(path)
            local_rows = [{'request_id': rid, 'target_layer': layer, **values,
                'recall_at_6': values['recall_sum']/values['events'] if values['events'] else None,
                'exact_match': values['exact_sum']/values['events'] if values['events'] else None,
                'fallback_rate': values['fallbacks']/values['events'] if values['events'] else None}
                for layer, values in sorted(totals.items())]
            atomic_json(folder / 'summary.json', {'rows': local_rows, 'all_events': len(seen),
                'mismatch_events': len(diffs), 'reference_events_sha256': reference_sha})
            done = _commit(folder, trial_id, {'request_id': rid, 'events': len(seen),
                'mismatches': len(diffs)}, ['summary.json','mismatches.json.gz'])
            del runtime, record; gc.collect()
        summary = read_json(folder / 'summary.json')
        rows.extend(summary['rows']); total += summary['all_events']; total_differences += summary['mismatch_events']
        files.extend([marker, folder / 'summary.json', folder / 'mismatches.json.gz'])
    if len(records) != 50 or len(rows) != 50 * len(LAYERS):
        raise ValueError('Accuracy must cover all 50 requests and 25 targets')
    base.mkdir(parents=True, exist_ok=True)
    _csv(base / 'accuracy_by_request_layer.csv', rows)
    report = {'requests': 50, 'events_including_first_decode': total,
        'mismatch_events_including_first_decode': total_differences,
        'exact_event_equivalence': total_differences == 0,
        'recall_at_6': statistics.mean(r['recall_at_6'] for r in rows),
        'exact_match': statistics.mean(r['exact_match'] for r in rows),
        'fallback_rate': statistics.mean(r['fallback_rate'] for r in rows),
        'main_excludes_first_decode': True, 'weighting': 'request and target-layer equally',
        'history_memory': history.memory_manifest() if hasattr(history, 'memory_manifest') else None}
    atomic_json(base / 'summary.json', report)
    files.extend([base / 'summary.json', base / 'accuracy_by_request_layer.csv'])
    return _stage_receipt(job, files, **report)


def benchmark(job, context):
    import torch
    from .history_capture_v2 import validate_architecture
    from .history_live_b import _device_map
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    records, gate, manifest, prompts, items, binding, precision, settings = context
    output = Path(job['output_dir']); base = output / 'benchmark'
    rounds = job.get('rounds', 3); entries = design(rounds)
    started = time.perf_counter_ns()
    model, tokenizer, _, proof = load_native({'model_key':'deepseek','model_path':job['model_path'],
        'revision':REVISION,'lease_path':job['lease_path']})
    model_load = (time.perf_counter_ns() - started) / 1e6
    if proof != manifest['model_proof']: raise ValueError('Model proof differs')
    spec, modules = decoder_spec(model, 'deepseek'); validate_architecture(model, spec, modules)
    by_id = {str(r['id']): r for r in records}
    current = None; history = None; warm = set(); summaries, files, setup = [], [], []
    for rid, method, rnd in entries:
        check_lease(job['lease_path']); budget(2 << 20)
        token = hashlib.sha256(json.dumps([rid, method, rnd], separators=(',', ':')).encode()).hexdigest()[:24]
        folder = base / 'trials' / token
        trial_id = hashlib.sha256((job['identity'] + ':benchmark:' + token).encode()).hexdigest()
        marker = folder / 'complete.json'; done = _receipt(marker, trial_id)
        if done is None:
            if current != method:
                history = None; gc.collect()
                before = time.perf_counter_ns()
                history = _history(records, gate, method, job['lease_path'])
                setup.append({'method': method, 'history_build_ms': (time.perf_counter_ns()-before)/1e6,
                    'history_memory': history.memory_manifest() if history and hasattr(history, 'memory_manifest') else None,
                    'rss': _rss(), 'gpu_allocated': torch.cuda.memory_allocated(),
                    'gpu_reserved': torch.cuda.memory_reserved()})
                current = method
            meta = read_json(items[rid]['metadata_path'])
            row = assemble_input(prompts[rid], items[rid], meta)
            if method not in warm:
                predictor = RequestInsideTimer(history, by_id[rid]) if history else None
                before = time.perf_counter_ns()
                run_trial(model, tokenizer, spec, modules, predictor, row, prompts[rid]['prompt'],
                    meta, 'pure' if method == 'pure' else 'local_first', job['lease_path'], maximum=9)
                setup.append({'method': method, 'warmup_decode': 8,
                    'warmup_ms': (time.perf_counter_ns()-before)/1e6})
                warm.add(method)
            predictor = RequestInsideTimer(history, by_id[rid]) if history else None
            torch.cuda.reset_peak_memory_stats()
            summary, events, tokens = run_trial(model, tokenizer, spec, modules, predictor, row,
                prompts[rid]['prompt'], meta, 'pure' if method == 'pure' else 'local_first',
                job['lease_path'], maximum=65, round_index=rnd)
            summary['method'] = method
            summary['predictor_initialization_cpu_enqueue_ms'] = (
                predictor.init_cpu_enqueue_ms if predictor is not None else 0.0)
            summary['predictor_initialization_note'] = (
                'per-request predictor initialization is inside request_wall_ms; '
                'CPU enqueue interval alone does not measure asynchronous GPU completion')
            for event in events: event['method'] = method
            for token_row in tokens: token_row['method'] = method
            summary['memory'] = dict(_rss(), gpu_allocated=torch.cuda.memory_allocated(),
                gpu_reserved=torch.cuda.memory_reserved(), gpu_peak_allocated=torch.cuda.max_memory_allocated(),
                gpu_peak_reserved=torch.cuda.max_memory_reserved())
            folder.mkdir(parents=True, exist_ok=True)
            atomic_json(folder / 'request.json', summary)
            _csv(folder / 'events.csv', events); _csv(folder / 'tokens.csv', tokens)
            check_lease(job['lease_path']); budget(1 << 20)
            done = _commit(folder, trial_id, {'request_id': rid, 'method': method, 'round': rnd},
                           ['request.json','events.csv','tokens.csv'])
            del predictor; gc.collect()
        summary = read_json(folder / 'request.json'); summaries.append(summary)
        files.extend([marker, folder/'request.json', folder/'events.csv', folder/'tokens.csv'])
    if len(summaries) != len(TIMING_IDS)*rounds*len(METHODS):
        raise ValueError('Incomplete fixed timing panel')
    by_method = []
    for method in METHODS:
        vals = [statistics.mean(x['request_wall_ms'] for x in summaries
                if x['method']==method and x['request_id']==rid) for rid in TIMING_IDS]
        by_method.append({'method': method, 'request_mean_ms': statistics.mean(vals),
            'request_values_ms': vals, 'requests': len(vals), 'rounds': rounds})
    pure = next(x['request_mean_ms'] for x in by_method if x['method']=='pure')
    pure_values = next(x['request_values_ms'] for x in by_method if x['method']=='pure')
    for row in by_method:
        row['ratio_to_pure'] = row['request_mean_ms']/pure
        row['paired_delta_ms'] = statistics.mean(a-b for a,b in zip(row['request_values_ms'],pure_values))
        rng = random.Random(17); ratios = []
        for _ in range(2000):
            idx = [rng.randrange(len(pure_values)) for _ in pure_values]
            ratios.append(statistics.mean(row['request_values_ms'][i] for i in idx) /
                          statistics.mean(pure_values[i] for i in idx))
        ratios.sort()
        row['ratio_ci95_low'] = ratios[49]
        row['ratio_ci95_high'] = ratios[1949]
        row['within_5_percent_mean'] = row['ratio_to_pure'] <= 1.05
        row['within_20_percent_mean'] = row['ratio_to_pure'] <= 1.20
        row['within_5_percent_ci_upper'] = row['ratio_ci95_high'] <= 1.05
        row['within_20_percent_ci_upper'] = row['ratio_ci95_high'] <= 1.20
    base.mkdir(parents=True, exist_ok=True)
    atomic_json(base/'summary.json', {'methods': by_method, 'request_count': len(TIMING_IDS),
        'rounds': rounds, 'consumer': 'cpu', 'execution': 'serial',
        'endpoint': 'tokenization start to GPU complete and CPU text ready'})
    atomic_json(base/'setup.json', {'model_load_ms': model_load, 'device_map': _device_map(model),
        'precision': precision, 'precision_settings': settings, 'phases': setup})
    files.extend([base/'summary.json',base/'setup.json'])
    return _stage_receipt(job, files, trials=len(entries), methods=by_method)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True, type=Path)
    args = parser.parse_args(); job = read_json(args.job)
    try:
        check_lease(job['lease_path']); context = _inputs(job)
        result = {'smoke': smoke, 'accuracy': accuracy, 'benchmark': benchmark}[job['stage']](job, context)
        print(json.dumps({'stage':job['stage'], 'passed':result['passed']}, ensure_ascii=False), flush=True)
    except BusinessBusy:
        raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir']) / 'last_worker_error.json', {
            'stage': job.get('stage'), 'identity': job.get('identity'),
            'error_type': type(exc).__name__, 'error': str(exc), 'time': now()})
        raise


if __name__ == '__main__': main()
