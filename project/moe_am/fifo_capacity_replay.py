"""New FIFO-capacity CPU replay; original capture/prediction sources stay frozen.

Only the FineState capacity factory is replaced inside an explicit worker
context.  All queries, causal commits, BF16 arithmetic and CPU routing continue
through the existing implementations.  No work or model import occurs here.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import csv
import hashlib
import importlib
import json
from pathlib import Path
import random
import statistics
import time

from .common import atomic_json, check_lease, digest, read_json, sha_file

ROOT = Path('/opt/moe/data/results/deepseek_fifo_capacity_v1')
FINE_ROOT = Path('/opt/moe/data/results/deepseek_wildchat_fine_sim_lru_v1')
COARSE_ROOT = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1')
BANK = COARSE_ROOT / 'bank_1024'
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
CAPACITIES = (64, 256, 1024)
TEST_CAPACITIES = (64, 256)
_ACTIVE_FACTORY = False


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _csv_read(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def _csv_write(path, rows):
    rows = list(rows); path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    names = list(dict.fromkeys(k for r in rows for k in r))
    temporary = path.with_name('.' + path.name + '.partial')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)


def _seal(path, value):
    path = Path(path)
    if path.exists():
        _need(read_json(path) == value, 'Immutable configuration changed: ' + str(path))
    else:
        atomic_json(path, value)
    return value


def _guard(lease, guard):
    def check():
        check_lease(lease)
        guard()
    return check


def _ordered(items, seed):
    result = sorted(items, key=lambda r: str(r['id']))
    _need(len({str(r['id']) for r in result}) == len(result), 'Repeated request ID')
    random.Random(seed).shuffle(result)
    return result


def _input_rows(items):
    return [{'id': str(r['id']), 'trace_sha256': r['trace_sha256']} for r in items]


@contextmanager
def capacity_factory(capacity, *, prefix_callback=None):
    """The only runtime adaptation; restoration is mandatory even on errors."""
    global _ACTIVE_FACTORY
    _need(type(capacity) is int and capacity in (0, *CAPACITIES), 'Unsupported FIFO capacity')
    _need(not _ACTIVE_FACTORY, 'Nested capacity factory is unsafe')
    replay = importlib.import_module('moe_am.fine_sim_lru_replay')
    state_module = importlib.import_module('moe_am.fine_sim_lru_state')
    original = replay._new_state
    state_class = state_module.FineState
    if prefix_callback is not None:
        class CapturedState(state_class):
            def snapshot(self, **kwargs):
                value = super().snapshot(**kwargs)
                prefix_callback(value)
                return value
        state_class = CapturedState
    def new(bank, coordinates, mode, tau, bindings):
        _need(mode == ('coarse_only' if capacity == 0 else 'coarse_recent') and tau is None,
              'Capacity adapter accepts only the declared coarse/FIFO policy')
        return state_class(bank, coordinates, mode=mode,
            capacity=1024 if capacity == 0 else capacity, tau=None, bindings=bindings)
    _ACTIVE_FACTORY = True; replay._new_state = new
    try:
        yield replay
    finally:
        replay._new_state = original; _ACTIVE_FACTORY = False


def _assets(phase):
    bank_manifest = read_json(BANK / 'manifest.json')
    _need(bank_manifest.get('passed') and bank_manifest['records'] == 1024, 'Coarse bank is not sealed')
    if phase == 'validation':
        prep = read_json(FINE_ROOT / 'prepare_complete.json')
        manifest_path = Path(prep['validation_trace_manifest'])
        _need(sha_file(manifest_path) == prep['validation_trace_manifest_sha256'], 'Validation source manifest changed')
        expected = 80
    else:
        manifest_path = FINE_ROOT / 'collection/test/trace_manifest.json'
        receipt = read_json(FINE_ROOT / 'collection/test/complete.json')
        _need(receipt.get('passed') and sha_file(manifest_path) == receipt['manifest_sha256'], 'Test capture is not sealed')
        expected = 200
    manifest = read_json(manifest_path); items = manifest['traces']
    _need(manifest.get('passed') and len(items) == expected
          and len({r['id'] for r in items}) == expected, 'Source population is incomplete')
    _need(manifest.get('model_revision', REVISION) == REVISION, 'Source checkpoint differs')
    return items, {'manifest_path': str(manifest_path), 'manifest_sha256': sha_file(manifest_path),
        'requests': expected, 'actual_decode': sum(r['n_decode'] for r in items),
        'coarse_manifest_sha256': sha_file(BANK / 'manifest.json'),
        'coarse_sha256': bank_manifest['files']['bank.safetensors']['sha256']}


def _bindings(config, capacity, seed, bindings):
    return dict(bindings or {}, model_revision=REVISION, source_revision=sha_file(__file__),
        capacity_adapter_source_sha256=sha_file(__file__), fifo_capacity=capacity,
        phase=config['phase'], phase_config_sha256=digest(config),
        source_manifest_sha256=config['source']['manifest_sha256'],
        ordered_inputs_sha256=digest(config['orders'][str(seed)]),
        coarse_tensor_sha256=config['source']['coarse_sha256'])


def _verified_stream(path, *, expected_binding=None):
    path = Path(path); value = read_json(path / 'complete.json')
    _need(value.get('passed') is True, 'Incomplete capacity stream')
    if expected_binding is not None:
        _need(value['binding'] == expected_binding, 'Stream identity/capacity/order changed')
    for name, expected in value['outputs'].items():
        _need(sha_file(path / name) == expected, 'Sealed stream artifact changed: ' + name)
    return value


def _run(context, items, output, config, capacity, seed, bindings, guard, callback=None):
    supplied = _bindings(config, capacity, seed, bindings)
    mode = 'coarse_only' if capacity == 0 else 'coarse_recent'
    expected = dict(supplied, coarse_sha256=config['source']['coarse_sha256'], mode=mode,
        tau=None, seed=seed, measure=False, ordered_inputs=_input_rows(_ordered(items, seed)))
    if (Path(output) / 'complete.json').exists():
        return _verified_stream(output, expected_binding=expected)
    with capacity_factory(capacity, prefix_callback=callback) as replay:
        return replay.run_stream(BANK, items, output, context, mode=mode, tau=None,
            seed=seed, bindings=supplied, guard=guard, resume=True, measure=False)


def quality_summary(rows):
    result = []
    for scope in ('main', 'cold'):
        for category in ('all', *sorted({r['category'] for r in rows})):
            selected = [r for r in rows if r['scope'] == scope and int(r['events'])
                        and (category == 'all' or r['category'] == category)]
            requests = defaultdict(list)
            for row in selected:
                requests[row['request_id']].append(row)
            result.append({'scope': scope, 'category': category, 'requests': len(requests),
                'events': sum(int(r['events']) for r in selected),
                **{metric: statistics.mean(statistics.mean(float(r[metric]) for r in part)
                    for part in requests.values()) if requests else None
                   for metric in ('recall_at6', 'exact_set')}})
    return result


def pareto_rows(rows):
    """Describe quality/storage tradeoffs; impose no invented quality threshold."""
    result = []
    for row in rows:
        dominated = any(other['recall_at6'] >= row['recall_at6']
            and other['exact_set'] >= row['exact_set'] and other['fine_payload_bytes'] <= row['fine_payload_bytes']
            and (other['recall_at6'] > row['recall_at6'] or other['exact_set'] > row['exact_set']
                 or other['fine_payload_bytes'] < row['fine_payload_bytes']) for other in rows)
        result.append(dict(row, nondominated=not dominated))
    return result


def validation(context, *, root=ROOT, lease=None, bindings=None, guard=lambda: None):
    root = Path(root); check = _guard(lease, guard); check()
    items, source = _assets('validation')
    baseline = COARSE_ROOT / 'validation/800'; baseline_proof = read_json(baseline / 'complete.json')
    baseline_csv = baseline / 'by_request_layer.csv'
    _need(baseline_proof.get('passed') and sha_file(baseline_csv) == baseline_proof['metrics_sha256'],
          'Existing validation coarse baseline changed')
    coarse_equivalence = FINE_ROOT / 'coarse_equivalence/complete.json'
    equivalent = read_json(coarse_equivalence)
    _need(equivalent.get('passed') and equivalent['events'] == 128000
          and equivalent['candidate_state_fallback_Top6_query_keys_mismatches'] == 0,
          'Original coarse protocol has not been verified')
    config = {'schema': 'fifo-capacity-validation-v1', 'phase': 'validation', 'source': source,
        'capacities': list(CAPACITIES), 'orders': {'17': _input_rows(_ordered(items, 17))},
        'baseline_path': str(baseline_csv), 'baseline_sha256': sha_file(baseline_csv),
        'coarse_equivalence_sha256': sha_file(coarse_equivalence),
        'new_sources': {'adapter': sha_file(__file__)}, 'bindings': bindings or {},
        'selection': 'No automatic tolerance; quality/storage Pareto only; explicit choice frozen before test'}
    _seal(root / 'validation/config.json', config)
    quality, candidates, receipts = [], [], {}
    for capacity in (0, *CAPACITIES):
        check()
        if capacity == 0:
            metrics = _csv_read(baseline_csv); storage = 0
            receipts['0'] = {'path': str(baseline / 'complete.json'), 'sha256': sha_file(baseline / 'complete.json'), 'reused': True}
        else:
            folder = root / 'validation' / f'fifo_{capacity}'
            proof = _run(context, items, folder, config, capacity, 17, bindings, check)
            metrics = _csv_read(folder / 'accuracy_by_request_layer.csv')
            storage = proof['state_storage']['fine_preallocated_payload_bytes']
            receipts[str(capacity)] = {'path': str(folder / 'complete.json'), 'sha256': sha_file(folder / 'complete.json'), 'reused': False}
        summary = quality_summary(metrics)
        quality.extend(dict(r, capacity=capacity) for r in summary)
        main = next(r for r in summary if r['scope'] == 'main' and r['category'] == 'all')
        candidates.append(dict(main, capacity=capacity, fine_payload_bytes=storage))
    candidates = pareto_rows(candidates)
    _csv_write(root / 'validation/quality.csv', quality)
    _csv_write(root / 'validation/candidates.csv', candidates)
    proof = {'passed': True, 'phase': 'validation', 'config_sha256': sha_file(root / 'validation/config.json'),
        'source': source, 'candidate_quality': candidates, 'streams': receipts,
        'selection_made': False, 'test_labels_read': False,
        'outputs': {p: sha_file(root / 'validation' / p) for p in ('quality.csv', 'candidates.csv')}}
    atomic_json(root / 'validation/complete.json', proof)
    return proof


def freeze_selection(capacity, reason, *, root=ROOT):
    root = Path(root)
    _need(type(capacity) is int and capacity in TEST_CAPACITIES, 'Choose64 or256 from validation')
    _need(isinstance(reason, str) and reason.strip(), 'Record the actual validation choice rationale')
    validation_proof = read_json(root / 'validation/complete.json')
    _need(validation_proof.get('passed') and validation_proof.get('test_labels_read') is False,
          'Validation is not complete before selection')
    value = {'passed': True, 'schema': 'fifo-capacity-selection-v1', 'chosen_capacity': capacity, 'capacity': capacity,
        'reason': reason, 'validation_complete_sha256': sha_file(root / 'validation/complete.json'),
        'candidate_quality': validation_proof['candidate_quality'], 'test_labels_used_for_choice': False}
    path = root / 'selection.json'
    if not path.exists():
        _need(not any((root / 'test').rglob('*')) if (root / 'test').exists() else True,
              'Capacity choice must precede all new test evaluation')
    _seal(path, value)
    return value


def _selection(root, chosen=None):
    path = Path(root) / 'selection.json'; value = read_json(path)
    _need(value.get('passed') and value['chosen_capacity'] in TEST_CAPACITIES
          and value['capacity'] == value['chosen_capacity']
          and value['test_labels_used_for_choice'] is False
          and value['validation_complete_sha256'] == sha_file(Path(root) / 'validation/complete.json'),
          'Selection was not sealed using this validation run')
    _need(chosen is None or chosen == value['chosen_capacity'], 'GPU/test choice differs from frozen validation selection')
    return value


def prefix_path(capacity, request_id, *, root=ROOT):
    return Path(root) / 'prefixes' / f'cap{capacity}' / (hashlib.sha256(str(request_id).encode()).hexdigest()[:24] + '.json')


def _prefix_callback(capacity, items, config, root):
    timed = read_json(FINE_ROOT / 'benchmark/config.json')['selected_requests']
    stream = _ordered(items, 17); ids = [str(r['id']) for r in stream]
    positions = {ids.index(rid): rid for rid in timed}
    replay = importlib.import_module('moe_am.fine_sim_lru_replay')
    def capture(snapshot):
        position = snapshot['stream_position']
        if position not in positions:
            return
        rid = positions[position]
        value = {'passed': True, 'schema': 'fifo-capacity-exact-prefix-v1', 'capacity': capacity,
            'seed': 17, 'request_id': rid, 'stream_position': position,
            'ordered_prior_ids': ids[:position], 'ordered_inputs_sha256': digest(_input_rows(stream)),
            'source_manifest_sha256': config['source']['manifest_sha256'],
            'fine_state': snapshot, 'semantic_sha256': replay.semantic_state_digest(snapshot)}
        _seal(prefix_path(capacity, rid, root=root), value)
    return capture


def load_prefix(capacity, request_id, *, root=ROOT):
    value = read_json(prefix_path(capacity, request_id, root=root))
    replay = importlib.import_module('moe_am.fine_sim_lru_replay')
    _need(value.get('passed') and value['capacity'] == capacity and value['request_id'] == request_id
          and value['seed'] == 17 and len(value['ordered_prior_ids']) == value['stream_position']
          and value['fine_state']['stream_position'] == value['stream_position']
          and replay.semantic_state_digest(value['fine_state']) == value['semantic_sha256'],
          'Exact FIFO prefix is incomplete or changed')
    return value


def test(context, chosen=None, *, root=ROOT, lease=None, bindings=None, guard=lambda: None):
    root = Path(root); check = _guard(lease, guard); check(); _selection(root, chosen)
    items, source = _assets('test')
    config = {'schema': 'fifo-capacity-test-v1', 'phase': 'test', 'source': source,
        'capacities': list(TEST_CAPACITIES), 'orders': {str(seed): _input_rows(_ordered(items, seed)) for seed in (17, 23)},
        'selection_sha256': sha_file(root / 'selection.json'), 'new_sources': {'adapter': sha_file(__file__)},
        'bindings': bindings or {}, 'old0and1024_read_only': True}
    _seal(root / 'test/config.json', config)
    replay = importlib.import_module('moe_am.fine_sim_lru_replay')
    from .fine_lossless_store import replay_extension
    receipts = {}; summaries = []; prefix_receipts = {}
    with replay_extension():
        for seed in (17, 23):
            for capacity in (0, *TEST_CAPACITIES, 1024):
                check()
                if capacity in (0, 1024):
                    mode = 'coarse_only' if capacity == 0 else 'coarse_recent'
                    folder = FINE_ROOT / 'evaluation' / f'seed{seed}' / mode
                    proof = _verified_stream(folder)
                    _need(proof['binding']['ordered_inputs'] == config['orders'][str(seed)],
                          'Old0/1024 uses another test population/order')
                else:
                    folder = root / 'test' / f'seed{seed}' / f'fifo_{capacity}'
                    callback = _prefix_callback(capacity, items, config, root) if seed == 17 else None
                    proof = _run(context, items, folder, config, capacity, seed, bindings, check, callback)
                    if seed == 17:
                        timed = read_json(FINE_ROOT / 'benchmark/config.json')['selected_requests']
                        for rid in timed:
                            prefix = load_prefix(capacity, rid, root=root)
                            reference, _ = _reference(capacity, rid, root)
                            _need(prefix['semantic_sha256'] == reference['prefix_semantic_sha256'],
                                  'Exported prefix differs from the actual new test stream')
                            path = prefix_path(capacity, rid, root=root)
                            prefix_receipts[f'{capacity}/{rid}'] = {'path': str(path), 'sha256': sha_file(path)}
                receipts[f'{seed}/{capacity}'] = {'path': str(folder / 'complete.json'),
                    'sha256': sha_file(folder / 'complete.json'), 'reused': capacity in (0, 1024)}
                summaries.extend(dict(r, capacity=capacity, seed=seed) for r in proof['quality'])
    _csv_write(root / 'test/quality.csv', summaries)
    proof = {'passed': True, 'phase': 'test', 'source': source,
        'config_sha256': sha_file(root / 'test/config.json'), 'selection_sha256': sha_file(root / 'selection.json'),
        'streams': receipts, 'new_streams': 4, 'read_only_old_streams': 4, 'prefixes': prefix_receipts,
        'outputs': {'quality.csv': sha_file(root / 'test/quality.csv')}}
    atomic_json(root / 'test/complete.json', proof)
    return proof


def _reference(capacity, rid, root):
    if capacity in (0, 1024):
        mode = 'coarse_only' if capacity == 0 else 'coarse_recent'
        folder = FINE_ROOT / 'evaluation/seed17' / mode
    else:
        folder = Path(root) / 'test/seed17' / f'fifo_{capacity}'
    proof = _verified_stream(folder)
    path = folder / 'requests' / hashlib.sha256(rid.encode()).hexdigest()[:24] / 'request.json'
    value = read_json(path)
    _need(sha_file(path) == proof['request_receipts'][rid], 'Benchmark reference receipt changed')
    return value, path


def _old_capacity_prefixes(capacity, bank, coordinates, items, root, check, resolver, config):
    """One completed-truth scan per legacycapacity, never one scan per trial."""
    replay = importlib.import_module('moe_am.fine_sim_lru_replay')
    ids = read_json(FINE_ROOT / 'benchmark/config.json')['selected_requests']
    if all(prefix_path(capacity, rid, root=root).exists() for rid in ids):
        for rid in ids:
            load_prefix(capacity, rid, root=root)
        return
    stream = _ordered(items, 17); positions = {str(r['id']): i for i, r in enumerate(stream)}
    callback = _prefix_callback(capacity, items, config, root)
    # Original stream bindings are needed for exact checkpoint restoration.
    mode = 'coarse_only' if capacity == 0 else 'coarse_recent'
    legacy = _verified_stream(FINE_ROOT / 'evaluation/seed17' / mode)
    with capacity_factory(capacity) as replay:
        state = replay._new_state(bank, coordinates, mode, None, legacy['binding'])
        completed = 0
        for rid in sorted(ids, key=positions.get):
            position = positions[rid]
            replay._build_true_prefix(state, stream[completed:position], resolver, check)
            snapshot = state.snapshot(stream_position=position, random_state=random.Random(17).getstate())
            expected, _ = _reference(capacity, rid, root)
            _need(replay.semantic_state_digest(snapshot) == expected['prefix_semantic_sha256'],
                  'Legacy rebuilt prefix differs from its sealed accuracy stream')
            callback(snapshot); completed = position
        del state


def benchmark_summary(output, trials):
    """Each request averages its three repeats before the fixed five average."""
    result = []
    for capacity in (0, *CAPACITIES):
        by_request = defaultdict(list)
        for trial in trials:
            if trial['capacity'] != capacity:
                continue
            folder = Path(output) / 'trials' / trial['folder']
            events, tokens = _csv_read(folder / 'events.csv'), _csv_read(folder / 'tokens.csv')
            by_request[trial['request_id']].append({
                'request_replay_ms': trial['replay_wall_ms'],
                'cpu_ready_us': statistics.mean(float(r['cpu_ready_us']) for r in events) if events else None,
                'token_wall_us': statistics.mean(float(r['token_prediction_and_maintenance_us']) for r in tokens) if tokens else None,
                'maintenance_us': statistics.mean(float(r['maintenance_us']) for r in tokens) if tokens else None})
        _need(len(by_request) == 5 and all(len(part) == 3 for part in by_request.values()),
              'Benchmark summary requires five requests and three repeats per capacity')
        means = {}
        for name in ('request_replay_ms', 'cpu_ready_us', 'token_wall_us', 'maintenance_us'):
            request_means = [statistics.mean(r[name] for r in part if r[name] is not None)
                             for part in by_request.values() if any(r[name] is not None for r in part)]
            means['mean_' + name] = statistics.mean(request_means) if request_means else None
        result.append({'capacity': capacity, 'requests': 5, 'rounds': 3, 'trials': 15, **means})
    return result


def benchmark(context, *, root=ROOT, lease=None, bindings=None, guard=lambda: None):
    """Four configurations, same5 true-prefix requests, three rotating repeats."""
    root = Path(root); check = _guard(lease, guard); check(); _selection(root)
    _need(read_json(root / 'test/complete.json').get('passed'), 'Complete new test streams before timing')
    items, source = _assets('test')
    original = read_json(FINE_ROOT / 'benchmark/config.json')
    ids = original['selected_requests']; stream = _ordered(items, 17)
    item_map = {str(r['id']): r for r in items}; positions = {str(r['id']): i for i, r in enumerate(stream)}
    _need(len(ids) == len(set(ids)) == 5 and ids == sorted(ids, key=positions.get), 'Original fixed5 selection changed')
    capacities = [0, *CAPACITIES]; random.Random(17).shuffle(capacities)
    config = {'schema': 'fifo-capacity-prefix-benchmark-v1', 'phase': 'benchmark', 'source': source,
        'orders': {'17': _input_rows(stream)}, 'selected_requests': ids, 'rounds': 3, 'prewarm_decode_tokens': 8,
        'capacities': [0, *CAPACITIES], 'base_order': capacities,
        'selection_sha256': sha_file(root / 'selection.json'), 'test_complete_sha256': sha_file(root / 'test/complete.json'),
        'new_sources': {'adapter': sha_file(__file__)}, 'bindings': bindings or {}, 'consumer': 'CPU Top6 IDs ready'}
    output = root / 'benchmark'; _seal(output / 'config.json', config); identity = digest(config)
    from .fine_lossless_store import replay_extension
    from .wildchat_bank import memory_snapshot
    replay = importlib.import_module('moe_am.fine_sim_lru_replay')
    began = time.perf_counter(); start = time.perf_counter()
    arrays, coordinates, _ = replay.load_fixed_bank(BANK); bank = replay.as_numpy_bank(arrays)
    bank_load_s = time.perf_counter() - start
    trial_receipts = {}; trial_values = []
    with replay_extension():
        resolver = replay.TraceRowResolver()
        start = time.perf_counter()
        for capacity in (0, 1024):
            _old_capacity_prefixes(capacity, bank, coordinates, items, root, check, resolver, config)
        legacy_prefix_construction_s = time.perf_counter() - start
        for i, rid in enumerate(ids):
            check(); item = item_map[rid]; record = replay._load_with_resolver(item, resolver)
            for turn in range(3):
                offset = (i + turn) % 4; order = capacities[offset:] + capacities[:offset]
                for execution_position, capacity in enumerate(order):
                    check(); folder = output / 'trials' / f'{i}_{turn}_cap{capacity}'
                    path = folder / 'complete.json'; key = f'{rid}/{turn}/{capacity}'
                    prefix = load_prefix(capacity, rid, root=root)
                    reference, reference_path = _reference(capacity, rid, root)
                    _need(prefix['semantic_sha256'] == reference['prefix_semantic_sha256'], 'Benchmark prefix does not match actual stream')
                    if path.exists():
                        proof = read_json(path)
                        _need(proof.get('passed') and proof['binding_id'] == identity
                              and proof['prefix_semantic_sha256'] == prefix['semantic_sha256'], 'Benchmark resume identity changed')
                        for name, expected in proof['outputs'].items():
                            _need(sha_file(folder / name) == expected, 'Sealed trial changed')
                        trial_receipts[key] = sha_file(path)
                        trial_values.append(dict(proof, folder=folder.name)); continue
                    mode = 'coarse_only' if capacity == 0 else 'coarse_recent'
                    start = time.perf_counter()
                    with capacity_factory(capacity) as replay:
                        state = replay._new_state(bank, coordinates, mode, None, prefix['fine_state']['bindings'])
                    state.restore(prefix['fine_state'], resolver)
                    restore_s = time.perf_counter() - start
                    start = time.perf_counter()
                    predictor = replay.CausalLocalPredictor(state, *context)
                    predictor_initialization_s = time.perf_counter() - start
                    warm = dict(item, n_decode=min(8, item['n_decode'])); start = time.perf_counter()
                    replay.replay_request(predictor, warm, record, measure=True, guard=check)
                    prewarm_s = time.perf_counter() - start; start = time.perf_counter()
                    state.restore(prefix['fine_state'], resolver)
                    reset_s = time.perf_counter() - start
                    snapshot = state.snapshot(stream_position=positions[rid], random_state=random.Random(17).getstate())
                    _need(replay.semantic_state_digest(snapshot) == prefix['semantic_sha256'], 'Prewarm altered exact prefix')
                    del snapshot
                    before = memory_snapshot()
                    measured = replay.replay_request(predictor, item, record, measure=True, guard=check)
                    after = memory_snapshot()
                    _csv_write(folder / 'events.csv', measured['events']); _csv_write(folder / 'tokens.csv', measured['tokens'])
                    proof = {'passed': True, 'binding_id': identity, 'capacity': capacity, 'round': turn,
                        'request_id': rid, 'execution_position': execution_position, 'n_decode': item['n_decode'],
                        'event_count': len(measured['events']), 'replay_wall_ms': measured['wall_ms'],
                        'prefix_semantic_sha256': prefix['semantic_sha256'],
                        'prefix_path': str(prefix_path(capacity, rid, root=root)), 'prefix_sha256': sha_file(prefix_path(capacity, rid, root=root)),
                        'reference_receipt': str(reference_path), 'reference_receipt_sha256': sha_file(reference_path),
                        'restore_and_state_initialization_s': restore_s, 'predictor_initialization_s': predictor_initialization_s,
                        'prewarm_s': prewarm_s, 'reset_after_prewarm_s': reset_s,
                        'actual_prewarm_decode': warm['n_decode'], 'memory_before': before, 'memory_after': after,
                        'state_storage': state.memory_bytes(), 'timing_scope': 'CPU predictor replay, not model decode',
                        'outputs': {name: sha_file(folder / name) for name in ('events.csv', 'tokens.csv')}}
                    atomic_json(path, proof); trial_receipts[key] = sha_file(path)
                    trial_values.append(dict(proof, folder=folder.name))
                    del predictor, state, measured, prefix
            del record
    _need(len(trial_receipts) == 60, 'The four-capacity benchmark requires60 trials')
    summary = benchmark_summary(output, trial_values)
    _csv_write(output / 'timing_summary.csv', summary)
    proof = {'passed': True, 'binding_id': identity, 'config_sha256': sha_file(output / 'config.json'),
        'requests': 5, 'rounds': 3, 'trials': 60, 'trial_receipts': trial_receipts,
        'summary': summary, 'bank_load_s': bank_load_s, 'legacy_prefix_construction_s': legacy_prefix_construction_s,
        'outputs': {'timing_summary.csv': sha_file(output / 'timing_summary.csv')},
        'wall_s': time.perf_counter() - began, 'timing_scope': 'Independent CPU predictor replay; no model throughput claim'}
    atomic_json(output / 'complete.json', proof)
    return proof
