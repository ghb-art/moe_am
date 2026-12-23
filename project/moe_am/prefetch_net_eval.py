"""Sequential CPU references and exact checks for the small prefetch pilot.

Every request starts with an empty64-record FIFO.  True current-token fields
are revealed in causal layer order and online rows are committed only after
all25 predictions.  Original and optimized states run one at a time; no second
history payload is retained for comparison.  Predicted vectors are represented
in the audit by their raw-BF16 SHA rather than copied into the result library.
"""
from __future__ import annotations

from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import time

from .common import atomic_json, digest, now, read_json, sha_file

ROOT = Path('/opt/moe/data/results/deepseek_prefetch_net_small_v1')
BANK = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1/bank_1024')
MODEL = Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'


def _need(value, message):
    if not value:
        raise ValueError(message)


def _raw(value):
    """Read CPU tensor bits without a numeric BF16 conversion."""
    import numpy as np
    if hasattr(value, 'detach'):
        import torch
        _need(value.device.type == 'cpu', 'CPU replay must not transfer CUDA inputs')
        value = value.detach().contiguous()
        if value.dtype == torch.bfloat16:
            value = value.view(torch.uint16)
        return value.numpy()
    return np.asarray(value)


def _bits_sha(value):
    import numpy as np
    raw = np.ascontiguousarray(_raw(value))
    # Shape/dtype are checked at the interface; the state receipt also stores
    # them explicitly.  Raw bits are the equality criterion here.
    return hashlib.sha256(raw.view(np.uint8)).hexdigest()


def _fine_digest(state):
    """Only initialized active payload rows participate; no uninitialized bytes."""
    import numpy as np
    out = hashlib.sha256()
    for slot in np.flatnonzero(state._active):
        out.update(str(int(slot)).encode())
        for name in ('values_a', 'values_m'):
            out.update(name.encode()); out.update(_raw(state.fine[name][slot]).tobytes())
        for name in ('keys_a', 'keys_m', 'flags'):
            out.update(name.encode()); out.update(_raw(state.fine[name][:, slot]).tobytes())
    metadata = dict(sequence=state.sequence, coordinates=state.coordinates,
        lru_slots=list(state.lru_slots), published=state._published.tolist(),
        generations=state._generation.tolist(), last_seen=state._last_seen,
        counters=dict(state.counters))
    out.update(json.dumps(metadata, sort_keys=True, separators=(',', ':')).encode())
    return out.hexdigest()


def _row(step, target, record, result):
    state = _raw(result['state'])
    _need(state.dtype.name == 'uint16', 'Prediction state must retain native BF16 raw words')
    predicted = list(result['ids'])
    truth = list(map(int, _raw(record['expert_ids'][step, target - 1]).tolist()))
    _need(len(predicted) == len(truth) == 6 and len(set(predicted)) == 6
          and all(type(i) is int and 0 <= i < 64 for i in predicted), 'Expected distinct CPU Top6')
    hits = len(set(predicted) & set(truth))
    return dict(request_id=record['id'], decode_step=step, target_layer=target,
        scope='cold' if step == 0 else 'main', predicted_ids=predicted, ids=predicted,
        truth_ids=truth, recall_at6=hits / 6, exact_set=int(hits == 6),
        candidate=result.get('candidate'), source=result.get('source'),
        fallback_reason=result.get('fallback_reason'),
        raw_candidates=result.get('raw_candidates'), valid_candidates=result.get('valid_candidates'),
        score=result.get('score'), state_sha256=_bits_sha(result['state']),
        state_shape=list(state.shape), state_dtype='BF16_raw_uint16',
        query_keys_sha256=_bits_sha(result['query_keys']))


EXACT_FIELDS = ('request_id', 'decode_step', 'target_layer', 'scope', 'predicted_ids',
    'truth_ids', 'candidate', 'source', 'fallback_reason', 'raw_candidates',
    'valid_candidates', 'score', 'state_sha256', 'state_shape', 'state_dtype',
    'query_keys_sha256')


def _play(record, state, context, consume, *, guard=lambda: None, request_factory=None):
    """Replay one request; evaluator alone holds the full current arrays."""
    from .fifo_capacity_core import CpuFineRequest, _predictor
    request_factory = request_factory or CpuFineRequest
    predictor = _predictor(state, context)
    request = request_factory(state, predictor, record, guard=guard, max_steps=64)
    steps = int(record['a'].shape[0]); targets = tuple(state.target_layers)
    _need(0 <= steps <= 64 and targets == tuple(range(2, 27)), 'Unexpected decode/physical layer range')
    counts = defaultdict(lambda: [0, 0, 0, 0]); events = 0
    for step in range(steps):
        guard(); request.begin_token(step)
        for target in targets:
            request.reveal('a', target - 1, record['a'][step, target - 2])
            request.reveal('m', target - 2, record['dense_m0'][step] if target == 2
                           else record['ffn'][step, target - 3])
            result = request.first(target, record['router_residual'][step, target - 2])
            row = _row(step, target, record, result); consume(row); events += 1
            c = counts[row['scope'], target]
            c[0] += 1; c[1] += round(row['recall_at6'] * 6)
            c[2] += row['exact_set']; c[3] += int(row['fallback_reason'] is not None)
        request.reveal('a', 26, record['a'][step, 25])
        request.reveal('m', 25, record['ffn'][step, 24])
        request.finish_token()
    closed = request.end_request()
    quality = []
    for scope in ('main', 'cold'):
        for layer in targets:
            n, hits, exact, fallback = counts[scope, layer]
            quality.append(dict(request_id=record['id'], panel=record.get('panel'),
                category=record.get('category'), scope=scope, target_layer=layer, events=n,
                recall_at6=hits / (6 * n) if n else None, exact_set=exact / n if n else None,
                fallback_rate=fallback / n if n else None))
    return dict(events=events, n_decode=steps, quality=quality,
        final_fine_sha256=_fine_digest(state), final_fine_records=state.size,
        request_closed=closed, memory=state.memory_bytes(),
        identity_cache_stats=state.identity_cache_stats() if hasattr(state, 'identity_cache_stats') else None)


def _request_dir(root, variant, rid):
    return Path(root) / 'cpu_equivalence' / variant / hashlib.sha256(rid.encode()).hexdigest()[:24]


def load_reference(root, rid, variant='original'):
    """Metadata-only reference consumed by actual live smoke/timing checks."""
    folder = _request_dir(root, variant, rid); receipt = read_json(folder / 'complete.json')
    path = folder / 'events.jsonl.gz'
    _need(receipt.get('passed') and receipt['events_sha256'] == sha_file(path), 'Reference is not sealed')
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    _need(len(rows) == receipt['events'], 'Reference event count differs')
    return {(int(r['decode_step']), int(r['target_layer'])): r for r in rows}


def ordered_records(selection):
    by_id = {r['id']: r for r in selection['records']}
    ordered = []
    for panel in ('wildchat', 'gsm8k'):
        ids = selection['orders'][panel]
        _need(len(ids) == len(set(ids)) == 8, 'Pilot needs eight fixed requests per panel')
        for rid in ids:
            _need(rid in by_id and by_id[rid]['panel'] == panel, 'Panel/request selection differs')
            ordered.append(by_id[rid])
    _need(len(ordered) == len(by_id) == 16, 'Selection is not exactly16 unique requests')
    return ordered


def evaluate(selection_path=None, *, model_path=MODEL, root=ROOT, guard=lambda: None, binding=None):
    """Generate original references, then verify optimized empty-FIFO replay."""
    import csv
    from .fine_sim_lru_state import FineState
    from .prefetch_net_match import OptimizedFineState
    from .prefetch_net_data import load_record
    from .fine_sim_lru_replay import load_fixed_bank
    from .fifo_capacity_core import _bank_arrays
    from .coarse_replay import context as cpu_context
    root = Path(root); selection_path = Path(selection_path or root / 'inputs/selection.json')
    selection = read_json(selection_path); records = ordered_records(selection)
    arrays, coordinates, coarse_sha = load_fixed_bank(BANK); arrays = _bank_arrays(arrays)
    config = dict(schema='prefetch-net-cpu-equivalence-v1', model_revision=REVISION,
        selection_sha256=sha_file(selection_path), coarse_sha256=coarse_sha, capacity=64,
        fine_policy='empty_at_each_request; causal_current_request_completed_tokens_only',
        target_layers=list(range(2, 27)), source_sha256=sha_file(Path(__file__)),
        mask_source_sha256=sha_file(Path(__file__).with_name('prefetch_net_match.py')),
        binding=binding)
    identity = digest(config); complete_path = root / 'cpu_equivalence/complete.json'
    if complete_path.exists():
        result = read_json(complete_path)
        _need(result.get('passed') and result['identity'] == identity, 'Completed CPU equivalence identity changed')
        for name, expected in result['outputs'].items():
            _need(sha_file(root / 'cpu_equivalence' / name) == expected, 'Completed CPU audit output changed')
        return result
    context = cpu_context(Path(model_path)); proofs, all_quality = [], []
    for item in records:
        guard(); record = load_record(item)
        # Metadata is explicit; no other panel/request truth is handed to a predictor.
        record.update({k: item[k] for k in ('id', 'document_group', 'category', 'panel')})
        original_proof = None
        for variant, cls in (('original', FineState), ('optimized', OptimizedFineState)):
            folder = _request_dir(root, variant, item['id']); folder.mkdir(parents=True, exist_ok=True)
            complete = folder / 'complete.json'; path = folder / 'events.jsonl.gz'
            if complete.exists():
                proof = read_json(complete)
                _need(proof.get('passed') and proof['identity'] == identity
                      and proof['events_sha256'] == sha_file(path), 'Existing request CPU reference changed')
            else:
                state = cls(arrays, coordinates, mode='coarse_recent', capacity=64,
                    bindings={'model_revision': REVISION, 'source_revision': identity,
                              'coarse_sha256': coarse_sha})
                started = time.monotonic(); temporary = folder / '.events.partial.gz'
                reference = None
                if variant == 'optimized':
                    reference_path = _request_dir(root, 'original', item['id']) / 'events.jsonl.gz'
                    reference = gzip.open(reference_path, 'rt', encoding='utf-8')
                try:
                    with gzip.open(temporary, 'wt', encoding='utf-8', compresslevel=6) as stream:
                        def consume(event):
                            if reference is not None:
                                expected_line = reference.readline()
                                _need(bool(expected_line), 'Optimized replay has extra events')
                                expected = json.loads(expected_line)
                                for key in EXACT_FIELDS:
                                    _need(event[key] == expected[key],
                                        f'Event differs at {item["id"]} t{event["decode_step"]} l{event["target_layer"]}: {key}')
                            stream.write(json.dumps(event, separators=(',', ':'), allow_nan=False) + '\n')
                        result = _play(record, state, context, consume, guard=guard)
                    if reference is not None:
                        _need(reference.readline() == '', 'Optimized replay is missing events')
                        _need(result['final_fine_sha256'] == original_proof['final_fine_sha256'],
                              'Final online fine payload/metadata differ')
                    temporary.replace(path)
                    proof = dict(passed=True, identity=identity, variant=variant, at=now(),
                        request_id=item['id'], panel=item['panel'], category=item['category'],
                        trace_sha256=item['trace_sha256'], events_sha256=sha_file(path),
                        audit_wall_seconds=time.monotonic() - started,
                        timing_scope='Audited replay, not a performance measurement',
                        original_reference_sha256=None if variant == 'original' else
                            sha_file(_request_dir(root, 'original', item['id']) / 'complete.json'),
                        **result)
                    atomic_json(complete, proof)
                finally:
                    if reference is not None:
                        reference.close()
                    del state
            if variant == 'original':
                original_proof = proof
            all_quality.extend(dict(row, variant=variant) for row in proof['quality'])
            proofs.append(dict(path=str(complete), sha256=sha_file(complete), request_id=item['id'], variant=variant))
        del record
    output = root / 'cpu_equivalence'; output.mkdir(parents=True, exist_ok=True)
    quality_path = output / 'accuracy_by_request.csv'
    with quality_path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_quality[0])); writer.writeheader(); writer.writerows(all_quality)
    atomic_json(output / 'config.json', config)
    result = dict(passed=True, identity=identity, at=now(), requests=16,
        events_each_variant=sum(read_json(p['path'])['events'] for p in proofs if p['variant'] == 'original'),
        exact_fields=list(EXACT_FIELDS), all_event_comparisons_passed=True,
        original_and_optimized_histories_sequential=True, per_request_fine_reset=True,
        request_receipts=proofs,
        outputs={p.name: sha_file(p) for p in (quality_path, output / 'config.json')})
    atomic_json(complete_path, result)
    return result
