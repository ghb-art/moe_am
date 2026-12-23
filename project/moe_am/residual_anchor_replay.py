"""Validate the residual handoff and earlier keys on the saved WildChat trajectories."""

from collections import Counter, defaultdict
from pathlib import Path

from .cache_followup_live import fingerprint, write_csv
from .common import atomic_json, digest, read_json, sha_file
from .residual_anchor_core import ANCHORS, CAPS, DirectRequest, EvidenceRequest, load_predictor, source_layer


def branch_fields(trace, supplement):
    import torch

    fields = torch.empty((len(trace['a']), 54, 2048), dtype=torch.bfloat16)
    fields[:, 0] = supplement['embedding']
    fields[:, 1] = supplement['attention_a0']
    fields[:, 2] = trace['dense_m0']
    fields[:, 4::2] = trace['ffn'][:, :25]
    fields[:, 3::2] = trace['a']
    return fields


def identical_fine(left, right):
    import numpy as np

    if (left.sequence, left.coordinates, left.lru_slots) != (right.sequence, right.coordinates, right.lru_slots):
        return False
    slots = list(left.lru_slots)
    for key in left.fine:
        a, b = left.fine[key], right.fine[key]
        selected = (slice(None), slots) if key.startswith('keys_') or key == 'flags' else slots
        if not np.array_equal(a[selected], b[selected]):
            return False
    return np.array_equal(left.fine_delta[:, slots], right.fine_delta[:, slots])


def replay(predictor, row, trace, supplement, *, mode, reference=None):
    from .paired_residual_replay import decode_lru

    earlier = mode == 'early'
    request = DirectRequest(predictor, row, lambda *_: None, audit=True, earlier=earlier)
    ref = EvidenceRequest(reference, row, lambda *_: None, audit=True) if reference is not None else None
    fields = branch_fields(trace, supplement)
    actual = trace['router_residual']
    for step in range(len(fields)):
        for anchor in ANCHORS:
            source = source_layer(anchor, earlier)
            if ref is not None:
                audit = [supplement['residual_z0'][step], *actual[step]]
                ref.consume(step, anchor, fields[step], audit)
            request.predict(step, anchor, actual[step, source - 1])
        if ref is not None:
            ref.consume(step, None, fields[step])
        request.consume(step, None, fields[step])
    request.close()
    if ref is not None:
        ref.close()
        if (ref.matches != request.matches or ref.forecasts != request.forecasts or
                not identical_fine(request.request.state, ref.request.state)):
            raise ValueError(f'Direct handoff changed candidates, scores, IDs or committed history for {row["id"]}')
    targets = range(2, 27)
    if ([(t, l) for t, l, _ in request.forecasts] != [(t, l) for t in range(len(fields)) for l in targets]
            or len(request.matches) != len(ANCHORS) * len(fields)
            or request.residual_checks != len(request.matches)):
        raise ValueError('Incomplete saved-trajectory forecast or residual checks')
    labels = trace['expert_ids'][:, 1:].tolist()
    resident = decode_lru(labels)
    counts = defaultdict(Counter)
    for step, target, ranked in request.forecasts:
        truth = set(labels[step][target - 2])
        prefix = set(ranked[:CAPS[(target - 2) % len(CAPS)]])
        hits = len(truth.intersection(ranked))
        key = ('main' if step else 'first', target)
        counts[key].update(events=1, hits=hits, exact=int(hits == 6),
                           prefix_hits=len(truth & prefix))
        gpu = resident[step][target - 2]
        if gpu is not None:
            missing = truth - gpu
            counts[key].update(missing=len(missing), missing_hits=len(missing & prefix),
                               wrong_missing=len(prefix - gpu - truth))
    entries = []
    for (phase, target), measures in sorted(counts.items()):
        keys = ('events', 'hits', 'exact', 'prefix_hits', 'missing', 'missing_hits', 'wrong_missing')
        entries.append(dict(id=row['id'], category=row['category'], arm=mode, phase=phase,
                            target=target, **{k: measures[k] for k in keys}))
    return entries, dict(id=row['id'], steps=len(fields), mode=mode,
                         anchors=len(request.matches), events=len(request.forecasts),
                         residual_checks=request.residual_checks,
                         reference_checks=0 if ref is None else ref.residual_checks,
                         match_sha256=fingerprint(request.matches),
                         forecast_sha256=fingerprint(request.forecasts))


def run(root, config, budget, guard=lambda: None):
    import torch

    from .coarse1000_layer1_eval_worker import embedding_table
    from .history_bank_capacity import cohorts
    from .paired_residual_replay import audit_trace
    from .paper1600_run_control import MODEL_PATH
    from .residual_increment_replay import request_input

    if torch.cuda.is_initialized() or torch.__version__ != '2.11.0+cu130':
        raise RuntimeError('Replay requires the fixed CPU-only PyTorch environment')
    torch.set_num_threads(1)
    root = Path(root)
    folder = root / 'replay'
    folder.mkdir(exist_ok=True)
    rows = cohorts()['development']
    if len(rows) != 80 or [r['id'] for r in rows] != config['development_ids']:
        raise ValueError('The saved development stream changed')
    metrics, receipts = [], []
    model = Path(MODEL_PATH)
    with torch.inference_mode(), embedding_table(model, config['model_receipt_sha256'], guard=guard) as (embedding, _):
        for mode in ('direct', 'early'):
            with load_predictor(config['predictor'], model, guard, budget, rows, earlier=mode == 'early') as predictor:
                reference = predictor.new_peer() if mode == 'direct' else None
                for index, row in enumerate(rows):
                    guard()
                    trace, supplement = request_input('development', row, embedding, guard)
                    audit_trace(row, trace, supplement)
                    entries, evidence = replay(predictor, row, trace, supplement, mode=mode, reference=reference)
                    metrics.extend(entries)
                    receipts.append(evidence)
                    if (index + 1) % 10 == 0:
                        atomic_json(root/'replay_progress.json', dict(arm=mode, completed=index+1, total=len(rows)))
                        print(f'{mode}: {index + 1}/{len(rows)}', flush=True)
                del reference
    if torch.cuda.is_initialized():
        raise RuntimeError('Offline residual replay initialized CUDA')
    budget(4 << 20)
    write_csv(folder/'by_request_layer.csv', metrics)
    atomic_json(folder/'requests.json', receipts)
    files = {name: sha_file(folder/name) for name in ('by_request_layer.csv', 'requests.json')}
    atomic_json(folder/'complete.json', dict(passed=True, files=files, binding=digest(config),
        request_count=len(rows), cuda_initialized=False,
        identical_direct_events=sum(r['events'] for r in receipts if r['mode'] == 'direct'),
        early_events=sum(r['events'] for r in receipts if r['mode'] == 'early')))
