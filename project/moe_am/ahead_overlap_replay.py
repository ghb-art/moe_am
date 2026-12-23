"""Guarded GPU replay for a single-stage predictor at multiple lead distances.

This is an offline accuracy worker, not a real-model concurrency benchmark.
It never owns or runs the model forward. The controller must supply a valid
GPU-priority lease and an immutable experiment configuration.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from .ahead_overlap_core import TokenLedger, apply_span, span
from .common import atomic_json, check_lease, digest, now, read_json, sha_file

TARGETS = tuple(range(4, 27))
DISTANCES = (1, 2, 3)
REASONS = {0: None, 1: 'zero_query', 2: 'nonfinite_query', 3: 'no_history',
           4: 'no_valid_candidate', 5: 'nonfinite_composed_state'}


def make_index(records, gate, lease):
    """Retain the original M1 geometry and use its exact matching kernel."""
    import torch
    from .history_evaluation import _normalized_projected
    from .local_single_final_adapter import FinalHistory
    from .local_single_device import LayerRows

    original = FinalHistory(records, gate, layers=TARGETS, capacity=64,
                            lease_path=lease, backend='triton')
    ordered = sorted(records, key=lambda row: str(row['id']))
    coordinates = original.index.coordinates
    offsets, offset = [], 0
    for record in ordered:
        count = len(record['a'])
        offsets.extend(range(offset + 1, offset + count))
        offset += count
    if len(offsets) != len(coordinates):
        raise ValueError('Offline history row geometry changed')
    layers = {}
    for target in TARGETS:
        for distance in DISTANCES:
            check_lease(lease)
            source = target - distance
            base = original.index.layers[target]
            if distance == 1:
                layers[distance, target] = base
                continue
            cols = []
            for branch, number in (('a', source), ('ffn', source - 1)):
                matrix = torch.cat([r[branch][:, number] for r in ordered], 0)
                keys, valid, _ = _normalized_projected(gate, target, matrix, 64)
                cols.append((torch.as_tensor(keys[offsets], device=gate.device).contiguous(),
                             torch.as_tensor(valid[offsets], device=gate.device).contiguous()))
            flags = []
            for r in ordered:
                good = torch.ones(len(r['a']) - 1, dtype=torch.bool)
                for branch, layer in span(source, target):
                    good &= torch.isfinite(r[branch][1:, layer]).all(dim=-1)
                flags.append(good)
            valid_value = torch.cat(flags).to(gate.device)
            layers[distance, target] = LayerRows(
                cols[0][0], cols[1][0], base.attention_value, base.moe_value,
                cols[0][1], cols[1][1], valid_value, valid_value)
    return original, layers


def replay_request(record, full, original, layers, gate, lease, old, max_steps=64):
    import torch
    from .five_core_evaluation import _tensor_sha
    from .local_first_rms_ab_v1 import route_one
    from .local_single_fused import match_raw
    from .local_single_fused_stage import stage_into_existing_slot
    from .local_single_graph import request_mapping
    from .local_split_core import empty_online

    rid, group = str(record['id']), record['document_group']
    if len(full['a']) != 64:
        raise ValueError('Expected original 64-step trace')
    allowed, offrank, onrank = request_mapping(original.index.coordinates,
        original.index.groups, rid, group, 64)
    device = gate.device
    allow = torch.tensor(allowed, dtype=torch.bool, device=device)
    offrank = torch.tensor(offrank, dtype=torch.int64, device=device)
    onrank = torch.tensor(onrank, dtype=torch.int64, device=device)
    online = {(d, l): empty_online(torch, 64, 64, 2048, device)
              for l in TARGETS for d in DISTANCES}
    ledgers = {d: TokenLedger(TARGETS) for d in DISTANCES}
    records = original.records
    rows = []
    if not 1 <= max_steps <= 64:
        raise ValueError('Invalid replay length')
    for step in range(max_steps):
        check_lease(lease)
        for ledger in ledgers.values():
            ledger.begin(step)
        pending = {}
        for target in TARGETS:
            for distance in DISTANCES:
                source = target-distance
                ledger = ledgers[distance]
                snap = ledger.snapshot(source, target)
                # Only these three real current-token tensors enter prediction.
                qa = full['a'][step, source].to(device).contiguous()
                qm = full['ffn'][step, source-1].to(device).contiguous()
                z = full['router_residual'][step, source-1].to(device).contiguous()
                norm, router = gate.layers[target]
                _, match = match_raw(layers[distance, target], online[distance, target],
                    allow, offrank, onrank, snap['completed_count'], sum(allowed),
                    qa, qm, norm.weight, router.weight, backend='triton')
                area, index, reason = (int(x.item()) for x in (match.area, match.index, match.reason))
                fallback = REASONS[reason]
                candidate = None
                state = z
                if reason == 0:
                    if area == 0:
                        hist_id, hist_step = original.index.coordinates[index]
                        hist = records[hist_id]
                    elif area == 1:
                        hist_id, hist_step = rid, index
                        hist = ledger.get_online(index, snap)
                    else:
                        raise ValueError('Successful match has invalid area')
                    updates = [(key, hist[key[0]][hist_step, key[1]].to(device).contiguous())
                               for key in span(source, target)]
                    state, fallback = apply_span(z, updates, source, target)
                    if fallback is None:
                        candidate = {'request_id': hist_id, 'decode_step': hist_step}
                predicted = route_one(gate, target, state, 'gamma_only')[2].reshape(-1).cpu().tolist()
                baseline = route_one(gate, target, z, 'gamma_only')[2].reshape(-1).cpu().tolist()
                state_sha = _tensor_sha(state)
                ledger.seal(target)
                # True target expert IDs are accessed only after prediction sealed.
                truth = full['expert_ids'][step, target-1].tolist()
                if distance == 1:
                    ref = old[step, target]
                    if (candidate != ref['attention']['candidate']
                            or fallback != ref['global_fallback_reason']
                            or state_sha != ref['predicted_state_sha256']
                            or set(predicted) != set(ref['predicted_ids'])):
                        raise ValueError('One-layer old M1 mismatch at '+str((rid,step,target)))
                rows.append({'request_id':rid,'decode_step':step,'target_layer':target,
                    'source_layer':source,'distance':distance,'candidate':candidate,
                    'fallback_reason':fallback,'valid_candidates':int(match.valid_candidates.item()),
                    'state_sha256':state_sha,'predicted_ids':predicted,
                    'baseline_ids':baseline,'truth_ids':truth})
                pending[distance,target] = (match.query_keys, match.query_valid)
        # The complete token becomes visible atomically only after every method
        # has sealed predictions. Late history fields are never query inputs.
        for target in TARGETS:
            for distance in DISTANCES:
                source = target-distance
                q, valid = pending[distance,target]
                dest = online[distance,target]
                a = full['a'][step,target].to(device).contiguous()
                m = full['ffn'][step,target-1].to(device).contiguous()
                stage_into_existing_slot(dest,step,q,valid,a,m)
                finite = all(bool(torch.isfinite(full[b][step,l]).all()) for b,l in span(source,target))
                if not finite:
                    dest.attention_value_valid[step] = False
                    dest.moe_value_valid[step] = False
        for ledger in ledgers.values():
            ledger.commit(full)
    if len(rows) != max_steps * len(TARGETS) * len(DISTANCES):
        raise ValueError('Missing replay events')
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--job', required=True)
    args = p.parse_args()
    job = read_json(args.job)
    check_lease(job['lease_path'])
    from .five_core_evaluation import load_context, load_request_record
    from .mechanism_m1_worker import old_events
    import torch
    prior = '/opt/moe/data/results/deepseek_five_core_comparison_v1'
    _, records, gate, invalid, binding = load_context(dict(job, output_dir=prior), 'local_first')
    if len(records) != 50 or invalid:
        raise ValueError('Unexpected request count or invalid native states')
    original, index = make_index(records, gate, job['lease_path'])
    stage = job['stage']
    if stage not in ('smoke', 'accuracy'):
        raise ValueError('Unknown replay stage')
    run_records = records[:2] if stage == 'smoke' else records
    steps = 8 if stage == 'smoke' else 64
    out = Path(job['output_dir']) / stage / 'requests'
    out.mkdir(parents=True, exist_ok=True)
    for record in run_records:
        check_lease(job['lease_path'])
        rid = record['id']
        directory = out / digest(rid)[:24]
        dest, receipt = directory / 'events.jsonl.gz', directory / 'complete.json'
        if receipt.exists():
            saved = read_json(receipt)
            if (saved['identity'] != job['identity'] or saved['request_id'] != rid
                    or saved['events_sha256'] != sha_file(dest)):
                raise ValueError('Existing request receipt differs')
            continue
        full = load_request_record(record)
        _, old = old_events(rid)
        with torch.inference_mode():
            rows = replay_request(record, full, original, index, gate, job['lease_path'], old, steps)
        directory.mkdir(parents=True, exist_ok=True)
        temp = dest.with_suffix('.tmp')
        with gzip.open(temp, 'wt', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, separators=(',',':'))+'\n')
        temp.replace(dest)
        atomic_json(receipt, {'identity':job['identity'],'request_id':rid,
            'trace_sha256':record['trace_sha256'],'events':len(rows),
            'events_sha256':sha_file(dest),'passed':True,'completed_at':now()})
        print(json.dumps({'request':rid,'events':len(rows)}), flush=True)
    atomic_json(Path(job['output_dir'])/stage/'complete.json',
        {'identity':job['identity'],'passed':True,'requests':len(run_records),
         'events_per_distance':len(run_records)*steps*len(TARGETS),
         'm1_matches_previous':True,'binding':binding,'completed_at':now()})


if __name__ == '__main__':
    main()
