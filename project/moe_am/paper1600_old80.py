"""Strict CPU replay of the frozen 80-request LRU64 prediction reference."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
from pathlib import Path

from .common import atomic_json, check_lease, now, read_json, sha_file
from .paper_wildchat_supervisor import ROOT, budget

PRIOR = ROOT.parent / 'deepseek_coarse1000_lru64_v1'


def worker(lease=None, source_snapshot=None):
    import torch
    from coarse1000_lru64_v1 import policy
    from coarse1000_lru64_v1.runner import inputs
    from coarse1000_lru256_v1.runner import request_rows
    from . import paper1600_sealed_bank
    from . import coarse_1000_layer1 as study
    from .coarse_replay import context
    from .paper1600_local import ScoredPredictor26
    from .wildchat_ready_cpu import load as load_scored, verify_source

    torch.set_num_threads(1)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_initialized():
        raise RuntimeError('Old80 equivalence must run without CUDA')
    from .paper_wildchat import audit
    if source_snapshot:
        frozen = read_json(source_snapshot)
        if any(sha_file(path) != expected for path, expected in frozen.items()):
            raise ValueError('Old80 audit source changed after queuing')
    baseline = audit()
    guard = lambda: check_lease(lease)
    guard(); started = time.monotonic(); rows = request_rows()
    if len(rows) != 80: raise ValueError('Expected 80 saved development requests')
    with paper1600_sealed_bank.load_banks(guard=guard, budget=budget) as assets:
        banks, _, _, _, embedding = assets
        arrays, coords, _ = banks['candidate']; banks.pop('baseline', None)
        gate, module, provider = context(str(study.MODEL))
        scored_module = load_scored(); source_proof = verify_source()
        state = policy.make_state(arrays, coords, 'lru64')
        predictor = ScoredPredictor26(state, gate, module, provider, scored_module)
        total = 0; evidence = []
        for index, row in enumerate(rows):
            guard(); trace, supp = inputs(row, embedding, guard)
            class Audited:
                def __init__(self, base): self.base, self.hashes = base, []
                def predict(self, *args, **kwargs):
                    value = self.base.predict(*args, **kwargs)
                    self.hashes.append(hashlib.sha256(value['state'].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest())
                    return value
            audit_predictor = Audited(predictor)
            actual = policy.accuracy_request(state, audit_predictor, row, trace, supp, guard=guard)
            path = PRIOR/'quality/requests'/(hashlib.sha256(row['id'].encode()).hexdigest()[:24]+'.json.gz')
            with gzip.open(path, 'rt') as file: expected = json.load(file)['lru64']['events']
            events = actual['events']
            if len(events) != len(expected) or len(events) != len(audit_predictor.hashes):
                raise RuntimeError('Event count differs for ' + row['id'])
            for i, (event, reference, state_sha) in enumerate(zip(events, expected, audit_predictor.hashes)):
                for field in ('candidate', 'fallback_reason', 'predicted_experts',
                              'candidate_source', 'candidate_publish_seq', 'legal_publish_cutoff'):
                    if event.get(field) != reference.get(field):
                        raise RuntimeError(f'Old80 mismatch: {row["id"]}, event {i}, field {field}')
                if state_sha != reference.get('state_sha256'):
                    raise RuntimeError(f'Old80 BF16 state mismatch: {row["id"]}, event {i}')
            total += len(events)
            evidence.append(dict(id=row['id'], events=len(events), reference_sha256=sha_file(path)))
            print(json.dumps({'phase':'old80_equivalence','completed':index+1,'total':80,'id':row['id']}),flush=True)
            del trace, supp, actual, expected
    if torch.cuda.is_initialized(): raise RuntimeError('CPU replay initialized CUDA')
    result = dict(passed=True, schema='paper1600-old80-equivalence-v1', requests=80,
        events=total, source_proof=source_proof, baseline_identity=baseline['prior_identity'],
        selection_sha256=baseline['coarse_selection_sha256'], references=evidence,
        candidate_fallback_state_ids_equal=True, elapsed_seconds=time.monotonic()-started,
        cuda_initialized=False, at=now())
    budget(1 << 20)
    target = ROOT/'old80_equivalence.json'
    if target.exists(): raise FileExistsError('Old80 evidence already exists')
    atomic_json(target, result)
    return result


def main():
    import argparse
    p = argparse.ArgumentParser();p.add_argument('--lease');p.add_argument('--source-snapshot');a = p.parse_args()
    print(json.dumps(worker(a.lease, a.source_snapshot), ensure_ascii=False))


if __name__ == '__main__': main()
