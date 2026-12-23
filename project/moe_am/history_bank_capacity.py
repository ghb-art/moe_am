"""Replay capacity and update choices for the fixed DeepSeek history predictor."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
from statistics import fmean
import sys
import time
from unittest.mock import patch

from . import coarse1000_layer1_eval as core, history_bank_dev_ablation as previous
from .common import atomic_json, check_lease, now, read_json, sha_file
from .history_bank_review import DATA, ROOT as PREVIOUS
from .paper_wildchat_supervisor import budget as project_budget

ROOT = DATA / 'results/deepseek_history_bank_capacity_v1'
EXECUTION = DATA / 'execution' / ROOT.name
COARSE = (50, 80, 100, 200, 300, 400, 500, 600, 800, 1000)
FINE = (0, 16, 32, 64, 128, 256)
PHASES = previous.PHASES
TIMING = DATA / 'results/deepseek_coarse1000_lru256_v1/timing/requests.json'
TEST_ORDER = DATA / 'results/deepseek_fifo_capacity_v1/test/config.json'
AUDIT_FIELDS = ('id', 'category', 'document_group', 'trace_sha256', 'n_decode')


@dataclass(frozen=True, order=True)
class Arm:
    coarse: int
    fine: int
    policy: str = 'lru'
    stride: int = 1

    @property
    def name(self):
        return f'c{self.coarse}-f{self.fine}-{self.policy}-s{self.stride}'

    def fine_only(self):
        return Arm(0, self.fine, self.policy, self.stride)


BASELINE = Arm(1000, 64)
EQUAL_BUDGET = Arm(936, 64)


def arms():
    grid = {Arm(c, f) for c in (0, *COARSE) for f in FINE}
    updates = {Arm(c, 64, policy, stride) for c in (200, 1000)
               for policy in ('lru', 'fifo', 'clock') for stride in (1, 2, 4)}
    # Matched fine-only states also evolve under the same update rule.
    return sorted(grid | updates | {a.fine_only() for a in updates} | {EQUAL_BUDGET})


def budget(extra=0):
    return project_budget(extra, root=ROOT, execution=EXECUTION)


def load_upstream():
    stamp = PREVIOUS / 'complete.json'
    if not stamp.is_file():
        return None
    config = read_json(PREVIOUS / 'config.json')
    complete = read_json(stamp)
    if sha_file(PREVIOUS / 'summary.md') != complete['summary_sha256']:
        raise ValueError('The previous experiment summary changed')
    from .history_bank_review import STAGES, verify
    if set(complete['stages']) != set(STAGES):
        raise ValueError('The previous experiment is incomplete')
    for stage, digest in complete['stages'].items():
        folder = PREVIOUS / stage
        if sha_file(folder / 'receipt.json') != digest or read_json(PREVIOUS / f'{stage}_owner.json')['sha256'] != digest:
            raise ValueError(f'Previous stage receipt changed: {stage}')
        verify(folder, stage, config)
    return sha_file(stamp)


def cohorts():
    from coarse1000_lru256_v1.runner import request_rows
    from .residual_increment_capture import test_rows

    dev, test = request_rows(), test_rows()
    orders = read_json(TEST_ORDER)['orders']
    index = {r['id']: r for r in test}
    output = {}
    for seed in ('17', '23'):
        source = orders[seed]
        if len(source) != 200 or {v['id']: v['trace_sha256'] for v in source} != {
                r['id']: r['trace_sha256'] for r in test}:
            raise ValueError('Confirmation requests or hashes differ from the sealed order')
        output[seed] = [index[v['id']] for v in source]
    return {'development': dev, **output}


def configuration(upstream, orders):
    from .residual_increment_study import ROOT as RESIDUAL, TEST
    directory = Path(__file__).parent
    files = ('history_bank_capacity_report.py', 'coarse1000_layer1_eval.py',
             'fine_sim_lru_state.py', 'fine_replacement_policy.py',
             'history_bank_dev_ablation.py', 'residual_increment_replay.py', 'residual_increment_capture.py')
    return dict(
        upstream=upstream, base=BASELINE.name, weight=[0.5, 0.5],
        arms=[vars(a) for a in arms()],
        sources={str(p): sha_file(p) for p in (
            Path(__file__), *(directory/name for name in files),
            previous.SELECTION, previous.REFERENCE, RESIDUAL/'capture.json', TEST, TIMING, TEST_ORDER)},
        cohorts={name: [{k: r[k] for k in AUDIT_FIELDS} for r in rows] for name, rows in orders.items()},
    )


def prefix(arrays, coords, ranked, count):
    if count == len(coords):
        return arrays, coords
    if count == 0:
        return previous.empty_coarse(arrays), ()
    indices = previous.prefix_indices(coords, ranked, count)
    return {key: value.take(indices, axis=0 if key.startswith('values_') else 1)
            for key, value in arrays.items()}, [coords[i] for i in indices]


def skip_commit(state, record, coord, *, audit):
    """Advance the causal cutoff without inserting an unselected Token."""
    rid, step = coord['request_id'], coord['decode_step']
    if step <= state._last_seen.get(rid, -1):
        raise ValueError('Duplicate or out-of-order token commit')
    valid, reason = True, None
    if audit:
        value, reason = state._record(record)
        valid = value is not None and reason is None
    state._last_seen[rid] = step
    state.sequence += 1
    state.counters['tokens_submitted'] += 1
    state.counters['eligible' if valid else 'ineligible'] += 1
    if valid:
        state.counters['periodic_skips'] += 1
    return dict(valid=valid, reason=reason, action='skip' if valid else 'ineligible',
                sequence=state.sequence, coordinate=coord, size=state.size)


class ReuseAudit:
    """Track occupied slots by immutable coordinates, excluding right-censored victims."""
    def __init__(self):
        self.entries = {}
        self.counts = Counter()

    @staticmethod
    def key(coord):
        return coord['request_id'], coord['decode_step']

    def match(self, target, result, cutoff):
        if result['source'] != 'fine':
            return
        item = self.entries[self.key(result['coordinate'])]
        age = cutoff + 1 - result['publish_seq']
        if not item['uses']:
            self.counts['first_age_sum'] += age
            self.counts['ever_used'] += 1
        item['uses'] += 1
        item['layers'].add(target)
        item['tokens'].add(cutoff)

    def finish(self, item):
        self.counts['record_token_reuse_sum'] += len(item['tokens'])
        self.counts['record_layer_reuse_sum'] += len(item['layers'])

    def commit(self, result):
        self.counts['eligible'] += int(result['valid'])
        if result['action'] != 'insert':
            return
        self.counts['insertions'] += 1
        victim = result['evicted']
        if victim is not None:
            item = self.entries.pop(self.key(victim))
            self.counts['evictions'] += 1
            self.counts['unused_evictions'] += not item['uses']
            self.finish(item)
        self.entries[self.key(result['coordinate'])] = dict(uses=0, layers=set(), tokens=set())

    def result(self):
        for item in self.entries.values():
            self.finish(item)
        self.counts['still_resident'] = len(self.entries)
        return dict(self.counts)


def make_state(bank, arm, audit=None):
    from .fine_replacement_policy import make_fine_state
    if arm.fine == 0:
        return core.make_state(*bank)
    state = make_fine_state(*bank, policy=arm.policy, capacity=arm.fine,
                            target_layers=core.TARGETS, value_layers=core.INTERNAL_VALUES)
    if arm.stride != 1 or audit is not None:
        commit = state.commit

        def periodic_commit(record, coord):
            step = coord['decode_step']
            if step > 0 and (step - 1) % arm.stride:
                result = skip_commit(state, record, coord, audit=audit is not None)
            else:
                result = commit(record, coord)
            if audit is not None:
                audit.commit(result)
            return result

        state.commit = periodic_commit
    if audit is not None:
        match = state.match

        def audited_match(layer, a, m, *, request_id, group, step, cutoff):
            result = match(layer, a, m, request_id=request_id, group=group, step=step, cutoff=cutoff)
            audit.match(layer + 1, result, cutoff)
            return result

        state.match = audited_match
    return state


class ShadowPredictor(core.Predictor26):
    """Score the same decision with a read-only fine search and the original head."""
    def __init__(self, state, *params):
        super().__init__(state, *params)
        self.shadow = []

    def predict(self, target, z, query_a, query_m, *, request_id, group, step, cutoff):
        import torch
        from .fine_sim_lru_state import _flags_valid, _key_valid

        live = super().predict(target, z, query_a, query_m, request_id=request_id,
                               group=group, step=step, cutoff=cutoff)
        # Normal lookup may refresh eviction order, but cannot change active
        # candidates, payload, validity or cutoff. Shadow reads never touch LRU.
        layer = target - 1
        keys = live['query_keys'].numpy()
        state = self.state
        legal = state._legal('fine', request_id, group, step, cutoff)
        legal &= _flags_valid(state.fine['flags'][layer])
        valid = all(live['query_valid']) and all(_key_valid(key) for key in keys)
        if live['source'] == 'fine':
            ids = live['ids']
        elif valid and (candidate := state._best('fine', state._score_layer('fine', layer, *keys), legal)):
            m, a = state.values(candidate, target)
            _, ids, _ = self.native.route(target, z, torch.from_numpy(m).view(torch.bfloat16),
                                           torch.from_numpy(a).view(torch.bfloat16), True)
            ids = ids.tolist()
        else:
            _, ids, _ = self.native.route(target, z, z, z, False)
            ids = ids.tolist()
        self.shadow.append((ids, bool(legal.any()), live['source'] == 'coarse'))
        return live


@contextmanager
def capture_states(predictor):
    original = predictor.predict
    hashes = []

    def predict(*args, **kwargs):
        import torch
        value = original(*args, **kwargs)
        hashes.append(hashlib.sha256(value['state'].contiguous().view(torch.uint8).numpy()).hexdigest())
        return value

    predictor.predict = predict
    try:
        yield hashes
    finally:
        del predictor.predict


def read_baseline(row, index):
    path = previous.JOINT/'quality/requests'/(hashlib.sha256(row['id'].encode()).hexdigest()[:24] + '.json.gz')
    if sha_file(path) != index[row['id']]:
        raise ValueError('Baseline event SHA differs')
    with gzip.open(path, 'rt') as stream:
        return json.load(stream)['lru64']['events']


def baseline_index():
    record = read_json(previous.REFERENCE)
    if not record['passed'] or not record['candidate_fallback_state_ids_equal']:
        raise ValueError('Baseline equivalence receipt missing')
    if record['selection_sha256'] != sha_file(previous.SELECTION):
        raise ValueError('Baseline coarse bank differs')
    return {r['id']: r['reference_sha256'] for r in record['references']}


def compare_baseline(events, hashes, old):
    names = ('decode_step', 'target_layer', 'candidate', 'fallback_reason', 'predicted_experts',
             'native_selected_experts', 'candidate_source', 'candidate_publish_seq', 'legal_publish_cutoff', 'score')
    for got, sha, want in zip(events, hashes, old, strict=True):
        if sha != want['state_sha256'] or any(got[key] != want[key] for key in names):
            raise ValueError(f'Frozen 1000 + LRU64 baseline differs at {got["request_id"]} '
                             f'token {got["decode_step"]}, layer {got["target_layer"]}')


def shadow_counts(events, shadow):
    counts = Counter()
    for event, (pred, eligible, used_coarse) in zip(events, shadow, strict=True):
        truth = set(event['native_selected_experts'])
        a = len(truth.intersection(event['predicted_experts']))
        b = len(truth.intersection(pred))
        step, layer = event['decode_step'], event['target_layer']
        phases = (previous.phase_for(step), 'main') if step else ('t0',)
        for phase in phases:
            for group in ('all', 'has_fine' if eligible else 'no_fine'):
                for metric, value in (('total', 1), ('gain', a > b), ('tie', a == b),
                                      ('loss', a < b), ('coarse', used_coarse),
                                      ('dual_hits', a), ('fine_hits', b)):
                    counts[phase, layer, group, metric] += value
    return counts


def save_counts(path, counts, shadow):
    import numpy as np
    partial = path.with_suffix('.tmp')
    with partial.open('wb') as stream:
        np.savez_compressed(stream, counts=counts, shadow=shadow)
    partial.replace(path)


def read_reused(rows, upstream):
    """Reuse sealed matching development counts with phase and row checks."""
    import numpy as np
    from . import history_bank_capacity_report as report
    digest = read_json(PREVIOUS / 'complete.json')['stages']['development']
    folder = PREVIOUS / 'development'
    if sha_file(folder / 'receipt.json') != digest or sha_file(PREVIOUS / 'complete.json') != upstream:
        raise ValueError('Development archive binding changed')
    path = folder / 'request_layer.csv.gz'
    if sha_file(path) != read_json(folder / 'receipt.json')['files'][path.name]:
        raise ValueError('Development archive counts changed')
    aliases = {'coarse1000': Arm(1000, 0), 'fine64': Arm(0, 64), 'coarse936_fine64': EQUAL_BUDGET}
    results = {a: np.zeros((len(rows), len(PHASES), 26, len(previous.COUNTS)), dtype=np.int32)
               for a in aliases.values()}
    with gzip.open(path, 'rt') as stream:
        import csv
        for entry in csv.DictReader(stream):
            if entry['arm'] not in aliases:
                continue
            i = int(entry['position'])
            if (entry['request_id'], entry['category']) != (rows[i]['id'], rows[i]['category']):
                raise ValueError('Reused counts differ in order')
            j, k = PHASES.index(entry['phase']), int(entry['layer']) - 1
            results[aliases[entry['arm']]][i, j, k] = [int(entry[key]) for key in previous.COUNTS]
    for arm, data in results.items():
        report.validate_counts(data, rows, early=(arm != Arm(1000,0)))
    return results


def formal_timing(arm, bank, rows, params, embedding, guard):
    import numpy as np
    from coarse1000_lru256_v1.policy import quiet_replay
    from .residual_increment_replay import request_input

    timing = read_json(TIMING)
    chosen = set(timing['request_ids'])
    if len(chosen) != 5 or not chosen <= {r['id'] for r in rows}:
        raise ValueError('Original fixed timing requests missing')
    measurements, event_times = [], []
    last = max(i for i, r in enumerate(rows) if r['id'] in chosen)
    row = rows[0]
    original, supplement = request_input('development', row, embedding, guard)
    n = min(8, row['n_decode'])
    warm_row = dict(row, n_decode=n)

    def slice_warm(mapping):
        return {k: v[:n] if hasattr(v, 'shape') and v.ndim and v.shape[0] == row['n_decode']
                else v for k, v in mapping.items()}

    for trial in range(3):
        warm = make_state(bank, arm)
        quiet_replay(warm, core.Predictor26(warm, *params), warm_row, slice_warm(original),
                     slice_warm(supplement), collect_timing=False)
        del warm
        state = make_state(bank, arm)
        predictor = core.Predictor26(state, *params)
        for row_item in rows[:last+1]:
            guard()
            measure = row_item['id'] in chosen
            trace, supp = request_input('development', row_item, embedding, guard)
            timing_result = quiet_replay(state, predictor, row_item, trace, supp, collect_timing=measure)
            if measure:
                pred = [x[2] for x in timing_result['prediction_ns']]
                tokens = timing_result['token_ns']
                if not tokens:
                    raise ValueError('Original timing request has no decode tokens')
                event_times.extend(pred)
                measurements.append(dict(request_id=row_item['id'], trial=trial, tokens=len(tokens),
                                         mean_prediction_us=fmean(pred)/1e3,
                                         mean_token_ms=fmean(x[1] for x in tokens)/1e6,
                                         mean_commit_us=fmean(x[2] for x in tokens)/1e3,
                                         request_ms=timing_result['request_wall_ns']/1e6))
        del predictor, state
    means = {key: fmean(fmean(r[key] for r in measurements if r['request_id'] == rid)
                        for rid in sorted(chosen))
             for key in ('mean_prediction_us', 'mean_token_ms', 'mean_commit_us', 'request_ms')}
    return dict(trials=measurements, **means,
                prediction_p50_us=float(np.quantile(event_times, .50))/1e3,
                prediction_p95_us=float(np.quantile(event_times, .95))/1e3)


def evaluate(arm, bank, rows, params, embedding, scope, guard, reused, output):
    import numpy as np
    from . import history_bank_capacity_report as report
    from .residual_increment_replay import request_input

    dev = scope == 'development'
    shadow = dev and arm == BASELINE
    audit = ReuseAudit() if dev and arm.fine and arm not in reused else None
    state = make_state(bank, arm, audit)
    predictor = ShadowPredictor(state, *params) if shadow else core.Predictor26(state, *params)
    dims = (len(rows), len(PHASES), 26)
    counts = np.zeros((*dims, len(previous.COUNTS)), dtype=np.int32)
    diagnostics = np.zeros((*dims, len(report.SHADOW_GROUPS), len(report.SHADOW_FIELDS)), dtype=np.int32) if shadow else np.empty(0)
    if arm in reused:
        counts = reused[arm]
    else:
        baseline = baseline_index() if shadow else {}
        for i, row in enumerate(rows):
            guard()
            trace, supp = request_input('development' if dev else 'confirmation', row, embedding, guard)
            if shadow:
                predictor.shadow.clear()
                with capture_states(predictor) as hashes:
                    result = core.replay_request(state, predictor, row, trace, supp, guard=guard)
                compare_baseline(result['events'], hashes, read_baseline(row, baseline))
                for (phase, layer, group, field), count in shadow_counts(result['events'], predictor.shadow).items():
                    diagnostics[i, PHASES.index(phase), layer-1,
                                report.SHADOW_GROUPS.index(group), report.SHADOW_FIELDS.index(field)] = count
            else:
                result = core.replay_request(state, predictor, row, trace, supp, guard=guard)
            for (phase, layer), metrics in previous.gather(row, result['events']).items():
                counts[i, PHASES.index(phase), layer-1] = [metrics[key] for key in previous.COUNTS]
    early = not (dev and arm == Arm(1000, 0) and arm in reused)
    report.validate_counts(counts, rows, early=early)
    memory = state.memory_bytes()
    if hasattr(state, 'policy_memory_bytes'):
        details = state.policy_memory_bytes()
        memory['metadata_array_bytes'] += details['clock_counter_bytes']
    maintenance = audit.result() if audit is not None else None
    # Drop the audit state before measuring the independent timing path.
    if audit and arm.stride > 1 and state.sequence != sum(r['n_decode'] for r in rows):
        raise ValueError('Periodic admission did not preserve the cutoff')
    del predictor, state
    report.save_quality(output, counts, diagnostics, memory, maintenance, early, arm in reused)


def run_scope(scope, orders, cfg, guard):
    from . import history_bank_capacity_report as report
    from .coarse1000_layer1_worker import MODEL
    from .coarse_replay import context
    from .paper1600_sealed_bank import load_banks

    dev = scope == 'development'
    rows = orders[scope]
    sequence = list(arms() if dev else report.confirmation_arms(ROOT/'development'))
    if dev:
        sequence.remove(BASELINE)
        sequence.insert(0, BASELINE)
    parent = ROOT / scope
    parent.mkdir(exist_ok=True)
    reused = read_reused(rows, cfg['upstream']) if dev else {}
    ranked = read_json(previous.SELECTION)['representatives']
    with load_banks(guard=guard, budget=budget) as (banks, _, _, _, embedding):
        arrays, coords, _ = banks['candidate']
        params = context(str(MODEL))
        for i, arm in enumerate(sequence, 1):
            guard()
            output = parent / arm.name
            output.mkdir(exist_ok=True)
            if report.done(output, dev):
                continue
            atomic_json(ROOT/'progress.json', dict(scope=scope, completed_arms=i-1, total=len(sequence), arm=arm.name))
            print(scope, i, '/', len(sequence), arm.name, flush=True)
            bank = prefix(arrays, coords, ranked, arm.coarse)
            if not report.done(output, False):
                evaluate(arm, bank, rows, params, embedding, scope, guard, reused, output)
            if dev:
                report.save_timing(output, formal_timing(arm, bank, rows, params, embedding, guard))
            del bank
            budget(2 << 20)
        if dev:
            report.development(parent, rows, sequence, ranked)
        else:
            report.confirmation(parent, rows, sequence)
    atomic_json(ROOT/'progress.json', dict(scope=scope, completed_arms=len(sequence), total=len(sequence)))


def worker(scope, lease):
    import torch
    from . import history_bank_capacity_report as report
    if not lease or os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_initialized():
        raise RuntimeError('A guarded CPU-only worker is required')
    torch.set_num_threads(1)
    cfg = read_json(ROOT/'config.json')
    orders = cohorts()
    if configuration(load_upstream(), orders) != cfg:
        raise ValueError('Frozen capacity experiment configuration differs')
    next_check = 0.

    def guard():
        nonlocal next_check
        current = time.monotonic()
        if current >= next_check:
            check_lease(lease)
            next_check = current + .25

    guard()
    if scope == 'report':
        report.final(ROOT)
    else:
        run_scope(scope, orders, cfg, guard)
    guard()
    if torch.cuda.is_initialized():
        raise RuntimeError('Unexpected CUDA initialization')
    artifact = ROOT/'summary.md' if scope == 'report' else ROOT/scope/'complete.json'
    atomic_json(ROOT/f'{scope}_worker.json', dict(scope=scope, sha256=sha_file(artifact), cuda_initialized=False))


def run():
    from coarse1000_sampled_v1 import runtime
    from .paper1600_run_control import require_controller_limits
    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT/'complete.json').exists():
            return
        def status(phase, **detail):
            atomic_json(ROOT/'status.json', dict(phase=phase, updated=now(), **detail))
        try:
            status('waiting_for_history_bank_review', prerequisite=str(PREVIOUS/'complete.json'))
            while (upstream := load_upstream()) is None:
                time.sleep(45)
            cfg = configuration(upstream, cohorts())
            path = ROOT/'config.json'
            if path.exists() and read_json(path) != cfg:
                raise ValueError('Cannot resume with a changed experiment configuration')
            budget(16 << 20)
            atomic_json(path, cfg)
            owners = {}
            with patch.object(runtime, 'ROOT', ROOT), patch.object(runtime, 'EXECUTION', EXECUTION), patch.object(runtime, 'budget', budget):
                for scope in ('development', '17', '23', 'report'):
                    status(scope)
                    owner = ROOT/f'{scope}_owner.json'
                    proof = ROOT/f'{scope}_worker.json'
                    if not owner.exists():
                        attempt = runtime.run_cpu(lambda lease: [
                            'env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
                            'OPENBLAS_NUM_THREADS=1', 'python3', '-B', '-m', 'moe_am.history_bank_capacity',
                            'worker', '--scope', scope, '--lease', lease], label=f'history-bank-capacity-{scope}')
                        atomic_json(owner, dict(attempt=str(attempt), sha256=sha_file(proof)))
                    artifact = ROOT/'summary.md' if scope == 'report' else ROOT/scope/'complete.json'
                    if (read_json(owner)['sha256'] != sha_file(proof)
                            or read_json(proof)['sha256'] != sha_file(artifact)):
                        raise ValueError(f'Stage receipt changed: {scope}')
                    owners[scope] = sha_file(owner)
            atomic_json(ROOT/'complete.json', dict(owner_sha256=owners, summary_sha256=sha_file(ROOT/'summary.md')))
            status('complete')
        except Exception as exc:
            status('interrupted', error=repr(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run', 'worker', 'status'))
    parser.add_argument('--scope', choices=('development', '17', '23', 'report'))
    parser.add_argument('--lease')
    args = parser.parse_args()
    if args.mode == 'run':
        run()
    elif args.mode == 'worker':
        worker(args.scope, args.lease)
    else:
        for name in ('status.json', 'progress.json'):
            if (ROOT/name).is_file():
                print(read_json(ROOT/name))


if __name__ == '__main__':
    # Keep a single Arm type when the report imports the CLI module.
    sys.modules[__spec__.name] = sys.modules[__name__]
    main()
