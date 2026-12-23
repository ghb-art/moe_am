"""Independent, read-only audit for Q7 arm D. No inference or GPU dependencies.

Usage: python3 -B code/q7_r56_verify.py RESULT_ROOT ORIGINAL_Q7_ROOT
A/B pair digests and priors come from the sealed Q7 audit, not another run.
"""
from collections import Counter, deque
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from types import FunctionType
import zlib

if __package__:
    from . import q7_verify as q7
    from .q7_r6_verify import _reference
else:
    import q7_verify as q7
    from q7_r6_verify import _reference

_check, _read, _sha = q7._check, q7._read, q7._sha


def _files(root, original, base):
    """Validate a single released D attempt, excluding partial or revoked attempts."""
    folder = root / 'eval/D'
    cfg = _read(folder / 'config.json')
    expected = dict(base, q7_arm='D', q7_admission_ranks=[5, 6],
                    q7_reject_sixth_if_fifth_rejected=True,
                    queue_sources=dict(base['queue_sources'], **{'q7_rank56.py': _sha(root / 'code/q7_rank56.py')}))
    _check(cfg == expected, 'D changed a setting beyond rank-five and rank-six admission')
    for name in ('inputs/evaluation80.jsonl', 'inputs/isolation.json', 'prior.json'):
        _check(_sha(root / name) == _sha(original / name), 'D reference copy ' + name)
    for name in ('q7_launch.py', 'q7_policy.py', 'q7_admission.py', 'q7_native.py'):
        _check(_sha(root / 'code' / name) == cfg['queue_sources'][name], 'D code ' + name)
    rows = q7._inputs(original, 'evaluation80')
    _check(cfg['request_ids'] == [r['id'] for r in rows], 'D input order')
    path = folder / 'measurement.json'
    proof = _read(path)
    nonce = Path(proof['attempt']).name
    prefix = Path('attempts') / nonce
    attempt = folder / prefix
    owner = _read(root / 'owners/prefill-eval-D.json')
    _check(nonce not in ('', '.', '..') and proof['passed'] is True and proof['requests'] == 80
           and proof['binding'] == q7._digest(cfg) and proof['segments'] == [nonce]
           and proof['arm'] == 'D' and proof['stage'] == 'prefill-eval-D'
           and proof['policy'] == 'timing' and proof['round'] == 0
           and 0 < proof['peak_sample_bytes'] <= cfg['gpu_sample_bytes']
           and _read(attempt / 'sample_peak.json')['peak_sample_bytes'] == proof['peak_sample_bytes']
           and owner['gpu'] and owner['sha256'] == _sha(path) and not (attempt / 'user_pause.json').exists(),
           'D measurement, release or stream continuity')
    names = {f'{i:04d}.json' for i in range(80)}
    files = {str(prefix / 'requests' / n) for n in names}
    files.update(str(prefix / n) for n in ('setup.json', 'sample_peak.json', 'smoke.json'))
    _check(set(proof['files']) == files
           and {f.name for f in (attempt / 'requests').glob('*.json')} == names
           and {f.name for f in (attempt / 'events').glob('*.z')} == {f'{i:04d}.z' for i in range(80)},
           'D request/event file set')
    for name in files:
        _check(proof['files'][name] == _sha(folder / name), name)
    return rows, attempt, proof, cfg['rank6_score']


def _replay(record, packed, policy, n, h, cascade):
    """Independently reconstruct the decision masks, preserving original rank."""
    steps = record['decode_steps']
    _check(sha256(packed).hexdigest() == record['receipt_sha256'], 'D event hash')
    size = steps * 26 * q7._RECORD.size
    decoder = zlib.decompressobj()
    data = decoder.decompress(packed, size + 1)
    _check(decoder.eof and len(data) == size and not decoder.unused_data, 'D event stream length')
    history = {l: deque(maxlen=3) for l in q7._LAYERS}
    stats = {(l, r): dict(layer=l, rank=r, **dict.fromkeys(q7._COUNTS, 0))
             for l in q7._LAYERS for r in q7._RANKS}
    true_ids, forecasts = [[] for _ in range(steps)], []
    dn, dh = Counter(), Counter()
    previous = 0
    for pos, row in enumerate(q7._RECORD.iter_unpack(data)):
        step, offset = divmod(pos, 26)
        layer = offset + 1
        ready, ids, missing, submitted, rejected = row[:5]
        ranked, truth, left = row[5:11], row[11:17], row[17:]
        point = (step, layer)
        _check(-2 <= missing < 64 and rejected in (0, 16, 32) and not (submitted & rejected)
               and not ((submitted | rejected) & ~max(0, missing)), ('D masks', point))
        _check(ids > 0 and ids >= previous and max(truth) < 64 and len(set(truth)) == 6,
               ('D actual IDs', point))
        previous = ids
        true_ids[step].append(truth)
        samples = [x for x in history[layer] if x is not None]
        window = median(samples) if samples else None
        history[layer].append(ids - ready if missing >= 0 else None)
        if missing == -2:
            _check(ready == 0 and ranked == (255,)*6 and left == (-1.,)*6, ('absent forecast', point))
            forecasts.append(())
            continue
        _check(ready > 0 and (missing < 0 or ready <= ids)
               and max(ranked) < 64 and len(set(ranked)) == 6, ('D forecast', point))
        forecasts.append(ranked)
        # The two tail bits retain their original ranks, even if earlier slots
        # are already mapped. Only direct decisions have timing observations.
        if missing >= 0 and missing & 48 == 48:
            if rejected & 16:
                _check(not ((submitted | rejected) & 32) and left[5] == -1.,
                       ('D sixth evaluated despite fifth rejection', point))
                cascade[layer]['cascade_count'] += 1
                cascade[layer]['cascade_hits'] += ranked[5] in truth
            elif (submitted | rejected) & 32:
                _check(submitted & 16, ('D sixth decided before missing fifth', point))
                # Both candidates use one clock and one window. Rounding to
                # zero or missing samples preclude evidence of strict order.
                if window is not None:
                    _check(left[4] >= left[5], ('D tail time order', point))
        for rank, expert in enumerate(ranked, 1):
            cell = stats[layer, rank]
            cell['predicted'] += 1
            bit = 1 << (rank - 1)
            remaining = left[rank-1]
            decided = bool((submitted | rejected) & bit)
            if not decided or window is None:
                _check(remaining == -1., ('D unsampled or unsubmitted time', point, rank))
            if missing < 0:
                continue
            cell['ingested'] += 1
            if not missing & bit:
                continue
            hit = expert in truth
            cell['valid'] += 1
            cell['hits'] += hit
            cell['no_sample_valid'] += window is None
            parent, child = (layer, rank), (layer, expert, rank)
            for key in (parent, child):
                dn[key] += 1
                dh[key] += hit
            if not decided:
                cell['undecided'] += 1
                continue
            accept = True
            if window is None:
                cell['no_sample'] += 1
            else:
                _check(0 <= remaining <= window, ('D in-lock remaining time', point, rank))
                cell['short'] += remaining < 200000
                if rank >= 5:
                    p_layer = (h[parent] + 32 * policy['priors'][rank - 1]) / (n[parent] + 32)
                    p_expert = (h[child] + 16 * p_layer) / (n[child] + 16)
                    accept = p_expert * min(remaining, 700000) >= 200000
            _check(bool(submitted & bit) == accept, ('D admission decision', point, rank))
            cell['rejected'] += not accept
            cell['passed'] += accept
            cell['started'] += accept
            cell['invalid'] += accept and not hit
    _check(record['native_sha256'] == q7._digest(true_ids) and record['forecast_sha256'] == q7._digest(forecasts),
           'D actual experts or forecast digest')
    _check(list(stats.values()) == record['q7']['by_layer_rank'], 'D per-layer original rank counts')
    count = sum(c['started'] for c in stats.values())
    demand = record['decode_demand_copies']
    _check(count == record['decode_prefetch_copies'] and demand >= 0
           and record['decode_copy_bytes'] == (count + demand) * (7405043712 // 428), 'D physical copies')
    n.update(dn)
    h.update(dh)
    return stats, size


def verify(root, original):
    root, original = Path(root), Path(original)
    audit, base, priors = _reference(original)
    inputs = _files(root, original, base)
    by_rank = {r: Counter() for r in q7._RANKS}
    timed_layers = {5: set(), 6: set()}
    cascade = {layer: dict(layer=layer, cascade_count=0, cascade_hits=0) for layer in q7._LAYERS}

    def replay(*args):
        stats, size = _replay(*args, cascade)
        for (layer, rank), counts in stats.items():
            by_rank[rank].update({k: counts[k] for k in q7._COUNTS})
            if rank >= 5 and counts['started'] + counts['rejected'] > counts['no_sample']:
                timed_layers[rank].add(layer)
        return stats, size

    # Isolate the D audit from the sealed A/B verifier. Reuse its checks of
    # request identity, warmup, timing endpoints, state and output digests.
    context = dict(vars(q7), _arm_files=lambda folder, frozen: inputs, _replay=replay)
    check_requests = FunctionType(q7.verify_arm.__code__, context)
    result = check_requests(root / 'eval/D', priors)
    for key in ('paired_sha256', 'warmup_sha256'):
        _check(result[key] == audit['A'][key] == audit['B'][key], 'D does not match A/B: ' + key)
    result['by_rank'] = [dict(rank=r, **c) for r, c in by_rank.items()]
    for rank, timed in timed_layers.items():
        result[f'rank{rank}_no_timed_decision_layers'] = sorted(set(q7._LAYERS) - timed)
    result['cascade_by_layer'] = list(cascade.values())
    for key in ('cascade_count', 'cascade_hits'):
        result[key] = sum(c[key] for c in cascade.values())
    _check(result['cascade_hits'] <= result['cascade_count'] <=
           min(by_rank[5]['rejected'], by_rank[6]['undecided']), 'D inconsistent exclusions')
    result['rank6_undecided_excluding_cascade'] = by_rank[6]['undecided'] - result['cascade_count']
    return dict(passed=True, D=result, paired_requests=80, q7_admission_ranks=[5, 6],
                q7_reject_sixth_if_fifth_rejected=True,
                reference_measurements={arm: audit[arm]['measurement_sha256'] for arm in ('A','B')},
                original_seal_sha256=_sha(original / 'complete.json'), clock_check=audit['clock_check'])


if __name__ == '__main__':
    import sys
    print(json.dumps(verify(sys.argv[1], sys.argv[2]), indent=2, allow_nan=False))
