"""Independent, read-only audit for Q7 arm C. No inference or GPU dependencies.

Usage: python3 -B code/q7_r6_verify.py RESULT_ROOT ORIGINAL_Q7_ROOT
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
else:
    import q7_verify as q7

_check, _read, _sha = q7._check, q7._read, q7._sha


def _reference(original):
    """Read the small authenticated Q7 reference files only, not its raw traces."""
    seal = _read(original / 'complete.json')
    _check(seal['passed'] and seal['requests'] == 240 and seal['independent_evaluation'],
           'Original Q7 experiment incomplete')
    paths = ['report/verification.json', 'inputs/isolation.json', 'inputs/evaluation80.jsonl',
             'prior.json', 'eval/A/config.json', 'eval/B/config.json',
             'eval/A/measurement.json', 'eval/B/measurement.json']
    for name in paths:
        _check(seal['files'][name] == _sha(original / name), 'Q7 reference changed: ' + name)
    _check(_sha(Path(q7.__file__)) == seal['files']['code/q7_verify.py'], 'Original verifier changed')
    audit = _read(original / 'report/verification.json')
    _check(audit['passed'] and audit['paired_requests'] == 80
           and seal['prior'] == _read(original / 'prior.json')['ranks'] == audit['calibration']['ranks'],
           'Q7 pair audit or frozen priors')
    cfg = _read(original / 'eval/B/config.json')
    a = _read(original / 'eval/A/config.json')
    for arm, ref in (('A', a), ('B', cfg)):
        _check(audit[arm]['passed'] and audit[arm]['requests'] == 80
               and audit[arm]['measurement_sha256'] == seal['files'][f'eval/{arm}/measurement.json']
               and _read(original / f'eval/{arm}/measurement.json')['binding'] == q7._digest(ref),
               'Q7 reference binding ' + arm)
    a['q7_arm'] = 'B'
    a['rank6_score']['enabled'] = True
    priors = [r['p0'] for r in seal['prior']]
    expected = dict(enabled=True, layer_strength=32, expert_strength=16, history_steps=3,
                    threshold_ns=200000, copy_ns=700000, priors=priors)
    _check(a == cfg and cfg['rank6_score'] == expected and cfg['q7_ranks'] == list(range(1, 7))
           and cfg['caps'] == [6]*26 and cfg['rank6_layers'] == list(range(1, 27))
           and not cfg['rank6_fallback_top5'] and cfg['input_sha256'] == seal['files']['inputs/evaluation80.jsonl'],
           'Q7 original configuration')
    return audit, cfg, priors


def _files(root, original, base):
    """Validate a single released C attempt, excluding partial or revoked attempts."""
    folder = root / 'eval/C'
    cfg = _read(folder / 'config.json')
    expected = dict(base, q7_arm='C', q7_admission_ranks=[6],
                    queue_sources=dict(base['queue_sources'], **{'q7_rank6.py': _sha(root / 'code/q7_rank6.py')}))
    _check(cfg == expected, 'C changed a setting beyond rank-six admission')
    rows = q7._inputs(original, 'evaluation80')
    _check(cfg['request_ids'] == [r['id'] for r in rows], 'C input order')
    path = folder / 'measurement.json'
    proof = _read(path)
    nonce = Path(proof['attempt']).name
    prefix = Path('attempts') / nonce
    attempt = folder / prefix
    owner = _read(root / 'owners/prefill-eval-C.json')
    _check(nonce not in ('', '.', '..') and proof['passed'] is True and proof['requests'] == 80
           and proof['binding'] == q7._digest(cfg) and proof['segments'] == [nonce]
           and proof['arm'] == 'C' and proof['stage'] == 'prefill-eval-C'
           and proof['policy'] == 'timing' and proof['round'] == 0
           and 0 < proof['peak_sample_bytes'] <= cfg['gpu_sample_bytes']
           and _read(attempt / 'sample_peak.json')['peak_sample_bytes'] == proof['peak_sample_bytes']
           and owner['gpu'] and owner['sha256'] == _sha(path) and not (attempt / 'user_pause.json').exists(),
           'C measurement, release or stream continuity')
    names = {f'{i:04d}.json' for i in range(80)}
    files = {str(prefix / 'requests' / n) for n in names}
    files.update(str(prefix / n) for n in ('setup.json', 'sample_peak.json', 'smoke.json'))
    _check(set(proof['files']) == files
           and {f.name for f in (attempt / 'requests').glob('*.json')} == names
           and {f.name for f in (attempt / 'events').glob('*.z')} == {f'{i:04d}.z' for i in range(80)},
           'C request/event file set')
    for name in files:
        _check(proof['files'][name] == _sha(folder / name), name)
    return rows, attempt, proof, cfg['rank6_score']


def _replay(record, packed, policy, n, h):
    """Independently reconstruct the decision masks, preserving original rank."""
    steps = record['decode_steps']
    _check(sha256(packed).hexdigest() == record['receipt_sha256'], 'C event hash')
    size = steps * 26 * q7._RECORD.size
    decoder = zlib.decompressobj()
    data = decoder.decompress(packed, size + 1)
    _check(decoder.eof and len(data) == size and not decoder.unused_data, 'C event stream length')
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
        _check(-2 <= missing < 64 and rejected in (0, 32) and not (submitted & rejected)
               and not ((submitted | rejected) & ~max(0, missing)), ('C masks', point))
        _check(ids > 0 and ids >= previous and max(truth) < 64 and len(set(truth)) == 6,
               ('C actual IDs', point))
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
               and max(ranked) < 64 and len(set(ranked)) == 6, ('C forecast', point))
        forecasts.append(ranked)
        for rank, expert in enumerate(ranked, 1):
            cell = stats[layer, rank]
            cell['predicted'] += 1
            bit = 1 << (rank - 1)
            remaining = left[rank-1]
            decided = bool((submitted | rejected) & bit)
            if not decided or window is None:
                _check(remaining == -1., ('C unsampled or unsubmitted time', point, rank))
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
                _check(0 <= remaining <= window, ('C in-lock remaining time', point, rank))
                cell['short'] += remaining < 200000
                if rank == 6:
                    p_layer = (h[parent] + 32 * policy['priors'][5]) / (n[parent] + 32)
                    p_expert = (h[child] + 16 * p_layer) / (n[child] + 16)
                    accept = p_expert * min(remaining, 700000) >= 200000
            _check(bool(submitted & bit) == accept, ('C admission decision', point, rank))
            cell['rejected'] += not accept
            cell['passed'] += accept
            cell['started'] += accept
            cell['invalid'] += accept and not hit
    _check(record['native_sha256'] == q7._digest(true_ids) and record['forecast_sha256'] == q7._digest(forecasts),
           'C actual experts or forecast digest')
    _check(list(stats.values()) == record['q7']['by_layer_rank'], 'C per-layer original rank counts')
    count = sum(c['started'] for c in stats.values())
    demand = record['decode_demand_copies']
    _check(count == record['decode_prefetch_copies'] and demand >= 0
           and record['decode_copy_bytes'] == (count + demand) * (7405043712 // 428), 'C physical copies')
    n.update(dn)
    h.update(dh)
    return stats, size


def verify(root, original):
    root, original = Path(root), Path(original)
    audit, base, priors = _reference(original)
    inputs = _files(root, original, base)
    by_rank = {r: Counter() for r in q7._RANKS}
    timed_layers = set()

    def replay(*args):
        stats, size = _replay(*args)
        for (layer, rank), counts in stats.items():
            by_rank[rank].update({k: counts[k] for k in q7._COUNTS})
            if rank == 6 and counts['started'] + counts['rejected'] > counts['no_sample']:
                timed_layers.add(layer)
        return stats, size

    # Use the sealed Q7 request/timing, warmup and pair-digest checks unchanged.
    # Local globals avoid mutating the verifier used for the original A/B audit.
    context = dict(vars(q7), _arm_files=lambda folder, frozen: inputs, _replay=replay)
    check_requests = FunctionType(q7.verify_arm.__code__, context)
    result = check_requests(root / 'eval/C', priors)
    for key in ('paired_sha256', 'warmup_sha256'):
        _check(result[key] == audit['A'][key] == audit['B'][key], 'C does not match A/B: ' + key)
    result['by_rank'] = [dict(rank=r, **c) for r, c in by_rank.items()]
    result['rank6_no_timed_decision_layers'] = sorted(set(q7._LAYERS) - timed_layers)
    return dict(passed=True, C=result, paired_requests=80, q7_admission_ranks=[6],
                reference_measurements={arm: audit[arm]['measurement_sha256'] for arm in ('A','B')},
                original_seal_sha256=_sha(original / 'complete.json'), clock_check=audit['clock_check'])


if __name__ == '__main__':
    import sys
    print(json.dumps(verify(sys.argv[1], sys.argv[2]), indent=2, allow_nan=False))
