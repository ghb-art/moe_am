"""Read-only, standard-library audit of the three Q7 streams, independent of the engine.

Run with python3 -B -m moe_am.q7_verify RESULT_ROOT. Only reads this experiment.
The archive records in-lock remaining time, not a second timestamp of the lock
acquisition. Recover the window from preceding rows and check the stored
remaining time and decision. The cache snapshot itself is the observed mask.
"""
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median
from struct import Struct
import unicodedata
import zlib


_RECORD = Struct('<qqbBB6B6B6d')
_LAYERS = range(1, 27)
_RANKS = range(1, 7)
_GROUPS = (0, 3, 6, 9, 12, 15, 18, 22, 26)
_COUNTS = ('predicted', 'ingested', 'valid', 'hits', 'passed', 'rejected',
           'no_sample', 'short', 'started', 'invalid', 'undecided', 'no_sample_valid')
_PAIRED = ('id', 'generated_ids', 'stop_reason', 'native_sha256', 'forecast_sha256',
           'prompt_routes_sha256')


def _check(ok, detail):
    if not ok:
        raise ValueError(f'Q7 audit failed: {detail}')


def _read(file):
    return json.loads(file.read_bytes())


def _sha(file):
    return sha256(file.read_bytes()).hexdigest()


def _digest(value, compact=False):
    body = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(',', ':') if compact else None)
    return sha256(body.encode()).hexdigest()


def _inputs(root, name):
    path = root / 'inputs' / (name + '.jsonl')
    rows = [json.loads(s) for s in path.read_bytes().splitlines()]
    index = _read(root / 'inputs/isolation.json')
    info = index['streams'][name]
    ids = [r['id'] for r in rows]
    _check(index['passed'] and index['independent'] and info['sha256'] == _sha(path)
           and info['request_ids'] == ids and len(set(ids)) == len(rows) == 80
           and sorted(Counter(r['category'] for r in rows).values()) == [10] * 8
           and info['revision'] == '264a684493dd7740541fa23a5310580a86b6f609', name)
    for row in rows:
        text = row['prompt']
        norm = ' '.join(unicodedata.normalize('NFKC', text).casefold().split())
        _check(0 < len(row['input_ids']) <= 512 and not row['truncated']
               and row['input_ids_sha256'] == _digest(row['input_ids'], compact=True)
               and row['text_sha256'] == sha256(text.encode()).hexdigest()
               and row['normalized_text_sha256'] == sha256(norm.encode()).hexdigest(),
               f"{name} input {row['id']}")
    return rows


def _arm_files(folder, priors):
    phase, arm = folder.parent.name, folder.name
    root = folder.parents[1]
    _check((phase, arm) in (('calibration', 'off'), ('eval', 'A'), ('eval', 'B')), folder)
    cfg = _read(folder / 'config.json')
    if arm != 'off' and priors is None:
        priors = [row['p0'] for row in _read(root / 'prior.json')['ranks']]
    if priors is not None:
        priors = list(priors)
    _check((priors is None) if arm == 'off' else
           len(priors) == 6 and all(0 <= p <= 1 for p in priors), 'rank priors')
    name = 'validation80' if arm == 'off' else 'evaluation80'
    rows = _inputs(root, name)
    ids = [r['id'] for r in rows]
    input_file = root / 'inputs' / (name + '.jsonl')
    policy = dict(enabled=arm == 'B', priors=priors, layer_strength=32, expert_strength=16,
                  threshold_ns=200000, copy_ns=700000, history_steps=3)
    expected = dict(q7_phase=phase, q7_arm=arm, q7_ranks=list(_RANKS),
                    q7_gate_cutoff='real Gate entry', rank6_score=policy, rank6_fallback_top5=[],
                    rank6_layers=list(_LAYERS), caps=[6]*26, top_k=6, requests=80, request_ids=ids,
                    input_sha256=_sha(input_file), order_sha256=_digest(ids, compact=True),
                    model_revision='604d5664dddd88a0433dbae533b7fe9472482de0', family='deepseek',
                    gpu_sample_bytes=13000000000, expert_slots=428, expert_slot_bytes=7405043712,
                    layer_slots={str(i): 17 if i <= 12 else 16 for i in _LAYERS},
                    coarse_records=384, fine_records=64, scale=1., prefill_arm='B', rolling_demand=3,
                    prefill_speculation_cap=0, prefill_samples=0, max_new_tokens=65,
                    token_local_weights=False, predict_enabled=True, history_enabled=True,
                    probability_eviction=True, timing_nodes=5, timing_probes=False,
                    prefetch_priority='probability / remaining physical layers',
                    groups=[dict(source=i, targets=list(range(i+1, j+1))) for i, j in zip(_GROUPS, _GROUPS[1:])])
    for key, value in expected.items():
        _check(cfg[key] == value, f'{arm}: {key}')
    for file in ('q7_launch.py', 'q7_admission.py', 'q7_policy.py', 'q7_native.py'):
        _check(_sha(root / 'code' / file) == cfg['queue_sources'][file], f'code/{file}')
    for file in (input_file, root / 'inputs/isolation.json', *([root / 'prior.json'] if arm != 'off' else [])):
        # Relative suffixes keep the archive portable. Never dereference an external path.
        suffix = '/' + str(file.relative_to(root))
        _check([v for k, v in cfg['reference_files'].items() if k.endswith(suffix)] == [_sha(file)], suffix)
    path = folder / 'measurement.json'
    proof = _read(path)
    nonce = Path(proof['attempt']).name
    prefix = Path('attempts') / nonce
    attempt = folder / prefix
    stage = f'prefill-{phase}-{arm}'
    _check(nonce not in ('', '.', '..') and proof['passed'] is True and proof['requests'] == 80
           and proof['binding'] == _digest(cfg) and proof['segments'] == [nonce]
           and proof['arm'] == arm and proof['stage'] == stage
           and proof['policy'] == 'timing' and proof['round'] == 0
           and 0 < proof['peak_sample_bytes'] <= cfg['gpu_sample_bytes']
           and _read(attempt / 'sample_peak.json')['peak_sample_bytes'] == proof['peak_sample_bytes'],
           f'{arm} measurement')
    owner = root / 'owners' / (stage + '.json')
    _check(not (attempt/'user_pause.json').exists(), stage + ' interrupted stream')
    _check(owner.is_file() and _read(owner)['gpu'] and _read(owner)['sha256'] == _sha(path),
           stage + ' released GPU owner receipt')
    requests = {f'{i:04d}.json' for i in range(80)}
    files = {str(prefix / 'requests' / n) for n in requests}
    files.update(str(prefix / n) for n in ('setup.json', 'sample_peak.json', 'smoke.json'))
    _check(set(proof['files']) == files
           and {p.name for p in (attempt / 'requests').glob('*.json')} == requests
           and {p.name for p in (attempt / 'events').glob('*.z')} == {f'{i:04d}.z' for i in range(80)},
           stage + ' file set')
    for filename in files:
        _check(_sha(folder / filename) == proof['files'][filename], filename)
    return rows, attempt, proof, policy


def _replay(record, packed, policy, n, h):
    """n and h accumulate completed requests only. No policy code is imported."""
    steps = record['decode_steps']
    _check(sha256(packed).hexdigest() == record['receipt_sha256'], 'event hash')
    decoder = zlib.decompressobj()
    size = steps * 26 * _RECORD.size
    raw = decoder.decompress(packed, size + 1)
    _check(decoder.eof and len(raw) == size and not decoder.unused_data, 'compressed event size')
    history = {l: deque(maxlen=3) for l in _LAYERS}
    stats = {(l, r): dict(layer=l, rank=r, **dict.fromkeys(_COUNTS, 0)) for l in _LAYERS for r in _RANKS}
    native, forecasts = [[] for _ in range(steps)], []
    next_n, next_h = Counter(), Counter()
    prev_id_time = 0
    for number, row in enumerate(_RECORD.iter_unpack(raw)):
        step, layer = divmod(number, 26)
        layer += 1
        ready, ids, missing, sent, rejected = row[:5]
        ranked, truth, remaining = row[5:11], row[11:17], row[17:]
        point = (step, layer)
        _check(-2 <= missing <= 63 and not (sent & rejected)
               and not ((sent | rejected) & ~max(0, missing)), ('masks', point))
        _check(ids >= prev_id_time and ids > 0 and len(set(truth)) == 6 and max(truth) < 64,
               ('real IDs', point))
        prev_id_time = ids
        native[step].append(truth)
        samples = [v for v in history[layer] if v is not None]
        window = median(samples) if samples else None
        history[layer].append(ids - ready if missing >= 0 else None)
        if missing == -2:
            _check(ready == 0 and ranked == (255,)*6 and remaining == (-1.,)*6, ('no prediction', point))
            forecasts.append(())
            continue
        _check(ready > 0 and (missing == -1 or ready <= ids)
               and len(set(ranked)) == 6 and max(ranked) < 64, ('forecast', point))
        forecasts.append(ranked)
        actual = set(truth)
        for r, e in enumerate(ranked, 1):
            cell = stats[layer, r]
            cell['predicted'] += 1
            bit, time_left = 1 << (r - 1), remaining[r - 1]
            decided = bool((sent | rejected) & bit)
            if not decided or window is None:
                _check(time_left == -1., ('unexpected remaining time', point, r))
            if missing < 0:
                continue
            cell['ingested'] += 1
            if not missing & bit:
                continue
            hit = e in actual
            cell['valid'] += 1
            cell['hits'] += hit
            cell['no_sample_valid'] += window is None
            parent, expert = (layer, r), (layer, e, r)
            for key in (parent, expert):
                next_n[key] += 1
                if hit:
                    next_h[key] += 1
            if not decided:
                cell['undecided'] += 1
                continue
            submitted = bool(sent & bit)
            permit = True
            if window is None:
                cell['no_sample'] += 1
            else:
                _check(0 <= time_left <= window, ('remaining time', point, r))
                cell['short'] += time_left < 200000
                if policy['enabled']:
                    p_layer = (h[parent] + 32 * policy['priors'][r-1]) / (n[parent] + 32)
                    p_expert = (h[expert] + 16 * p_layer) / (n[expert] + 16)
                    permit = (p_expert * min(time_left, 700000) >= 200000)
            _check(submitted == permit, ('threshold decision', point, r))
            cell['passed'] += submitted
            cell['started'] += submitted
            cell['invalid'] += submitted and not hit
            cell['rejected'] += not submitted
    _check(record['native_sha256'] == _digest(native) and record['forecast_sha256'] == _digest(forecasts),
           'native routes or predicted ranks')
    _check(list(stats.values()) == record['q7']['by_layer_rank'], 'per-layer and per-rank counts')
    actual_copies = sum(c['started'] for c in stats.values())
    demand = record['decode_demand_copies']
    _check(actual_copies == record['decode_prefetch_copies'] and demand >= 0
           and record['decode_copy_bytes'] == (demand + actual_copies) * (7405043712 // 428),
           'physical copies')
    n.update(next_n)
    h.update(next_h)
    return stats, len(raw)


def verify_arm(folder, priors=None):
    """Recompute every layer/rank cell and frozen request boundary for one completed stream."""
    folder = Path(folder)
    rows, attempt, proof, policy = _arm_files(folder, priors)
    totals, by_rank, by_layer = Counter(), defaultdict(Counter), defaultdict(Counter)
    n, h = Counter(), Counter()
    pairing = []
    for i, row in enumerate(rows):
        rec = _read(attempt / 'requests' / f'{i:04d}.json')
        steps = rec['decode_steps']
        _check(rec['index'] == i and rec['id'] == row['id'] and rec['category'] == row['category']
               and rec['source_input_sha256'] == row['input_ids_sha256']
               and rec['attempt'] == attempt.name and rec['binding'] == proof['binding']
               and rec['q7']['completed_requests'] == i + 1, f'input or state continuity at {i}')
        _check(0 <= steps <= 64 and steps + 1 == len(rec['generated_ids'])
               and rec['forecast_events'] == 26 * steps and rec['stop_reason']
               and 0 <= rec['on_time_forecasts'] <= rec['forecast_events'], f'generation at {i}')
        span = rec['token_span_ns']
        _check(all(isfinite(rec[k]) and rec[k] >= 0 for k in ('prefill_ms', 'ttft_ms', 'decode_ms',
                    'request_ms', 'drain_ms', 'input_to_last_ms', 'token_span_ns', 'ttft_ns'))
               and rec['ttft_ms'] == rec['ttft_ns'] / 1e6
               and rec['input_to_last_ms'] >= rec['generate_to_last_ms'] == (rec['ttft_ns'] + span)/1e6
               and (rec['tpot_ms'] == span/steps/1e6 if steps else rec['tpot_ms'] is None and span == 0),
               f'CPU endpoints at {i}')
        packed = (attempt / 'events' / f'{i:04d}.z').read_bytes()
        try:
            stats, size = _replay(rec, packed, policy, n, h)
        except (ValueError, zlib.error) as exc:
            raise ValueError(f'{folder.name} request {i}: {exc}') from exc
        for (layer, rank), counts in stats.items():
            values = {key: counts[key] for key in _COUNTS}
            totals.update(values)
            by_rank[rank].update(values)
            by_layer[layer].update(values)
        totals.update(dict(steps=steps, generated_tokens=steps+1, event_bytes=len(packed),
                           uncompressed_bytes=size, demand=rec['decode_demand_copies']))
        pairing.append([rec[key] for key in _PAIRED])
    smoke = _read(attempt / 'smoke.json')
    _check([s['id'] for s in smoke] == [rows[i]['id'] for i in (0,40)], 'warmup requests')
    smoke_pair = [[s[k] for k in (*_PAIRED, 'prefill_gate_sha256', 'prefill_moe_sha256')] for s in smoke]
    _check(totals['predicted'] <= totals['steps'] * 156
           and totals['valid'] == totals['started'] + totals['rejected'] + totals['undecided']
           and all(by_rank[r]['valid'] > 0 for r in _RANKS), 'all-rank coverage')
    ranks = [dict(rank=r, N=c['valid'], H=c['hits'], p0=c['hits']/c['valid'])
             for r, c in sorted(by_rank.items())]
    return dict(passed=True, requests=80, segments=1, arm=proof['arm'], peak_sample_bytes=proof['peak_sample_bytes'],
                totals=dict(totals), ranks=ranks, checked_layer_rank_cells=len(rows)*156,
                no_timed_decision_layers=[l for l,c in by_layer.items()
                                          if c['passed']+c['rejected']==c['no_sample']],
                paired_sha256=_digest(pairing), warmup_sha256=_digest(smoke_pair),
                measurement_sha256=_sha(folder / 'measurement.json'))


def verify(root):
    root = Path(root)
    off = verify_arm(root / 'calibration/off')
    frozen = _read(root / 'prior.json')
    _check(frozen['ranks'] == off['ranks'] and frozen['calibration_sha256'] == off['measurement_sha256']
           and frozen['input_sha256'] == _sha(root / 'inputs/validation80.jsonl'), 'frozen priors')
    priors = [r['p0'] for r in off['ranks']]
    rows = _inputs(root, 'validation80') + _inputs(root, 'evaluation80')
    isolation = _read(root / 'inputs/isolation.json')['evaluation80_vs_all_excluded']
    _check(isolation['passed'] and not any(isolation['collisions'].values())
           and isolation['near_duplicates'] == 0, 'exclusion receipt')
    for field in ('id', 'document_group', 'input_ids_sha256', 'normalized_text_sha256', 'text_sha256'):
        _check(len({row[field] for row in rows}) == 160, 'overlap: '+field)
    control = _read(root / 'eval/A/config.json')
    control['q7_arm'] = 'B'
    control['rank6_score']['enabled'] = True
    _check(control == _read(root / 'eval/B/config.json'), 'non-admission configuration difference')
    a, b = [verify_arm(root / 'eval' / arm, priors) for arm in ('A', 'B')]
    for key in ('paired_sha256', 'warmup_sha256'):
        _check(a[key] == b[key], 'generated tokens, routes or forecast mismatch: '+key)
    return dict(passed=True, calibration=off, A=a, B=b, verified_requests=240, paired_requests=80,
                config_differences=['q7_arm', 'rank6_score.enabled'],
                clock_check='Reconstructed three-step median and checked in-lock remaining time bounds '
                            'and threshold. No separate submission timestamp in the event format.')


if __name__ == '__main__':
    import sys
    print(json.dumps(verify(sys.argv[1]), indent=2, allow_nan=False))
