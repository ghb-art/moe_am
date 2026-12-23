"""Lossless per-request ledger for 25 forecasts and one resident match per step."""
import gzip
import json

from moe_am import paper1600_system_worker as system
from moe_am.common import atomic_json, read_json, sha_file
from moe_am.paper_wildchat_events import unpack

MATCH_FIELDS = ('candidate', 'candidate_source', 'candidate_publish_seq',
                'legal_publish_cutoff', 'score', 'fallback_reason')
SUMMARY_FIELDS = ('request_id', 'arm', 'mode', 'decode_steps', 'generated_token_ids',
                  'stop_reason', 'native_expert_sha256', 'decode_ms', 'prefill_ms',
                  'text_ready_ms', 'tail_drain_ms', 'request_ms', 'gpu_allocated_bytes',
                  'gpu_reserved_bytes', 'gpu_peak_allocated_bytes', 'gpu_peak_reserved_bytes')


def write_result(folder, index, row, result, *, native_events, budget):
    steps = result['decode_steps']
    times = result.pop('_paper_core_timing')
    predictions, matches = result['prediction_events'], result['resident_matches']
    layers = system._layer_summary(result, times)
    if not (len(predictions) == len(times) == 25 * steps and len(matches) == steps
            and len(native_events) == 26 * steps):
        raise ValueError('Missing measured nonresident forecast, core timing, native route or resident match')
    native = {(e['decode_step'], e['target_layer']): e['native_selected_experts'] for e in native_events}
    forecasts, timings, resident = [], [], []
    for i, (p, t) in enumerate(zip(predictions, times)):
        key = i // 25, 2 + i % 25
        if (p['step'], p['layer']) != key or (t['step'], t['layer']) != key:
            raise ValueError('Nonresident timing and forecast order differs')
        forecasts.append([*key, list(p['ids']), native[key], *[p.get(f) for f in MATCH_FIELDS]])
        timings.append([*key, t['core_ns'], p['enqueued_ns'], p['worker_started_ns'], p['cpu_result_ready_ns']])
    for t, p in enumerate(matches):
        if (p['step'], p['layer']) != (t, 1):
            raise ValueError('Missing or misordered first-layer match')
        resident.append([t, 1, *[p.get(f) for f in MATCH_FIELDS]])
    summary = {k: result[k] for k in SUMMARY_FIELDS}
    summary.update(category=row['category'], document_group=row['document_group'], layers=layers,
                   resident_matches=len(resident), cpu_memory=result['_paper_cpu_memory'],
                   gpu_sample=result['_paper_gpu_sample'], pinned_memory=result['_paper_pinned_memory'],
                   transfer_payload_bytes=17_301_504 * len(result['transfers']),
                   uniform_gate_readiness='unmeasured')
    rel = f'requests/{index:04d}'
    outputs = []
    for name, value in [('real_events.json.gz', dict(request_id=row['id'], category=row['category'],
                                                      match_fields=MATCH_FIELDS, predictions=forecasts,
                                                      resident_matches=resident)),
                        ('prediction_times.json.gz', timings)]:
        blob = gzip.compress(json.dumps(value, separators=(',', ':'), allow_nan=False).encode(), compresslevel=3, mtime=0)
        budget(len(blob) + (1 << 16))
        system._atomic_bytes(folder / rel / name, blob)
        outputs.append(f'{rel}/{name}')
    budget(1 << 16)
    atomic_json(folder / rel / 'summary.json', summary)
    return [*outputs, rel + '/summary.json']


def check_request(old_folder, directory):
    rid, category, reference = unpack((old_folder / 'predictions.pwc').read_bytes())
    with gzip.open(directory / 'real_events.json.gz', 'rt', encoding='utf-8') as stream:
        actual = json.load(stream)
    if (rid != actual['request_id'] or category != actual['category'] or
            list(MATCH_FIELDS) != actual['match_fields']):
        raise ValueError(f'Request identity or ledger version changed at {directory}')
    first, other = [], []
    main = [0, 0, 0]
    for event in reference:
        step, layer = event['decode_step'], event['target_layer']
        match = [event[f] for f in MATCH_FIELDS]
        if layer == 1:
            first.append([step, layer, *match])
        else:
            other.append([step, layer, event['predicted_experts'], event['native_selected_experts'], *match])
            if step:
                main[0] += len(set(event['predicted_experts']) & set(event['native_selected_experts']))
                main[1] += event['exact_match']
                main[2] += 1
    for expected, key in ((first, 'resident_matches'), (other, 'predictions')):
        if expected != actual[key]:
            for i, (a, b) in enumerate(zip(expected, actual[key])):
                if a != b:
                    raise ValueError(f'{rid} {key} event {i}: old={a}, new={b}')
            raise ValueError(f'{rid} missing or extra {key}')
    return len(other), len(first), main
