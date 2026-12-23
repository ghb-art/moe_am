"""Causal CPU replay of two-, three- and four-layer paired retrieval.

This is a new-core equivalence check for D2 and new quality measurement for
D3/D4. It references existing native model trajectories read-only. No model
forward, CUDA operation or compilation is performed by this module.
"""
from pathlib import Path
import collections
import csv
import gzip
import io
import json
import math
import random
import statistics
import time

from .common import atomic_json, check_lease, digest, now, read_json, sha_file

REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
REFERENCE = Path('/opt/moe/data/results/deepseek_prefetch_twohop_full_v1/quality')
LEADS = (2, 3, 4)
TARGETS = tuple(range(2, 27))
SCOPES = ('main', 'cold_start', 'all')
FIELDS = ('recall_at_6', 'exact_match', 'fallback_rate') + tuple(
    name for k in (3, 4, 6) for name in
    (f'selected_top{k}_precision', f'selected_top{k}_recall_at_6',
     f'selected_top{k}_all_correct'))


def require(value, message):
    if not value:
        raise ValueError(message)


def quality_metrics(ranked, truth, fallback):
    for ids in (ranked, truth):
        require(len(ids) == len(set(ids)) == 6 and
                all(type(i) is int and 0 <= i < 64 for i in ids), 'Expected six distinct expert IDs')
    correct = set(truth)
    result = dict(recall_at_6=len(set(ranked) & correct)/6,
                  exact_match=float(set(ranked) == correct),
                  fallback_rate=float(fallback is not None))
    for k in (3, 4, 6):
        hits = len(set(ranked[:k]) & correct)
        result.update({f'selected_top{k}_precision': hits/k,
                       f'selected_top{k}_recall_at_6': hits/6,
                       f'selected_top{k}_all_correct': float(hits == k)})
    return result


def replay_token(request, current, step):
    """Evaluator-owned arrays reveal only the fields legal at each packet.

    Consumers must exhaust this generator, including final real-history
    maintenance. No current-token target truth is passed to advance().
    """
    request.begin_token(step)
    request.reveal('e', 0, current['embeddings'][step])
    request.reveal('a', 0, current['a'][step, 0])
    yield from request.advance(1, current['embeddings'][step]+current['a'][step, 0])
    for packet in range(2, 27):
        request.reveal('ffn', packet-2, current['ffn'][step, packet-2])
        request.reveal('a', packet-1, current['a'][step, packet-1])
        yield from request.advance(packet, current['router_residual'][step, packet-2])
    request.reveal('ffn', 25, current['ffn'][step, 25])
    request.reveal('a', 26, current['a'][step, 26])
    request.finish_token()


def validate_event(event, request_id, step, target, lead):
    from .prefetch_multihop_core import source_for
    require(event['request_id'] == request_id and event['decode_step'] == step
            and event['target_layer'] == target and event['max_lead'] == lead,
            'Duplicate, missing or out-of-order prediction identity')
    source = source_for(target, lead)
    require(event['source_layer'] == source and event['distance'] == target-source,
            'Prediction uses the wrong source or lookahead')
    quality_metrics(event['predicted_experts'], event['truth_ids'], event['fallback_reason'])
    require(isinstance(event['predicted_state_sha256'], str)
            and len(event['predicted_state_sha256']) == 64, 'Missing BF16 prediction-state SHA')
    require(event['scope'] == ('cold_start' if step == 0 else 'main'), 'Wrong cold-start scope')


def compare_d2(event, reference):
    fields = ('request_id', 'decode_step', 'target_layer', 'candidate', 'fallback_reason',
              'intermediate_candidate', 'intermediate_fallback_reason',
              'predicted_experts', 'truth_ids', 'predicted_state_sha256')
    require(all(event[k] == reference[k] for k in fields),
            'New D2 core differs from the frozen candidate/fallback/ranked6/BF16 state/native label ledger')


def validate_history_candidates(event, records):
    """Audit each actual hop against independent identity/causal metadata."""
    rid, step = event['request_id'], event['decode_step']
    path = event['hops']
    require(bool(path) and path[-1]['layer'] == event['target_layer']
            and all(event['source_layer'] < h['layer'] <= event['target_layer'] for h in path)
            and [h['layer'] for h in path] == sorted({h['layer'] for h in path}),
            'Invalid or duplicated retrieval-hop path')
    require(path[-1]['candidate'] == event['candidate']
            and path[-1]['fallback_reason'] == event['fallback_reason'],
            'Final retrieval hop differs from delivered prediction')
    require(len(event['hop_state_sha256']) == len(path) and
            all(isinstance(h, str) and len(h) == 64 for h in event['hop_state_sha256']),
            'Incomplete intermediate BF16 state audit')
    for hop in path:
        candidate = hop['candidate']
        require(type(hop['matched']) is bool, 'Missing actual-query versus route-only marker')
        if not hop['matched']:
            require(hop is path[-1] and candidate is None and hop['fallback_reason'] is not None,
                    'Synthetic fallback was counted as an actual historical query')
        if candidate is None:
            require(hop['fallback_reason'] is not None, 'No candidate without a fallback reason')
            continue
        require(set(candidate) == {'request_id', 'decode_step'}, 'Invalid historical candidate coordinate')
        other, u = candidate['request_id'], candidate['decode_step']
        require(other in records and type(u) is int and 1 <= u < records[other]['n_decode'],
                'Historical value has an invalid or first-token endpoint')
        if other == rid:
            require(u < step, 'Online candidate uses the current or future token')
        else:
            require(records[other]['document_group'] != records[rid]['document_group'],
                    'Offline candidate violates document-group isolation')


def _event_writer(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = path.open('wb')
    compressed = gzip.GzipFile(filename='', fileobj=raw, mode='wb', compresslevel=6, mtime=0)
    return raw, io.TextIOWrapper(compressed, encoding='utf-8')


def _write_csv(path, rows):
    require(bool(rows), 'Missing CSV rows: '+str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _add_bucket(buckets, step, target, metrics):
    for scope in (('cold_start', 'all') if step == 0 else ('main', 'all')):
        row = buckets.setdefault((scope, target), dict(events=0, **dict.fromkeys(FIELDS, 0.0)))
        row['events'] += 1
        for name in FIELDS:
            row[name] += metrics[name]


def _request_layers(buckets, rid, lead):
    rows = []
    for (scope, target), value in sorted(buckets.items()):
        count = value['events']
        rows.append(dict(request_id=rid, max_lead=lead, scope=scope, target_layer=target,
                         events=count, **{name: value[name]/count for name in FIELDS}))
    validate_request_layers(rows, rid, lead)
    return rows


def validate_request_layers(rows, rid, lead):
    expected = {(scope, layer, count) for scope, count in
                (('main', 63), ('cold_start', 1), ('all', 64)) for layer in TARGETS}
    require(len(rows) == 75 and {(r['scope'], r['target_layer'], r['events']) for r in rows} == expected
            and all(r['request_id'] == rid and r['max_lead'] == lead for r in rows),
            'Request summary does not cover every layer and valid decode scope')
    require(all(math.isfinite(r[name]) and 0 <= r[name] <= 1 for r in rows for name in FIELDS),
            'Invalid request quality statistic')


def _request_values(rows, lead, scope, layers):
    selected = [r for r in rows if r['max_lead'] == lead and r['scope'] == scope
                and r['target_layer'] in layers]
    ids = sorted({r['request_id'] for r in selected})
    require(len(ids) == 50 and len(selected) == 50*len(layers), 'Missing quality panel requests/layers')
    return {rid: {name: statistics.mean(r[name] for r in selected if r['request_id'] == rid)
                  for name in FIELDS} for rid in ids}


def bootstrap_panel(values, *, seed=17, repeats=2000):
    ids = sorted(values)
    require(bool(ids) and all(set(v) == set(FIELDS) for v in values.values()),
            'Bootstrap requires complete request-level metrics')
    rng = random.Random(seed)
    draws = [[rng.randrange(len(ids)) for _ in ids] for _ in range(repeats)]
    result = {}
    for name in FIELDS:
        numbers = [values[rid][name] for rid in ids]
        boot = sorted(math.fsum(numbers[i] for i in draw)/len(ids) for draw in draws)
        result[name] = statistics.mean(numbers)
        result[name+'_95ci'] = [boot[int(.025*repeats)-1], boot[int(.975*repeats)-1]]
    return result


def _summaries(rows):
    panels, paired, request_rows, layer_rows = {}, [], [], []
    ranges = {'all_layers': TARGETS, 'common_layers4_26': tuple(range(4, 27))}
    for lead in LEADS:
        own = {}
        for scope in SCOPES:
            for label, layers in ranges.items():
                values = _request_values(rows, lead, scope, layers)
                own[scope+'_'+label] = dict(max_lead=lead, scope=scope, target_layers=list(layers),
                    requests=50, events=(1 if scope == 'cold_start' else 63 if scope == 'main' else 64)*50*len(layers),
                    weighting='within-request target-layer equal, then request equal',
                    bootstrap_seed=17, bootstrap_repeats=2000, **bootstrap_panel(values))
                if label == 'all_layers':
                    request_rows.extend(dict(request_id=rid, max_lead=lead, scope=scope,
                        target_layers=len(layers), **value) for rid, value in values.items())
            for layer in TARGETS:
                part = [r for r in rows if r['max_lead'] == lead and r['scope'] == scope
                        and r['target_layer'] == layer]
                require(len(part) == 50, 'Missing per-layer requests')
                layer_rows.append(dict(max_lead=lead, scope=scope, target_layer=layer, requests=50,
                    events=sum(r['events'] for r in part),
                    **{name: statistics.mean(r[name] for r in part) for name in FIELDS}))
        panels[str(lead)] = own
    for scope in SCOPES:
        for label, layers in ranges.items():
            for candidate, reference in ((3, 2), (4, 2), (4, 3)):
                a, b = (_request_values(rows, lead, scope, layers) for lead in (candidate, reference))
                values = {rid: {name: a[rid][name]-b[rid][name] for name in FIELDS} for rid in a}
                stats = bootstrap_panel(values)
                for name in FIELDS:
                    paired.append(dict(candidate_lead=candidate, reference_lead=reference,
                        scope=scope, layer_range=label, metric=name, difference=stats[name],
                        low=stats[name+'_95ci'][0], high=stats[name+'_95ci'][1], requests=50,
                        bootstrap_repeats=2000, seed=17))
    return panels, paired, request_rows, layer_rows


def _frozen_references(records):
    summary_path = REFERENCE/'summary.json'
    summary = read_json(summary_path)
    require(summary['passed'] and summary['events'] == 80000 and
            summary['full_top6_set_checks'] == summary['state_sha_checks'] == 80000,
            'Frozen D2 quality reference incomplete')
    seal_path = REFERENCE.parent/'final_complete.json'
    verify_path = REFERENCE.parent/'independent_verification.json'
    seal, verification = read_json(seal_path), read_json(verify_path)
    require(seal['passed'] and seal['science_complete']
            and seal['verification_sha256'] == sha_file(verify_path)
            and verification['passed']
            and verification['inputs'][str(summary_path)] == sha_file(summary_path)
            and summary['config_sha256'] == sha_file(REFERENCE/'config.json'),
            'Old D2 quality is not bound to its completed scientific seal')
    inputs = {str(summary_path): sha_file(summary_path), str(seal_path): sha_file(seal_path),
              str(verify_path): sha_file(verify_path),
              str(REFERENCE/'config.json'): sha_file(REFERENCE/'config.json')}
    ledgers = {}
    for record in records:
        rid = record['id']
        marker = REFERENCE/'requests'/(rid.replace(':', '_')+'.json')
        require(sha_file(marker) == summary['request_receipts'][rid], 'Frozen D2 request receipt differs')
        receipt = read_json(marker)
        event_path = REFERENCE/'events'/(rid.replace(':', '_')+'.jsonl.gz')
        require(receipt['passed'] and receipt['events'] == 1600 and receipt['request_id'] == rid
                and receipt['events_sha256'] == sha_file(event_path), 'Frozen D2 event ledger differs')
        ledgers[rid] = event_path
        inputs.update({str(marker): sha_file(marker), str(event_path): sha_file(event_path),
                       record['trace_file']: record['trace_sha256'],
                       record['sidecar_file']: sha_file(record['sidecar_file'])})
    return summary, ledgers, inputs


def run(lease, *, root, model, config, budget):
    """Run only inside the caller's bounded CPU worker; never launch a job."""
    import torch
    from .cpu_background_inputs import load_inputs
    from .cpu_klook_core import history_type
    from .first_layer_prefetch_core import FirstLayerHistory
    from .five_core_evaluation import load_request_record, _tensor_sha
    from .gamma_async_cpu_index import CpuGammaGate
    from .local_single_cpu_core import CpuGateBank
    from .oneahead_top3_policy import BUILD, load
    from .prefetch_multihop_core import MultiHopHistory
    from .noextra_precision import settings
    require(torch.__version__ == '2.11.0+cu130' and torch.get_num_threads() == 1
            and not torch.cuda.is_initialized(), 'Fixed CPU-only one-thread runtime required')
    started = time.monotonic()
    check_lease(lease)
    budget(32 << 20)
    parent = config() if callable(config) else config
    out = Path(root)/'quality'
    records, _, binding, precision, prior = load_inputs(dict(model_path=str(model), lease_path=lease))
    require(len(records) == 50 and len({r['id'] for r in records}) == 50
            and all(r['n_decode'] == 64 for r in records), 'Expected fifty complete native histories')
    old_summary, ledgers, inputs = _frozen_references(records)
    own_sources = {str(Path(__file__).with_name(name)): sha_file(Path(__file__).with_name(name))
                   for name in ('prefetch_multihop_quality.py', 'prefetch_multihop_core.py')}
    cfg = dict(parent_identity=parent['identity'], sources=own_sources, source_inputs=inputs,
        model_path=str(model), revision=REVISION, leads=list(LEADS), seed=17,
        events_per_lead=80000, main_events_per_lead=78750, cold_events_per_lead=1250,
        model_input_binding=binding, precision=precision, precision_settings=settings(),
        ranked_router_build_sha256=sha_file(BUILD/'build.json'),
        d2_validation='New matching core independently replays the frozen eighty-thousand D2 event ledger',
        history_copies=1, online='Only completely committed true tokens; u>=1; current request and group excluded offline')
    cfg['identity'] = digest(cfg)
    path = out/'config.json'
    if path.exists():
        require(read_json(path) == cfg, 'Frozen multi-hop quality configuration differs')
    else:
        atomic_json(path, cfg)
    bank = CpuGateBank.from_checkpoint(model)
    base = history_type(1, 6, native_module=load())(
        records, CpuGammaGate(bank), lease_path=lease)
    first = FirstLayerHistory(base)
    layers, receipts, totals = [], {}, collections.Counter()
    record_metadata = {r['id']: dict(document_group=r['document_group'], n_decode=r['n_decode']) for r in records}
    with torch.inference_mode():
        for lead in LEADS:
            history = MultiHopHistory(base, first, max_lead=lead)
            for descriptor in sorted(records, key=lambda r: r['id']):
                check_lease(lease)
                budget(2 << 20)
                rid = descriptor['id']
                marker = out/f'd{lead}'/'requests'/(rid.replace(':', '_')+'.json')
                events = out/f'd{lead}'/'events'/(rid.replace(':', '_')+'.jsonl.gz')
                if marker.exists():
                    receipt = read_json(marker)
                    require(receipt['passed'] and receipt['identity'] == cfg['identity']
                            and receipt['request_id'] == rid and receipt['max_lead'] == lead
                            and receipt['events'] == 1600 and receipt['events_sha256'] == sha_file(events)
                            and receipt['d2_reference_checks'] == (1600 if lead == 2 else 0),
                            'Resumed multi-hop request receipt differs')
                    validate_request_layers(receipt['request_layer_rows'], rid, lead)
                    layers.extend(receipt['request_layer_rows'])
                    totals[lead] += 1600
                    receipts[f'd{lead}:{rid}'] = sha_file(marker)
                    continue
                current = load_request_record(descriptor)
                z0 = current['embeddings']+current['a'][:, 0]
                require(torch.equal(((z0+current['ffn'][:, 0])+current['a'][:, 1]).view(torch.int16),
                                    current['router_residual'][:, 0].view(torch.int16)),
                        'Native dense0 residual chronology differs')
                request = history.for_request(dict(id=rid, document_group=descriptor['document_group']), audit=True)
                partial = events.with_suffix(events.suffix+'.partial')
                raw, text = _event_writer(partial)
                buckets = {}
                count = checked = 0
                with gzip.open(ledgers[rid], 'rt') as old:
                    try:
                        for step in range(64):
                            check_lease(lease)
                            target = 2
                            for value in replay_token(request, current, step):
                                ids = list(value['ids'])
                                truth = current['expert_ids'][step, target-1].tolist()
                                state_sha = _tensor_sha(value['state'])
                                row = dict(request_id=rid, decode_step=step, target_layer=value['target_layer'],
                                    source_layer=value['source_layer'], distance=value['distance'], max_lead=lead,
                                    scope='cold_start' if step == 0 else 'main', predicted_experts=ids,
                                    truth_ids=truth, candidate=value['candidate'], fallback_reason=value['fallback_reason'],
                                    predicted_state_sha256=state_sha, intermediate_candidate=value['intermediate_candidate'],
                                    intermediate_fallback_reason=value['intermediate_fallback_reason'],
                                    hops=list(value['hop_records']), failed_hop=value['failed_hop'],
                                    hop_state_sha256=[_tensor_sha(v) for v in value['intermediate_states']]+[state_sha],
                                    raw_candidates=value['raw_candidates'], valid_candidates=value['valid_candidates'], score=value['score'])
                                validate_event(row, rid, step, target, lead)
                                validate_history_candidates(row, record_metadata)
                                if lead == 2:
                                    line = next(old, None)
                                    require(line is not None, 'Frozen D2 ledger ended early')
                                    compare_d2(row, json.loads(line))
                                    checked += 1
                                text.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
                                _add_bucket(buckets, step, target, quality_metrics(ids, truth, value['fallback_reason']))
                                target += 1
                                count += 1
                            require(target == 27, 'Missing target in a complete true token')
                        if lead == 2:
                            require(next(old, None) is None, 'Frozen D2 ledger has extra events')
                        request.end_request()
                    finally:
                        text.close()
                        raw.close()
                require(count == 1600 and checked == (1600 if lead == 2 else 0), 'Incomplete multi-hop request')
                partial.replace(events)
                own = _request_layers(buckets, rid, lead)
                atomic_json(marker, dict(passed=True, identity=cfg['identity'], request_id=rid, max_lead=lead,
                    events=count, events_sha256=sha_file(events), d2_reference_checks=checked,
                    request_layer_rows=own))
                layers.extend(own)
                receipts[f'd{lead}:{rid}'] = sha_file(marker)
                totals[lead] += count
                del request, current, z0
                print(json.dumps(dict(stage='multihop_quality', max_lead=lead,
                    requests=sum(k.startswith(f'd{lead}:') for k in receipts), total=50)), flush=True)
    require(dict(totals) == {lead: 80000 for lead in LEADS} and len(receipts) == 150,
            'Multi-hop quality grid incomplete')
    panels, paired, request_rows, layer_rows = _summaries(layers)
    for name in ('recall_at_6', 'exact_match'):
        require(abs(panels['2']['main_all_layers'][name]-old_summary['panels']['main'][name]) < 1e-13,
                'D2 request/layer aggregation did not reproduce old quality')
    _write_csv(out/'by_request_layer.csv', layers)
    _write_csv(out/'by_request.csv', request_rows)
    _write_csv(out/'by_layer.csv', layer_rows)
    _write_csv(out/'paired.csv', paired)
    require(not torch.cuda.is_initialized(), 'CPU quality unexpectedly initialized CUDA')
    require((config() if callable(config) else config) == parent, 'Parent source configuration changed')
    result = dict(passed=True, identity=cfg['identity'], events=240000, events_per_lead=dict(totals),
        requests=50, request_receipts=receipts, d2_reference_checks=80000,
        panels=panels, paired=paired, cuda_initialized=False, config_sha256=sha_file(path),
        wall_seconds=time.monotonic()-started,
        scope='New multi-hop core causal CPU replay; D2 compared eventwise to sealed reference; D3/D4 new predictions; no model generation, system timing or prefetch.')
    atomic_json(out/'summary.json', result)
    return result
