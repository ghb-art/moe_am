"""Read sealed CPU replay logs without recomputing predictions or model states.

Each token's 25 events are read and compared before its three commit records
are applied.  Different stream lengths, missing layers, changed truths and
unbound artifacts are errors; ``zip`` never silently drops an event.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from fractions import Fraction
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import time

MODES = ('coarse_only', 'coarse_recent', 'coarse_sim_lru')
TARGETS = tuple(range(2, 27))
DIRECTIONS = ('fifo_better', 'sim_better', 'same_recall_different_set', 'same_set')


def _read(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def _sha(path, guard=lambda: None):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            guard()
            value.update(block)
    return value.hexdigest()


def _json(path, value):
    temp = Path(path).with_name('.' + Path(path).name + '.partial')
    temp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                               indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def _csv(path, rows, names):
    temp = Path(path).with_name('.' + Path(path).name + '.partial')
    with temp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, names)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def coordinate(value):
    if value is None:
        return None
    return str(value['request_id']), int(value['decode_step'])


def event_key(event):
    return str(event['request_id']), int(event['decode_step']), int(event['target_layer'])


def checked_event(event, expected, *, category=None, trace_sha=None):
    if event_key(event) != expected:
        raise ValueError('Missing, duplicated or misordered event: ' + repr((event_key(event), expected)))
    scope = 'cold' if expected[1] == 0 else 'main'
    if event.get('scope') != scope:
        raise ValueError('Decode scope differs from the actual decode number')
    if category is not None and event['category'] != category:
        raise ValueError('Event category changed')
    if trace_sha is not None and event['trace_sha256'] != trace_sha:
        raise ValueError('Event trace identity changed')
    sets = []
    for name in ('predicted_ids', 'truth_ids'):
        values = event[name]
        if (not isinstance(values, list) or len(values) != 6 or len(set(values)) != 6
                or any(type(v) is not int or not 0 <= v < 64 for v in values)):
            raise ValueError('Expected six unique physical expert IDs')
        sets.append(set(values))
    hits = len(sets[0] & sets[1])
    if (not math.isclose(float(event['recall_at6']), hits / 6, abs_tol=1e-12, rel_tol=0)
            or event['exact_set'] != int(hits == 6)):
        raise ValueError('Saved quality does not match saved expert IDs')
    if event.get('score') is not None and not math.isfinite(float(event['score'])):
        raise ValueError('Saved selected score is nonfinite')
    source = event.get('candidate_source')
    if source not in ('coarse', 'fine', None):
        raise ValueError('Unknown candidate source')
    if (event.get('candidate') is None) != (source is None):
        raise ValueError('Candidate coordinate/source mismatch')
    if event.get('paired_values_same_record') is not True:
        raise ValueError('Historical a/m pairing was not sealed')
    return hits


def compare_event(coarse, fifo, sim):
    """Compare saved sets, preserving candidate-only differences as evidence."""
    key = event_key(fifo)
    hits = {name: checked_event(value, key) for name, value in
            zip(MODES, (coarse, fifo, sim))}
    if any(set(v['truth_ids']) != set(fifo['truth_ids']) for v in (coarse, sim)):
        raise ValueError('The aligned methods have different native expert labels')
    if any(v['legal_publish_cutoff'] != fifo['legal_publish_cutoff'] for v in (coarse, sim)):
        raise ValueError('The aligned methods have different legal token cutoffs')
    if any(v['category'] != fifo['category'] or v['trace_sha256'] != fifo['trace_sha256']
           for v in (coarse, sim)):
        raise ValueError('The aligned methods have different request/category/trace identity')
    fh, sh = hits['coarse_recent'], hits['coarse_sim_lru']
    same = set(fifo['predicted_ids']) == set(sim['predicted_ids'])
    if coordinate(fifo['candidate']) == coordinate(sim['candidate']):
        if not same or fifo['predicted_state_sha256'] != sim['predicted_state_sha256']:
            raise ValueError('Hard anomaly: same historical coordinate produced different BF16 state or Top6 set: '
                + repr({'event': key, 'candidate': coordinate(fifo['candidate']),
                    'fifo_ids': fifo['predicted_ids'], 'sim_ids': sim['predicted_ids'],
                    'fifo_state_sha256': fifo['predicted_state_sha256'],
                    'sim_state_sha256': sim['predicted_state_sha256']}))
    direction = ('fifo_better' if fh > sh else 'sim_better' if sh > fh
                 else 'same_set' if same else 'same_recall_different_set')
    coord_diff = coordinate(fifo['candidate']) != coordinate(sim['candidate'])
    source_diff = fifo['candidate_source'] != sim['candidate_source']
    return {'direction': direction, 'coarse_hits': hits['coarse_only'],
            'fifo_hits': fh, 'sim_hits': sh, 'same_set': same,
            'candidate_coordinate_different': coord_diff,
            'candidate_source_different': source_diff,
            'candidate_identity_different': coord_diff or source_diff,
            'predicted_state_sha_different': fifo['predicted_state_sha256'] != sim['predicted_state_sha256']}


class JsonLines:
    """A bounded-memory physical-line reader with explicit end-of-stream checks."""
    def __init__(self, stream, path, sha):
        self.stream, self.path, self.sha, self.line = stream, str(path), sha, 0

    def next(self):
        text = self.stream.readline()
        if not text:
            raise ValueError('Premature end of saved log: ' + self.path)
        self.line += 1
        if len(text.encode('utf-8')) > 16384:
            raise ValueError('Saved metadata row exceeds its bounded schema')
        value = json.loads(text)
        if not isinstance(value, dict):
            raise ValueError('Expected a saved JSON object')
        return value

    def reference(self):
        return {'path': self.path, 'row': self.line, 'sha256': self.sha}

    def exhausted(self):
        if self.stream.readline():
            raise ValueError('Unexpected extra saved row: ' + self.path)


class FixedSamples:
    """First two cases per declared stratum; a fixed seed caps the final list."""
    def __init__(self, limit=24):
        if type(limit) is not int or limit < 0:
            raise ValueError('sample_limit must be a nonnegative integer')
        self.limit, self.rows = limit, defaultdict(list)

    def add(self, stratum, value):
        if len(self.rows[stratum]) < 2:
            self.rows[stratum].append(value)

    def finish(self):
        strata = sorted(self.rows)
        random.Random(17).shuffle(strata)
        # Round-robin first cases before any stratum's second case.
        selected = [self.rows[s][i] for i in range(2) for s in strata if i < len(self.rows[s])]
        return selected[:self.limit]


def _event_summary(event, hits, reference):
    return {key: event.get(key) for key in ('predicted_ids', 'candidate_source', 'candidate',
        'candidate_row', 'candidate_generation', 'candidate_publish_seq', 'score',
        'fallback_reason', 'raw_candidates', 'valid_candidates', 'predicted_state_sha256')} | {
        'hits': hits, 'event_ref': reference}


def _classification_reason(value):
    # The pure metadata state module owns the classification; this adapter
    # keeps its precise label while supplying stable top-level CSV buckets.
    label = value.get('reason', value.get('classification', value.get('status')))
    if label in ('not_admitted', 'evicted', 'retained_competition', 'unattributable'):
        group = {'not_admitted': 'admission', 'evicted': 'eviction',
                 'retained_competition': 'ranking', 'unattributable': 'unattributable'}[label]
        return group, value['subreason']
    if not label:
        raise ValueError('Candidate state classification has no reason')
    if label in ('never_admitted_coarse', 'never_admitted_fine'):
        return 'admission', label.removeprefix('never_admitted_')
    if label == 'admitted_then_evicted':
        return 'eviction', 'previously_admitted'
    if label in ('present_fine', 'present_coarse_competition'):
        return 'ranking', 'fine' if label == 'present_fine' else 'coarse'
    if label.startswith('unattributable_'):
        return 'unattributable', label.removeprefix('unattributable_')
    # A changed/unknown state contract must stop, not silently become ranking.
    raise ValueError('Unknown candidate state classification: ' + str(label))


def _attributions(comparison, fifo, sim, states):
    direction = comparison['direction']
    if (not comparison['candidate_identity_different'] and comparison['same_set']
            and fifo['fallback_reason'] == sim['fallback_reason']):
        pairs = []
    else:
        # Always keep both availability directions. Only the more accurate
        # candidate's direction receives the signed quality contribution.
        pairs = [('fifo_better' if direction == 'fifo_better' else 'fifo_reference',
                  'coarse_sim_lru', fifo),
                 ('sim_better' if direction == 'sim_better' else 'sim_reference',
                  'coarse_recent', sim)]
    result = []
    for reference_direction, other, preferred in pairs:
        if preferred.get('fallback_reason') is not None or preferred.get('candidate') is None:
            detail = {'reason': 'unattributable_fallback',
                      'preferred_fallback_reason': preferred.get('fallback_reason')}
        else:
            detail = states[other].classify(preferred)
        reason, subreason = _classification_reason(detail)
        competing = sim if other == 'coarse_sim_lru' else fifo
        score_delta = (None if preferred.get('score') is None or competing.get('score') is None
                       else float(competing['score']) - float(preferred['score']))
        result.append({'reference_direction': reference_direction, 'other_method': other,
            'primary_attribution': reference_direction in ('fifo_better', 'sim_better'),
            'reason': reason, 'subreason': subreason, 'detail': detail,
            'cross_method_recorded_score_proxy': score_delta,
            'score_order_anomaly': reason == 'ranking' and score_delta is not None and score_delta < 0,
            'score_margin_interpretation': 'Other selected score minus preferred selected score from separate logs. Preferred record was NOT rescored in the other matrix; this is a cross-method proxy, not a causal proof.'})
    return result


def align_request(item, readers, states, *, event_sink, count_sink, attribution_sink,
                  sample_sink, guard=lambda: None, targets=TARGETS):
    """Pure log alignment; only state metadata is maintained, never a/m vectors."""
    rid, category = str(item['id']), str(item['category'])
    tokens, events, differences = 0, 0, 0
    for step in range(int(item['n_decode'])):
        guard()
        pending = {mode: readers[mode]['updates'].next() for mode in MODES}
        refs = {mode: readers[mode]['updates'].reference() for mode in MODES}
        for mode, row in pending.items():
            update = row['update']
            if (str(update['request_id']), int(update['decode_step'])) != (rid, step):
                raise ValueError('Missing, duplicated or misordered token commit')
            if coordinate(update['coordinate']) != (rid, step):
                raise ValueError('Commit coordinate differs from its token')
            if (str(update['coordinate']['document_group']) != str(item['document_group'])
                    or update['coordinate']['category'] != category):
                raise ValueError('Commit request/group/category metadata changed')
        begun = False
        for target in targets:
            rows = {mode: readers[mode]['events'].next() for mode in MODES}
            event_refs = {mode: readers[mode]['events'].reference() for mode in MODES}
            for value in rows.values():
                checked_event(value, (rid, step, target), category=category,
                              trace_sha=item.get('trace_sha256'))
            if not begun:
                for mode, state in states.items():
                    state.begin_token(rid, str(item['document_group']), step,
                        cutoff=rows[mode]['legal_publish_cutoff'], category=category)
                begun = True
            comparison = compare_event(*(rows[mode] for mode in MODES))
            for mode, state in states.items():
                state.observe(rows[mode])
            evidence = _attributions(comparison, rows['coarse_recent'], rows['coarse_sim_lru'], states)
            comparison['mutually_present_different_selection'] = (
                comparison['candidate_coordinate_different'] and len(evidence) == 2
                and all(value['detail'].get('available') is True for value in evidence)
                and all(rows[mode]['fallback_reason'] is None for mode in ('coarse_recent','coarse_sim_lru')))
            common = {'request_id': rid, 'category': category, 'decode_step': step,
                      'target_layer': target, 'scope': rows['coarse_recent']['scope']}
            count_sink(common, comparison)
            for result in evidence:
                attribution_sink(common, comparison, result)
            if (comparison['candidate_identity_different'] or not comparison['same_set']
                    or rows['coarse_recent']['fallback_reason'] != rows['coarse_sim_lru']['fallback_reason']):
                output = common | comparison | {
                    'truth_ids': rows['coarse_recent']['truth_ids'],
                    'trace_sha256': rows['coarse_recent']['trace_sha256'],
                    'legal_publish_cutoff': rows['coarse_recent']['legal_publish_cutoff'],
                    'coarse': _event_summary(rows['coarse_only'], comparison['coarse_hits'], event_refs['coarse_only']),
                    'fifo': _event_summary(rows['coarse_recent'], comparison['fifo_hits'], event_refs['coarse_recent']),
                    'sim': _event_summary(rows['coarse_sim_lru'], comparison['sim_hits'], event_refs['coarse_sim_lru']),
                    'attributions': evidence,
                    'commit_refs_after_this_token': refs}
                event_sink(output)
                for result in evidence:
                    sample_sink((common['scope'], comparison['direction'], result['reason'], result['subreason']), output)
                differences += 1
            events += 1
        # Every target is compared before any method publishes the token.
        for mode, state in states.items():
            state.commit(pending[mode]['update'], reference=refs[mode])
        tokens += 1
    for value in readers.values():
        value['events'].exhausted()
        value['updates'].exhausted()
    return {'requests': 1, 'tokens': tokens, 'events': events, 'difference_records': differences,
            'cold_events': len(targets) if tokens else 0,
            'main_events': max(0, tokens - 1) * len(targets)}


def analyze_pairs(old_root, output, *, seeds=(17, 23), lease=None, guard=None, sample_limit=24):
    """Analyze all saved events in the exact two original stateful orders.

    ``output`` is the new attribution directory. No old artifact is written.
    Caller owns platform/CPU/disk policy; this function checks its lease and
    guard at least once per token and during source hashing.
    """
    from .fine_difference_state import DifferenceState
    old_root, output = Path(old_root).resolve(), Path(output).resolve()
    if output == old_root or old_root in output.parents:
        raise ValueError('Post-hoc outputs must not be written inside the sealed old results')
    if len(set(seeds)) != len(seeds):
        raise ValueError('Duplicate order seeds')
    def check():
        if lease is not None:
            from .common import check_lease
            check_lease(lease)
        if guard is not None:
            guard()
    check()
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    inputs = {}
    def bind(path, expected=None):
        path = Path(path)
        actual = _sha(path, check)
        if expected is not None and actual != expected:
            raise ValueError('Sealed metadata/log changed: ' + str(path))
        previous = inputs.setdefault(str(path), actual)
        if previous != actual:
            raise ValueError('Input changed during this analysis')
        return actual
    config_path = old_root / 'experiment_config.json'
    config = _read(config_path); bind(config_path)
    manifest_path = old_root / 'collection/test/trace_manifest.json'
    manifest = _read(manifest_path); bind(manifest_path)
    if manifest.get('passed') is not True or manifest['model_revision'] != config['revision']:
        raise ValueError('Test manifest model/availability changed')
    items = {str(x['id']): x for x in manifest['traces']}
    if len(items) != len(manifest['traces']):
        raise ValueError('Duplicate request IDs in the trace manifest')
    bank = old_root.parent / 'deepseek_wildchat_coarse_v1/bank_1024'
    bank_manifest = _read(bank / 'manifest.json')
    bind(bank / 'manifest.json', config['bindings']['coarse_manifest_sha256'])
    bind(bank / 'coordinates.json', bank_manifest['files']['coordinates.json']['sha256'])
    coordinates = _read(bank / 'coordinates.json')
    if len(coordinates) != 1024 or len({coordinate(x) for x in coordinates}) != 1024:
        raise ValueError('The fixed coarse coordinate bank changed')
    tau_path = old_root / 'calibration/tau_frozen.json'
    if not tau_path.exists():
        tau_path = old_root / 'calibration/complete.json'
    frozen_tau = _read(tau_path); bind(tau_path)
    tau = float(frozen_tau['selected_tau'])
    totals, counts, causes = Counter(), defaultdict(Counter), Counter()
    weighted_counts, weighted_causes, weighted_macro = defaultdict(Fraction), defaultdict(Fraction), defaultdict(Fraction)
    score_anomalies, score_anomalies_by_cause = Counter(), Counter()
    per_seed = {}
    samples = FixedSamples(sample_limit)
    log_temp = output / '.differences.jsonl.gz.partial'
    with gzip.open(log_temp, 'wt', encoding='utf-8', compresslevel=6) as sink:
        for seed in seeds:
            check()
            complete = {}
            folders = {mode: old_root / f'evaluation/seed{seed}' / mode for mode in MODES}
            for mode, folder in folders.items():
                complete[mode] = _read(folder / 'complete.json'); bind(folder / 'complete.json')
                if complete[mode].get('passed') is not True:
                    raise ValueError('Original stream is not sealed complete')
            canonical = complete['coarse_only']['binding']
            order = [str(x['id']) for x in canonical['ordered_inputs']]
            if len(set(order)) != len(order) or set(order) != set(items):
                raise ValueError('Original order does not cover the full test set exactly once')
            if any(x.get('trace_sha256') != items[str(x['id'])]['trace_sha256']
                   for x in canonical['ordered_inputs']):
                raise ValueError('Original ordered input trace SHA differs from the test manifest')
            for mode, value in complete.items():
                b = value['binding']
                if (b['ordered_inputs'] != canonical['ordered_inputs'] or b['model_revision'] != config['revision']
                        or b['mode'] != mode or int(b['seed']) != int(seed)
                        or b['source_revision'] != config['bindings']['source_revision']
                        or b['coarse_sha256'] != config['bindings']['coarse_tensor_sha256']
                        or b.get('tau') != (tau if mode == 'coarse_sim_lru' else None)):
                    raise ValueError('Original methods do not share the frozen stream identity')
            states = {mode: DifferenceState(mode, coordinates, capacity=1024, tau=tau)
                      for mode in MODES}
            seed_total = Counter()
            n_main = sum(int(x['n_decode']) > 1 for x in items.values())
            n_cold = sum(int(x['n_decode']) > 0 for x in items.values())
            for position, rid in enumerate(order):
                check(); item = items[rid]
                readers = {}
                request_delta, request_cause_delta = Counter(), Counter()
                with ExitStack() as stack:
                    for mode, folder in folders.items():
                        request_dir = folder / 'requests' / hashlib.sha256(rid.encode()).hexdigest()[:24]
                        receipt_path = request_dir / 'request.json'
                        receipt = _read(receipt_path)
                        bind(receipt_path, complete[mode]['request_receipts'][rid])
                        if (receipt.get('passed') is not True or receipt['request_id'] != rid
                                or receipt['stream_position'] != position
                                or receipt['n_decode'] != item['n_decode']
                                or receipt['binding_id'] != complete[mode]['binding_id']):
                            raise ValueError('Request receipt/order/length changed')
                        readers[mode] = {}
                        for kind in ('events', 'updates'):
                            path = request_dir / (kind + '.jsonl.gz')
                            value = bind(path, receipt['outputs'][path.name])
                            handle = stack.enter_context(gzip.open(path, 'rt', encoding='utf-8'))
                            readers[mode][kind] = JsonLines(handle, path, value)
                    def event_sink(row):
                        row['seed'] = int(seed)
                        sink.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
                    def count_sink(row, cmp):
                        key = (int(seed), row['scope'], cmp['direction'], row['target_layer'], row['category'])
                        counter = counts[key]
                        counter['events'] += 1
                        for name in ('coarse_hits', 'fifo_hits', 'sim_hits', 'same_set',
                                     'candidate_coordinate_different', 'candidate_source_different',
                                     'candidate_identity_different', 'predicted_state_sha_different',
                                     'mutually_present_different_selection'):
                            counter[name] += int(cmp[name])
                        request_delta[key] += cmp['fifo_hits'] - cmp['sim_hits']
                    def attribution_sink(row, cmp, reason):
                        key = (int(seed), row['scope'], cmp['direction'], row['target_layer'],
                            row['category'], reason['reference_direction'], reason['other_method'],
                            reason['reason'], reason['subreason'])
                        causes[key] += 1
                        if reason['primary_attribution']:
                            request_cause_delta[key] += cmp['fifo_hits'] - cmp['sim_hits']
                        if reason['score_order_anomaly']:
                            score_anomalies[int(seed), row['scope'], reason['other_method']] += 1
                            score_anomalies_by_cause[key] += 1
                    result = align_request(item, readers, states, event_sink=event_sink,
                        count_sink=count_sink, attribution_sink=attribution_sink,
                        sample_sink=lambda key, value: samples.add((int(seed), *key), value), guard=check)
                seed_total.update(result)
                for key, delta in request_delta.items():
                    scope = key[1]
                    denominator = (n_main * len(TARGETS) * (int(item['n_decode']) - 1)
                                   if scope == 'main' else n_cold * len(TARGETS))
                    contribution = Fraction(delta, 6 * denominator)
                    weighted_counts[key] += contribution
                    weighted_macro[int(seed), scope] += contribution
                for key, delta in request_cause_delta.items():
                    scope = key[1]
                    denominator = (n_main * len(TARGETS) * (int(item['n_decode']) - 1)
                                   if scope == 'main' else n_cold * len(TARGETS))
                    weighted_causes[key] += Fraction(delta, 6 * denominator)
            for mode, value in complete.items():
                if (seed_total['events'] != value['events'] or seed_total['requests'] != value['requests']
                        or seed_total['main_events'] != value['main_events']
                        or seed_total['cold_events'] != value['cold_events']):
                    raise ValueError('Aligned counts differ from a sealed original stream')
            totals.update(seed_total); per_seed[str(seed)] = dict(seed_total)
    log_temp.replace(output / 'differences.jsonl.gz')
    count_names = ['seed', 'scope', 'direction', 'target_layer', 'category', 'events',
        'coarse_hits', 'fifo_hits', 'sim_hits', 'same_set', 'candidate_coordinate_different',
        'candidate_source_different', 'candidate_identity_different', 'predicted_state_sha_different',
        'mutually_present_different_selection',
        'weighted_fifo_minus_sim_recall_contribution']
    _csv(output / 'event_counts.csv', [dict(zip(count_names[:5], key), **value,
        weighted_fifo_minus_sim_recall_contribution=float(weighted_counts[key]))
         for key, value in sorted(counts.items())], count_names)
    cause_names = ['seed', 'scope', 'direction', 'target_layer', 'category',
                   'reference_direction', 'other_method', 'reason', 'subreason', 'events',
                   'weighted_fifo_minus_sim_recall_contribution', 'score_order_anomaly_events']
    _csv(output / 'attribution_counts.csv', [dict(zip(cause_names[:10], (*key, value)),
        weighted_fifo_minus_sim_recall_contribution=float(weighted_causes[key]),
        score_order_anomaly_events=score_anomalies_by_cause[key])
         for key, value in sorted(causes.items())], cause_names)
    macro_rows = []
    for (seed, scope), delta in sorted(weighted_macro.items()):
        cause_sum = sum((value for key, value in weighted_causes.items()
                         if key[:2] == (seed, scope)), Fraction())
        if cause_sum != delta:
            raise ValueError('Attribution weighted contributions do not exactly recover macro FIFO-SIM Recall')
        macro_rows.append({'seed': seed, 'scope': scope,
            'fifo_minus_sim_recall': float(delta), 'attribution_contribution_sum': float(cause_sum),
            'exact_fraction_numerator': delta.numerator, 'exact_fraction_denominator': delta.denominator,
            'exact_fraction_reconciliation': True})
    _csv(output / 'weighted_reconciliation.csv', macro_rows, ['seed', 'scope', 'fifo_minus_sim_recall',
        'attribution_contribution_sum', 'exact_fraction_numerator', 'exact_fraction_denominator', 'exact_fraction_reconciliation'])
    _json(output / 'examples.json', {'sampling_rule': 'First two events per (seed,scope,direction,reason,subreason); fixed seed17 shuffled strata, first cases before second, capped without inspecting score or visual effect.',
        'sample_limit': sample_limit, 'available_strata': len(samples.rows), 'examples': samples.finish()})
    _json(output / 'input_files.json', {'files': inputs, 'raw_tensors_read': False})
    outputs = {p.name: _sha(p, check) for p in output.iterdir() if p.name in (
        'differences.jsonl.gz', 'event_counts.csv', 'attribution_counts.csv', 'weighted_reconciliation.csv',
        'examples.json', 'input_files.json')}
    value = {'schema': 'sealed-fifo-sim-event-attribution-v1', 'passed': True,
        'old_root': str(old_root), 'seeds': list(seeds), 'counts': dict(totals), 'per_seed': per_seed,
        'model_revision': config['revision'], 'frozen_tau': tau, 'outputs': outputs,
        'analysis_wall_s': time.monotonic() - started,
        'no_predictor_or_model_rerun': True, 'raw_vectors_loaded': False,
        'score_order_anomalies': [dict(seed=k[0], scope=k[1], other_method=k[2], events=v)
                                  for k,v in sorted(score_anomalies.items())],
        'mutually_present_different_selection_events': sum(
            value['mutually_present_different_selection'] for value in counts.values()),
        'weighted_reconciliation': macro_rows,
        'weighted_difference_definition': 'FIFO minus SIM Recall; each main event weight 1/[number of nonempty-main requests * 25 * (request D-1)], each cold event 1/[number of nonempty requests * 25]; exact rational accumulation.',
        'scope': 'Saved-output comparison and metadata candidate availability; attribution is not a causal counterfactual experiment.',
        'equal_recall_rule': 'same_recall_different_set has no better method; both reference directions are retained.',
        'dual_attribution_count_rule': 'Both availability directions are counted per differing event. Signed Recall contribution is assigned only to the strictly more accurate reference direction; ties contribute zero.',
        'score_margin_limit': 'Only a difference of saved winner scores is available; no unchosen-candidate rescore, near-tie causal claim or invented margin.',
        'old_files_modified': False}
    value['analysis_sources'] = {str(Path(__file__).resolve()): _sha(__file__, check),
        str(Path(__file__).with_name('fine_difference_state.py').resolve()):
            _sha(Path(__file__).with_name('fine_difference_state.py'), check)}
    _json(output / 'complete.json', value)
    return value
