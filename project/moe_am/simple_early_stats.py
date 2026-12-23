"""Small, CPU-only statistics for the fixed simple early-routing comparison.

This module never reads activations or computes predictions.  Events must be
sealed first-stage/corrected results; confirmation outcomes are not consulted
by ``lock_candidate``.  GSM8K is reused data, so its split is an internal
holdout, not a claim of new independent observations.  The old A reference is
conditional on its overlapping leave-one-request/group-out history libraries.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict

LAYERS = tuple(range(2, 27))
STAGES = ('first', 'corrected')
SCOPES = ('main', 'cold_start')
CANDIDATES = ('previous_ids', 'previous_branches', 'local_copy', 'delta_full')
METHODS = ('zero', 'A', *CANDIDATES)
METRICS = ('recall_at_6', 'exact_match', 'fallback_rate')
LIMITATION = ('GSM8K is reused data; this is an internal request/group holdout. '
              'A is a conditional, transductive historical-library reference; '
              'intervals do not establish new-data or cross-model generalization.')
AGGREGATION = ('event -> request/target-layer mean -> equal requests within each '
               'target layer -> equal available target layers; missing is not zero')


def _names(values, label):
    values = tuple(values)
    if any(not isinstance(x, str) or not x for x in values) or len(set(values)) != len(values):
        raise ValueError('Expected unique nonempty '+label)
    return tuple(sorted(values))


def _layers(values):
    values = tuple(values)
    if (not values or len(set(values)) != len(values)
            or any(type(x) is not int or x not in LAYERS for x in values)):
        raise ValueError('Target layers must be unique physical layers 2..26')
    return tuple(sorted(values))


def _mean(values):
    values = [x for x in values if x is not None]
    return math.fsum(values)/len(values) if values else None


def _quantile(values, probability):
    values = sorted(values)
    if not values:
        return None
    p = (len(values)-1)*probability
    lo, hi = math.floor(p), math.ceil(p)
    return values[lo] + (values[hi]-values[lo])*(p-lo)


def split_requests(records, *, seed=17, exploration_target=25):
    """Choose a seeded whole-group subset nearest the requested request count.

    Equal-distance counts prefer not to exceed the target.  A deterministic
    subset-sum keeps an exact 25/25 split when whole groups permit it.  If no
    nonempty two-way grouping is possible, the empty side is reported.
    """
    if type(seed) is not int or type(exploration_target) is not int:
        raise ValueError('Seed and exploration target must be integers')
    by_id, grouped, datasets = {}, defaultdict(list), set()
    for record in records:
        rid = record.get('id', record.get('request_id'))
        group = record.get('document_group')
        if not isinstance(rid, str) or not rid or rid in by_id:
            raise ValueError('Request IDs must be unique nonempty strings')
        if not isinstance(group, str) or not group:
            raise ValueError('Every request requires a document group')
        by_id[rid] = group
        grouped[group].append(rid)
        if record.get('dataset') is not None:
            datasets.add(record['dataset'])
    total = len(by_id)
    if not total or not 0 <= exploration_target <= total or len(datasets) > 1:
        raise ValueError('Invalid request count, target or mixed datasets')
    groups = sorted(grouped)
    random.Random(seed).shuffle(groups)
    reachable = {0: ()}
    for group in groups:
        size = len(grouped[group])
        for count, chosen in list(reachable.items()):
            if count+size not in reachable:
                reachable[count+size] = (*chosen, group)
    possible = [n for n in reachable if 0 < n < total] if len(groups) > 1 else list(reachable)
    chosen_count = min(possible, key=lambda n: (abs(n-exploration_target), n > exploration_target, n))
    exploration_groups = set(reachable[chosen_count])
    exploration = sorted(rid for rid, group in by_id.items() if group in exploration_groups)
    confirmation = sorted(set(by_id)-set(exploration))
    warnings = []
    if chosen_count != exploration_target:
        warnings.append('Whole document groups prevent the exact requested split')
    if not exploration or not confirmation:
        warnings.append('A nonempty two-way whole-group split is unavailable')
    source = json.dumps(sorted(by_id.items()), ensure_ascii=False, separators=(',', ':')).encode()
    return {'schema':'simple-early-internal-split-v1', 'seed':seed,
            'exploration_target':exploration_target,
            'exploration_request_ids':exploration, 'confirmation_request_ids':confirmation,
            'exploration_document_groups':sorted(exploration_groups),
            'confirmation_document_groups':sorted(set(groups)-exploration_groups),
            'request_groups':dict(sorted(by_id.items())),
            'counts':{'all':total, 'exploration':len(exploration), 'confirmation':len(confirmation),
                      'document_groups':len(groups)},
            'source_identity_sha256':hashlib.sha256(source).hexdigest(),
            'warnings':warnings, 'limitation':LIMITATION}


def _selected(events, request_ids, methods, layers, stages, scope=None):
    ids, methods, layers, stages = set(request_ids), set(methods), set(layers), set(stages)
    seen, datasets = set(), set()
    for event in events:
        rid, method = event.get('request_id'), event.get('method')
        # Read no outcome fields from other requests or methods (in particular,
        # confirmation results cannot affect exploratory candidate locking).
        if rid not in ids or method not in methods:
            continue
        stage = event.get('stage')
        if stage not in STAGES:
            raise ValueError('Unknown prediction stage')
        if stage not in stages:
            continue
        layer, step = event.get('layer'), event.get('decode_step')
        if type(layer) is not int or layer not in LAYERS or type(step) is not int or step < 0:
            raise ValueError('Invalid physical layer or decode position')
        if layer not in layers:
            continue
        actual_scope = 'cold_start' if step == 0 else 'main'
        if 'scope' in event and event['scope'] != actual_scope:
            raise ValueError('Event scope disagrees with decode position')
        if scope is not None and scope != actual_scope:
            continue
        coordinate = (rid, stage, layer, step, method)
        if coordinate in seen:
            raise ValueError('Duplicate prediction event')
        seen.add(coordinate)
        try:
            recall, exact = float(event['recall_at_6']), float(event['exact_match'])
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError('Missing or invalid event metric') from exc
        units = round(recall*6) if math.isfinite(recall) and 0 <= recall <= 1 else -1
        if (units not in range(7) or abs(recall-units/6) > 1e-12
                or exact not in (0., 1.) or exact != int(units == 6)):
            raise ValueError('Metrics must describe one valid Top-6 set comparison')
        fallback = event.get('fallback', False)
        if fallback is None:
            fallback = False
        if not isinstance(fallback, (bool, str)):
            raise ValueError('Fallback must be a boolean or reason string')
        if event.get('dataset') is not None:
            datasets.add(event['dataset'])
            if len(datasets) > 1:
                raise ValueError('Tasks must be summarized independently')
        yield {'request_id':rid, 'method':method, 'stage':stage, 'layer':layer,
               'decode_step':step, 'scope':actual_scope, 'units':units,
               'exact':int(exact), 'fallback':bool(fallback)}


def _cell(bucket):
    n, units, exact, fallbacks = bucket or (0, 0, 0, 0)
    return {'n_events':n, 'fallback_count':fallbacks,
            'recall_at_6':units/(6*n) if n else None,
            'exact_match':exact/n if n else None,
            'fallback_rate':fallbacks/n if n else None}


def _manifest(coordinates, ids, layers, scope=None):
    """Normalize independent, outcome-free (request, step, layer) metadata."""
    if coordinates is None:
        return None
    ids, layers, result = set(ids), set(layers), set()
    for coordinate in coordinates:
        if not isinstance(coordinate, (tuple, list)) or len(coordinate) != 3:
            raise ValueError('Expected manifest coordinate (request_id, decode_step, layer)')
        rid, step, layer = coordinate
        if (not isinstance(rid, str) or not rid or type(step) is not int or step < 0
                or type(layer) is not int or layer not in LAYERS):
            raise ValueError('Invalid independent event-manifest coordinate')
        if rid not in ids or layer not in layers:
            continue
        if scope is not None and ('cold_start' if step == 0 else 'main') != scope:
            continue
        normalized = rid, step, layer
        if normalized in result:
            raise ValueError('Duplicate independent event-manifest coordinate')
        result.add(normalized)
    return result


def _manifest_sha(coordinates):
    if coordinates is None:
        return None
    data = json.dumps(sorted(coordinates), ensure_ascii=False, separators=(',', ':')).encode()
    return hashlib.sha256(data).hexdigest()


def _summarize(selected, ids, methods, layers, stages, expected=None):
    buckets = {}
    observed, unexpected = defaultdict(int), defaultdict(int)
    for event in selected:
        panel = event['scope'], event['stage'], event['method']
        observed[panel] += 1
        if expected is not None and (event['request_id'], event['decode_step'], event['layer']) not in expected:
            unexpected[panel] += 1
        key = (event['scope'], event['stage'], event['request_id'], event['layer'], event['method'])
        b = buckets.setdefault(key, [0, 0, 0, 0])
        for i, value in enumerate((1, event['units'], event['exact'], event['fallback'])):
            b[i] += value
    request_layer, request_rows, layer_rows, overall = [], [], [], []
    for scope in SCOPES:
        for stage in stages:
            for method in methods:
                cells = {}
                for rid in ids:
                    request_cells = []
                    for layer in layers:
                        c = _cell(buckets.get((scope, stage, rid, layer, method)))
                        cells[rid, layer] = c
                        request_layer.append({'scope':scope, 'stage':stage, 'request_id':rid,
                                              'layer':layer, 'method':method, **c})
                        request_cells.append(c)
                    request_rows.append({'scope':scope, 'stage':stage, 'request_id':rid, 'method':method,
                        'n_events':sum(c['n_events'] for c in request_cells),
                        'n_layers_valid':sum(c['n_events'] > 0 for c in request_cells),
                        'n_layers_expected':len(layers),
                        **{k:_mean(c[k] for c in request_cells) for k in METRICS}})
                means = []
                for layer in layers:
                    layer_cells = [cells[rid, layer] for rid in ids]
                    result = {'scope':scope, 'stage':stage, 'layer':layer, 'method':method,
                        'n_events':sum(c['n_events'] for c in layer_cells),
                        'n_requests_valid':sum(c['n_events'] > 0 for c in layer_cells),
                        'n_requests_expected':len(ids),
                        **{k:_mean(c[k] for c in layer_cells) for k in METRICS}}
                    layer_rows.append(result); means.append(result)
                overall.append({'scope':scope, 'stage':stage, 'method':method,
                    'n_events':sum(c['n_events'] for c in means),
                    'n_requests_expected':len(ids),
                    'n_requests_valid':sum(any(cells[rid, layer]['n_events'] for layer in layers) for rid in ids),
                    'n_layers_valid':sum(c['n_events'] > 0 for c in means),
                    'n_layers_expected':len(layers),
                    **{k:_mean(c[k] for c in means) for k in METRICS}})
    coverage = []
    for scope in SCOPES:
        n_expected = (sum(('cold_start' if step == 0 else 'main') == scope
                          for _, step, _ in expected) if expected is not None else None)
        for stage in stages:
            for method in methods:
                key = scope, stage, method
                n_observed, n_unexpected = observed[key], unexpected[key]
                coverage.append({'scope':scope, 'stage':stage, 'method':method,
                    'n_observed_events':n_observed, 'n_expected_events':n_expected,
                    'missing_expected_events':(n_expected-(n_observed-n_unexpected)) if expected is not None else None,
                    'unexpected_events':n_unexpected if expected is not None else None,
                    'coverage_verified':expected is not None,
                    'coverage_complete':expected is not None and n_observed == n_expected and n_unexpected == 0})
    return {'aggregation':AGGREGATION, 'limitation':LIMITATION,
            'expected_manifest_sha256':_manifest_sha(expected), 'coverage_rows':coverage,
            'coverage_verified':expected is not None,
            'coverage_complete':all(r['coverage_complete'] for r in coverage),
            'request_layer_rows':request_layer, 'request_rows':request_rows,
            'layer_rows':layer_rows, 'overall_rows':overall}


def summarize_events(events, request_ids, methods=METHODS, *, layers=LAYERS, stages=STAGES,
                     expected_coordinates=None):
    """Return complete grids, including null cells for zero-event requests.

    ``fallback`` is a boolean or reason string; fallback predictions remain
    ordinary scored events.  Per-event recall must be an integer overlap / 6.
    Every event requires an explicit stage.  Without an independent expected
    coordinate manifest these descriptive values have unverified coverage.
    """
    ids, methods, layers = _names(request_ids, 'request IDs'), _names(methods, 'methods'), _layers(layers)
    stages = tuple(stages)
    if not stages or len(set(stages)) != len(stages) or any(x not in STAGES for x in stages):
        raise ValueError('Invalid prediction stages')
    expected = _manifest(expected_coordinates, ids, layers)
    return _summarize(_selected(events, ids, methods, layers, stages), ids, methods, layers, stages, expected)


def lock_candidate(events, split, *, layers=LAYERS, expected_coordinates=None):
    """Lock one candidate using exploratory first/main events only.

    All four candidates must cover the independent manifest, not just the
    same possibly incomplete observed panel.  The fixed complexity order is
    used only after equal recall and exact hit rate.  No confirmation outcome
    or corrected-stage metric is read.
    """
    ids = _names(split['exploration_request_ids'], 'exploration IDs')
    confirmation = _names(split['confirmation_request_ids'], 'confirmation IDs')
    if set(ids) & set(confirmation):
        raise ValueError('Exploration and confirmation requests overlap')
    groups = split.get('request_groups', {})
    if (not isinstance(groups, dict)
            or any(not isinstance(groups.get(r), str) or not groups[r] for r in (*ids, *confirmation))):
        raise ValueError('Every split request requires a nonempty document group')
    if {groups[r] for r in ids} & {groups[r] for r in confirmation}:
        raise ValueError('Exploration and confirmation document groups overlap')
    layers = _layers(layers)
    expected = _manifest(expected_coordinates, ids, layers, scope='main')
    selected = list(_selected(events, ids, CANDIDATES, layers, ('first',), scope='main'))
    coordinates = {method:set() for method in CANDIDATES}
    for row in selected:
        coordinates[row['method']].add((row['request_id'], row['decode_step'], row['layer']))
    alignment = all(coordinates[m] == coordinates[CANDIDATES[0]] for m in CANDIDATES)
    coverage = expected is not None and all(coordinates[m] == expected for m in CANDIDATES)
    summary = _summarize(selected, ids, CANDIDATES, layers, ('first',), expected)
    ranking = [r for r in summary['overall_rows'] if r['scope'] == 'main']
    valid = bool(selected) and coverage and all(r['recall_at_6'] is not None for r in ranking)
    if valid:
        ranking.sort(key=lambda r: (-r['recall_at_6'], -r['exact_match'], CANDIDATES.index(r['method'])))
    return {'passed':valid, 'winner':ranking[0]['method'] if valid else None,
            'ranking':ranking, 'stage':'first', 'scope':'main',
            'exploration_request_ids':list(ids), 'confirmation_request_ids':list(confirmation),
            'event_count_by_method':{m:len(coordinates[m]) for m in CANDIDATES},
            'coverage_verified':expected is not None, 'coverage_complete':coverage,
            'relative_alignment_complete':alignment, 'expected_manifest_sha256':_manifest_sha(expected),
            'n_expected_events':len(expected) if expected is not None else None,
            'missing_expected_counts':{m:len(expected-coordinates[m]) for m in CANDIDATES} if expected is not None else None,
            'unexpected_counts':{m:len(coordinates[m]-expected) for m in CANDIDATES} if expected is not None else None,
            'complexity_tie_order':list(CANDIDATES),
            'reason':None if valid else ('Independent expected event manifest is required' if expected is None
                                        else 'No complete exploratory event panel matching the manifest'),
            'limitation':LIMITATION}


def paired_comparison(events, left, right, request_ids, *, scope='main', stage='first',
                      layers=LAYERS, repetitions=2000, seed=17, expected_coordinates=None):
    """Paired event deltas with entire-request resampling and equal layers.

    Independent-manifest mismatch or an absent manifest blocks inference:
    matched-only descriptions remain available but formal estimates/intervals
    are null.  Requests with no expected events remain explicit missing records
    and are never assigned zero accuracy.
    """
    ids, layers = _names(request_ids, 'request IDs'), _layers(layers)
    _names((left, right), 'comparison methods')
    if (scope not in SCOPES or stage not in STAGES or type(repetitions) is not int
            or repetitions < 1 or type(seed) is not int):
        raise ValueError('Invalid comparison scope, stage or bootstrap settings')
    sides = {left:{}, right:{}}
    expected = _manifest(expected_coordinates, ids, layers, scope=scope)
    for row in _selected(events, ids, (left, right), layers, (stage,), scope=scope):
        sides[row['method']][row['request_id'], row['decode_step'], row['layer']] = row
    lc, rc = set(sides[left]), set(sides[right])
    missing_left, missing_right, common = rc-lc, lc-rc, lc & rc
    alignment = not missing_left and not missing_right
    complete = expected is not None and lc == rc == expected
    buckets = {}
    for key in sorted(common):
        a, b = sides[left][key], sides[right][key]
        item = buckets.setdefault((key[0], key[2]), [0, 0, 0])
        item[0] += 1; item[1] += a['units']-b['units']; item[2] += a['exact']-b['exact']
    metric_names = ('recall_at_6', 'exact_match')
    matrices = {k:[] for k in metric_names}
    request_layer, request_rows = [], []
    for rid in ids:
        values = {k:[] for k in metric_names}
        count = 0
        for layer in layers:
            n, recall, exact = buckets.get((rid, layer), (0, 0, 0)); count += n
            cell = {'recall_at_6':recall/(6*n) if n else None, 'exact_match':exact/n if n else None}
            for k in metric_names:values[k].append(cell[k])
            request_layer.append({'request_id':rid, 'scope':scope, 'stage':stage, 'layer':layer,
                                  'n_matched_events':n, **{k+'_delta':cell[k] for k in metric_names}})
        for k in metric_names:matrices[k].append(values[k])
        request_rows.append({'request_id':rid, 'scope':scope, 'stage':stage,
            'n_matched_events':count,
            'missing_left_events':sum(k[0] == rid for k in missing_left),
            'missing_right_events':sum(k[0] == rid for k in missing_right),
            **{k+'_delta':_mean(values[k]) for k in metric_names}})
    point = {k:[_mean(matrices[k][i][j] for i in range(len(ids)))
                for j in range(len(layers))] for k in metric_names}
    draws = {(k, layer):[] for k in metric_names for layer in (*layers, 'all')}
    if complete and common:
        rng = random.Random(seed)
        for _ in range(repetitions):
            indices = [rng.randrange(len(ids)) for _ in ids]
            for k in metric_names:
                means = [_mean(matrices[k][i][j] for i in indices) for j in range(len(layers))]
                for layer, value in zip(layers, means):
                    if value is not None:draws[k, layer].append(value)
                value = _mean(means)
                if value is not None:draws[k, 'all'].append(value)
    layer_rows, overall = [], {}
    for k in metric_names:
        for j, layer in enumerate((*layers, 'all')):
            value = point[k][j] if layer != 'all' else _mean(point[k])
            boot = draws[k, layer]
            item = {'metric':k, 'scope':scope, 'stage':stage, 'layer':layer,
                'mean_delta':value if complete else None, 'matched_only_mean_delta':value,
                'ci_low':_quantile(boot, .025), 'ci_high':_quantile(boot, .975),
                'bootstrap_repetitions':repetitions, 'valid_bootstrap_draws':len(boot)}
            if layer == 'all':overall[k] = item
            else:layer_rows.append(item)
    return {'comparison':left+'_minus_'+right, 'left':left, 'right':right,
            'scope':scope, 'stage':stage, 'seed':seed, 'coverage_complete':complete,
            'coverage_verified':expected is not None, 'relative_alignment_complete':alignment,
            'expected_manifest_sha256':_manifest_sha(expected),
            'n_expected_events':len(expected) if expected is not None else None,
            'missing_expected_left':len(expected-lc) if expected is not None else None,
            'missing_expected_right':len(expected-rc) if expected is not None else None,
            'unexpected_left':len(lc-expected) if expected is not None else None,
            'unexpected_right':len(rc-expected) if expected is not None else None,
            'n_requests_expected':len(ids), 'n_matched_events':len(common),
            'missing_left_events':len(missing_left), 'missing_right_events':len(missing_right),
            'zero_event_request_ids':[r['request_id'] for r in request_rows if not r['n_matched_events']],
            'status':('complete' if complete and common else 'no_events' if complete
                      else 'manifest_unverified' if expected is None
                      else 'event_coordinates_differ' if not alignment else 'expected_panel_differs'),
            'request_layer_rows':request_layer, 'request_rows':request_rows,
            'layer_rows':layer_rows, 'overall':overall,
            'aggregation':AGGREGATION, 'limitation':LIMITATION}
