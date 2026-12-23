"""Evidence-bound, CPU-only accuracy summaries for simple early routing.

Exploration never opens confirmation outputs.  It locks one candidate once;
confirmation evaluates that lock and produces accuracy-only receipts.  This
module neither runs a model nor measures predictor or request performance.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import gzip
import io
import itertools
import json
import math
import os
from pathlib import Path
import tempfile

from .common import check_lease, digest, now, read_json, sha_file
from .history_v2_budget import v2_budget
from .simple_early_experiment import ROOT, SOURCE_NAMES, _folder
from . import simple_early_stats as stats

LAYERS = tuple(range(2, 27))
STAGES = ('first', 'corrected')
REQUESTS_PER_HALF = 25
LIMIT = 24 << 30
PRECHECK = Path('/opt/moe/data/results/gsm8k_full_trace_timing_v1/precheck.json')
SUMMARY_FILES = ('accuracy_by_request.csv', 'accuracy_request_layer.csv',
                 'accuracy_by_layer.csv', 'accuracy_overall.csv', 'coverage.csv', 'summary.json')
TIMING_UNMEASURED = {'measured':False, 'predictor_event_ms':None, 'request_wall_ms':None,
                     'reason':'This receipt covers accuracy replay only; real-model timing is separate.'}
_UNBOUND = object()


def _sha_value(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _safe(folder, name, expected=_UNBOUND):
    folder = Path(folder).resolve()
    raw = folder/name
    path = raw.resolve()
    if raw.is_symlink() or not path.is_relative_to(folder) or not path.is_file():
        raise ValueError('Missing or unsafe evidence: '+str(raw))
    if expected is not _UNBOUND and (not _sha_value(expected) or sha_file(path) != expected):
        raise ValueError('Evidence SHA differs: '+str(raw))
    return path


def _context(root):
    root = Path(root).resolve()
    config_path = _safe(root, 'run_config.json')
    config = read_json(config_path)
    protocol_path = _safe(root, 'protocol.json', config.get('protocol_sha256'))
    manifest_path = _safe(root, 'event_manifest.json', config.get('event_manifest_sha256'))
    protocol, manifest = read_json(protocol_path), read_json(manifest_path)
    if (config.get('schema') != 'simple-early-native-v1'
            or protocol.get('schema') != 'simple-early-routing-v1'
            or protocol.get('seed') != 17 or protocol.get('route_mode') != 'native'
            or protocol.get('layers') != list(LAYERS)
            or protocol.get('methods') != ['zero', *stats.CANDIDATES]
            or protocol.get('candidate_complexity_order') != list(stats.CANDIDATES)
            or config.get('base_image') != protocol.get('base_image')):
        raise ValueError('Frozen native protocol or configuration differs')
    sources = config.get('sources')
    if not isinstance(sources, dict) or set(sources) != set(SOURCE_NAMES):
        raise ValueError('Frozen native source inventory is incomplete')
    for name, wanted in sources.items():
        _safe(Path(__file__).parent, name, wanted)
    split = protocol.get('split', {})
    exploration, confirmation = split.get('exploration_ids'), split.get('confirmation_ids')
    for values in (exploration, confirmation):
        if (not isinstance(values, list) or len(values) != REQUESTS_PER_HALF
                or len(set(values)) != len(values)
                or any(not isinstance(rid, str) or not rid for rid in values)):
            raise ValueError('Expected the fixed request count in each half')
    if set(exploration) & set(confirmation):
        raise ValueError('Exploration and confirmation requests overlap')
    groups, request_groups = split.get('groups'), {}
    if not isinstance(groups, dict) or not groups:
        raise ValueError('Missing frozen document groups')
    for group, ids in groups.items():
        if not isinstance(group, str) or not group or not isinstance(ids, list) or not ids:
            raise ValueError('Invalid frozen document group')
        for rid in ids:
            if not isinstance(rid, str) or rid in request_groups:
                raise ValueError('A request occurs in more than one frozen document group')
            request_groups[rid] = group
    all_ids = sorted(exploration+confirmation)
    if set(request_groups) != set(all_ids):
        raise ValueError('Frozen document groups do not cover the request panel')
    frozen_split = stats.split_requests(
        [{'id':rid, 'document_group':request_groups[rid]} for rid in all_ids],
        seed=17, exploration_target=REQUESTS_PER_HALF)
    if (exploration != frozen_split['exploration_request_ids']
            or confirmation != frozen_split['confirmation_request_ids']):
        raise ValueError('Registered split differs from its seeded whole-group rule')
    if (manifest.get('schema') != 'simple-early-frozen-event-manifest-v1'
            or manifest.get('protocol_sha256') != config['protocol_sha256']
            or manifest.get('layers') != list(LAYERS) or manifest.get('stages') != list(STAGES)
            or not isinstance(manifest.get('requests'), dict)
            or set(manifest['requests']) != set(all_ids)):
        raise ValueError('Independent event manifest is missing or differs')
    pre_path = _safe(PRECHECK.parent, PRECHECK.name, manifest.get('source_precheck_sha256'))
    pre = read_json(pre_path)
    if (pre.get('passed') is not True or pre.get('source_dir') != protocol.get('source_dir')
            or pre.get('requests_sha256') != protocol.get('requests_sha256')
            or pre.get('model_revision') != protocol.get('revision')):
        raise ValueError('Independent precheck identity differs')
    traces = pre.get('traces', [])
    if not isinstance(traces, list) or len({r.get('id') for r in traces}) != len(traces):
        raise ValueError('Independent precheck trace inventory is invalid')
    traces = {r['id']:r for r in traces}
    coordinates = []
    for rid in all_ids:
        entry, bound = manifest['requests'][rid], traces.get(rid, {})
        n = entry.get('n_decode')
        if (type(n) is not int or not 0 <= n <= 64 or n != bound.get('n_decode')
                or entry.get('trace_sha256') != bound.get('trace_sha256')
                or entry.get('metadata_sha256') != bound.get('metadata_sha256')
                or bound.get('document_group') != request_groups[rid]
                or not _sha_value(entry.get('trace_sha256'))
                or not _sha_value(entry.get('metadata_sha256'))):
            raise ValueError('Manifest trace dimensions or source identity differs: '+rid)
        coordinates.extend((rid, step, layer) for step in range(n) for layer in LAYERS)
    main = [c for c in coordinates if c[1] > 0]
    if (manifest.get('all_coordinates_count') != len(coordinates)
            or manifest.get('main_coordinates_count') != len(main)
            or manifest.get('all_coordinates_sha256') != digest(coordinates)
            or manifest.get('main_coordinates_sha256') != digest(main)):
        raise ValueError('Independent manifest coordinate digest differs')
    return {'root':root, 'config':config, 'protocol':protocol, 'manifest':manifest,
            'precheck':pre, 'split':frozen_split, 'request_groups':request_groups,
            'coordinates':coordinates, 'all_ids':all_ids,
            'protocol_sha256':config['protocol_sha256'],
            'event_manifest_sha256':config['event_manifest_sha256'],
            'run_config_sha256':sha_file(config_path), 'source_sha256':sources,
            'statistics_source_sha256':sha_file(Path(stats.__file__)),
            'results_source_sha256':sha_file(Path(__file__))}


def _phase(context, mode, selection=None):
    root, protocol = context['root'], context['protocol']
    ids = protocol['split']['exploration_ids' if mode == 'explore' else 'confirmation_ids']
    methods = list(protocol['methods']) if mode == 'explore' else ['zero', selection['winner']]
    selected_sha = None if mode == 'explore' else sha_file(root/'selection.json')
    expected_methods = [*methods, 'A']
    path = _safe(root, mode+'/complete.json')
    phase = read_json(path)
    identity = digest({'protocol_sha256':context['protocol_sha256'], 'sources':context['source_sha256'],
        'mode':mode, 'ids':ids, 'methods':methods, 'manifest_sha256':context['event_manifest_sha256'],
        'selection_sha256':selected_sha})
    folders = {_folder(rid) for rid in ids}
    binding = phase.get('original_binding', {})
    expected_traces = {rid:context['manifest']['requests'][rid]['trace_sha256'] for rid in sorted(ids)}
    if (phase.get('passed') is not True or phase.get('mode') != mode
            or phase.get('identity') != identity or phase.get('requests') != REQUESTS_PER_HALF
            or phase.get('request_ids') != ids or phase.get('methods') != expected_methods
            or phase.get('protocol_sha256') != context['protocol_sha256']
            or phase.get('event_manifest_sha256') != context['event_manifest_sha256']
            or phase.get('source_sha256') != context['source_sha256']
            or phase.get('selection_sha256') != selected_sha
            or not isinstance(phase.get('request_receipts'), dict)
            or set(phase['request_receipts']) != folders
            or binding.get('mode') != 'native' or binding.get('authorized_ids') != sorted(ids)
            or binding.get('requests_sha256') != protocol['requests_sha256']
            or binding.get('collection_complete_sha256') != context['precheck']['collect_sha256']
            or binding.get('calibration_sha256') != context['precheck']['calibration_sha256']
            or binding.get('traces') != expected_traces
            or binding.get('confirmation_trace_files_opened') !=
               (False if mode == 'explore' else 'confirmation_phase_only')):
        raise ValueError('Native phase identity or authorized request panel differs: '+mode)
    requests, total = [], 0
    for rid in ids:
        folder = root/mode/'requests'/_folder(rid)
        marker = _safe(folder, 'complete.json', phase['request_receipts'][folder.name])
        done = read_json(marker)
        n = context['manifest']['requests'][rid]['n_decode']
        expected_rows = n*len(LAYERS)*len(STAGES)*len(expected_methods)
        if (done.get('passed') is not True or done.get('identity') != identity
                or done.get('request_id') != rid or done.get('trace_sha256') != expected_traces[rid]
                or done.get('decode_steps') != n or done.get('rows') != expected_rows
                or done.get('methods') != expected_methods):
            raise ValueError('Native request marker differs from the independent manifest: '+rid)
        events = _safe(folder, 'events.jsonl.gz', done.get('events_sha256'))
        requests.append({'id':rid, 'n_decode':n, 'folder':folder,
                         'marker_sha256':sha_file(marker), 'events_path':events,
                         'events_sha256':done['events_sha256'], 'expected_rows':expected_rows})
        total += expected_rows
    if phase.get('rows') != total:
        raise ValueError('Native phase row count differs from independent dimensions')
    return {'mode':mode, 'path':path, 'sha256':sha_file(path), 'receipt':phase,
            'ids':ids, 'methods':expected_methods, 'requests':requests}


def _expert_ids(values):
    if (not isinstance(values, list) or len(values) != 6
            or any(type(i) is not int or not 0 <= i < 64 for i in values) or len(set(values)) != 6):
        raise ValueError('Event does not contain a native Top-6 set')
    return tuple(values)


def _events(context, phase, lease_path=None, keep_methods=None):
    """Yield one slim metrics dictionary at a time; retain no raw event list."""
    methods = phase['methods']; method_index = {m:i for i,m in enumerate(methods)}
    layer_index = {layer:i for i,layer in enumerate(LAYERS)}
    stage_index = {stage:i for i,stage in enumerate(STAGES)}
    keep = set(methods if keep_methods is None else keep_methods)
    for request in phase['requests']:
        check_lease(lease_path)
        rid, n = request['id'], request['n_decode']
        _safe(request['folder'], 'complete.json', request['marker_sha256'])
        path = _safe(request['folder'], 'events.jsonl.gz', request['events_sha256'])
        seen = bytearray(request['expected_rows'])
        count, truths, tokens, reference_sha = 0, {}, {}, None
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            for line in stream:
                if not line.strip() or len(line) > (1 << 20):
                    raise ValueError('Empty or oversized native event line')
                row = json.loads(line)
                if not isinstance(row, dict):raise ValueError('Native event must be an object')
                step, layer, stage, method = (row.get(k) for k in ('decode_step','layer','stage','method'))
                if (row.get('request_id') != rid or row.get('document_group') != context['request_groups'][rid]
                        or type(step) is not int or not 0 <= step < n
                        or type(layer) is not int or layer not in layer_index
                        or stage not in stage_index or method not in method_index):
                    raise ValueError('Event has a wrong request, physical layer, stage or method')
                position = (((step*len(LAYERS)+layer_index[layer])*len(STAGES)+stage_index[stage])
                            *len(methods)+method_index[method])
                if seen[position]:raise ValueError('Duplicate native prediction event')
                seen[position] = 1;count += 1
                if (row.get('scope') != ('cold_start' if step == 0 else 'main')
                        or row.get('previous_decode_step') != (step-1 if step else None)
                        or row.get('source_trace_sha256') != context['manifest']['requests'][rid]['trace_sha256']
                        or row.get('reference_role') != ('frozen_A' if method == 'A' else 'new_native_replay')
                        or row.get('native_smoke_checked') is not False):
                    raise ValueError('Native event causal/source metadata differs')
                source = row.get('A_request_reference_sha256')
                if not _sha_value(source) or reference_sha is not None and source != reference_sha:
                    raise ValueError('A event reference changes within a request')
                reference_sha = source
                token = row.get('input_token_id')
                if type(token) is not int or token < 0 or step in tokens and tokens[step] != token:
                    raise ValueError('Consumed token identity differs within a decode step')
                tokens[step] = token
                prediction, truth = _expert_ids(row.get('predicted_experts')), _expert_ids(row.get('native_selected_experts'))
                coordinate = step, layer
                if coordinate in truths and truths[coordinate] != truth:
                    raise ValueError('Methods do not share the same native target experts')
                truths[coordinate] = truth
                overlap = len(set(prediction) & set(truth))
                recall, exact = row.get('recall_at_6'), row.get('exact_match')
                if (not isinstance(recall, (int,float)) or not 0 <= recall <= 1 or not math.isfinite(recall)
                        or abs(recall-overlap/6) > 1e-12
                        or exact not in (False,True) or bool(exact) != (overlap == 6)):
                    raise ValueError('Stored metrics differ from the native Top-6 comparison')
                reason, fallback = row.get('fallback_reason'), row.get('fallback')
                if (type(fallback) is not bool or (reason is not None and (not isinstance(reason,str) or not reason))
                        or fallback != (reason is not None)):
                    raise ValueError('Fallback event accounting is inconsistent')
                if method in keep:
                    yield {'request_id':rid, 'decode_step':step, 'layer':layer,
                           'stage':stage, 'method':method, 'scope':row['scope'],
                           'recall_at_6':overlap/6, 'exact_match':overlap == 6, 'fallback':fallback}
        if count != request['expected_rows'] or not all(seen):
            raise ValueError('Native events do not cover the independent request manifest')
        _safe(request['folder'], 'events.jsonl.gz', request['events_sha256'])
    _safe(context['root'], phase['mode']+'/complete.json', phase['sha256'])


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()


def _csv_bytes(rows):
    if not rows:raise ValueError('An expected summary table is empty')
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
    return stream.getvalue().encode()


def _install(path, data):
    """Never overwrite a committed selection or a differing derived output."""
    path = Path(path)
    if path.exists():
        if path.is_symlink() or path.read_bytes() != data:
            raise ValueError('Existing immutable result differs: '+str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.'+path.name+'.', dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:
            stream.write(data);stream.flush();os.fsync(stream.fileno())
        os.replace(temp,path)
    finally:
        if os.path.exists(temp):os.unlink(temp)


def _bound(context, phase):
    return {'protocol_sha256':context['protocol_sha256'],
            'event_manifest_sha256':context['event_manifest_sha256'],
            'run_config_sha256':context['run_config_sha256'],
            'exploration_complete_sha256':phase['sha256'],
            'source_sha256':context['source_sha256'],
            'statistics_source_sha256':context['statistics_source_sha256'],
            'results_source_sha256':context['results_source_sha256']}


def _summary_payloads(summary, details):
    tables = {'accuracy_by_request.csv':summary['request_rows'],
              'accuracy_request_layer.csv':summary['request_layer_rows'],
              'accuracy_by_layer.csv':summary['layer_rows'],
              'accuracy_overall.csv':summary['overall_rows'], 'coverage.csv':summary['coverage_rows']}
    payloads = {name:_csv_bytes(rows) for name,rows in tables.items()}
    payloads['summary.json'] = _json_bytes({**details, 'overall_rows':summary['overall_rows'],
        'coverage_rows':summary['coverage_rows'], 'aggregation':summary['aggregation'],
        'limitation':summary['limitation'], 'timing':TIMING_UNMEASURED})
    return payloads


def _outputs(folder, names, hashes):
    if not isinstance(hashes, dict) or set(hashes) != set(names):
        raise ValueError('Derived output inventory is incomplete')
    for name, wanted in hashes.items():_safe(folder,name,wanted)


def _selection(context, exploration):
    path = _safe(context['root'],'selection.json')
    selected = read_json(path)
    if (selected.get('passed') is not True or selected.get('winner') not in stats.CANDIDATES
            or selected.get('stage') != 'first' or selected.get('scope') != 'main'
            or any(selected.get(k) != v for k,v in _bound(context,exploration).items())
            or not isinstance(selected.get('locked_at'),str) or not selected['locked_at']):
        raise ValueError('Exploratory selection is not bound to this completed replay')
    decision = selected.get('decision',{})
    expected_coordinates = {c for c in context['coordinates']
                            if c[0] in set(exploration['ids']) and c[1] > 0}
    expected_decision_sha = stats._manifest_sha(expected_coordinates)
    if (decision.get('passed') is not True or decision.get('winner') != selected['winner']
            or decision.get('stage') != 'first' or decision.get('scope') != 'main'
            or decision.get('coverage_complete') is not True or decision.get('coverage_verified') is not True
            or decision.get('relative_alignment_complete') is not True
            or decision.get('expected_manifest_sha256') != expected_decision_sha
            or decision.get('n_expected_events') != len(expected_coordinates)
            or decision.get('event_count_by_method') != {m:len(expected_coordinates) for m in stats.CANDIDATES}
            or decision.get('missing_expected_counts') != {m:0 for m in stats.CANDIDATES}
            or decision.get('unexpected_counts') != {m:0 for m in stats.CANDIDATES}
            or decision.get('complexity_tie_order') != list(stats.CANDIDATES)
            or decision.get('exploration_request_ids') != context['split']['exploration_request_ids']
            or decision.get('confirmation_request_ids') != context['split']['confirmation_request_ids']):
        raise ValueError('Exploratory selection decision or event coverage differs')
    _outputs(context['root']/'explore_summary',SUMMARY_FILES,selected.get('outputs'))
    summary = read_json(context['root']/'explore_summary/summary.json')
    if summary.get('selection_decision') != decision:
        raise ValueError('Selection is not the decision stored in the bound exploration summary')
    return selected


def _complete(folder, expected, output_names):
    path = folder/'complete.json'
    if not path.exists():return None
    result = read_json(_safe(folder,'complete.json'))
    if result.get('passed') is not True or any(result.get(k) != v for k,v in expected.items()):
        raise ValueError('Existing accuracy completion differs from the current bound inputs')
    _outputs(folder,output_names,result.get('outputs'))
    return result


def _publish_outputs(context, phase, folder, payloads, lease_path):
    check_lease(lease_path)
    # Re-evaluate identities before committing, without opening the other
    # half's outputs or any original activation file.
    fresh = _context(context['root'])
    if any(fresh[k] != context[k] for k in ('protocol_sha256','event_manifest_sha256','run_config_sha256',
                                           'source_sha256','statistics_source_sha256','results_source_sha256')):
        raise ValueError('Registered identities changed during accuracy analysis')
    _safe(context['root'],phase['mode']+'/complete.json',phase['sha256'])
    v2_budget(sum(len(v) for v in payloads.values())+(1 << 20),limit_bytes=LIMIT)
    for name,data in payloads.items():
        check_lease(lease_path);_install(folder/name,data)
    return {name:sha_file(folder/name) for name in payloads}


def summarize_explore(root=ROOT, *, lease_path=None):
    root = Path(root).resolve()
    check_lease(lease_path)
    with (root/'results.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        context = _context(root);phase = _phase(context,'explore');folder = root/'explore_summary'
        if (root/'selection.json').exists():
            selected = _selection(context,phase)
        else:
            summary = stats.summarize_events(_events(context,phase,lease_path),phase['ids'],phase['methods'],
                        layers=LAYERS,expected_coordinates=context['coordinates'])
            if not summary['coverage_verified'] or not summary['coverage_complete']:
                raise ValueError('Exploratory summary lacks independently complete event coverage')
            decision = stats.lock_candidate(_events(context,phase,lease_path),context['split'],
                        layers=LAYERS,expected_coordinates=context['coordinates'])
            if not decision['passed']:raise ValueError('No valid exploratory candidate lock')
            payloads = _summary_payloads(summary,{'phase':'explore_summary','accuracy_only':True,
                'requests':REQUESTS_PER_HALF,'selection_decision':decision,
                'interpretation':'Exploration only; the winning rank is not an independent efficacy finding.'})
            hashes = _publish_outputs(context,phase,folder,payloads,lease_path)
            selected = {'passed':True,'winner':decision['winner'],'stage':'first','scope':'main',
                **_bound(context,phase),'decision':decision,'outputs':hashes,'locked_at':now(),
                'interpretation':'Unique exploratory lock; confirmation outcomes were not read.'}
            check_lease(lease_path);_install(root/'selection.json',_json_bytes(selected))
        expected = {'phase':'explore_summary','accuracy_only':True,'winner':selected['winner'],
            **_bound(context,phase),'selection_sha256':sha_file(root/'selection.json'),
            'requests':REQUESTS_PER_HALF,'coverage_verified':True,'coverage_complete':True,
            'timing':TIMING_UNMEASURED,'real_model_timing_measured':False}
        reused = _complete(folder,expected,SUMMARY_FILES)
        if reused is not None:return reused
        result = {'passed':True,**expected,'outputs':selected['outputs'],'completed_at':now()}
        check_lease(lease_path);_install(folder/'complete.json',_json_bytes(result))
        return result


def _comparison_rows(comparison, role, key):
    return [{'comparison':comparison['comparison'],'comparison_role':role,
             'scope':comparison['scope'],'stage':comparison['stage'],**row}
            for row in comparison[key]]


def confirm_summary(root=ROOT, *, lease_path=None):
    root = Path(root).resolve();check_lease(lease_path)
    with (root/'results.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        context = _context(root);exploration = _phase(context,'explore')
        selected = _selection(context,exploration)
        exploratory_marker = _complete(root/'explore_summary',{
            'phase':'explore_summary','accuracy_only':True,'winner':selected['winner'],
            **_bound(context,exploration),'selection_sha256':sha_file(root/'selection.json'),
            'requests':REQUESTS_PER_HALF,'coverage_verified':True,'coverage_complete':True,
            'timing':TIMING_UNMEASURED,'real_model_timing_measured':False},SUMMARY_FILES)
        if exploratory_marker is None:raise ValueError('Exploration summary is not complete')
        phase = _phase(context,'confirm',selected);folder = root/'confirm_summary'
        methods = ['zero',selected['winner'],'A']
        extra_names = ('paired_by_request.csv','paired_request_layer.csv','paired_by_layer.csv',
                       'paired_overall.csv','comparisons.json','full50_accuracy_by_request.csv',
                       'full50_accuracy_request_layer.csv','full50_accuracy_by_layer.csv',
                       'full50_accuracy_overall.csv','full50_coverage.csv')
        names = (*SUMMARY_FILES,*extra_names)
        expected = {'phase':'confirm_summary','accuracy_only':True,'winner':selected['winner'],
            **_bound(context,exploration),'selection_sha256':sha_file(root/'selection.json'),
            'confirmation_complete_sha256':phase['sha256'],
            'exploration_summary_complete_sha256':sha_file(root/'explore_summary/complete.json'),
            'requests_confirmation':REQUESTS_PER_HALF,'requests_descriptive':REQUESTS_PER_HALF*2,
            'coverage_verified':True,'coverage_complete':True,'timing':TIMING_UNMEASURED,
            'global_goal_complete':False,'real_model_timing_measured':False}
        reused = _complete(folder,expected,names)
        if reused is not None:return reused
        summary = stats.summarize_events(_events(context,phase,lease_path),phase['ids'],methods,
                    layers=LAYERS,expected_coordinates=context['coordinates'])
        if not summary['coverage_verified'] or not summary['coverage_complete']:
            raise ValueError('Confirmation is not an independently complete event panel')
        comparisons, request_rows, request_layers, layer_rows, overall_rows = [], [], [], [], []
        for stage in STAGES:
            for right in ('A','zero'):
                comparison = stats.paired_comparison(_events(context,phase,lease_path),selected['winner'],
                    right,phase['ids'],scope='main',stage=stage,layers=LAYERS,repetitions=2000,seed=17,
                    expected_coordinates=context['coordinates'])
                if not comparison['coverage_verified'] or not comparison['coverage_complete']:
                    raise ValueError('Confirmation pairing lacks independent manifest coverage')
                role = 'primary_first' if stage == 'first' and right == 'A' else (
                    'supplementary_corrected' if right == 'A' else 'secondary_descriptive_zero')
                request_rows.extend(_comparison_rows(comparison,role,'request_rows'))
                request_layers.extend(_comparison_rows(comparison,role,'request_layer_rows'))
                layer_rows.extend(_comparison_rows(comparison,role,'layer_rows'))
                overall_rows.extend({'comparison':comparison['comparison'],'comparison_role':role,**row}
                                    for row in comparison['overall'].values())
                comparisons.append({k:v for k,v in comparison.items()
                                    if k not in ('request_rows','request_layer_rows','layer_rows')})
        full = stats.summarize_events(itertools.chain(
                    _events(context,exploration,lease_path,methods),_events(context,phase,lease_path)),
                    context['all_ids'],methods,layers=LAYERS,expected_coordinates=context['coordinates'])
        if not full['coverage_verified'] or not full['coverage_complete']:
            raise ValueError('Combined descriptive winner panel is incomplete')
        payloads = _summary_payloads(summary,{'phase':'confirm_summary','accuracy_only':True,
            'requests':REQUESTS_PER_HALF,'winner':selected['winner'],
            'full50_descriptive_overall_rows':full['overall_rows'],
            'interpretation':'Internal holdout of reused GSM8K; only first/A is primary. '
                'Corrected is supplementary; combined 50-request results are descriptive, not independent confirmation.'})
        for name,rows in (('paired_by_request.csv',request_rows),('paired_request_layer.csv',request_layers),
                          ('paired_by_layer.csv',layer_rows),('paired_overall.csv',overall_rows),
                          ('full50_accuracy_by_request.csv',full['request_rows']),
                          ('full50_accuracy_request_layer.csv',full['request_layer_rows']),
                          ('full50_accuracy_by_layer.csv',full['layer_rows']),
                          ('full50_accuracy_overall.csv',full['overall_rows']),('full50_coverage.csv',full['coverage_rows'])):
            payloads[name] = _csv_bytes(rows)
        payloads['comparisons.json'] = _json_bytes({'comparisons':comparisons,'limitation':stats.LIMITATION,
            'primary':'locked winner minus A, first/main only','timing':TIMING_UNMEASURED})
        hashes = _publish_outputs(context,phase,folder,payloads,lease_path)
        _safe(root,'explore/complete.json',exploration['sha256'])
        _safe(root,'selection.json',expected['selection_sha256'])
        result = {'passed':True,**expected,'outputs':hashes,'completed_at':now(),
            'scope':'Accuracy only; native replay and an internal reused-data holdout. Real-model timing unmeasured.'}
        check_lease(lease_path);_install(folder/'complete.json',_json_bytes(result))
        return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('command',choices=('summarize_explore','confirm_summary'))
    parser.add_argument('--root',default=str(ROOT))
    parser.add_argument('--lease-path')
    args = parser.parse_args()
    function = summarize_explore if args.command == 'summarize_explore' else confirm_summary
    print(json.dumps(function(args.root,lease_path=args.lease_path),ensure_ascii=False,allow_nan=False))


if __name__ == '__main__':
    main()
