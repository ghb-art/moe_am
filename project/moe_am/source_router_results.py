"""Evidence-bound CPU summaries for the preregistered source-router NN study.

Only GSM exploration outcomes select NN1 or NN3.  The unchanged same-task
history libraries contain other confirmation documents' outputs: neither an
internal GSM split nor the locked cross-domain C4 check is an IID holdout.
This module reads sealed result JSON, never activation files or model weights.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import gzip
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import tempfile

from .common import check_lease, digest, now, read_json, sha_file
from .history_v2_budget import v2_budget
from . import simple_early_stats as stats

ROOT = Path('/opt/moe/data/results/source_router_prediction_v2')
PROTOCOL_SHA = '9cda01c9e156f324a6d0059f3ccf3d197bc5583db664ec3238e69888238ed94b'
METHODS = ('source_router_nn1', 'source_router_nn3')
LAYERS = tuple(range(2, 27))
STAGES = ('first', 'corrected')
GSM_HALF = 25
C4_QUERIES = 50
GSM_BANK = 50
C4_BANK = 200
LIMIT = 24 << 30
SOURCE_REQUIRED = frozenset(('source_router_experiment.py', 'source_router_online.py',
    'local_cross_layer_index.py', 'noextra_equivalence.py', 'history_capture_v2.py',
    'history_evaluation.py', 'history_v2_finalize.py', 'simple_early_experiment.py'))
SUMMARY_FILES = ('accuracy_by_request.csv', 'accuracy_request_layer.csv',
    'accuracy_by_layer.csv', 'accuracy_overall.csv', 'coverage.csv', 'summary.json')
TIMING_UNMEASURED = {'measured':False, 'predictor_event_ms':None, 'request_wall_ms':None,
    'reason':'Accuracy replay only; real-model timing is a separate measurement.'}
_UNBOUND = object()


def _folder(rid):
    return hashlib.sha256(rid.encode()).hexdigest()[:24]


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


def _external(path, wanted):
    path = Path(path)
    return _safe(path.parent, path.name, wanted)


def _ids(values, count, label):
    if (not isinstance(values, list) or len(values) != count or len(set(values)) != count
            or any(not isinstance(x, str) or not x for x in values)):
        raise ValueError('Registered '+label+' request IDs differ')
    return values


def _context(root):
    root = Path(root).resolve()
    protocol_path = _safe(root, 'protocol.json', PROTOCOL_SHA)
    p = read_json(protocol_path)
    config_path = _safe(root, 'run_config.json')
    config = read_json(config_path)
    sources = config.get('source_sha256', config.get('sources'))
    if (p.get('schema') != 'source-router-prediction-v2' or p.get('seed') != 17
            or p.get('layers') != list(LAYERS) or p.get('main_excludes_decode_step_0') is not True
            or p.get('registered_before_new_method_metrics') is not True
            or p.get('methods') != [{'name':METHODS[0], 'neighbors':1}, {'name':METHODS[1], 'neighbors':3}]
            or config.get('protocol_sha256') != PROTOCOL_SHA
            or not isinstance(sources, dict) or not SOURCE_REQUIRED.issubset(sources)):
        raise ValueError('Frozen protocol or source inventory differs')
    for name, wanted in sources.items():
        if Path(name).name != name:raise ValueError('Unsafe frozen source name')
        _safe(Path(__file__).parent, name, wanted)
    limitations = p.get('limitations')
    if not isinstance(limitations, list) or not limitations or any(not isinstance(x, str) or not x for x in limitations):
        raise ValueError('Registered interpretation limitations are missing')
    datasets = p.get('datasets', {})
    gsm, c4 = datasets.get('gsm8k', {}), datasets.get('c4', {})
    explore = _ids(gsm.get('exploration_ids'), GSM_HALF, 'GSM exploration')
    confirm = _ids(gsm.get('internal_confirmation_ids'), GSM_HALF, 'GSM internal confirmation')
    gsm_bank = _ids(gsm.get('history_request_ids'), GSM_BANK, 'GSM history')
    c4_ids = _ids(c4.get('confirmation_ids'), C4_QUERIES, 'C4 confirmation')
    c4_bank = _ids(c4.get('history_request_ids'), C4_BANK, 'C4 history')
    if (set(explore) & set(confirm) or set(explore+confirm) != set(gsm_bank)
            or not set(c4_ids).issubset(c4_bank) or set(gsm_bank) & set(c4_bank)):
        raise ValueError('Registered query/history membership differs')
    source=Path(p['source_dir'])
    for rel,key in (('requests.jsonl','requests_sha256'),('collect/complete.json','source_collect_complete_sha256'),
            ('route_replay_audit.json','source_calibration_sha256'),('sampling_audit.json','source_sampling_sha256')):
        _safe(source,rel,p.get(key))
    collected=read_json(source/'collect/complete.json');calibrated=read_json(source/'route_replay_audit.json')
    if (collected.get('passed') is not True or calibrated.get('passed') is not True
            or calibrated.get('route_mode')!='native'
            or calibrated.get('global_mode_applies_to_all_datasets_and_methods') is not True
            or calibrated.get('collection_complete_sha256')!=p['source_collect_complete_sha256']
            or calibrated.get('requests_sha256')!=p['requests_sha256']):
        raise ValueError('Original collection/native calibration receipt chain differs')
    pre = read_json(_external(p['gsm_source_precheck_path'], p.get('gsm_source_precheck_sha256')))
    if (pre.get('passed') is not True or pre.get('source_dir') != p.get('source_dir')
            or pre.get('requests_sha256') != p.get('requests_sha256')
            or pre.get('model_revision') != p.get('revision')):
        raise ValueError('Independent GSM source precheck differs')
    traces = pre.get('traces', [])
    if not isinstance(traces, list) or len({x.get('id') for x in traces}) != len(traces):
        raise ValueError('Independent GSM trace inventory differs')
    traces = {x['id']:x for x in traces}
    registered, groups = {}, {}
    for dataset, bank, key in (('gsm8k',gsm_bank,'gsm_metadata_manifest'), ('c4',c4_bank,'c4_metadata_manifest')):
        inventory = p.get(key)
        if not isinstance(inventory, dict) or set(inventory) != set(bank):
            raise ValueError('Independent registered metadata inventory differs: '+dataset)
        for rid in bank:
            item = inventory[rid]
            group = traces.get(rid, {}).get('document_group') if dataset == 'gsm8k' else item.get('document_group')
            n = item.get('n_decode')
            if (type(n) is not int or not 0 <= n <= 64 or not isinstance(group, str) or not group
                    or not _sha_value(item.get('trace_sha256')) or not _sha_value(item.get('metadata_sha256'))):
                raise ValueError('Invalid independent trace dimensions or group: '+rid)
            if dataset == 'gsm8k' and any(item.get(k) != traces.get(rid, {}).get(k)
                for k in ('n_decode','trace_sha256','metadata_sha256')):
                raise ValueError('GSM metadata differs from the independent precheck: '+rid)
            registered[rid] = {**item, 'document_group':group, 'dataset':dataset}
            groups[rid] = group
    if {groups[x] for x in explore} & {groups[x] for x in confirm}:
        raise ValueError('GSM exploration and confirmation split a document group')
    # The C4 audit contains provenance/coverage only, not any new method outcome.
    audit = read_json(_external(c4['holdout_audit_path'], c4.get('holdout_audit_sha256')))
    selection = audit.get('selection', {})
    if (audit.get('passed') is not True or selection.get('selected_request_ids') != c4_ids):
        raise ValueError('C4 query panel differs from the bound pre-outcome metadata audit')
    return {'root':root, 'protocol':p, 'config':config, 'sources':sources,
        'protocol_sha256':PROTOCOL_SHA, 'run_config_sha256':sha_file(config_path),
        'statistics_source_sha256':sha_file(Path(stats.__file__)),
        'results_source_sha256':sha_file(Path(__file__)), 'registered':registered,
        'groups':groups, 'explore_ids':explore, 'gsm_confirm_ids':confirm,
        'c4_confirm_ids':c4_ids, 'limitations':limitations}


def _coordinates(context, ids):
    return [(rid, t, layer) for rid in ids for t in range(context['registered'][rid]['n_decode']) for layer in LAYERS]


def _manifest(context, dataset, ids, methods):
    rows = {rid:{k:context['registered'][rid][k] for k in
        ('n_decode','trace_sha256','metadata_sha256','document_group')} for rid in ids}
    coordinates = [(rid,t,layer,stage,method) for rid in ids
        for t in range(rows[rid]['n_decode']) for layer in LAYERS for stage in STAGES for method in methods]
    return {'schema':'source-router-event-manifest-v1', 'protocol_sha256':PROTOCOL_SHA,
        'dataset':dataset, 'request_ids':ids, 'methods':methods, 'layers':list(LAYERS),
        'stages':list(STAGES), 'requests':rows, 'coordinates_count':len(coordinates),
        'coordinates_sha256':digest(coordinates),
        'main_coordinates_count':sum(x[1]>0 for x in coordinates),
        'main_coordinates_sha256':digest([x for x in coordinates if x[1]>0])}


def _phase(context, mode, selection=None):
    if mode == 'gsm_explore':dataset, part, ids = 'gsm8k','explore',context['explore_ids']
    elif mode == 'gsm_confirm':dataset, part, ids = 'gsm8k','confirm',context['gsm_confirm_ids']
    elif mode == 'c4_confirm':dataset, part, ids = 'c4','confirm',context['c4_confirm_ids']
    else:raise ValueError('Unknown results phase')
    selected_sha = None if selection is None else sha_file(context['root']/'selection.json')
    methods = ['zero','A',*(METHODS if selection is None else (selection['winner'],))]
    folder = context['root']/dataset/part
    manifest = _manifest(context,dataset,ids,methods)
    manifest_path = _safe(folder, 'manifest.json')
    if read_json(manifest_path) != manifest:
        raise ValueError('Phase manifest differs from the independent registered dimensions')
    identity = digest({'protocol_sha256':PROTOCOL_SHA, 'source_sha256':context['sources'],
        'mode':mode, 'dataset':dataset, 'ids':ids, 'methods':methods,
        'selection_sha256':selected_sha, 'manifest':manifest})
    path = _safe(folder,'complete.json'); done = read_json(path)
    if (done.get('passed') is not True or done.get('identity') != identity or done.get('mode') != mode
            or done.get('dataset') != dataset or done.get('requests') != len(ids) or done.get('request_ids') != ids
            or done.get('methods') != methods or done.get('protocol_sha256') != PROTOCOL_SHA
            or done.get('source_sha256') != context['sources'] or done.get('selection_sha256') != selected_sha
            or done.get('manifest_sha256') != sha_file(manifest_path)
            or done.get('history_request_count') != (GSM_BANK if dataset=='gsm8k' else C4_BANK)
            or not isinstance(done.get('request_receipts'),dict)
            or set(done['request_receipts']) != {_folder(rid) for rid in ids}):
        raise ValueError('Native phase identity or fixed request panel differs: '+mode)
    requests, count = [], 0
    for rid in ids:
        request_folder = folder/'requests'/_folder(rid)
        marker = _safe(request_folder,'complete.json',done['request_receipts'][request_folder.name])
        receipt = read_json(marker); entry = manifest['requests'][rid]
        expected = entry['n_decode']*len(LAYERS)*len(STAGES)*len(methods)
        if (receipt.get('passed') is not True or receipt.get('identity') != identity
                or receipt.get('request_id') != rid or receipt.get('trace_sha256') != entry['trace_sha256']
                or receipt.get('decode_steps') != entry['n_decode'] or receipt.get('methods') != methods
                or receipt.get('rows') != expected):
            raise ValueError('Native request marker differs from independent dimensions: '+rid)
        events = _safe(request_folder,'events.jsonl.gz',receipt.get('events_sha256'))
        requests.append({'id':rid,'n_decode':entry['n_decode'],'folder':request_folder,
            'marker_sha256':sha_file(marker),'events_path':events,'events_sha256':receipt['events_sha256'],
            'expected_rows':expected})
        count += expected
    if done.get('rows') != count or count != manifest['coordinates_count']:
        raise ValueError('Native phase total differs from the independent event panel')
    return {'mode':mode,'dataset':dataset,'folder':folder,'path':path,'sha256':sha_file(path),
        'manifest_sha256':sha_file(manifest_path),'receipt':done,'ids':ids,'methods':methods,'requests':requests}


def _experts(values):
    if (not isinstance(values,list) or len(values)!=6 or len(set(values))!=6
            or any(type(i) is not int or not 0<=i<64 for i in values)):
        raise ValueError('Invalid native Top-6 expert set')
    return tuple(values)


def _candidate(context, row, rid, step):
    value, method, fallback = row.get('candidate'), row['method'], row['fallback']
    if method == 'zero':
        if value is not None or fallback:raise ValueError('Zero baseline must not retrieve or fall back')
        return
    if value is None:
        if not fallback:raise ValueError('Successful retrieval is missing a candidate')
        return
    if fallback:raise ValueError('Fallback must not retain a selected candidate')
    if method in METHODS:
        k = 1 if method == METHODS[0] else 3
        if not isinstance(value,list) or not 1<=len(value)<=k:
            raise ValueError('Registered NN candidate count differs')
        rows = value
    else:
        if not isinstance(value,dict):raise ValueError('A candidate coordinate must be an object')
        rows = [value]
    seen, previous = set(), None
    for item in rows:
        if not isinstance(item,dict):raise ValueError('Candidate must be a coordinate object')
        source, u = item.get('request_id'), item.get('decode_step')
        bound = context['registered'].get(source,{})
        if (bound.get('dataset') != context['registered'][rid]['dataset'] or type(u) is not int
                or not 1<=u<bound.get('n_decode',0)
                or source==rid and u>=step
                or source!=rid and bound.get('document_group')==context['groups'][rid]
                or (source,u) in seen):
            raise ValueError('Candidate violates registered library/group/online cutoff')
        seen.add((source,u))
        if method in METHODS:
            score, weight = item.get('score'),item.get('weight')
            if (type(score) not in (int,float) or not math.isfinite(score)
                    or type(weight) not in (int,float) or weight != 1.0/len(rows)):
                raise ValueError('Invalid NN similarity or uniform averaging weight')
            rank = -score,source,u
            if previous is not None and rank < previous:raise ValueError('NN candidate order differs from stable ranking')
            previous = rank


def _events(context, phase, lease_path=None, keep_methods=None):
    """Validate raw rows one at a time, retaining only scalar metrics for stats."""
    methods = phase['methods']; mi = {m:i for i,m in enumerate(methods)}
    li = {l:i for i,l in enumerate(LAYERS)}; si = {s:i for i,s in enumerate(STAGES)}
    keep = set(methods if keep_methods is None else keep_methods)
    for request in phase['requests']:
        check_lease(lease_path);rid,n=request['id'],request['n_decode']
        _safe(request['folder'],'complete.json',request['marker_sha256'])
        path = _safe(request['folder'],'events.jsonl.gz',request['events_sha256'])
        seen = bytearray(request['expected_rows']);count=0;truths={};tokens={};refs=set()
        with gzip.open(path,'rt',encoding='utf-8') as stream:
            for line in stream:
                if not line.strip() or len(line)>(1<<20):raise ValueError('Empty or oversized native event')
                row=json.loads(line)
                if not isinstance(row,dict):raise ValueError('Native event must be an object')
                step,layer,stage,method=(row.get(k) for k in ('decode_step','layer','stage','method'))
                if (row.get('request_id')!=rid or row.get('document_group')!=context['groups'][rid]
                        or type(step) is not int or not 0<=step<n or type(layer) is not int or layer not in li
                        or stage not in si or method not in mi):
                    raise ValueError('Event request, physical layer, explicit stage or method differs')
                position=(((step*len(LAYERS)+li[layer])*len(STAGES)+si[stage])*len(methods)+mi[method])
                if seen[position]:raise ValueError('Duplicate native prediction event')
                seen[position]=1;count+=1
                if (row.get('scope')!=('cold_start' if step==0 else 'main')
                        or row.get('source_trace_sha256')!=context['registered'][rid]['trace_sha256']
                        or not _sha_value(row.get('state_sha256'))):
                    raise ValueError('Event scope, sealed state or source SHA differs')
                token=row.get('input_token_id')
                if type(token) is not int or token<0 or step in tokens and tokens[step]!=token:
                    raise ValueError('Methods do not share the consumed token identity')
                tokens[step]=token
                prediction,truth=_experts(row.get('predicted_experts')),_experts(row.get('native_selected_experts'))
                coordinate=step,layer
                if coordinate in truths and truths[coordinate]!=truth:
                    raise ValueError('Methods do not share native target truth')
                truths[coordinate]=truth;hit=len(set(prediction)&set(truth))
                recall,exact=row.get('recall_at_6'),row.get('exact_match')
                if (type(recall) not in (int,float) or not math.isfinite(recall) or abs(recall-hit/6)>1e-12
                        or type(exact) is not bool or exact!=(hit==6)):
                    raise ValueError('Stored metrics differ from native experts')
                fallback,reason=row.get('fallback'),row.get('fallback_reason')
                if (type(fallback) is not bool or reason is not None and (not isinstance(reason,str) or not reason)
                        or fallback!=(reason is not None)):
                    raise ValueError('Fallback metadata differs')
                reference=row.get('A_reference_sha256')
                if phase['dataset']=='gsm8k':
                    if method in ('A','zero'):
                        if not _sha_value(reference):raise ValueError('GSM A reference receipt is missing')
                        refs.add(reference)
                        if len(refs)>1:raise ValueError('GSM A reference changes within one request')
                    elif reference is not None:
                        raise ValueError('NN methods must not retain an A reference')
                elif reference is not None:raise ValueError('C4 must use freshly evaluated A, not an old partial reference')
                _candidate(context,row,rid,step)
                if method in keep:
                    yield {'request_id':rid,'decode_step':step,'layer':layer,'stage':stage,'method':method,
                        'scope':row['scope'],'recall_at_6':hit/6,'exact_match':hit==6,'fallback':fallback}
        if count!=request['expected_rows'] or not all(seen):
            raise ValueError('Native events do not cover the independent request manifest')
        _safe(request['folder'],'events.jsonl.gz',request['events_sha256'])
    _safe(phase['folder'],'complete.json',phase['sha256'])


def _json_bytes(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def _csv_bytes(rows):
    if not rows:raise ValueError('Expected a nonempty summary table')
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows);return stream.getvalue().encode()


def _install(path,data):
    path=Path(path)
    if path.exists():
        if path.is_symlink() or path.read_bytes()!=data:raise ValueError('Existing immutable result differs: '+str(path))
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
        os.replace(temp,path)
    finally:
        if os.path.exists(temp):os.unlink(temp)


def _bound(context,exploration):
    return {'protocol_sha256':PROTOCOL_SHA,'run_config_sha256':context['run_config_sha256'],
        'exploration_complete_sha256':exploration['sha256'],
        'exploration_manifest_sha256':exploration['manifest_sha256'],
        'source_sha256':context['sources'],'statistics_source_sha256':context['statistics_source_sha256'],
        'results_source_sha256':context['results_source_sha256']}


def _payloads(summary,details,context):
    tables={'accuracy_by_request.csv':summary['request_rows'],
        'accuracy_request_layer.csv':summary['request_layer_rows'],'accuracy_by_layer.csv':summary['layer_rows'],
        'accuracy_overall.csv':summary['overall_rows'],'coverage.csv':summary['coverage_rows']}
    result={name:_csv_bytes([{'dataset':details['dataset'],**row} for row in rows]) for name,rows in tables.items()}
    # Do not inherit stats' GSM-only limitation wording for the C4 panel.
    result['summary.json']=_json_bytes({**details,'overall_rows':summary['overall_rows'],
        'coverage_rows':summary['coverage_rows'],'aggregation':summary['aggregation'],
        'limitations':context['limitations'],'timing':TIMING_UNMEASURED,
        'zero_event_request_ids':sorted({r['request_id'] for r in summary['request_rows'] if not r['n_events']})})
    return result


def _outputs(folder,names,hashes):
    if not isinstance(hashes,dict) or set(hashes)!=set(names):raise ValueError('Derived output inventory differs')
    for name,wanted in hashes.items():_safe(folder,name,wanted)


def _complete(folder,expected,names):
    if not (folder/'complete.json').exists():return None
    done=read_json(_safe(folder,'complete.json'))
    if done.get('passed') is not True or any(done.get(k)!=v for k,v in expected.items()):
        raise ValueError('Accuracy completion differs from bound inputs')
    _outputs(folder,names,done.get('outputs'));return done


def _publish(context,phase,folder,payloads,lease_path):
    check_lease(lease_path);fresh=_context(context['root'])
    for key in ('protocol_sha256','run_config_sha256','sources','statistics_source_sha256','results_source_sha256'):
        if fresh[key]!=context[key]:raise ValueError('Frozen identities changed during analysis')
    _safe(phase['folder'],'complete.json',phase['sha256'])
    v2_budget(sum(len(x) for x in payloads.values())+(1<<20),limit_bytes=LIMIT)
    for name,data in payloads.items():check_lease(lease_path);_install(folder/name,data)
    return {name:sha_file(folder/name) for name in payloads}


def _decision(summary,context,phase):
    if not summary['coverage_verified'] or not summary['coverage_complete']:
        raise ValueError('Exploration does not cover the independent frozen manifest')
    ranking=[r for r in summary['overall_rows']
             if r['scope']=='main' and r['stage']=='first' and r['method'] in METHODS]
    if len(ranking)!=2 or any(r['recall_at_6'] is None or r['exact_match'] is None for r in ranking):
        raise ValueError('No valid first-stage exploratory selection panel')
    ranking.sort(key=lambda r:(-r['recall_at_6'],-r['exact_match'],METHODS.index(r['method'])))
    coordinates=[c for c in _coordinates(context,phase['ids']) if c[1]>0]
    return {'passed':True,'winner':ranking[0]['method'],'stage':'first','scope':'main',
        'ranking':ranking,'complexity_tie_order':list(METHODS),'coverage_verified':True,
        'coverage_complete':True,'exploration_request_ids':phase['ids'],
        'n_expected_events_per_method':len(coordinates),'expected_coordinates_sha256':digest(coordinates)}


def _selection(context,exploration):
    selected=read_json(_safe(context['root'],'selection.json'))
    if (selected.get('passed') is not True or selected.get('winner') not in METHODS
            or selected.get('stage')!='first' or selected.get('scope')!='main'
            or any(selected.get(k)!=v for k,v in _bound(context,exploration).items())
            or not isinstance(selected.get('locked_at'),str) or not selected['locked_at']):
        raise ValueError('Selection is not bound to completed GSM exploration')
    folder=context['root']/'gsm8k/explore_summary'
    _outputs(folder,SUMMARY_FILES,selected.get('outputs'))
    summary=read_json(folder/'summary.json')
    decision=selected.get('decision')
    expected=_decision({'overall_rows':summary.get('overall_rows',[]),
        'coverage_verified':True,'coverage_complete':True},context,exploration)
    if decision!=expected or summary.get('selection_decision')!=decision or selected['winner']!=decision['winner']:
        raise ValueError('Selection decision differs from the bound exploration summary')
    return selected


def _explore_expected(context,phase,selected):
    return {'phase':'gsm_explore_summary','dataset':'gsm8k','accuracy_only':True,'winner':selected['winner'],
        **_bound(context,phase),'selection_sha256':sha_file(context['root']/'selection.json'),
        'requests':GSM_HALF,'coverage_verified':True,'coverage_complete':True,'timing':TIMING_UNMEASURED,
        'global_goal_complete':False,'real_model_timing_measured':False}


def summarize_explore(root=ROOT,*,lease_path=None):
    root=Path(root).resolve();check_lease(lease_path)
    with (root/'results.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        context=_context(root);phase=_phase(context,'gsm_explore');folder=root/'gsm8k/explore_summary'
        if (root/'selection.json').exists():selected=_selection(context,phase)
        else:
            summary=stats.summarize_events(_events(context,phase,lease_path),phase['ids'],phase['methods'],
                layers=LAYERS,expected_coordinates=_coordinates(context,phase['ids']))
            decision=_decision(summary,context,phase)
            payloads=_payloads(summary,{'phase':'gsm_explore_summary','dataset':'gsm8k','accuracy_only':True,
                'requests':GSM_HALF,'selection_decision':decision,
                'interpretation':'Exploratory method lock only. Reused GSM and transductive history are not independent confirmation.'},context)
            hashes=_publish(context,phase,folder,payloads,lease_path)
            selected={'passed':True,'winner':decision['winner'],'stage':'first','scope':'main',
                **_bound(context,phase),'decision':decision,'outputs':hashes,'locked_at':now(),
                'interpretation':'Only GSM exploration outcomes selected NN1/NN3; no confirmation outcome was read. '
                    'Full GSM historical library still includes other confirmation documents outputs.',
                'limitations':context['limitations']}
            check_lease(lease_path);_install(root/'selection.json',_json_bytes(selected))
        expected=_explore_expected(context,phase,selected)
        reused=_complete(folder,expected,SUMMARY_FILES)
        if reused is not None:return reused
        result={'passed':True,**expected,'outputs':selected['outputs'],'completed_at':now()}
        check_lease(lease_path);_install(folder/'complete.json',_json_bytes(result));return result


def _comparison_rows(comparison,role,key,dataset):
    return [{'dataset':dataset,'comparison':comparison['comparison'],'comparison_role':role,
        'scope':comparison['scope'],'stage':comparison['stage'],**row} for row in comparison[key]]


def _confirm(root,dataset,lease_path):
    root=Path(root).resolve();check_lease(lease_path)
    with (root/'results.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        context=_context(root);exploration=_phase(context,'gsm_explore');selected=_selection(context,exploration)
        explore_marker=_complete(root/'gsm8k/explore_summary',_explore_expected(context,exploration,selected),SUMMARY_FILES)
        if explore_marker is None:raise ValueError('Completed exploratory summary is required')
        phase=_phase(context,'gsm_confirm' if dataset=='gsm8k' else 'c4_confirm',selected)
        folder=root/dataset/'confirm_summary';methods=['zero','A',selected['winner']]
        names=(*SUMMARY_FILES,'paired_by_request.csv','paired_request_layer.csv','paired_by_layer.csv',
            'paired_overall.csv','comparisons.json')
        if dataset=='gsm8k':names=(*names,*('full50_'+n for n in SUMMARY_FILES if n!='summary.json'))
        expected={'phase':'gsm_confirm_summary' if dataset=='gsm8k' else 'c4_confirm_summary',
            'dataset':dataset,'accuracy_only':True,'winner':selected['winner'],**_bound(context,exploration),
            'selection_sha256':sha_file(root/'selection.json'),'confirmation_complete_sha256':phase['sha256'],
            'confirmation_manifest_sha256':phase['manifest_sha256'],
            'exploration_summary_complete_sha256':sha_file(root/'gsm8k/explore_summary/complete.json'),
            'requests_confirmation':len(phase['ids']),'requests_descriptive':GSM_BANK if dataset=='gsm8k' else None,
            'history_request_count':GSM_BANK if dataset=='gsm8k' else C4_BANK,
            'coverage_verified':True,'coverage_complete':True,'timing':TIMING_UNMEASURED,
            'global_goal_complete':False,'real_model_timing_measured':False}
        reused=_complete(folder,expected,names)
        if reused is not None:return reused
        coordinates=_coordinates(context,phase['ids'])
        summary=stats.summarize_events(_events(context,phase,lease_path),phase['ids'],methods,
            layers=LAYERS,expected_coordinates=coordinates)
        if not summary['coverage_verified'] or not summary['coverage_complete']:
            raise ValueError('Confirmation lacks complete independent manifest coverage')
        comparisons=[];request_rows=[];request_layers=[];layer_rows=[];overall_rows=[]
        for stage in STAGES:
            for right in ('A','zero'):
                comparison=stats.paired_comparison(_events(context,phase,lease_path),selected['winner'],right,
                    phase['ids'],scope='main',stage=stage,layers=LAYERS,repetitions=2000,seed=17,
                    expected_coordinates=coordinates)
                if not comparison['coverage_verified'] or not comparison['coverage_complete']:
                    raise ValueError('Confirmation comparison lacks complete independent manifest coverage')
                role=('primary_conditional_cross_domain_first' if dataset=='c4' else 'supplementary_internal_first') \
                    if stage=='first' and right=='A' else ('supplementary_corrected' if right=='A' else 'secondary_descriptive_zero')
                request_rows.extend(_comparison_rows(comparison,role,'request_rows',dataset))
                request_layers.extend(_comparison_rows(comparison,role,'request_layer_rows',dataset))
                layer_rows.extend(_comparison_rows(comparison,role,'layer_rows',dataset))
                overall_rows.extend({'dataset':dataset,'comparison':comparison['comparison'],
                    'comparison_role':role,**row} for row in comparison['overall'].values())
                comparisons.append({k:v for k,v in comparison.items()
                    if k not in ('request_rows','request_layer_rows','layer_rows','limitation')})
        details={'phase':expected['phase'],'dataset':dataset,'accuracy_only':True,'requests':len(phase['ids']),
            'winner':selected['winner'],'interpretation':('Locked-method conditional/transductive cross-domain check; '
                'not new-population IID confirmation.' if dataset=='c4' else
                'Reused GSM internal evaluation; full50 is descriptive, not independent confirmation.')}
        payloads=_payloads(summary,details,context)
        if dataset=='gsm8k':
            all_ids=context['explore_ids']+context['gsm_confirm_ids']
            full=stats.summarize_events(itertools.chain(_events(context,exploration,lease_path,methods),
                _events(context,phase,lease_path)),all_ids,methods,layers=LAYERS,
                expected_coordinates=_coordinates(context,all_ids))
            if not full['coverage_verified'] or not full['coverage_complete']:
                raise ValueError('Descriptive GSM50 panel lacks independently complete coverage')
            for name,key in (('accuracy_by_request.csv','request_rows'),('accuracy_request_layer.csv','request_layer_rows'),
                ('accuracy_by_layer.csv','layer_rows'),('accuracy_overall.csv','overall_rows'),('coverage.csv','coverage_rows')):
                payloads['full50_'+name]=_csv_bytes([{'dataset':'gsm8k',**row} for row in full[key]])
        for name,rows in (('paired_by_request.csv',request_rows),('paired_request_layer.csv',request_layers),
            ('paired_by_layer.csv',layer_rows),('paired_overall.csv',overall_rows)):
            payloads[name]=_csv_bytes(rows)
        payloads['comparisons.json']=_json_bytes({'dataset':dataset,'comparisons':comparisons,
            'primary_protocol_endpoint':'locked winner minus A, C4 first/main; GSM internal and corrected supplementary',
            'limitations':context['limitations'],'timing':TIMING_UNMEASURED})
        hashes=_publish(context,phase,folder,payloads,lease_path)
        _safe(exploration['folder'],'complete.json',exploration['sha256'])
        _safe(root,'selection.json',expected['selection_sha256'])
        result={'passed':True,**expected,'outputs':hashes,'limitations':context['limitations'],'completed_at':now()}
        check_lease(lease_path);_install(folder/'complete.json',_json_bytes(result));return result


def summarize_gsm_confirm(root=ROOT,*,lease_path=None):
    return _confirm(root,'gsm8k',lease_path)


def summarize_c4_confirm(root=ROOT,*,lease_path=None):
    return _confirm(root,'c4',lease_path)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('command',choices=('summarize_explore','summarize_gsm_confirm','summarize_c4_confirm'))
    parser.add_argument('--root',default=str(ROOT));parser.add_argument('--lease-path')
    args=parser.parse_args()
    print(json.dumps(globals()[args.command](args.root,lease_path=args.lease_path),ensure_ascii=False,allow_nan=False))


if __name__=='__main__':main()
