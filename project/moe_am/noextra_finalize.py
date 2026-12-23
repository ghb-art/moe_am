"""Verify and summarize the no-extra-storage local-routing experiment.

This module consumes committed receipts only. The paired timing evaluator is
also used by the guarded controller when deciding which candidate survives.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import statistics
import tempfile

from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file

ROOT = Path('/opt/moe/data/results/local_cross_layer_noextra_v1')
LIMIT = 24 << 30
METHODS = ('pure', 'baseline', 'A', 'final')
VERSIONS = ('A', 'B', 'C', 'D')


def _number(value):
    if value is None or value == '': return None
    try: result = float(value)
    except (ValueError, TypeError): return None
    return result if math.isfinite(result) else None


def _quantile(values, probability):
    values = sorted(values)
    if not values: return None
    p = (len(values)-1)*probability; lo = math.floor(p); hi = math.ceil(p)
    return values[lo] + (values[hi]-values[lo])*(p-lo)


def request_rows(run_dir, request_ids):
    """Validate the four-method, four-round, per-request atomic groups."""
    run_dir = Path(run_dir); done = read_json(run_dir/'complete.json')
    ids = list(request_ids)
    if (not done.get('passed') or done.get('mode') != 'run' or done.get('requests') != 5
            or done.get('rounds') != 4 or done.get('trials') != 80
            or done.get('request_ids') != ids or tuple(done.get('methods', ())) != METHODS
            or done.get('full_token_ids_equal') is not True
            or done.get('incomplete_sessions_excluded') is not True):
        raise ValueError('Complete fixed five-request/four-round run is required')
    if sha_file(run_dir/'request_latency.csv') != done.get('latency_sha256'):
        raise ValueError('Request latency output SHA differs')
    groups = done.get('group_receipts_sha256')
    if not isinstance(groups, dict) or len(groups) != 5:
        raise ValueError('Request-group inventory is incomplete')
    rows, visited, observed_groups = [], set(), set()
    for name, expected in sorted(groups.items()):
        if Path(name).name != name: raise ValueError('Unsafe request group path')
        group_path = run_dir/'groups'/name
        if group_path.is_symlink() or sha_file(group_path) != expected:
            raise ValueError('Request-group receipt SHA differs')
        group = read_json(group_path); rid = group.get('request_id')
        if (not group.get('passed') or group.get('identity') != done.get('identity')
                or rid not in ids or rid in observed_groups or not group.get('session')):
            raise ValueError('Request-group identity or session differs')
        observed_groups.add(rid); session = group['session']
        items = group.get('trials_sha256')
        if not isinstance(items, dict) or len(items) != 16:
            raise ValueError('One atomic request group requires 16 trials')
        for filename, wanted in items.items():
            if Path(filename).name != filename or filename in visited:
                raise ValueError('Unsafe or repeated trial name')
            visited.add(filename); path = run_dir/'trials'/filename
            if path.is_symlink() or sha_file(path) != wanted:
                raise ValueError('Trial SHA differs')
            trial = read_json(path)
            if (not trial.get('passed') or trial.get('identity') != done.get('identity')
                    or trial.get('request_id') != rid or trial.get('session') != session):
                raise ValueError('Trial identity, request or paired session differs')
            rows.append(trial)
    inventory = done.get('trials_sha256')
    if (observed_groups != set(ids) or not isinstance(inventory, dict)
            or set(inventory) != visited or any(inventory[k] != sha_file(run_dir/'trials'/k) for k in visited)):
        raise ValueError('Committed trial inventory differs from groups')
    expected = {(rid, method, rnd) for rid in ids for method in METHODS for rnd in range(4)}
    coords = {(r['request_id'],r.get('method'),r.get('round')) for r in rows}
    if len(rows) != 80 or coords != expected: raise ValueError('Trial coordinates differ')
    for rid in ids:
        sample = [r for r in rows if r['request_id'] == rid]
        tokens = {tuple(r.get('generated_token_ids', ())) for r in sample}
        stops = {r.get('stop_reason') for r in sample}
        if len(tokens) != 1 or not next(iter(tokens), ()) or len(stops) != 1:
            raise ValueError('Generated token IDs or stop reason differ across methods')
        if any(_number(r.get('request_wall_ms')) is None for r in sample):
            raise ValueError('Missing or nonfinite request wall time')
    return done, rows


def paired_candidate(run_dir, request_ids, *, seed=17, repetitions=2000):
    """Compute final minus A, first averaging the four rounds per request."""
    if seed != 17 or repetitions != 2000: raise ValueError('Frozen paired bootstrap settings differ')
    receipt, rows = request_rows(run_dir, request_ids)
    indexed = {(r['request_id'],r['method'],r['round']):r for r in rows}
    deltas = []
    for rid in request_ids:
        differences = []
        for rnd in range(4):
            a = indexed[(rid,'A',rnd)]; b = indexed[(rid,'final',rnd)]
            if a['session'] != b['session']: raise ValueError('Unpaired worker sessions')
            differences.append(float(b['request_wall_ms']) - float(a['request_wall_ms']))
        deltas.append(statistics.mean(differences))
    rng = random.Random(seed); n = len(deltas)
    draws = [statistics.mean(deltas[rng.randrange(n)] for _ in range(n)) for _ in range(repetitions)]
    mean = statistics.mean(deltas); low = _quantile(draws,.025); high = _quantile(draws,.975)
    memory = request_memory_gate(rows,request_ids)
    timing_passed = mean < 0 and high < 0
    return {'passed':timing_passed and memory['passed'], 'timing_passed':timing_passed,
            'request_memory_passed':memory['passed'],'request_memory':memory,'mean_delta_ms':mean,
            'ci_low_ms':low,'ci_high_ms':high,'per_request_delta_ms':dict(zip(request_ids,deltas)),
            'requests':n,'rounds_per_request':4,'seed':seed,'bootstrap_repetitions':repetitions,
            'confidence_scope':'conditional on the five fixed requests and paired experiment conditions',
            'run_receipt_sha256':sha_file(Path(run_dir)/'complete.json'),
            'version':receipt.get('version')}


def request_memory_gate(rows,request_ids):
    """Conservative, paired real-model memory check in addition to memory worker.

    No allocator is cleared between trials. Actual per-trial request peak and
    request-index steady/released readings must be present. A higher candidate
    maximum is retained as unresolved rather than explained away as noise.
    Separate per-event CPU-native/temporary analysis remains mandatory.
    """
    by={(r.get('request_id'),r.get('method'),r.get('round')):r for r in rows}
    quantities=(('gpu_peak','allocated_bytes'),('gpu_peak','reserved_bytes'),
                ('memory_after_index','rss_bytes'),('memory_after_index','pss_bytes'),
                ('memory_after_index','cuda_allocated_bytes'),('memory_after_index','cuda_reserved_bytes'),
                ('memory_after','rss_bytes'),('memory_after','pss_bytes'),
                ('memory_after','cuda_allocated_bytes'),('memory_after','cuda_reserved_bytes'))
    metrics={};missing=[];increased={}
    for group,field in quantities:
        a_values=[];b_values=[]
        for rid in request_ids:
            for rnd in range(4):
                a=by.get((rid,'A',rnd));b=by.get((rid,'final',rnd))
                if not a or not b:
                    missing.append(f'{rid}/{rnd}/trial');continue
                av=_memory_value(a,group,field);bv=_memory_value(b,group,field)
                if av is None or bv is None:missing.append(f'{rid}/{rnd}/{group}.{field}');continue
                a_values.append(av);b_values.append(bv)
        key=group+'.'+field
        if len(a_values)!=len(request_ids)*4 or len(b_values)!=len(request_ids)*4:continue
        deltas=[b-a for a,b in zip(a_values,b_values)]
        metrics[key]={'A_max':max(a_values),'candidate_max':max(b_values),
                      'paired_mean_delta':statistics.mean(deltas),'paired_min_delta':min(deltas),
                      'paired_max_delta':max(deltas)}
        if max(b_values)>max(a_values):increased[key]=max(b_values)-max(a_values)
    # Increment of request-owned index memory is measured against each trial's
    # same-session pre-index snapshot, without subtracting the model footprint.
    for field in ('rss_bytes','pss_bytes','cuda_allocated_bytes','cuda_reserved_bytes'):
        a_values=[];b_values=[]
        for rid in request_ids:
            for rnd in range(4):
                a=by.get((rid,'A',rnd));b=by.get((rid,'final',rnd))
                if not a or not b:continue
                av0=_memory_value(a,'memory_before',field);av1=_memory_value(a,'memory_after_index',field)
                bv0=_memory_value(b,'memory_before',field);bv1=_memory_value(b,'memory_after_index',field)
                if any(x is None for x in (av0,av1,bv0,bv1)):
                    missing.append(f'{rid}/{rnd}/index_increment.{field}');continue
                a_values.append(av1-av0);b_values.append(bv1-bv0)
        key='index_increment.'+field
        if len(a_values)!=len(request_ids)*4 or len(b_values)!=len(request_ids)*4:continue
        diffs=[b-a for a,b in zip(a_values,b_values)]
        metrics[key]={'A_max':max(a_values),'candidate_max':max(b_values),
                      'paired_mean_delta':statistics.mean(diffs),'paired_min_delta':min(diffs),
                      'paired_max_delta':max(diffs)}
        if max(b_values)>max(a_values):increased[key]=max(b_values)-max(a_values)
    return {'passed':not missing and not increased,'missing':missing,'increased_bytes':increased,
            'measurements':metrics,
            'note':'Strict observed maxima; an unexplained increase requires paired repeat/diagnosis and is not a pass. Separate allocation coverage is required.'}


def _read_csv(path):
    with Path(path).open(newline='',encoding='utf-8') as stream: return list(csv.DictReader(stream))


def _verified_output(base, receipt, name):
    outputs=receipt.get('outputs')
    if not isinstance(outputs,dict) or name not in outputs: raise ValueError('Missing output receipt: '+name)
    path=base/name
    if path.is_symlink() or sha_file(path)!=outputs[name]: raise ValueError('Changed output SHA: '+name)
    return path


def _accuracy(root, version):
    folder=root/'accuracy'/version; path=folder/'complete.json'
    if not path.is_file():return None
    rec=read_json(path); eq=root/'equivalence'/version/'full'/'complete.json'
    if (not rec.get('passed') or rec.get('requests')!=50 or rec.get('events')!=80000
            or rec.get('equivalence_sha256')!=sha_file(eq)):
        raise ValueError('Accuracy receipt differs from complete equivalence: '+version)
    rows=_read_csv(_verified_output(folder,rec,'accuracy_overall.csv'))
    return {'receipt':rec,'rows':rows,'sha256':sha_file(path)}


def _verify_live(root, version, enabled):
    """Ensure each of 50 actual generations checked all live prediction events."""
    folder=root/'request'/version/'verify';path=folder/'complete.json';done=read_json(path)
    if (not done.get('passed') or done.get('mode')!='verify' or done.get('version')!=version
            or done.get('enabled')!=enabled or done.get('requests')!=50 or done.get('trials')!=50
            or done.get('methods')!=['final'] or done.get('full_token_ids_equal') is not True):
        raise ValueError('Live 50-request candidate verification is incomplete')
    groups=done.get('group_receipts_sha256');trials=done.get('trials_sha256')
    if not isinstance(groups,dict) or len(groups)!=50 or not isinstance(trials,dict) or len(trials)!=50:
        raise ValueError('Live verification receipts are incomplete')
    if sha_file(folder/'request_latency.csv')!=done.get('latency_sha256'):
        raise ValueError('Live verification output changed')
    request_ids=set()
    for name,wanted in groups.items():
        if Path(name).name!=name or sha_file(folder/'groups'/name)!=wanted:
            raise ValueError('Live verification group changed')
        group=read_json(folder/'groups'/name);rid=group.get('request_id')
        files=group.get('trials_sha256')
        if (not group.get('passed') or group.get('identity')!=done.get('identity') or rid in request_ids
                or not isinstance(files,dict) or len(files)!=1):
            raise ValueError('Live verification group identity differs')
        request_ids.add(rid)
        name2,wanted2=next(iter(files.items()))
        if Path(name2).name!=name2 or trials.get(name2)!=wanted2 or sha_file(folder/'trials'/name2)!=wanted2:
            raise ValueError('Live verification trial changed')
        trial=read_json(folder/'trials'/name2);n=trial.get('real_decode_forwards')
        if (not trial.get('passed') or trial.get('identity')!=done.get('identity') or trial.get('request_id')!=rid
                or trial.get('session')!=group.get('session') or trial.get('method')!='final'
                or type(n) is not int or n<1 or trial.get('live_prediction_events_verified')!=n*25*2):
            raise ValueError('Live prediction event verification is incomplete')
    if len(request_ids)!=50 or request_ids!=set(done.get('request_ids',[])):
        raise ValueError('Live verification request inventory differs')
    return sha_file(path)


def _benchmark(root, version, selected=None):
    # Select only an explicitly matching, complete benchmark. Never combine
    # multiple incomparable runs or silently select the best result.
    matches=[]
    for path in sorted((root/'benchmark').glob('*/complete.json')):
        rec=read_json(path)
        if rec.get('passed') and version in rec.get('versions',[]):matches.append((path,rec))
    if not matches:return None
    if len(matches)>1:
        exact=[x for x in matches if x[1].get('versions')==['A',version]]
        if len(exact)==1:matches=exact
        elif version=='A':
            exact=[x for x in matches if x[1].get('versions')==['A']]
            if len(exact)==1:matches=exact
            elif selected and selected!='A':
                exact=[x for x in matches if x[1].get('versions')==['A',selected]]
                if len(exact)==1:matches=exact
    if len(matches)!=1:return {'ambiguous':True,'paths':[str(x[0]) for x in matches]}
    path,rec=matches[0]
    if rec.get('requests')!=5 or rec.get('rounds',0)<3:raise ValueError('Insufficient replay timing sample')
    rows=_read_csv(_verified_output(path.parent,rec,'timing_summary.csv'))
    return {'receipt':rec,'rows':[r for r in rows if r.get('method')==version],
            'sha256':sha_file(path),'path':str(path)}


def _memory_value(trial, name, field):
    value=trial.get(name)
    return _number(value.get(field)) if isinstance(value,dict) else None


def _mean(values):
    values=[v for v in values if v is not None]
    return statistics.mean(values) if values else None


def _request_summary(rows):
    result=[]
    for method in METHODS:
        sample=[r for r in rows if r['method']==method]
        row={'method':method,'trials':len(sample)}
        for field in ('request_wall_ms','prefill_first_token_ready_wall_ms','decode_wall_ms','decode_ms_per_token','real_decode_forwards'):
            vals=[_number(r.get(field)) for r in sample]
            row[field+'_mean']=_mean(vals);row[field+'_p50']=_quantile([x for x in vals if x is not None],.5)
            row[field+'_p95']=_quantile([x for x in vals if x is not None],.95)
        for name,field,label in [('memory_after_index','rss_bytes','rss_steady_bytes'),
                                 ('memory_after_index','pss_bytes','pss_steady_bytes'),
                                 ('memory_after_index','cuda_allocated_bytes','cuda_allocated_steady_bytes'),
                                 ('memory_after_index','cuda_reserved_bytes','cuda_reserved_steady_bytes'),
                                 ('gpu_peak','allocated_bytes','cuda_allocated_peak_bytes'),
                                 ('gpu_peak','reserved_bytes','cuda_reserved_peak_bytes')]:
            vals=[_memory_value(r,name,field) for r in sample]
            row[label+'_mean']=_mean(vals);row[label+'_max']=max((v for v in vals if v is not None),default=None)
        for field,label in [('rss_bytes','predictor_rss_increment_bytes'),('pss_bytes','predictor_pss_increment_bytes'),
                            ('cuda_allocated_bytes','predictor_cuda_allocated_increment_bytes'),
                            ('cuda_reserved_bytes','predictor_cuda_reserved_increment_bytes')]:
            pairs=[(_memory_value(r,'memory_before',field),_memory_value(r,'memory_after_index',field)) for r in sample]
            row[label+'_mean']=_mean([after-before for before,after in pairs if before is not None and after is not None])
        result.append(row)
    return result


def _atomic_csv(path, rows):
    if not rows: raise ValueError('Cannot write an empty CSV')
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.partial',dir=path.parent)
    try:
        with os.fdopen(fd,'w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            stream.flush();os.fsync(stream.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)


def _atomic_text(path, value):
    fd,name=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.partial',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as stream:
            stream.write(value);stream.flush();os.fsync(stream.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)


def _fmt(value, scale=1, places=3):
    value=_number(value)
    return '未测' if value is None else f'{value*scale:.{places}f}'


def _table(head, rows):
    def safe(x):return str(x).replace('|','\\|').replace('\n',' ')
    return '| '+' | '.join(map(safe,head))+' |\n| '+' | '.join(['---']*len(head))+' |\n'+''.join('| '+' | '.join(map(safe,row))+' |\n' for row in rows)


def _profile_breakdown(root):
    records=[]
    fields={'query_samples.json':('projection_cpu_submit_ms','projection_d2h_wall_ms','numpy_center_normalize_wall_ms'),
            'finite_samples.json':('finite_check_wall_ms',),
            'component_samples.json':('input_and_cast_gpu_ms','weight_cast_and_projection_gpu_ms',
                                     'rmsnorm_gpu_ms','gate_topk_gpu_ms','id_delivery_wait_ms',
                                     'matching_ms','mask_select_ms','value_fetch_transfer_ms',
                                     'residual_compose_ms','reveal_wall_ms','commit_wall_ms')}
    for scope in ('profile','profile_live'):
        path=root/scope/'complete.json'
        if not path.is_file():continue
        receipt=read_json(path)
        for name,keys in fields.items():
            source=path.parent/name
            if name not in receipt.get('outputs',{}) or sha_file(source)!=receipt['outputs'][name]:
                raise ValueError('Profile source changed: '+name)
            samples=read_json(source)
            for stage in ('first','corrected','history_commit'):
                subset=[x for x in samples if x.get('stage')==stage]
                for key in keys:
                    vals=[_number(x.get(key)) for x in subset];vals=[x for x in vals if x is not None]
                    if vals:
                        records.append({'scope':scope,'stage':stage,'measurement':key,'n':len(vals),
                                        'mean_ms':statistics.mean(vals),'p50_ms':_quantile(vals,.5),'p95_ms':_quantile(vals,.95)})
    return records


def finalize(job):
    """Commit a final summary after the controller has selected a version."""
    from .history_v2_budget import v2_budget
    root=Path(job['output_dir']).resolve();lease=job['lease_path']
    if root!=ROOT.resolve() or job.get('result_limit_bytes')!=LIMIT:
        raise ValueError('Dedicated root and 24 GiB budget required')
    check_lease(lease);v2_budget(16<<20,limit_bytes=LIMIT)
    audit=read_json(root/'audit.json');selection=read_json(root/'selection.json')
    if not audit.get('passed') or not selection.get('passed') or selection.get('version') not in VERSIONS:
        raise ValueError('Audited source and completed selection are required')
    for rel,wanted in selection.get('evidence_sha256',{}).items():
        path=(root/rel).resolve()
        if not path.is_relative_to(root) or sha_file(path)!=wanted:raise ValueError('Selection evidence changed: '+rel)
    version=selection['version'];ids=audit['timing_request_ids']
    run_rel=selection.get('request_run_rel',f'request/{version}/run')
    allowed={f'request/{version}/run',f'request/{version}/run_repeat1'}
    if run_rel not in allowed:raise ValueError('Unexpected selected request run path')
    run=(root/run_rel).resolve()
    if not run.is_relative_to(root):raise ValueError('Selected request run escapes result root')
    receipt, trials=request_rows(run,ids);paired=paired_candidate(run,ids)
    if version!='A':
        memory_rel=selection.get('memory_comparison_rel',f'memory/{version}/comparison.complete.json')
        if memory_rel not in (f'memory/{version}/comparison.complete.json',f'memory/{version}/repeat1/comparison.complete.json'):
            raise ValueError('Unexpected selected memory comparison path')
        memory_path=root/memory_rel;memory=read_json(memory_path)
        if not memory.get('passed') or memory.get('comparison_passed') is not True:
            raise ValueError('Selected candidate lacks passing strict memory comparison')
        _verify_live(root,version,selection.get('enabled'))
        if not paired['passed']:raise ValueError('Selected candidate lacks paired 95% latency improvement')
        incremental=selection.get('decisions',{}).get(version,{}).get('incremental_result')
        if incremental is not None:
            from .noextra_step_stats import paired_step
            checked=paired_step(root/'request'/version/'step',ids)
            if not checked.get('passed') or checked!=incremental:
                # The controller adds these two provenance fields after the
                # statistical calculation; compare the numeric result itself.
                selected={k:v for k,v in incremental.items() if k not in ('request_step_rel',)}
                if not checked.get('passed') or checked!=selected:
                    raise ValueError('Selected incremental improvement is not supported')
    if receipt.get('version')!=version or receipt.get('enabled')!=selection.get('enabled'):
        raise ValueError('Selected candidate and timing identity differ')
    request_summary=_request_summary(trials)
    profile=[]
    for name in ('profile','profile_live'):
        path=root/name/'complete.json'
        if not path.is_file():profile.append({'name':name,'status':'unmeasured'});continue
        rec=read_json(path)
        if not rec.get('passed'):raise ValueError('Profiling receipt failed: '+name)
        for filename,wanted in rec.get('outputs',{}).items():
            if Path(filename).name!=filename or sha_file(path.parent/filename)!=wanted:raise ValueError('Profile output changed')
        profile.append({'name':name,'status':'measured','receipt_sha256':sha_file(path),'scope':rec.get('input_placement','cpu_trace_replay')})
    results=[]
    for v in VERSIONS:
        eq=root/'equivalence'/v/'full'/'complete.json';decision=root/'decisions'/(v+'.json')
        entry={'version':v,'decision':read_json(decision) if decision.is_file() else None,
               'equivalence':read_json(eq) if eq.is_file() else None,
               'accuracy':_accuracy(root,v),'benchmark':_benchmark(root,v,version)}
        mem_rel=(entry['decision'] or {}).get('memory_receipt',f'memory/{v}/comparison.complete.json')
        if mem_rel not in (f'memory/{v}/comparison.complete.json',f'memory/{v}/repeat1/comparison.complete.json'):
            raise ValueError('Unexpected candidate memory comparison path')
        mem=root/mem_rel;entry['memory']=read_json(mem) if mem.is_file() else None
        results.append(entry)
    for item in results:
        if item['equivalence'] is not None:
            rec=item['equivalence']
            if not rec.get('passed') or rec.get('requests')!=50 or rec.get('events')!=80000:
                raise ValueError('A claimed complete equivalence is invalid')
    # At least selected-version accuracy must exist; A is mandatory as a baseline.
    if results[0]['accuracy'] is None or next(x for x in results if x['version']==version)['accuracy'] is None:
        raise ValueError('Selected version and A accuracy are required')
    by_method={r['method']:r for r in request_summary}
    measured_requests={version:by_method['final']}
    for v in ('B','C','D'):
        decision=next(item['decision'] for item in results if item['version']==v) or {}
        v_run=decision.get('request_run_rel',f'request/{v}/run')
        if v_run not in (f'request/{v}/run',f'request/{v}/run_repeat1'):
            raise ValueError('Unexpected candidate request run path')
        other=root/v_run/'complete.json'
        if not other.is_file() or v==version:continue
        _, other_rows=request_rows(other.parent,ids)
        measured_requests[v]=next(r for r in _request_summary(other_rows) if r['method']=='final')
    table=[]
    for item in results:
        v=item['version'];acc=item['accuracy'];bench=item['benchmark'];r=None
        if v=='A':r=by_method['A']
        else:r=measured_requests.get(v)
        for stage in ('first','corrected'):
            match=[x for x in acc['rows'] if x.get('scope')=='main' and x.get('stage')==stage
                   and x.get('method')==('old_local' if v=='A' else 'optimized')] if acc else []
            a=match[0] if len(match)==1 else {}
            t=[x for x in (bench.get('rows',[]) if bench else [])
               if x.get('stage')==stage and x.get('period')=='all' and x.get('layer')=='all']
            tok=[x for x in (bench.get('rows',[]) if bench else [])
                 if x.get('stage')=='both_token_wall' and x.get('layer')=='all']
            table.append({'version':v,'stage':stage,'recall_at_6':a.get('recall_at_6') or None,
                'exact_match':a.get('exact_match') or None,'request_wall_ms':r['request_wall_ms_mean'] if r else None,
                'predictor_event_ms':t[0].get('mean_ms') if len(t)==1 else None,
                'predictor_token_ms':tok[0].get('mean_ms') if len(tok)==1 else None,
                'rss_bytes':r['rss_steady_bytes_mean'] if r else None,
                'cuda_allocated_steady_bytes':r['cuda_allocated_steady_bytes_mean'] if r else None,
                'cuda_allocated_peak_bytes':r['cuda_allocated_peak_bytes_max'] if r else None,
                'cuda_reserved_steady_bytes':r['cuda_reserved_steady_bytes_mean'] if r else None,
                'cuda_reserved_peak_bytes':r['cuda_reserved_peak_bytes_max'] if r else None})
    decision_rows=[]
    for item in results:
        d=item['decision'] or {};eq=item['equivalence'];mem=item['memory']
        decision_rows.append([item['version'],d.get('status','未测'),d.get('reason',''),
            '通过' if eq and eq.get('passed') else '未测',
            '通过' if mem and mem.get('passed') and mem.get('comparison_passed') is True else ('未通过/不足' if mem else '未测')])
    summary=['# GSM8K 局部跨层执行开销实验','',
        f'最终保留版本：**{version}**。A 是本轮重测的上一版；未通过或未测的结果均不视为新性能结论。','',
        _table(['版本','决策','原因','50请求等价','严格内存'],decision_rows),
        '', '## 准确率与开销','',_table(['版本','阶段','Recall@6','完整集合命中率','完整请求 ms','事件 ms','每Token两阶段 ms','RSS bytes','GPU allocated稳态/峰值 bytes'],
          [[x['version'],x['stage'],_fmt(x['recall_at_6'],100,2),_fmt(x['exact_match'],100,2),
            _fmt(x['request_wall_ms']),_fmt(x['predictor_event_ms']),_fmt(x['predictor_token_ms']),
            _fmt(x['rss_bytes'],1,0),_fmt(x['cuda_allocated_steady_bytes'],1,0)+' / '+_fmt(x['cuda_allocated_peak_bytes'],1,0)] for x in table]),
        '', '完整请求四组在同 worker、5 条固定请求、每条 4 轮下测量；CPU 专家 ID 可用是预测事件终点。',
        '',_table(['方法','完整请求均值 ms','prefill 首Token均值 ms','decode均值 ms','每decode Token均值 ms'],
          [[r['method'],_fmt(r['request_wall_ms_mean']),_fmt(r['prefill_first_token_ready_wall_ms_mean']),
            _fmt(r['decode_wall_ms_mean']),_fmt(r['decode_ms_per_token_mean'])] for r in request_summary]),
        '',((f"候选减 A 的请求级配对差：{_fmt(paired['mean_delta_ms'])} ms，95% 区间 [{_fmt(paired['ci_low_ms'])}, {_fmt(paired['ci_high_ms'])}] ms；2000 次 bootstrap。")
            if version!='A' else
            (f"四组中的 final 和 A 均运行 A，属于 A 自身的计时重复；配对差 {_fmt(paired['mean_delta_ms'])} ms，95% 区间 [{_fmt(paired['ci_low_ms'])}, {_fmt(paired['ci_high_ms'])}] ms，不是新候选收益。")),
        '配对区间只描述这五条固定请求和本轮测试条件；不会据此推断吞吐收益。',
        '', '## profiling 与内存','',
        _table(['来源','状态','输入位置'],[[x['name'],x['status'],x.get('scope','未测')] for x in profile]),
        '候选行选择发生在 CPU，行号 GPU→CPU 等待不适用。同步和分配分项见对应 profiler 原始收据；profiling 不计入主计时。',
        '实际模型驻留、allocated/reserved、预测器单独存储和独立峰值见内存收据；RSS/PSS 噪声不可当作新增存储许可。','']
    if version=='A':summary.append('当前没有候选满足全部门槛，实际保留 A；具体失败或未测状态见上表。\n')
    allocator_evidence=root/'allocator_evidence.json'
    if allocator_evidence.is_file():
        summary.append('运行中的 NumPy OpenBLAS 库包含内部静态工作区池；glibc 堆和内存映射跟踪不能单独证明池内复用的峰值。只读库和符号证据见 allocator_evidence.json。\n')
    breakdown=_profile_breakdown(root)
    if breakdown:
        _atomic_csv(root/'profile_breakdown.csv',breakdown)
        summary.insert(-1,'分阶段操作及拷贝测量见 profile_breakdown.csv；记录了 profiler 探针开销，不能相加替代主墙钟。')
    check_lease(lease);_atomic_csv(root/'version_summary.csv',table);_atomic_csv(root/'request_summary.csv',request_summary)
    atomic_json(root/'paired_request_ci.json',paired)
    atomic_json(root/'setup_and_memory.json',{'selection':selection,'profile':profile,
        'request_setup':read_json(run/'setup.json'),'request_summary':request_summary,
        'memory_receipts':{r['version']:r['memory'] for r in results},
        'note':'Per-method trial peaks and independent candidate memory gates are distinct measurements.'})
    _atomic_text(root/'summary.md','\n'.join(summary))
    names=['version_summary.csv','request_summary.csv','paired_request_ci.json','setup_and_memory.json','summary.md']
    if breakdown:names.append('profile_breakdown.csv')
    if allocator_evidence.is_file():names.append('allocator_evidence.json')
    result={'passed':True,'version':version,'enabled':selection.get('enabled'),'requests_accuracy':50,
        'requests_timing':5,'trials':80,'paired_ci':paired,'selection_sha256':sha_file(root/'selection.json'),
        'request_complete_sha256':sha_file(run/'complete.json'),'finalizer_sha256':sha_file(__file__),
        'outputs':{name:sha_file(root/name) for name in names},'completed_at':now()}
    check_lease(lease);v2_budget(limit_bytes=LIMIT);atomic_json(root/'complete.json',result)
    return result


def partial(job):
    """Publish a clearly partial report without a final completion marker."""
    from .history_v2_budget import v2_budget
    root=Path(job['output_dir']).resolve();lease=job['lease_path']
    if root!=ROOT.resolve() or job.get('result_limit_bytes')!=LIMIT:
        raise ValueError('Dedicated root and 24 GiB budget required')
    check_lease(lease);v2_budget(8<<20,limit_bytes=LIMIT)
    audit=read_json(root/'audit.json')
    if not audit.get('passed'):raise ValueError('Input audit is absent')
    rows=[]
    for version in VERSIONS:
        eq=root/'equivalence'/version/'full';mismatch=eq/'mismatch.json'
        marker=eq/'complete.json';result=read_json(marker) if marker.is_file() else None
        dec=root/'decisions'/(version+'.json');decision=read_json(dec) if dec.is_file() else {}
        mem=root/'memory'/version/'comparison.complete.json';memrec=read_json(mem) if mem.is_file() else {}
        run=root/'request'/version/'run'/'complete.json';runrec=read_json(run) if run.is_file() else {}
        rows.append({'version':version,'equivalence_requests':len(list((eq/'requests').glob('*/complete.json'))),
            'equivalence_passed':bool(result and result.get('passed') and result.get('requests')==50),
            'mismatch_recorded':mismatch.is_file(),'decision_status':decision.get('status','未测'),
            'decision_reason':decision.get('reason',''),
            'memory_passed':(memrec.get('passed') and memrec.get('comparison_passed') is True) if memrec else None,
            'memory_reason':memrec.get('reason') if memrec else None,
            'request_complete':bool(runrec and runrec.get('passed')),
            'request_trials':runrec.get('trials') if runrec else None})
    breakdown=_profile_breakdown(root);out=root/'partial';out.mkdir(parents=True,exist_ok=True)
    _atomic_csv(out/'version_status.csv',rows)
    if breakdown:_atomic_csv(out/'profile_breakdown.csv',breakdown)
    text=['# 本轮局部跨层实验：部分结果','',
          '本文件只描述有收据的已完成工作；未完成的候选、准确率和真实请求时延均未作为结果。','',
          _table(['版本','已提交等价请求','全量等价','记录到差异','决策','原因','内存门槛','真实请求试次'],
            [[r['version'],r['equivalence_requests'],r['equivalence_passed'],r['mismatch_recorded'],
              r['decision_status'],r['decision_reason'],r['memory_passed'] if r['memory_passed'] is not None else '未测',
              r['request_trials'] if r['request_trials'] is not None else '未测'] for r in rows]),
          '', '独立 profiling 如已完成，分项见 profile_breakdown.csv；仪器本身的开销不能与正式时延混合。','']
    _atomic_text(out/'summary.md','\n'.join(text))
    names=['version_status.csv','summary.md']+(['profile_breakdown.csv'] if breakdown else [])
    result={'passed':True,'kind':'partial_report','finished':False,'completed_at':now(),
            'outputs':{name:sha_file(out/name) for name in names}}
    check_lease(lease);atomic_json(out/'complete.json',result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True)
    job=read_json(parser.parse_args().job)
    try: result=partial(job) if job.get('mode')=='partial' else finalize(job)
    except BusinessBusy: raise SystemExit(75)
    print(json.dumps(result,ensure_ascii=False,sort_keys=True))


if __name__=='__main__':main()
