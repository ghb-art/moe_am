"""Read-only SHA-bound audit of serial prediction Graph nodes in saved Kineto traces.

This does not initiate CUDA or run the model.  It separates GPU kernel activity
inside cudaGraphLaunch by Kineto correlation and compares graph topology on the
same fixed profiled request.  Profiler samples are not a timing benchmark.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT=Path('/opt/moe/data/results/deepseek_gamma_async_system_v1')


def sha(path):
    out=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):out.update(block)
    return out.hexdigest()


def _quantile(v,q):
    x=sorted(v)
    if not x:raise ValueError('Empty samples')
    p=(len(x)-1)*q;i=int(p);j=min(i+1,len(x)-1)
    return x[i]+(p-i)*(x[j]-x[i])


def marker_stream(events,name):
    cpu=[e for e in events if e.get('name')==name and e.get('cat')=='user_annotation' and e.get('ph')=='X']
    if len(cpu)!=1:raise ValueError('Missing or repeated CPU stream marker')
    c=cpu[0];ext=c.get('args',{}).get('External id')
    gpu=[e for e in events if e.get('name')==name and e.get('cat')=='gpu_user_annotation' and e.get('ph')=='X' and e.get('args',{}).get('External id')==ext]
    if ext is None or len(gpu)!=1:raise ValueError('No unique matching GPU stream marker')
    correlations={e.get('args',{}).get('correlation') for e in events
      if e.get('cat') in ('cuda_runtime','cuda_driver') and e.get('ph')=='X'
      and e.get('pid')==c.get('pid') and e.get('tid')==c.get('tid')
      and c['ts']<=e.get('ts',-1)<=c['ts']+c['dur']}
    correlations.discard(None)
    kernels=[e for e in events if e.get('cat')=='kernel' and e.get('args',{}).get('correlation') in correlations]
    streams={e.get('args',{}).get('stream') for e in kernels};devices={e.get('args',{}).get('device') for e in kernels}
    if len(streams)!=1 or len(devices)!=1 or None in streams or None in devices or gpu[0].get('tid') not in streams or gpu[0].get('pid') not in devices:
        raise ValueError('CPU launch and GPU annotation do not identify one stream/device')
    return {'stream':next(iter(streams)),'device':next(iter(devices)), 'host_pid':c['pid'], 'host_tid':c['tid']}


def analyze_events(events, *, expected=200):
    model=marker_stream(events,'GAMMA_MODEL_STREAM_MARKER')
    markers=[e for e in events if e.get('name')=='GAMMA_MEASURE_REQUEST' and e.get('cat')=='user_annotation' and e.get('ph')=='X']
    if len(markers)!=1:raise ValueError('One CPU request marker required')
    start=markers[0]['ts'];end=start+markers[0]['dur']
    launches=[e for e in events if e.get('cat')=='cuda_runtime' and e.get('name')=='cudaGraphLaunch'
        and e.get('ph')=='X' and e.get('pid')==model['host_pid'] and e.get('tid')==model['host_tid']
        and start<=e.get('ts',-1) and e['ts']+e.get('dur',0)<=end]
    if len(launches)!=expected:raise ValueError(f'Expected {expected} Graph launches, got {len(launches)}')
    ids=[e.get('args',{}).get('correlation') for e in launches]
    if None in ids or len(set(ids))!=expected:raise ValueError('Graph launch correlations not unique')
    keys=set(ids);grouped=defaultdict(list)
    for e in events:
        if e.get('cat')!='kernel' or e.get('ph')!='X':continue
        arg=e.get('args',{});cor=arg.get('correlation')
        if cor not in keys:continue
        if arg.get('stream')!=model['stream'] or arg.get('device')!=model['device']:
            raise ValueError('Prediction graph kernel on unexpected stream/device')
        if not (start<=e.get('ts',-1) and e['ts']+e.get('dur',0)<=end and e.get('dur',0)>0):
            raise ValueError('Graph kernel outside complete request interval')
        grouped[cor].append(e)
    if set(grouped)!=keys:raise ValueError('Graph launch without GPU kernels')
    samples=[];kernel_names=Counter()
    for e in launches:
        ks=grouped[e['args']['correlation']]
        for k in ks:kernel_names[k['name']]+=1
        samples.append({'kernels':len(ks),'kernel_sum_us':sum(k['dur'] for k in ks),
            'gpu_span_us':max(k['ts']+k['dur'] for k in ks)-min(k['ts'] for k in ks),
            'cpu_launch_us':e['dur']})
    def summary(field):
        v=[r[field] for r in samples]
        return {'mean':statistics.mean(v),'p50':_quantile(v,.5),'p95':_quantile(v,.95)}
    return {'launches':len(launches),'total_graph_kernels':sum(r['kernels'] for r in samples),
        'kernels_per_graph':summary('kernels'),'gpu_kernel_sum_us':summary('kernel_sum_us'),
        'gpu_graph_span_us':summary('gpu_span_us'),'cpu_graph_launch_us':summary('cpu_launch_us'),
        'model_stream':model,'kernel_names_top':kernel_names.most_common(25)}


def _bound_path(root,receipt,relative):
    rel=Path(relative)
    p=root/rel
    if rel.is_absolute() or not p.resolve().is_relative_to(root.resolve()) or p.is_symlink() or not p.is_file():
        raise ValueError('Unsafe source path')
    expected=receipt.get('outputs',{}).get(str(rel))
    if not expected or sha(p)!=expected:raise ValueError('Source digest mismatch: '+str(rel))
    return p,expected


def analyze_saved(root=ROOT):
    root=Path(root).resolve();marker=root/'profile'/'complete.json'
    receipt=json.loads(marker.read_text())
    if receipt.get('passed') is not True or receipt.get('stage')!='profile' or not receipt.get('identity'):
        raise ValueError('Expected a verified complete profile')
    attempt=Path(receipt['attempt'])
    manifest,_=_bound_path(root,receipt,attempt/'trials.json')
    trials=json.loads(manifest.read_text())
    selected=[r for r in trials if r.get('method') in ('A-S','B-S')]
    if len(selected)!=2 or {x['method'] for x in selected}!={'A-S','B-S'} or len({x['request_id'] for x in selected})!=1 or any(x.get('decode_forwards')!=8 or x.get('passed') is not True for x in selected):
        raise ValueError('A-S/B-S profiler request coverage differs')
    results={};trace_hashes={}
    for method in ('A-S','B-S'):
        path,digest=_bound_path(root,receipt,attempt/f'kineto_{method}.json.gz')
        with gzip.open(path,'rt',encoding='utf-8') as f: trace=json.load(f)
        results[method]=analyze_events(trace['traceEvents'],expected=200)
        trace_hashes[method]=digest
        del trace
    return {'identity':receipt['identity'],'source_profile_complete_sha256':sha(marker),
      'source_traces_sha256':trace_hashes,'request_id':selected[0]['request_id'],
      'scope':'one independent profile per variant, each 8 decode tokens × 25 targets, fixed request; profiling overhead applies; not a formal request benchmark',
      'results':results,
      'gamma_minus_native_gpu_kernel_sum_us':results['B-S']['gpu_kernel_sum_us']['mean']-results['A-S']['gpu_kernel_sum_us']['mean'],
      'limitations':['Graph kernel sums are device activity only and exclude CPU queue/ID delivery.',
                     'One profiler sample per variant cannot establish causal source of rare formal-request stalls.']}
