"""Read-only reanalysis of SHA-bound Kineto traces; no GPU or model use.

Produces a separate supplementary JSON.  Kernel streams are identified from
same-name CPU/GPU annotations and correlated CUDA launches, never by guessing
which stream is busiest.  Original traces and scientific receipts are unmodified.
"""
from __future__ import annotations
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path

ROOT=Path('/opt/moe/data/results/deepseek_gamma_async_system_v1')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def marker_stream(events,name):
    cpu=[x for x in events if x.get('name')==name and x.get('cat')=='user_annotation' and x.get('ph')=='X']
    if len(cpu)!=1:raise ValueError('Expected exactly one CPU user annotation: '+name)
    mark=cpu[0];start=mark['ts'];end=start+mark['dur'];external=mark.get('args',{}).get('External id')
    if external is None:raise ValueError('CPU annotation missing external ID')
    gpu=[x for x in events if x.get('name')==name and x.get('cat')=='gpu_user_annotation'
         and x.get('ph')=='X' and x.get('args',{}).get('External id')==external]
    if len(gpu)!=1:raise ValueError('Expected one matching GPU annotation: '+name)
    correlations={x.get('args',{}).get('correlation') for x in events
        if x.get('cat') in ('cuda_runtime','cuda_driver') and x.get('ph')=='X'
        and x.get('pid')==mark.get('pid') and x.get('tid')==mark.get('tid')
        and start<=x.get('ts',-1)<=end}
    correlations.discard(None)
    kernels=[x for x in events if x.get('cat')=='kernel' and x.get('args',{}).get('correlation') in correlations]
    streams={x.get('args',{}).get('stream') for x in kernels};streams.discard(None)
    devices={x.get('args',{}).get('device') for x in kernels};devices.discard(None)
    if len(streams)!=1 or len(devices)!=1 or gpu[0].get('tid') not in streams or gpu[0].get('pid') not in devices:
        raise ValueError('CPU launch and GPU annotation do not uniquely agree: '+name)
    return {'stream':next(iter(streams)),'device':next(iter(devices)),'external_id':external,
            'host_pid':mark.get('pid'),'host_tid':mark.get('tid'),
            'correlated_marker_kernels':len(kernels),'gpu_annotation_verified':True}


def union(intervals):
    out=[]
    for a,b in sorted(intervals):
        if b<=a:continue
        if out and a<=out[-1][1]:out[-1][1]=max(out[-1][1],b)
        else:out.append([a,b])
    return out


def overlap(a,b):
    a,b=union(a),union(b);i=j=0;both=0
    while i<len(a) and j<len(b):
        both+=max(0,min(a[i][1],b[j][1])-max(a[i][0],b[j][0]))
        if a[i][1]<=b[j][1]:i+=1
        else:j+=1
    left=sum(y-x for x,y in a);right=sum(y-x for x,y in b)
    return {'model_union_ns':left,'compared_union_ns':right,'intersection_ns':both,
            'overlap_fraction_of_compared':both/right if right else None}


def intervals(items):return [(round(x['ts']*1000),round((x['ts']+x['dur'])*1000)) for x in items]


def analyze(trace,mode):
    events=trace['traceEvents']
    model=marker_stream(events,'GAMMA_MODEL_STREAM_MARKER')
    predict=marker_stream(events,'GAMMA_PREDICTION_STREAM_MARKER')
    if model['device']!=predict['device'] or model['stream']==predict['stream']:
        raise ValueError('Markers do not identify distinct streams on one GPU')
    windows=[e for e in events if e.get('name')=='GAMMA_MEASURE_REQUEST'
             and e.get('cat')=='user_annotation' and e.get('ph')=='X']
    if len(windows)!=1:raise ValueError('Expected one CPU request annotation')
    window=windows[0];start=window['ts'];end=start+window['dur']
    def within(e):
        return (e.get('ph')=='X' and isinstance(e.get('ts'),(float,int)) and
            isinstance(e.get('dur'),(float,int)) and e['dur']>0 and start<=e['ts'] and e['ts']+e['dur']<=end)
    kernels=[x for x in events if x.get('cat')=='kernel' and within(x) and x.get('args',{}).get('device')==model['device']]
    mk=[x for x in kernels if x['args'].get('stream')==model['stream']]
    pk=[x for x in kernels if x['args'].get('stream')==predict['stream']]
    if not mk:raise ValueError('No model-stream kernels in request window')
    copies=[x for x in events if x.get('cat')=='gpu_memcpy' and within(x)
            and x.get('args',{}).get('device')==model['device']
            and x.get('args',{}).get('stream')==predict['stream']
            and 'dtoh' in x.get('name','').lower()]
    cpu_marks=[x for x in events if x.get('cat')=='user_annotation' and x.get('name')=='GAMMA_CPU_PREDICTOR_CORE' and within(x)]
    out={'method':mode,'model_stream':model,'prediction_stream':predict,
         'kernel_counts':{'model_stream':len(mk),'prediction_stream':len(pk)},
         'cpu_core_markers':len(cpu_marks),'gpu_overlap':None,'prediction_stream_d2h_overlap':None,
         'cpu_gpu_core_overlap':None,'cpu_gpu_reason':'Kineto did not record the 200 worker core annotations',
         'scope':'single independent 8-decode diagnostic including prefill; kernel overlap uses stream union, model stream includes snapshots and prediction stream includes maintenance; not formal timing',
         'trace_timebase':'Kineto Chrome trace GPU activity timestamps; intervals converted microseconds to nanoseconds',
         'prediction_kernel_names_top':Counter(x['name'] for x in pk).most_common(12)}
    if mode=='B-A':
        if not pk:raise ValueError('No prediction-stream kernels for B-A')
        out['gpu_overlap']=overlap(intervals(mk),intervals(pk))
        out['prediction_stream_d2h_count']=len(copies)
        if copies:out['prediction_stream_d2h_overlap']=overlap(intervals(mk),intervals(copies))
    elif mode=='B-C':
        out['prediction_stream_d2h_count']=len(copies)
        out['copy_stream_note']='CPU input transfer stream was not explicitly marked in this trace; attribution is unverified.'
    else:raise ValueError('Only async arms supported')
    return out


def run(output):
    receipt=json.loads((ROOT/'profile'/'complete.json').read_text());output=Path(output)
    if receipt.get('passed') is not True:raise ValueError('Original profile incomplete')
    base=ROOT/receipt['attempt'];results=[]
    for method in ('B-A','B-C'):
        path=base/f'kineto_{method}.json.gz';relative=str(path.relative_to(ROOT))
        wanted=receipt['outputs'][relative]
        if path.is_symlink() or digest(path)!=wanted:raise ValueError('Original trace SHA differs')
        with gzip.open(path,'rt',encoding='utf-8') as stream:trace=json.load(stream)
        result=analyze(trace,method);result.update(trace_relative=relative,trace_sha256=wanted)
        results.append(result);del trace
    if output.exists():raise FileExistsError('Refuse to overwrite supplementary output')
    output.parent.mkdir(parents=True,exist_ok=True)
    data={'source_profile_complete_sha256':digest(ROOT/'profile'/'complete.json'),'results':results,
          'cpu_policy':'CPU worker markers absent; CPU/GPU overlap is NA.',
          'limitation':'This diagnostic is not a replacement for formal request timing and has profiler overhead.'}
    tmp=output.with_name(output.name+'.partial')
    with tmp.open('x',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,output)
    return data


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
    print(json.dumps(run(args.output),ensure_ascii=False))

if __name__=='__main__':main()
