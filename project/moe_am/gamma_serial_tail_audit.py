"""Post-hoc CPU-only audit of sealed A-S/B-S timing events.

Input files are read-only and every committed request/profile output is
hash-verified before analysis.  This analysis never replaces the original
request-level result; its 100 ms tail threshold was chosen after observing the
data and is strictly an exploratory sensitivity calculation.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from .gamma_async_report import METHODS, REQUEST_IDS, _trial_index, summarize_trials

ROOT = Path('/opt/moe/data/results/deepseek_gamma_async_system_v1')
TAIL_US = 100_000.0


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as inp:
        for block in iter(lambda: inp.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    with Path(path).open(encoding='utf-8') as inp:
        return json.load(inp)


def checked(path, expected):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or sha(path) != expected:
        raise ValueError('Missing or changed committed artifact: ' + str(path))
    return path


def verified_stage(root, stage):
    controller = load(root / 'receipts' / (stage + '.json'))
    marker = checked(root / stage / 'complete.json', controller['stage_receipt_sha256'])
    result = load(marker)
    if (controller.get('passed') is not True or result.get('passed') is not True
            or result.get('stage') != stage or controller.get('stage') != stage
            or controller.get('identity') != result.get('identity')):
        raise ValueError('Stage identity or receipt differs: ' + stage)
    outputs = result.get('outputs')
    if not isinstance(outputs, dict) or not outputs:
        raise ValueError('Stage has no committed outputs')
    for relative, digest in outputs.items():
        if Path(relative).is_absolute():
            raise ValueError('Unsafe output path')
        path = root / relative
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError('Output escapes experiment root')
        checked(path, digest)
    return result, sha(marker)


def qtile(values, q):
    if not values:
        return None
    values = sorted(values)
    x = (len(values)-1)*q
    i = int(x); j = min(i+1,len(values)-1)
    return values[i] + (values[j]-values[i])*(x-i)


def describe(values):
    if not values:
        return {'n': 0, 'mean_us': None, 'p50_us': None, 'p95_us': None, 'p99_us': None}
    return {'n':len(values), 'mean_us':mean(values), 'p50_us':median(values),
            'p95_us':qtile(values,.95), 'p99_us':qtile(values,.99), 'max_us':max(values)}


def event_delay(event):
    start, end = event['cpu_e0_submit_ns'], event['cpu_id_ready_ns']
    if type(start) is not int or type(end) is not int or end < start:
        raise ValueError('Invalid CPU monotonic timing')
    return (end-start)/1000.0


def event_diagnostic(event):
    stamps = [event.get(x) for x in ('gpu_e0_offset_ns','gpu_prediction_start_offset_ns',
                                     'gpu_prediction_done_offset_ns','gpu_id_copy_done_offset_ns')]
    if any(type(v) is not int for v in stamps) or stamps != sorted(stamps):
        raise ValueError('GPU markers unavailable or out of order')
    return {'request_id':event['request_id'], 'round':event['round'],
            'decode_step':event['decode_step'], 'target_layer':event['target_layer'],
            'cpu_submit_to_ready_us':event_delay(event),
            'gpu_e0_to_prediction_start_us':(stamps[1]-stamps[0])/1000,
            'gpu_prediction_start_to_done_us':(stamps[2]-stamps[1])/1000,
            'gpu_prediction_done_to_id_copy_us':(stamps[3]-stamps[2])/1000,
            'candidate':event['candidate'], 'fallback_reason':event['fallback_reason']}


def analyze_events(trials, events):
    index = _trial_index(trials)
    grouped = defaultdict(dict); raw = {'A-S':[],'B-S':[]}; outliers=[]
    for event in events:
        method = event.get('method')
        if method not in raw:
            continue
        rid, rnd, step, layer = (event.get(x) for x in
                                 ('request_id','round','decode_step','target_layer'))
        if ((rid,rnd,method) not in index or type(step) is not int or
                not 0 <= step < index[rid,rnd,method]['decode_forwards'] or
                type(layer) is not int or not 2 <= layer <= 26):
            raise ValueError('Unexpected event coordinate')
        key=(rid,rnd,step,layer)
        if method in grouped[key]: raise ValueError('Duplicated event coordinate')
        grouped[key][method]=event
        delay=event_delay(event);raw[method].append(delay)
        if method=='B-S' and delay>TAIL_US:outliers.append(event_diagnostic(event))
    expected=sum(index[rid,rnd,'A-S']['decode_forwards']*25 for rid in REQUEST_IDS for rnd in range(3))
    if len(grouped)!=expected or any(set(e)!=set(raw) for e in grouped.values()):
        raise ValueError('Incomplete paired event coverage')
    if any(pair['A-S'].get('candidate')!=pair['B-S'].get('candidate') or
           pair['A-S'].get('fallback_reason')!=pair['B-S'].get('fallback_reason')
           for pair in grouped.values()):
        raise ValueError('A/B candidate or fallback mismatch')
    layers=[]
    for layer in range(2,27):
        diffs=[event_delay(v['B-S'])-event_delay(v['A-S']) for k,v in grouped.items() if k[3]==layer]
        layers.append({'target_layer':layer, 'events':len(diffs), 'mean_b_minus_a_us':mean(diffs),
                       'median_b_minus_a_us':median(diffs),
                       'b_faster_fraction':sum(x<0 for x in diffs)/len(diffs)})
    pairs=[]
    for rid in REQUEST_IDS:
        for rnd in range(3):
            a=index[rid,rnd,'A-S'];b=index[rid,rnd,'B-S']
            pairs.append({'request_id':rid, 'round':rnd,
                'a_request_ms':a['request_complete_ms'], 'b_request_ms':b['request_complete_ms'],
                'b_minus_a_request_ms':b['request_complete_ms']-a['request_complete_ms'],
                'b_minus_a_decode_ms':b['decode_ms']-a['decode_ms']})
    b_kept=[x for x in raw['B-S'] if x <= TAIL_US]
    timing=summarize_trials(trials)
    return {'formal_request_comparison':timing['contrasts']['rms_saving'],
            'formal_comparison_expression':'A-S minus B-S, milliseconds',
            'event_scope':'CPU submit to CPU ID ready; pooled events; not GPU E0 timing',
            'a_events':describe(raw['A-S']), 'b_events':describe(raw['B-S']),
            'posthoc_threshold_us':TAIL_US,
            'b_events_without_posthoc_long_tail':describe(b_kept),
            'posthoc_removed_events':len(raw['B-S'])-len(b_kept),
            'outliers':outliers,
            'outlier_boundary_note':'GPU E0/start/done/copy are CUDA event offsets on the same device. E0→prediction-start includes unknown host submission and/or prior GPU work; it does not identify a cause.',
            'posthoc_note':'Threshold selected after inspection. Never remove events from the formal result or infer a corrected wall clock.',
            'candidate_and_fallback_equal':True},pairs,layers


def rows(path, items):
    if not items:raise ValueError('Empty CSV')
    with path.open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(items[0]));writer.writeheader();writer.writerows(items)
        stream.flush();os.fsync(stream.fileno())


def run(root, output):
    root=Path(root).resolve(); output=Path(output)
    if output.exists(): raise FileExistsError('Refuse to overwrite prior audit')
    request,rsha=verified_stage(root,'request');profile,psha=verified_stage(root,'profile')
    if request['identity']!=profile['identity']:raise ValueError('Request/profile identities differ')
    attempt=root/request['attempt']; trials=load(attempt/'trials.json')
    events=[]
    for path in sorted((attempt/'trials').glob('*/events.jsonl.gz')):
        with gzip.open(path,'rt',encoding='utf-8') as stream:
            for line in stream:
                e=json.loads(line)
                if e.get('method') in ('A-S','B-S'):events.append(e)
    analysis,pairs,layers=analyze_events(trials,events)
    output.mkdir(parents=True,exist_ok=False)
    rows(output/'paired_requests.csv',pairs);rows(output/'layer_differences.csv',layers)
    result={'passed':True, 'identity':request['identity'],
            'request_complete_sha256':rsha, 'profile_complete_sha256':psha,
            'request_outputs_sha_verified':len(request['outputs']),
            'profile_outputs_sha_verified':len(profile['outputs']),
            'request_analysis':analysis,
            'output_sha256':{'paired_requests.csv':sha(output/'paired_requests.csv'),
                             'layer_differences.csv':sha(output/'layer_differences.csv')},
            'script_sha256':sha(__file__)}
    path=output/'event_audit.json'
    with path.open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,ensure_ascii=False);f.write('\n');f.flush();os.fsync(f.fileno())
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=run(args.root,args.output)
    print(json.dumps({'passed':result['passed'], 'output':str(args.output),
                      'identity':result['identity'], 'event_audit_sha256':sha(args.output/'event_audit.json')}))


if __name__=='__main__':main()
