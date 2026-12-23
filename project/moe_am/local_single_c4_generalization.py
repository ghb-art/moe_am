"""Cross-task C4 replay against the frozen 50-request GSM8K history.

This guarded worker samples five full-length and all eight natural-EOS C4
traces without using expert outcomes, validates their bytes, and compares the
CPU local single-stage reference with an explicit Triton fused implementation.
It does not resume the old C4 controller or regenerate requests.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import statistics

from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file
from .five_core_live import _cpu_ids, _csv
from .local_single_benchmark import _commit, _inputs, _receipt, _stage_receipt
from .local_single_pipeline import PRIOR, REVISION, budget, validate_config

LAYERS = tuple(range(2, 27))
SEED = 17


def residual_pair(residual, layer):
    """Separate source E0 input from the target's true pre-Gate input."""
    if type(layer) is not int or layer not in LAYERS:
        raise ValueError('Unknown target layer')
    return residual[layer-2], residual[layer-1]


def select_samples(rows, metadata, *, seed=SEED, full_count=5):
    """Select using only IDs, decode length and natural stop reason."""
    by_id = {str(r['id']):r for r in rows}
    if len(by_id) != len(rows) or set(by_id) != set(metadata):
        raise ValueError('C4 request and metadata identities differ')
    eos, full = [], []
    for rid, row in sorted(by_id.items()):
        meta = metadata[rid]
        if (row.get('dataset') != 'c4' or meta.get('dataset') != 'c4'
                or meta.get('id') != rid or meta.get('document_group') != row.get('document_group')
                or meta.get('input_ids') != row.get('input_ids') or len(row['input_ids']) != 256
                or meta.get('prompt_length') != 256 or meta.get('passed') is not True):
            raise ValueError('C4 request and trace metadata disagree')
        n = meta.get('n_decode')
        if type(n) is not int or not 0 <= n <= 64 or len(meta.get('generated_token_ids',[])) != n+1:
            raise ValueError('C4 decode length is invalid')
        if meta.get('stop_reason') == 'eos': eos.append(rid)
        elif meta.get('stop_reason') == 'max_new_tokens' and n == 64: full.append(rid)
        else: raise ValueError('Unknown natural stop reason or full length')
    if len(full) < full_count:
        raise ValueError('Not enough full-length C4 requests')
    chosen = sorted(random.Random(seed).sample(full, full_count) + eos)
    return {'seed':seed, 'selection_rule':'all natural EOS plus seed-17 sample of full decode requests',
            'full_count':full_count, 'eos_available':len(eos), 'full_available':len(full),
            'ids':chosen, 'stratified_on_observed_length':True}


def token_overlap(c4_rows, gsm_rows):
    """Token 5-gram check is not a substitute for cross-dataset text grouping."""
    def grams(row):
        ids = row['input_ids']
        return {tuple(ids[i:i+5]) for i in range(max(0,len(ids)-4))}
    c4grams = [grams(r) for r in c4_rows]; gsmgrams = [grams(r) for r in gsm_rows]
    best, over = 0., 0
    for a in c4grams:
        for b in gsmgrams:
            score = len(a & b)/len(a | b) if a | b else 0.
            best = max(best, score); over += int(score >= .90)
    return {'pairs':len(c4grams)*len(gsmgrams),'max_token_5gram_jaccard':best,
            'pairs_at_least_0_90':over,
            'note':'Token-prefix overlap only; C4/GSM8K original texts were grouped separately, so cross-dataset text near-duplicate exclusion is unproven.'}


def compare(cpu, fused):
    from .five_core_evaluation import _tensor_sha
    a,b = list(_cpu_ids(cpu)),list(_cpu_ids(fused))
    keys = ('candidate','fallback_reason','raw_candidates','valid_candidates')
    equality = {key+'_equal':cpu.get(key)==fused.get(key) for key in keys}
    equality['top6_set_equal'] = set(a) == set(b)
    equality['bf16_state_equal'] = _tensor_sha(cpu['state']) == _tensor_sha(fused['state'])
    if fused.get('projection_backend') != 'triton' or fused.get('match_backend') != 'triton':
        raise RuntimeError('Triton request silently changed backend')
    return a,b,equality


def _metadata(source, rows, collect):
    byid = {str(row['id']):row for row in rows}
    result = {}; paths = {}
    for path in (source/'trace_metadata').glob('c4_*.json'):
        meta = read_json(path); rid = str(meta.get('id'))
        if rid in result or rid not in byid or meta.get('identity') != collect.get('identity'):
            raise ValueError('C4 metadata is duplicate or collection identity changed')
        result[rid] = meta; paths[rid] = path
    if len(result) != 200 or len(rows) != 200:
        raise ValueError('Expected the entire 200-request C4 sampling frame')
    return result, paths


def _selected_manifest(source, rows, metadata, meta_paths, collect, gsm_records):
    selected = select_samples(rows, metadata)
    if selected['eos_available'] != 8 or selected['full_available'] != 192 or len(selected['ids']) != 13:
        raise ValueError('C4 fixed natural length strata differ from audited source')
    byid = {str(x['id']):x for x in rows}
    gsm_ids = {str(x['id']) for x in gsm_records}
    gsm_groups = {x['document_group'] for x in gsm_records}
    gsm_input_sha = {hashlib.sha256(json.dumps(x['input_ids'],separators=(',',':')).encode()).hexdigest()
                     for x in gsm_records}
    if len(gsm_ids)!=50 or len(gsm_groups)!=50:
        raise ValueError('The fixed GSM8K history must have 50 different source groups')
    items=[]
    for rid in selected['ids']:
        row, meta = byid[rid], metadata[rid]
        ids_sha = hashlib.sha256(json.dumps(row['input_ids'],separators=(',',':')).encode()).hexdigest()
        if (rid in gsm_ids or row['document_group'] in gsm_groups or ids_sha in gsm_input_sha
                or ids_sha != row.get('input_ids_sha256')):
            raise ValueError('Cross-task source/group/token identity collision')
        path = source / meta['trace_path']
        if not path.resolve().is_relative_to(source.resolve()) or path.is_symlink() or not path.is_file():
            raise ValueError('Unsafe C4 trace path')
        items.append({'id':rid, 'document_group':row['document_group'], 'input_ids_sha256':ids_sha,
            'source':row['source'], 'text_sha256':row['text_sha256'], 'prompt_length':256,
            'stop_reason':meta['stop_reason'], 'n_decode':meta['n_decode'],
            'trace_path':str(path),'trace_sha256':meta['trace_sha256'],
            'metadata_path':str(meta_paths[rid]),'metadata_sha256':sha_file(meta_paths[rid])})
    selected['items'] = items
    selected['history'] = {'dataset':'gsm8k','requests':50,'excluded_id_and_group':True,
                           'online_policy':'current request completed decode positions u>=1 only'}
    selected['token_overlap'] = token_overlap([byid[rid] for rid in selected['ids']], gsm_records)
    selected['interpretation'] = ('Eight EOS cases are deliberately oversampled; main estimates are not '
        'representative population averages. Existing C4 prefixes all have 256 input tokens. '
        'Cross-task exact hashes/IDs and token 5-grams do not prove disjoint original-text near-duplicate groups.')
    return selected


def run(job):
    if job.get('stage') != 'c4_cross_validation' or job.get('model_revision') != REVISION:
        raise ValueError('Unexpected validation stage or model revision')
    output=Path(job['output_dir']);cache=output/'triton_cache'
    if output.is_symlink() or cache.is_symlink():
        raise ValueError('Output or private compiler cache cannot be a symlink')
    cache.mkdir(parents=True,exist_ok=True)
    # This precedes torch, Triton and any kernel module import in this worker.
    os.environ['TRITON_CACHE_DIR']=str(cache)
    import torch
    from safetensors.torch import load_file
    from .five_core_evaluation import _tensor_sha
    from .history_capture_v2 import GateBank
    from .local_single_reference import SingleSharedLocalIndex
    from .local_single_fused_adapter import FusedHistory

    config = read_json(job['run_config_path'])
    _, execution, _, _ = validate_config(config['config'])
    check_lease(job['lease_path']); budget(32 << 20, execution=execution)
    records, gate, gsm_manifest, prompts, items, binding, precision, settings = _inputs(dict(job,stage='smoke'))
    source = Path(gsm_manifest['source_dir'])
    collect_path = source/'collect/complete.json'; calibration_path=source/'route_replay_audit.json'
    if sha_file(collect_path) != gsm_manifest['collect_sha256'] or sha_file(calibration_path) != gsm_manifest['calibration_sha256']:
        raise ValueError('Frozen collection/calibration SHA differs')
    collect, calibration = read_json(collect_path), read_json(calibration_path)
    if (collect.get('passed') is not True or collect.get('request_count') != 250
            or calibration.get('passed') is not True or calibration.get('route_mode') != 'native'
            or calibration.get('invalid_router_states') or calibration.get('collection_complete_sha256') != sha_file(collect_path)):
        raise ValueError('Global native router calibration is incomplete')
    requests_path=source/'requests.jsonl'
    if sha_file(requests_path) != gsm_manifest['requests_sha256']:
        raise ValueError('Frozen sampling request SHA differs')
    all_rows=[json.loads(line) for line in requests_path.read_text().splitlines() if line.strip()]
    c4rows=[r for r in all_rows if r.get('dataset')=='c4']
    metadata, meta_paths=_metadata(source,c4rows,collect)
    selection=_selected_manifest(source,c4rows,metadata,meta_paths,collect,records)
    base=output/'c4_cross_validation'; base.mkdir(parents=True,exist_ok=True)
    selection_path=base/'selection.json'
    if selection_path.exists() and read_json(selection_path) != selection:
        raise ValueError('Frozen C4 selection or metadata changed')
    if not selection_path.exists(): atomic_json(selection_path,selection)
    selected_by_id={x['id']:x for x in selection['items']}
    reference=SingleSharedLocalIndex(records,gate,layers=LAYERS,lease_path=job['lease_path'])
    fused=FusedHistory(records,gate,layers=LAYERS,capacity=64,lease_path=job['lease_path'],backend='triton')
    summaries=[];files=[selection_path];total_events=0;mismatch_events=0
    for rid in selection['ids']:
        check_lease(job['lease_path']);budget(4 << 20,execution=execution)
        item=selected_by_id[rid];folder=base/'requests'/hashlib.sha256(rid.encode()).hexdigest()[:24]
        trial_id=hashlib.sha256((job['identity']+':c4:'+rid).encode()).hexdigest()
        if sha_file(item['metadata_path'])!=item['metadata_sha256'] or sha_file(item['trace_path'])!=item['trace_sha256']:
            raise ValueError('C4 selected trace or metadata SHA differs')
        done=_receipt(folder/'complete.json',trial_id)
        if done is None:
            meta=metadata[rid]; trace=load_file(item['trace_path'],device='cpu'); n=item['n_decode']
            expected={'a':(n,27,2048),'ffn':(n,27,2048),'router_residual':(n,26,2048),
                'router_logits':(n,26,64),'expert_ids':(n,26,6),'expert_weights':(n,26,6),
                'input_token_ids':(n,),'decode_steps':(n,)}
            if any(k not in trace or tuple(trace[k].shape)!=shape for k,shape in expected.items()):
                raise ValueError('C4 native trace shapes differ')
            if any(trace[k].dtype!=torch.bfloat16 for k in ('a','ffn','router_residual')):
                raise ValueError('C4 branches and residuals must be native BF16')
            if (any(trace[k].dtype!=torch.float32 for k in ('router_logits','expert_weights'))
                    or any(trace[k].dtype!=torch.int64 for k in ('expert_ids','input_token_ids','decode_steps'))
                    or trace['decode_steps'].tolist()!=list(range(n))):
                raise ValueError('C4 router, token or decode-step dtypes differ')
            if trace['input_token_ids'].tolist()!=meta['generated_token_ids'][:-1]:
                raise ValueError('C4 consumed decode IDs differ from actual generation')
            ref=reference.for_request(item,capacity=64,audit=False)
            cand=fused.for_request(item,audit=True)
            folder.mkdir(parents=True,exist_ok=True)
            path=folder/'events.jsonl.gz';tmp=folder/'.events.jsonl.gz.partial'
            layers={l:{'events':0,'cpu_recall_sum':0.,'fused_recall_sum':0.,'cpu_exact':0,
                'fused_exact':0,'mismatch_events':0,'cpu_fallback':0,'fused_fallback':0} for l in LAYERS}
            count=mismatch=0
            with torch.inference_mode(),gzip.open(tmp,'wt',encoding='utf-8') as stream:
                for step in range(n):
                    check_lease(job['lease_path'])
                    a=trace['a'][step].to(gate.device);m=trace['ffn'][step].to(gate.device)
                    residual=trace['router_residual'][step].to(gate.device)
                    for obj in (ref,cand):obj.begin_token(step);obj.reveal('m',0,m[0])
                    for layer in LAYERS:
                        for obj in (ref,cand):obj.reveal('a',layer-1,a[layer-1])
                        z,native_z=residual_pair(residual,layer)
                        if not torch.equal((z+m[layer-1])+a[layer],native_z):
                            raise ValueError('C4 native BF16 residual reconstruction differs')
                        c=ref.first(layer,z);f=cand.first(layer,z)
                        cpu_ids,fused_ids,equality=compare(c,f)
                        native=trace['expert_ids'][step,layer-1].tolist()
                        if len(set(native))!=6:raise ValueError('Invalid original native experts')
                        # z is the earlier trigger state. Calibration must use
                        # the *target layer's* original pre-Gate residual.
                        native_logits,native_weights,native_ids=gate.native_details(layer,native_z)
                        if (not torch.equal(native_logits.detach().reshape(-1).cpu(),trace['router_logits'][step,layer-1])
                            or not torch.equal(native_weights.detach().reshape(-1).cpu(),trace['expert_weights'][step,layer-1])
                            or not torch.equal(native_ids.detach().reshape(-1).cpu(),trace['expert_ids'][step,layer-1])):
                            raise ValueError('C4 real residual native gate replay differs')
                        is_mismatch=not all(equality.values());count+=1;mismatch+=int(is_mismatch)
                        event={'decode_step':step,'target_layer':layer,'native_experts':native,
                            'cpu_ids':cpu_ids,'fused_ids':fused_ids,
                            'cpu_candidate':c.get('candidate'),'fused_candidate':f.get('candidate'),
                            'cpu_fallback':c.get('fallback_reason'),'fused_fallback':f.get('fallback_reason'),
                            'cpu_state_sha256':_tensor_sha(c['state']),'fused_state_sha256':_tensor_sha(f['state']),
                            'cpu_raw_candidates':c.get('raw_candidates'),'fused_raw_candidates':f.get('raw_candidates'),
                            'cpu_valid_candidates':c.get('valid_candidates'),'fused_valid_candidates':f.get('valid_candidates'),
                            'equality':equality,'cpu_recall':len(set(cpu_ids)&set(native))/6.,
                            'fused_recall':len(set(fused_ids)&set(native))/6.,
                            'cpu_exact':set(cpu_ids)==set(native),'fused_exact':set(fused_ids)==set(native)}
                        stream.write(json.dumps(event,allow_nan=False,separators=(',',':'))+'\n')
                        if step>0:
                            cell=layers[layer];cell['events']+=1;cell['cpu_recall_sum']+=event['cpu_recall']
                            cell['fused_recall_sum']+=event['fused_recall'];cell['cpu_exact']+=event['cpu_exact']
                            cell['fused_exact']+=event['fused_exact'];cell['mismatch_events']+=is_mismatch
                            cell['cpu_fallback']+=c.get('fallback_reason') is not None
                            cell['fused_fallback']+=f.get('fallback_reason') is not None
                        for obj in (ref,cand):obj.reveal('m',layer-1,m[layer-1])
                    for obj in (ref,cand):obj.reveal('a',26,a[26]);obj.finish_token()
                    del a,m,residual
            if count != n*len(LAYERS):raise ValueError('C4 event coverage incomplete')
            check_lease(job['lease_path']);budget(2<<20,execution=execution);tmp.replace(path)
            layer_rows=[]
            for layer,cell in sorted(layers.items()):
                nmain=cell['events'];layer_rows.append({'request_id':rid,'target_layer':layer,'main_events':nmain,
                    **{k:(cell[k]/nmain if nmain else None) for k in ('cpu_recall_sum','fused_recall_sum','cpu_exact','fused_exact','cpu_fallback','fused_fallback')},
                    'main_mismatch_events':cell['mismatch_events']})
            summary={'request_id':rid,'stop_reason':item['stop_reason'],'decode_steps':n,
                     'events':count,'mismatches':mismatch,'layers':layer_rows,'trace_sha256':item['trace_sha256']}
            atomic_json(folder/'summary.json',summary)
            done=_commit(folder,trial_id,{'request_id':rid,'events':count,'mismatches':mismatch},
                         ['summary.json','events.jsonl.gz'])
            del trace,ref,cand;gc.collect()
        row=read_json(folder/'summary.json');summaries.append(row);total_events+=row['events'];mismatch_events+=row['mismatches']
        files.extend([folder/'complete.json',folder/'summary.json',folder/'events.jsonl.gz'])
    if len(summaries)!=13:raise ValueError('All 13 selected C4 requests are required')
    layer_rows=[row for request in summaries for row in request['layers']]
    _csv(base/'accuracy_by_request_layer.csv',layer_rows)
    valid=[row for row in layer_rows if row['main_events']]
    report={'passed':True,'requests':len(summaries),'events_including_cold_start':total_events,
        'mismatch_events_including_cold_start':mismatch_events,'exact_event_equivalence':mismatch_events==0,
        'cpu_recall_at_6':statistics.mean(x['cpu_recall_sum'] for x in valid),
        'fused_recall_at_6':statistics.mean(x['fused_recall_sum'] for x in valid),
        'cpu_exact_match':statistics.mean(x['cpu_exact'] for x in valid),
        'fused_exact_match':statistics.mean(x['fused_exact'] for x in valid),
        'main_weighting':'request and target layer equally, first decode excluded; EOS stratum deliberately oversampled',
        'selected_request_ids':selection['ids'],'history_requests':50,
        'original_text_near_duplicate_exclusion':'unproven; groups created per dataset',
        'backend_requested':'triton','compiler_cache':str(cache),'precision':precision,'precision_settings':settings}
    atomic_json(base/'summary.json',report);files.extend([base/'summary.json',base/'accuracy_by_request_layer.csv'])
    return _stage_receipt(job,files,requests=13,events=total_events,mismatches=mismatch_events)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True,type=Path)
    args=parser.parse_args()
    try:run(read_json(args.job))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
