"""Full CPU/GPU single-trigger gamma-only retrieval on saved trajectories.

Both devices perform their own projection, key generation, exact matching,
BF16 composition and gamma-only gate.  This is an offline causal accuracy
worker; it does not run a model forward or benchmark asynchronous delivery.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import uuid

from .common import atomic_json, check_lease, now, read_json, sha_file
from .five_core_gate_boundary import _events, _state_sha, event_key
from .gamma_async_accuracy import (RESULT, REVISION, SOURCE, _checked, _cpu_rows,
        _load_records, _prior, _space, request_key, scoped_summary)
from .local_first_rms_ab_v1 import LAYERS, route_one, summarize


class GpuGammaGate:
    """Borrow native weights, keep FP32 retrieval and switch only final input."""
    __slots__=('bank','device','layers')
    def __init__(self,bank):
        if str(bank.device) != 'cuda:0':raise ValueError('Expected native CUDA gate bank')
        self.bank,self.device,self.layers=bank,bank.device,bank.layers
    def project(self,layer,value):return self.bank.project(layer,value)
    def native_details(self,layer,state):
        import torch
        result=route_one(self.bank,layer,state,'gamma_only')
        if not bool(torch.isfinite(result[0]).all()):
            raise ValueError('Nonfinite GPU gamma-only router logits')
        return result
    def route(self,layer,state,mode):
        if mode!='native':raise ValueError('Only frozen native gate interface accepted')
        return self.native_details(layer,state)[2].detach().reshape(-1).cpu()


def validate_job(job):
    if (not isinstance(job,dict) or job.get('stage')!='full_devices'
            or job.get('gpu') is not True or job.get('model_revision')!=REVISION
            or not job.get('identity') or not job.get('lease_path')
            or Path(job.get('output_dir','')).resolve()!=RESULT or RESULT.is_symlink()):
        raise ValueError('Expected a guarded full-device saved-trace accuracy job')
    return True


def _gpu_result(request,layer,z):
    """Explicit audit readback; never a timing or asynchronous implementation."""
    result=request.first_device(layer,z)
    ids=[int(x) for x in result['ids_device'].detach().cpu().tolist()]
    area,index,reason,count=(int(x.item()) for x in (result['area'],result['index'],
                                  result['reason'],result['match'].valid_candidates))
    reasons={0:None,1:'zero_query',2:'nonfinite_query',3:'no_history',
             4:'no_valid_candidate',5:'nonfinite_composed_state'}
    if reason not in reasons:raise ValueError('Unexpected GPU fallback reason')
    if area==0:
        rid,u=request.bank.index.coordinates[index];candidate={'request_id':rid,'decode_step':u}
    elif area==1:
        candidate={'request_id':request.inner.request_id,'decode_step':index}
    elif area==-1:candidate=None
    else:raise ValueError('Invalid selected GPU history region')
    if (reason==0)!=(candidate is not None):raise ValueError('GPU selection/fallback differs')
    return {'ids':ids,'state':result['state'],'candidate':candidate,
            'fallback_reason':reasons[reason],'valid_candidates':count,
            'raw_candidates':result['raw_candidates'],
            'query_keys':result['match'].query_keys.detach().cpu().numpy(),
            'query_valid':result['match'].query_valid.detach().cpu().numpy(),
            'query_zero':result['match'].query_zero.detach().cpu().numpy()}


def compare_queries(cpu,gpu):
    import numpy as np
    left,right=np.asarray(cpu['query_keys']),np.asarray(gpu['query_keys'])
    if left.shape!=(2,64) or right.shape!=(2,64):raise ValueError('Invalid query key geometry')
    if left.dtype!=np.float32 or right.dtype!=np.float32:raise ValueError('Query key dtype differs')
    finite=np.isfinite(left)&np.isfinite(right)
    difference=np.abs(left[finite]-right[finite])
    return {'query_key_max_abs':float(difference.max()) if difference.size else None,
            'query_key_nonfinite_coordinates':int((~finite).sum()),
            'query_valid_equal':bool(np.array_equal(cpu['query_valid'],gpu['query_valid'])),
            'query_zero_equal':bool(np.array_equal(cpu['query_zero'],gpu['query_zero']))}


def compare_offline_keys(cpu_history,gpu_history):
    """Compare same shared candidate coordinates and actual normalized keys."""
    import numpy as np
    if tuple(cpu_history.coordinates)!=gpu_history.index.coordinates:
        raise ValueError('CPU/GPU offline history coordinates differ')
    result=[]
    for layer in LAYERS:
        source=cpu_history.keys[layer];target=gpu_history.index.layers[layer]
        for name,gpu_key,gpu_valid in (('a',target.attention_key,target.attention_valid),
                                        ('old',target.old_moe_key,target.old_moe_valid)):
            left=source[name][0];right=gpu_key.detach().cpu().numpy()
            flags=gpu_valid.detach().cpu().numpy()
            if left.shape!=right.shape or left.dtype!=right.dtype or left.dtype!=np.float32:
                raise ValueError('CPU/GPU offline key geometry differs')
            finite=np.isfinite(left)&np.isfinite(right);difference=np.abs(left[finite]-right[finite])
            result.append({'layer':layer,'branch':name,'rows':left.shape[0],
                'max_abs':float(difference.max()) if difference.size else None,
                'nonfinite_coordinates':int((~finite).sum()),
                'validity_different':int(np.count_nonzero(source[name][1]!=flags))})
    return result


def _rows(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        result=[json.loads(line) for line in stream]
    if len(result)!=1600:raise ValueError('Expected one complete request')
    keys={(x['decode_step'],x['target_layer']) for x in result}
    if keys!={(t,l) for t in range(64) for l in LAYERS}:raise ValueError('Request event grid differs')
    return result


def _saved_map(path):return {(r['decode_step'],r['target_layer']):r for r in _rows(path)}


def _safe_csv(path,rows):
    if not rows:raise ValueError('No full-path accuracy rows')
    temp=path.with_suffix(path.suffix+'.partial');path.parent.mkdir(parents=True,exist_ok=True)
    with temp.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        stream.flush();os.fsync(stream.fileno())
    os.replace(temp,path)


def _completed_stage(root,identity):
    marker=root/'complete.json'
    if not marker.exists():return None
    result=read_json(_checked(marker))
    if (result.get('passed') is not True or result.get('stage')!='full_devices'
            or result.get('identity')!=identity or len(result.get('request_receipts',{}))!=50):
        raise ValueError('Completed full-device stage identity differs')
    summary=read_json(_checked(root/'summary.json',result['summary_sha256']))
    _checked(RESULT/'cpu_gpu_full_predictor_accuracy.csv',result['accuracy_sha256'])
    _checked(RESULT/'cpu_gpu_stage_differences.csv',result['differences_sha256'])
    manifest,evaluation,_,sources=_prior()
    if (summary.get('source')!=sources or summary.get('requests')!=50
            or summary.get('events_including_first_decode')!=80000
            or summary.get('code_sha256')!=sha_file(__file__)
            or summary.get('cpu_index_sha256')!=sha_file(Path(__file__).with_name('gamma_async_cpu_index.py'))):
        raise ValueError('Completed full-device scientific source differs')
    fixed_root=RESULT/'accuracy'/'fixed_gpu'
    fixed_marker=_checked(fixed_root/'complete.json')
    if summary.get('fixed_gpu_complete_sha256')!=sha_file(fixed_marker):
        raise ValueError('The fixed-state stage changed after full-device evaluation')
    fixed=read_json(fixed_marker)
    if (fixed.get('passed') is not True or fixed.get('identity')!=identity
            or fixed.get('stage')!='fixed_gpu' or len(fixed.get('request_receipts',{}))!=50):
        raise ValueError('Required fixed-state stage changed')
    _checked(fixed_root/'summary.json',fixed['summary_sha256'])
    expected={}
    for item in manifest['traces']:
        _checked(item['metadata_path'],item['metadata_sha256']);_checked(item['trace_path'],item['trace_sha256'])
        rid=item['id'];source,_=_events(SOURCE,'local_first',rid,evaluation);source_sha=sha_file(source)
        expected[rid]=hashlib.sha256((identity+':full_devices:'+rid+':'+source_sha).encode()).hexdigest()
        frel=f'requests/{request_key(rid)}/complete.json'
        fpath=fixed_root/frel;frec=read_json(_checked(fpath,fixed['request_receipts'][frel]))
        if (frec.get('passed') is not True or frec.get('request_id')!=rid
                or frec.get('source_events_sha256')!=source_sha or frec.get('events')!=1600):
            raise ValueError('Completed fixed-state request source differs')
        _checked(fpath.parent/'events.jsonl.gz',frec['events_sha256'])
    observed=set()
    for rel,digest in result['request_receipts'].items():
        path=root/rel
        if Path(rel).is_absolute() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError('Unsafe request receipt path')
        receipt=read_json(_checked(path,digest))
        rid=receipt.get('request_id')
        if (rid not in expected or rid in observed or receipt.get('identity')!=expected[rid]
                or receipt.get('passed') is not True or receipt.get('events')!=1600):
            raise ValueError('Completed full-device request identity differs')
        rows=_rows(_checked(path.parent/'events.jsonl.gz',receipt['events_sha256']))
        if any(row.get('request_id')!=rid for row in rows):raise ValueError('Request rows differ')
        observed.add(rid)
    if observed!=set(expected):raise ValueError('Completed stage is missing request identities')
    return result


def _committed(folder,identity,rid):
    path=folder/'complete.json'
    if not path.exists():
        if folder.exists() and any(folder.iterdir()):
            if folder.is_symlink() or (folder/'mismatch.json').exists():
                raise RuntimeError('Scientific mismatch retained; diagnosis required')
            hashes={}
            for prior in folder.rglob('*'):
                if prior.is_symlink():raise ValueError('Unsafe interrupted request')
                if prior.is_file():hashes[str(prior.relative_to(folder))]=sha_file(prior)
            archive=folder.parent.parent/'interrupted'/f'{folder.name}-{uuid.uuid4().hex}'
            archive.parent.mkdir(parents=True,exist_ok=True);os.replace(folder,archive)
            atomic_json(archive/'interrupted.json',{'request_id':rid,'identity':identity,
                'original_folder':str(folder),'reason':'No complete request receipt',
                'preserved_files_sha256':hashes,'archived_at':now()})
        return None
    receipt=read_json(_checked(path))
    if (receipt.get('passed') is not True or receipt.get('identity')!=identity
            or receipt.get('request_id')!=rid or receipt.get('events')!=1600):
        raise ValueError('Full-path request receipt identity differs')
    return _rows(_checked(folder/'events.jsonl.gz',receipt['events_sha256']))


def _commit(folder,identity,rid,rows):
    folder.mkdir(parents=True,exist_ok=True)
    temporary=folder/'events.jsonl.gz.partial';final=folder/'events.jsonl.gz'
    if temporary.exists() or final.exists() or (folder/'complete.json').exists():
        raise FileExistsError('Request already has evidence')
    with gzip.open(temporary,'wt',encoding='utf-8') as stream:
        for row in rows:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    os.replace(temporary,final)
    atomic_json(folder/'complete.json',{'passed':True,'identity':identity,'request_id':rid,
        'events':len(rows),'events_sha256':sha_file(final),'completed_at':now()})


def _guarded_commit(folder,identity,rid,rows,execution,lease):
    check_lease(lease);_space(execution,8<<20)
    return _commit(folder,identity,rid,rows)


def _row(saved,cr,gr):
    from .five_core_evaluation import _tensor_sha
    return {'request_id':saved['request_id'],'decode_step':saved['decode_step'],
        'target_layer':saved['target_layer'],'scope':saved['scope'],
        'cpu_candidate':cr['candidate'],'gpu_candidate':gr['candidate'],
        'cpu_fallback':cr['fallback_reason'],'gpu_fallback':gr['fallback_reason'],
        'cpu_state_sha256':_tensor_sha(cr['state']),'gpu_state_sha256':_tensor_sha(gr['state']),
        'cpu_ids':cr['ids'],'gpu_ids':gr['ids'],'truth_ids':saved['native_selected_experts'],
        'cpu_raw_candidates':cr['raw_candidates'],'gpu_raw_candidates':gr['raw_candidates'],
        'cpu_valid_candidates':cr['valid_candidates'],'gpu_valid_candidates':gr['valid_candidates'],
        **compare_queries(cr,gr)}


def full_devices(job):
    validate_job(job)
    import torch
    from .history_capture_v2 import GateBank,runtime_precision
    from .joint_collector import verify_official_assets
    from .local_single_cpu_core import CpuGateBank
    from .local_single_final_adapter import FinalHistory
    from .gamma_async_cpu_index import CpuGammaGate,SharedCpuGammaHistory
    from .noextra_precision import settings
    lease=job['lease_path'];check_lease(lease)
    if (not torch.cuda.is_available() or torch.cuda.get_device_name(0)!='NVIDIA L20'
            or str(torch.__version__)!='2.11.0+cu130' or torch.get_num_threads()!=4):
        raise ValueError('Pinned CUDA/CPU runtime configuration differs')
    manifest,evaluation,cpu_events,sources=_prior()
    if Path(job.get('model_path','')).resolve()!=Path(manifest['model_path']).resolve():
        raise ValueError('Pinned model path differs')
    if verify_official_assets({'model_path':manifest['model_path'],'model_key':'deepseek',
                               'revision':REVISION})!=manifest['model_proof']:
        raise ValueError('Official checkpoint proof differs')
    calibration=read_json(_checked(Path(manifest['source_dir'])/'route_replay_audit.json',manifest['calibration_sha256']))
    config=read_json(SOURCE/'run_config.json')
    if (runtime_precision()!=calibration['precision'] or settings()!=read_json(
            _checked(config['precision_settings_path'],config['precision_settings_sha256'])).get('settings')):
        raise ValueError('Frozen numerical runtime differs')
    fixed_root=RESULT/'accuracy'/'fixed_gpu';fixed=read_json(_checked(fixed_root/'complete.json'))
    if (fixed.get('passed') is not True or fixed.get('stage')!='fixed_gpu'
            or fixed.get('identity')!=job['identity']):raise ValueError('Fixed GPU A/B audit required first')
    _checked(fixed_root/'summary.json',fixed['summary_sha256'])
    execution=Path(job.get('execution_dir','/opt/moe/data/execution/deepseek_gamma_async_system_v1'))
    _space(execution,256<<20)
    root=RESULT/'accuracy'/'full_devices'
    complete=_completed_stage(root,job['identity'])
    if complete is not None:return complete
    records=_load_records(manifest,lease)
    for item in manifest['traces']:
        metadata=read_json(_checked(item['metadata_path'],item['metadata_sha256']))
        if metadata.get('dataset')!='gsm8k':raise ValueError('History dataset differs')
        records[item['id']]['dataset']='gsm8k'
    cpu_rows=_cpu_rows(cpu_events,set(records))
    gpu_original=GateBank.from_checkpoint(manifest['model_path'],device='cuda:0')
    gpu_gate=GpuGammaGate(gpu_original)
    cpu_original=CpuGateBank.from_checkpoint(manifest['model_path'])
    cpu_gate=CpuGammaGate(cpu_original)
    ordered=[records[rid] for rid in sorted(records)]
    # Exactly one retained CPU index and one device index; the GPU builder's
    # temporary CPU construction is discarded by FinalHistory before use.
    gpu_history=FinalHistory(ordered,gpu_gate,layers=LAYERS,capacity=64,lease_path=lease,backend='triton')
    cpu_history=SharedCpuGammaHistory(ordered,cpu_gate,layers=LAYERS,capacity=64,lease_path=lease)
    offline=compare_offline_keys(cpu_history,gpu_history)
    root.mkdir(parents=True,exist_ok=True)
    all_rows=[];receipts={}
    with torch.inference_mode():
        for rid in sorted(records):
            check_lease(lease);_space(execution,8<<20)
            current=records[rid];source_path,_=_events(SOURCE,'local_first',rid,evaluation)
            fixed_receipt=read_json(_checked(fixed_root/'requests'/request_key(rid)/'complete.json',
                             fixed['request_receipts'][f'requests/{request_key(rid)}/complete.json']))
            if (fixed_receipt.get('passed') is not True or fixed_receipt.get('request_id')!=rid
                    or fixed_receipt.get('source_events_sha256')!=sha_file(source_path)):
                raise ValueError('Fixed GPU request source binding differs')
            fixed_rows=_saved_map(_checked(fixed_root/'requests'/request_key(rid)/'events.jsonl.gz',
                                            fixed_receipt['events_sha256']))
            original={}
            with gzip.open(source_path,'rt',encoding='utf-8') as stream:
                for line in stream:
                    row=json.loads(line);t,l,_=event_key(row)
                    if (t,l) in original:raise ValueError('Duplicate sealed source event')
                    original[t,l]=row
            if len(original)!=1600:raise ValueError('Sealed event grid incomplete')
            identity=hashlib.sha256((job['identity']+':full_devices:'+rid+':'+sha_file(source_path)).encode()).hexdigest()
            folder=root/'requests'/request_key(rid);rows=_committed(folder,identity,rid)
            if rows is None:
                gp=gpu_history.for_request(current,audit=True);cp=cpu_history.for_request(current,audit=True)
                rows=[]
                for step in range(current['n_decode']):
                    check_lease(lease)
                    gp.begin_token(step);cp.begin_token(step)
                    g_m0=current['ffn'][step,0].to(gpu_gate.device)
                    gp.reveal('m',0,g_m0);cp.reveal('m',0,current['ffn'][step,0])
                    for layer in LAYERS:
                        saved=original[step,layer];expected=fixed_rows[step,layer]
                        for request,value in ((gp,current['a'][step,layer-1].to(gpu_gate.device)),
                                              (cp,current['a'][step,layer-1])):
                            request.reveal('a',layer-1,value)
                        z=current['router_residual'][step,layer-2]
                        gr=_gpu_result(gp,layer,z.to(gpu_gate.device));cr=cp.first(layer,z)
                        actual=_row(saved,cr,gr)
                        if (gr['candidate']!=saved['candidate'] or gr['fallback_reason']!=saved['fallback_reason']
                                or gr['raw_candidates']!=saved['raw_candidates']
                                or gr['valid_candidates']!=saved['valid_candidates']
                                or actual['gpu_state_sha256']!=saved['predicted_state_sha256']
                                or set(gr['ids'])!=set(expected['b_ids'])):
                            atomic_json(folder/'mismatch.json',{'request_id':rid,'step':step,'layer':layer,
                                'saved_candidate':saved['candidate'],'gpu_candidate':gr['candidate'],
                                'saved_fallback':saved['fallback_reason'],'gpu_fallback':gr['fallback_reason'],
                                'expected_state_sha256':saved['predicted_state_sha256'],
                                'gpu_state_sha256':actual['gpu_state_sha256'],
                                'expected_gamma':expected['b_ids'],'gpu_gamma':gr['ids']})
                            raise ValueError('Full GPU retrieval differs from fixed source; diagnose')
                        prior=cpu_rows[rid,step,layer]
                        if (actual['cpu_state_sha256']==prior['state_sha256']
                                and set(cr['ids'])!=set(prior['b_ids'])):
                            raise ValueError('Identical CPU state produced a different gamma-only Top-6')
                        rows.append(actual)
                        for request,value in ((gp,current['ffn'][step,layer-1].to(gpu_gate.device)),
                                              (cp,current['ffn'][step,layer-1])):
                            request.reveal('m',layer-1,value)
                    gp.reveal('a',26,current['a'][step,26].to(gpu_gate.device))
                    cp.reveal('a',26,current['a'][step,26]);gp.finish_token();cp.finish_token()
                if len(rows)!=1600:raise ValueError('Full-path request incomplete')
                _guarded_commit(folder,identity,rid,rows,execution,lease)
            receipts[str((folder/'complete.json').relative_to(root))]=sha_file(folder/'complete.json')
            all_rows.extend(rows)
    if len(all_rows)!=80000 or len(receipts)!=50:raise ValueError('Full-path panel incomplete')
    comparison=[{'request_id':r['request_id'],'target_layer':r['target_layer'],'scope':r['scope'],
                 'a_ids':r['cpu_ids'],'b_ids':r['gpu_ids'],'truth_ids':r['truth_ids']} for r in all_rows]
    summary=summarize(comparison,draws=2000,seed=17)
    cold=scoped_summary(comparison,'cold_start')
    check_lease(lease);_space(execution,16<<20)
    main=[r for r in all_rows if r['scope']=='main'];stage=[]
    for layer in LAYERS:
        part=[r for r in main if r['target_layer']==layer]
        if len(part)!=50*63:raise ValueError('Per-layer main event coverage differs')
        cpu_hits=sum(len(set(r['cpu_ids'])&set(r['truth_ids'])) for r in part)
        gpu_hits=sum(len(set(r['gpu_ids'])&set(r['truth_ids'])) for r in part)
        stage.append({'target_layer':layer,'events':len(part),
             'cpu_recall':cpu_hits/(6*len(part)),'gpu_recall':gpu_hits/(6*len(part)),
             'cpu_exact':sum(set(r['cpu_ids'])==set(r['truth_ids']) for r in part)/len(part),
             'gpu_exact':sum(set(r['gpu_ids'])==set(r['truth_ids']) for r in part)/len(part),
             'query_key_max_abs':max((r['query_key_max_abs'] for r in part if r['query_key_max_abs'] is not None),default=None),
             'query_validity_different':sum(not r['query_valid_equal'] for r in part),
             'query_zero_different':sum(not r['query_zero_equal'] for r in part),
             'candidate_different':sum(r['cpu_candidate']!=r['gpu_candidate'] for r in part),
             'cpu_fallbacks':sum(r['cpu_fallback'] is not None for r in part),
             'gpu_fallbacks':sum(r['gpu_fallback'] is not None for r in part),
             'fallback_different':sum(r['cpu_fallback']!=r['gpu_fallback'] for r in part),
             'state_different':sum(r['cpu_state_sha256']!=r['gpu_state_sha256'] for r in part),
             'top6_different':sum(set(r['cpu_ids'])!=set(r['gpu_ids']) for r in part)})
    _safe_csv(RESULT/'cpu_gpu_stage_differences.csv',stage)
    accuracy=[]
    for scope,data in (('main',summary),('cold_start',cold)):
        paired=data['paired'];means=data['request_equal_layer_equal']
        accuracy.append({'scope':scope,'requests':data['request_count'],'events':data['main_event_count'],
            'cpu_recall':means['a_recall'],'gpu_recall':means['b_recall'],
            'gpu_minus_cpu_recall':paired['delta_recall']['mean'],
            'recall_ci_low':paired['delta_recall']['bootstrap_95'][0],
            'recall_ci_high':paired['delta_recall']['bootstrap_95'][1],
            'cpu_exact':means['a_exact'],'gpu_exact':means['b_exact'],
            'gpu_minus_cpu_exact':paired['delta_exact']['mean'],
            'exact_ci_low':paired['delta_exact']['bootstrap_95'][0],
            'exact_ci_high':paired['delta_exact']['bootstrap_95'][1],
            'sets_differ':means['sets_differ'],'recall_improved':means['recall_improved'],
            'recall_equal':means['recall_equal'],'recall_worse':means['recall_worse'],
            'set_diff_recall_equal':means['set_diff_recall_equal']})
    _safe_csv(RESULT/'cpu_gpu_full_predictor_accuracy.csv',accuracy)
    atomic_json(root/'summary.json',{'passed':True,'requests':50,'events_including_first_decode':80000,
        'main_events':78750,'comparison':summary,'cold_start_comparison':cold,'offline_key_differences':offline,
        'source':sources,'model_revision':REVISION,'runtime_precision':runtime_precision(),
        'code_sha256':sha_file(__file__),
        'cpu_index_sha256':sha_file(Path(__file__).with_name('gamma_async_cpu_index.py')),
        'fixed_gpu_complete_sha256':sha_file(fixed_root/'complete.json'),
        'reduction_settings':settings(),'gpu_index_bytes':gpu_history.offline_bytes,
        'scope':'saved-trace full CPU/GPU serial gamma retrieval; no real forward or async timing',
        'request_receipts':receipts,'completed_at':now()})
    done={'passed':True,'stage':'full_devices','identity':job['identity'],
          'summary_sha256':sha_file(root/'summary.json'),
          'accuracy_sha256':sha_file(RESULT/'cpu_gpu_full_predictor_accuracy.csv'),
          'differences_sha256':sha_file(RESULT/'cpu_gpu_stage_differences.csv'),
          'request_receipts':receipts,'completed_at':now()}
    check_lease(lease);_space(execution,1<<20)
    atomic_json(root/'complete.json',done);return done


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True,type=Path)
    args=parser.parse_args();print(json.dumps(full_devices(read_json(args.job)),sort_keys=True))


if __name__=='__main__':main()
