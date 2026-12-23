"""Reuse the sealed replay; change only FP16 historical-key decode."""
import gc
import gzip
import json
import random
import statistics
import time

from .common import atomic_json,check_lease,now,read_json,sha_file
from .history_bitwidth_eval import load_record,metrics,replay,write_events


def context():
    from .history_bitwidth_eval import source_context
    from .history_fp16_native import load
    manifest,meta,gate,_,provider,binding=source_context()
    return manifest,meta,gate,load(),provider,binding


def old_rows(combo,rid):
    from . import history_fp16_hardware as main
    folder=main.OLD_ROOT/'accuracy'/combo/rid.replace(':','_')
    summary=read_json(main.OLD_ROOT/'accuracy'/combo/'complete.json');proof=read_json(folder/'complete.json')
    if (not proof.get('passed') or sha_file(folder/'complete.json')!=summary['request_receipts'][rid]
            or sha_file(folder/'events.jsonl.gz')!=proof['events_sha256']):raise ValueError('Old format event reference changed')
    with gzip.open(folder/'events.jsonl.gz','rt') as stream:rows=[json.loads(x) for x in stream]
    if len(rows)!=1600:raise ValueError('Reference event grid missing')
    return rows,proof['events_sha256']


def accuracy(lease):
    import torch
    from . import history_fp16_hardware as main
    from .history_bitwidth_codec import ValueBank,KeyBank
    from .history_bitwidth_core import History
    from .cpu_klook_accuracy import reference
    from .cpu_overlap_report import _csv
    manifest,meta,gate,module,provider,binding=context();identity=main.freeze();guard=lambda:check_lease(lease)
    values=ValueBank(manifest,8,guard);combinations={}
    for vb,kb in main.COMBINATIONS:
        combo=main.combo_name(vb,kb);out=main.ROOT/'accuracy'/combo
        if (out/'complete.json').exists():
            done=read_json(out/'complete.json')
            if done.get('identity')!=identity:raise ValueError('Accuracy identity differs')
            combinations[combo]=done;continue
        keys=KeyBank(main.BASE,kb);history=History(values,keys,gate,module,meta,provider)
        receipts={};request_metrics=[];layer_rows=[]
        for item in sorted(manifest['traces'],key=lambda v:str(v['id'])):
            guard();main.space(2<<20);rid=str(item['id']);folder=out/rid.replace(':','_');seal=folder/'complete.json'
            if seal.exists():
                proof=read_json(seal)
                if (proof.get('identity')!=identity or not proof.get('equivalence_to_old_format')
                        or sha_file(folder/'events.jsonl.gz')!=proof['events_sha256']):raise ValueError('Existing accuracy receipt changed')
            else:
                record=load_record(item,meta['record_groups']);result=replay(history,record,baseline=reference('l1k6',rid))
                old,h=old_rows(combo,rid)
                for actual,expected in zip(result['rows'],old):
                    if actual!=expected:raise ValueError('Hardware change altered original-format prediction event')
                m,layers=metrics(result['rows'],rid);event_path=write_events(folder,result['rows'])
                atomic_json(folder/'metrics.json',{'results':m,'layers':layers})
                atomic_json(seal,{'passed':True,'identity':identity,'events':1600,'request_id':rid,
                    'events_sha256':sha_file(event_path),'metrics_sha256':sha_file(folder/'metrics.json'),
                    'equivalence_to_old_format':True,'old_format_events_sha256':h,
                    'workspace_bytes':result['workspace_bytes'],'request_storage':result['request_storage'],'at':now()})
                del result,record,old
            proof=read_json(seal)
            if sha_file(folder/'metrics.json')!=proof['metrics_sha256']:raise ValueError('Accuracy metrics changed')
            metric=read_json(folder/'metrics.json');receipts[rid]=sha_file(seal)
            request_metrics.append(metric['results']);layer_rows.extend(metric['layers'])
            print(json.dumps({'stage':'accuracy','combo':combo,'requests':len(receipts),'total':50}),flush=True)
        if len(receipts)!=50:raise ValueError('50 requests required')
        done={'passed':True,'identity':identity,'value_bits':vb,'key_bits':kb,'requests':50,'events':80000,
            'main_events':78750,'cold_events':1250,'equivalence_to_old_format':True,
            'storage':history.storage(),'results':{scope:{name:statistics.mean(x[scope][name] for x in request_metrics)
                for name in request_metrics[0][scope]} for scope in ('main','cold')},
            'request_receipts':receipts,'at':now()}
        _csv(out/'by_layer_request.csv',layer_rows);atomic_json(out/'complete.json',done);combinations[combo]=done
        del history,keys;gc.collect()
    if torch.cuda.is_initialized():raise ValueError('CPU accuracy initializedCUDA')
    atomic_json(main.ROOT/'accuracy/complete.json',{'passed':True,'identity':identity,'combinations':combinations,
        'source_binding':binding,'cuda_initialized':False,'at':now()})


def benchmark(lease):
    import numpy as np
    import torch
    from . import history_fp16_hardware as main
    from .history_bitwidth_codec import ValueBank,KeyBank
    from .history_bitwidth_core import History
    from .gamma_async_report import REQUEST_IDS
    from .five_core_live import _rss
    manifest,meta,gate,module,provider,_=context();identity=main.freeze();guard=lambda:check_lease(lease)
    items={str(x['id']):x for x in manifest['traces']};order=list(main.COMBINATIONS);random.Random(17).shuffle(order)
    setup_start=time.monotonic();values=ValueBank(manifest,8,guard);value_build_ms=(time.monotonic()-setup_start)*1000
    receipts={}
    for rnd in range(3):
        shift=rnd%2
        for vb,kb in order[shift:]+order[:shift]:
            combo=main.combo_name(vb,kb);base=main.ROOT/'benchmark'/combo/str(rnd)
            if (base/'complete.json').exists():
                done=read_json(base/'complete.json')
                if done.get('identity')!=identity:raise ValueError('Timing identity changed')
                receipts[f'{combo}/{rnd}']=sha_file(base/'complete.json');continue
            guard();main.space(4<<20);start=time.monotonic();keys=KeyBank(main.BASE,kb)
            history=History(values,keys,gate,module,meta,provider);build_ms=(time.monotonic()-start)*1000
            record=load_record(items[REQUEST_IDS[0]],meta['record_groups']);start=time.monotonic()
            warm=replay(history,record,steps=8,measure=True);warmup_ms=(time.monotonic()-start)*1000
            del warm,record;gc.collect();request_receipts={}
            ids=list(REQUEST_IDS);ids=ids[rnd:]+ids[:rnd]
            for rid in ids:
                guard();record=load_record(items[rid],meta['record_groups']);out=base/rid.replace(':','_');seal=out/'complete.json'
                if seal.exists():
                    proof=read_json(seal)
                    if proof.get('identity')!=identity:raise ValueError('Timing receipt identity changed')
                else:
                    before=_rss();result=replay(history,record,measure=True);after=_rss()
                    with gzip.open(main.ROOT/'accuracy'/combo/rid.replace(':','_')/'events.jsonl.gz','rt') as stream:
                        expected=[json.loads(x) for x in stream]
                    for i,row in enumerate(expected):
                        if result['ids'][i].tolist()!=row['ids'] or result['selected'][i]!=(row['candidate'],row['fallback_reason']):
                            raise ValueError('Timing predictions differ from accuracy')
                    out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'timing.npz',events=result['timing'],tokens=result['tokens'])
                    atomic_json(seal,{'passed':True,'identity':identity,'combo':combo,'round':rnd,'request_id':rid,
                        'predictor_replay_wall_ms':result['wall_ms'],'workspace_bytes':result['workspace_bytes'],
                        'storage':history.storage(),'request_storage':result['request_storage'],
                        'CPU_before':before,'CPU_after':after,'timing_sha256':sha_file(out/'timing.npz'),'at':now()})
                    del result,expected
                request_receipts[rid]=sha_file(seal);del record
                print(json.dumps({'stage':'benchmark','combo':combo,'round':rnd,'requests':len(request_receipts)}),flush=True)
            atomic_json(base/'complete.json',{'passed':True,'identity':identity,'requests':5,'request_receipts':request_receipts,
                'build_ms':build_ms,'value_build_ms':value_build_ms,'warmup_ms':warmup_ms,'at':now()})
            receipts[f'{combo}/{rnd}']=sha_file(base/'complete.json');del history,keys;gc.collect()
    if torch.cuda.is_initialized():raise ValueError('CPU timing initializedCUDA')
    atomic_json(main.ROOT/'benchmark/complete.json',{'passed':True,'identity':identity,'groups':6,'requests':30,
        'receipts':receipts,'cuda_initialized':False,'at':now()})
