"""Serial CPU-ready replay benchmark, separated from accuracy and formatting."""
import argparse
import csv
import gc
import random
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .common import atomic_json,check_lease,digest,now,read_json,sha_file
from .gamma_async_report import REQUEST_IDS
from .gamma_async_trial import _rss,_upload
from .gamma_async_lifecycle import rebind_graphs
from .gamma_gc_worker_v1 import cleanup,storage_inventory
from .gamma_fullgpu_tail_v1 import _build
from .local_single_graph_serial import SerialOrigin,SerialGraphRequest
from .mechanism_feature_bank import FeatureBank
from .mechanism_session import Session

ROOT=Path('/opt/moe/data/results/deepseek_mechanism_comparison_v1')
EXECUTION=Path('/opt/moe/data/execution/deepseek_mechanism_comparison_v1')
METHODS=('B0','B1','M1','M2H2','M2H4','M3','M4')


def memory(device):
    rss,pss=_rss()
    return {'rss_bytes':rss,'pss_bytes':pss,'gpu_allocated_bytes':torch.cuda.memory_allocated(device),
            'gpu_reserved_bytes':torch.cuda.memory_reserved(device),
            'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(device),
            'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(device)}


def table_structure(session):
    result={'targets':len(session.tables),'baseline_entries':0,'condition_entries':0,
            'supported_entries':0,'suffix_lengths':{},'referenced_rows':0}
    for table in session.tables.values():
        result['baseline_entries']+=len(table.baseline.entries)
        result['referenced_rows']+=len(table.coordinates)
        if table.conditioned is not None:
            for suffix,entry in table.conditioned.entries.items():
                result['condition_entries']+=1
                length=str(len(suffix));result['suffix_lengths'][length]=result['suffix_lengths'].get(length,0)+1
                result['supported_entries']+=int(entry.supported())
    return result


def ordinary(method,record,trace,ctx,features,anchors,coordinates,records,trace_registry,steps,*,measure,profile=False):
    device=ctx.model_stream.device;gate=ctx.graphs_b[2].gate;index=ctx.gpu_history.index
    before=memory(device);torch.cuda.reset_peak_memory_stats(device)
    tick=time.perf_counter_ns();session=Session(method,record,index,gate,features,anchors,coordinates,records)
    setup_ms=(time.perf_counter_ns()-tick)/1e6;after_setup=memory(device)
    table_stats=table_structure(session)
    inventory=storage_inventory({'ctx':ctx,'features':features,'anchors':anchors,'traces':trace_registry},session) if measure and not profile else None
    events=[];tokens=[]
    with torch.inference_mode():
        for step in range(steps):
            check_lease(ctx.lease_path);begin=time.perf_counter_ns();session.begin(step)
            for layer in range(2,27):
                z=trace['router_residual'][step,layer-2].to(device)
                if method=='B0':a=m=z
                else:
                    a=trace['a'][step,layer-1].to(device);m=trace['ffn'][step,layer-2].to(device)
                if profile:
                    ev_start=torch.cuda.Event(enable_timing=True);ev_end=torch.cuda.Event(enable_timing=True);ev_start.record(ctx.model_stream)
                start=time.perf_counter_ns();value=session.first(layer,z,a,m);end=time.perf_counter_ns()
                if profile:ev_end.record(ctx.model_stream);ev_end.synchronize()
                if measure:events.append((step,layer,(end-start)/1e6,ev_start.elapsed_time(ev_end) if profile else None))
                del value
            if method=='B0':pairs={l:None for l in range(2,27)}
            else:
                pairs={}
                for layer in range(2,27):
                    m=trace['ffn'][step,layer-1];a=trace['a'][step,layer]
                    pairs[layer]=(m.to(device),a.to(device),m,a)
            session.commit(pairs);ctx.model_stream.synchronize();end=time.perf_counter_ns()
            if measure:tokens.append((step,(end-begin)/1e6))
    after=memory(device);after_table_stats=table_structure(session)
    inventory_end=storage_inventory({'ctx':ctx,'features':features,'anchors':anchors,'traces':trace_registry},session) if measure and not profile else None
    del session;maintenance=time.perf_counter_ns();gc.collect()
    maintenance_ms=(time.perf_counter_ns()-maintenance)/1e6
    return events,tokens,{'setup_ms':setup_ms,'maintenance_ms':maintenance_ms,'before':before,'after_setup':after_setup,'after':after,
                          'unique_storage':inventory,'unique_storage_at_end':inventory_end,
                          'table_structure_at_setup':table_stats,'table_structure_at_end':after_table_stats}


def frozen_m1(record,trace,ctx,features,anchors,trace_registry,steps,*,measure,profile=False):
    before=memory(ctx.model_stream.device);torch.cuda.reset_peak_memory_stats(ctx.model_stream.device)
    started=time.perf_counter_ns();rid=record['id']
    rebind_graphs([*ctx.graphs_a.values(),*ctx.graphs_b.values()],ctx.delivery,ctx.model_stream,
                  request_id=rid,mode='serial',previous_actor=None)
    ctx.sink.reset(rid);ctx.arena.begin_request(rid);origin=SerialOrigin();ctx.claim()
    p=SerialGraphRequest(ctx.graphs_b,ctx.gpu_history.index.coordinates,record,torch,ctx.model_stream,origin)
    setup_ms=(time.perf_counter_ns()-started)/1e6;after_setup=memory(ctx.model_stream.device)
    inventory=storage_inventory({'ctx':ctx,'features':features,'anchors':anchors,'traces':trace_registry}) if measure and not profile else None;events=[];tokens=[]
    try:
        with torch.inference_mode():
            for step in range(steps):
                check_lease(ctx.lease_path);begin=time.perf_counter_ns()
                with origin.scope('root_pre'):p.begin_token(step)
                for layer in range(2,27):
                    m=_upload(ctx.arena,step,trace['ffn'][step,layer-2]);a=_upload(ctx.arena,step,trace['a'][step,layer-1])
                    z=_upload(ctx.arena,step,trace['router_residual'][step,layer-2])
                    with origin.scope('moe',layer-2):p.reveal('ffn',layer-2,m)
                    with origin.scope('attention',layer-1):p.reveal('a',layer-1,a)
                    if profile:
                        ev_start=torch.cuda.Event(enable_timing=True);ev_end=torch.cuda.Event(enable_timing=True);ev_start.record(ctx.model_stream)
                    start=time.perf_counter_ns()
                    with origin.scope('norm_pre',layer-1):value=p.first(layer,z)
                    end=time.perf_counter_ns()
                    if profile:ev_end.record(ctx.model_stream);ev_end.synchronize()
                    if measure:events.append((step,layer,(end-start)/1e6,ev_start.elapsed_time(ev_end) if profile else None))
                    del value
                m=_upload(ctx.arena,step,trace['ffn'][step,25]);a=_upload(ctx.arena,step,trace['a'][step,26])
                with origin.scope('moe',25):p.reveal('ffn',25,m)
                with origin.scope('attention',26):p.reveal('a',26,a)
                with origin.scope('root_post'):p.finish_token()
                ctx.model_stream.synchronize();end=time.perf_counter_ns()
                if measure:tokens.append((step,(end-begin)/1e6))
        ctx.sink.check_complete(steps,expected=steps*25)
        if ctx.arena.counts[:steps]!=[77]*steps:raise ValueError('M1 producer count differs')
        ctx.arena.request_id=None;ctx.arena.counts=None
    finally:ctx.release()
    after=memory(ctx.model_stream.device)
    inventory_end=storage_inventory({'ctx':ctx,'features':features,'anchors':anchors,'traces':trace_registry}) if measure and not profile else None
    maintenance=time.perf_counter_ns();cleanup(ctx)
    maintenance_ms=(time.perf_counter_ns()-maintenance)/1e6
    return events,tokens,{'setup_ms':setup_ms,'maintenance_ms':maintenance_ms,'before':before,'after_setup':after_setup,
                          'after':after,'unique_storage':inventory,'unique_storage_at_end':inventory_end}


def write_csv(path,header,rows):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name('.'+path.name+'.partial')
    with tmp.open('w',newline='',encoding='utf-8') as out:
        writer=csv.writer(out);writer.writerow(header);writer.writerows(rows)
    tmp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);args=p.parse_args()
    job=read_json(args.job);config=read_json(ROOT/'benchmark/config.json')
    if job['identity']!=config['identity']:raise ValueError('Benchmark identity changed')
    for path,wanted in config['source_sha256'].items():
        if sha_file(path)!=wanted:raise ValueError('Benchmark source changed: '+path)
    from . import gamma_async_guard as budget
    from .gamma_gc_budget_guard_v1 import tree_bytes
    budget.OUTPUT,budget.EXECUTION,budget.RUN_LIMIT,budget._tree_bytes=ROOT,EXECUTION,512<<20,tree_bytes
    check_lease(job['lease_path']);start=time.perf_counter_ns()
    records,_,ctx,setup=_build(job);load_ms=(time.perf_counter_ns()-start)/1e6
    am=read_json(ROOT/'anchors/complete.json');coords={k:v['coordinates'] for k,v in am['layers'].items()}
    trace_start=time.perf_counter_ns();byid={r['id']:r for r in records};traces={}
    for rid in REQUEST_IDS:
        record=byid[rid]
        with safe_open(record['trace_file'],framework='pt',device='cpu') as handle:
            z=handle.get_tensor('router_residual')
        # Reuse the only resident copy of the original a/m histories.
        traces[rid]={'a':record['a'],'ffn':record['ffn'],'router_residual':z}
    trace_load_ms=(time.perf_counter_ns()-trace_start)/1e6
    base=list(METHODS);random.Random(17).shuffle(base);warm=[]
    def execute(method,rid,steps,measure,profile=False):
        anchors=None;features=None;feature_before=memory(ctx.model_stream.device)
        torch.cuda.reset_peak_memory_stats(ctx.model_stream.device);ft=time.perf_counter_ns()
        if method in ('M3','M4'):
            anchors=load_file(str(ROOT/'anchors/reference.safetensors'),device='cuda:0')['keys']
        if method in ('M2H2','M2H4','M3','M4'):
            features=FeatureBank(records,ctx.gpu_history.index,ctx.graphs_b[2].gate,anchors,
                need_first=method in ('M2H2','M2H4','M4'),need_states=method in ('M3','M4'),lease=job['lease_path'])
        feature_ms=(time.perf_counter_ns()-ft)/1e6
        feature_after=memory(ctx.model_stream.device)
        if method=='M1':result=frozen_m1(byid[rid],traces[rid],ctx,features,anchors,traces,steps,measure=measure,profile=profile)
        else:result=ordinary(method,byid[rid],traces[rid],ctx,features,anchors,coords,records,traces,steps,measure=measure,profile=profile)
        result[2]['method_feature_build_ms']=feature_ms
        result[2]['feature_before']=feature_before;result[2]['feature_after']=feature_after
        return result
    if job.get('stage')=='benchmark_smoke':
        # Verify that offline batched state assignment and the single-query
        # online assignment agree for every available key, not just means.
        from .mechanism_core import state_for_query
        state_checks=0
        anchors=load_file(str(ROOT/'anchors/reference.safetensors'),device='cuda:0')['keys']
        features=FeatureBank(records,ctx.gpu_history.index,ctx.graphs_b[2].gate,anchors,
            need_first=True,need_states=True,lease=job['lease_path'])
        for layer in range(2,27):
            offline=ctx.gpu_history.index.layers[layer];anchor=anchors[layer-2]
            for i,wanted in enumerate(features.states[layer]):
                if i%100==0:check_lease(job['lease_path'])
                q=torch.stack((offline.attention_key[i],offline.old_moe_key[i]))
                result=state_for_query(q,anchor,coords[str(layer)])
                got=-1 if result is None else result[0]
                if got!=wanted:raise ValueError('Offline/online state assignment differs: '+str((layer,i,wanted,got)))
                state_checks+=1
            for i,wanted in enumerate(features.first_states[layer]):
                result=state_for_query(features.first[layer][i],anchor,coords[str(layer)])
                got=-1 if result is None else result[0]
                if got!=wanted:raise ValueError('First-token state assignment differs: '+str((layer,i,wanted,got)))
                state_checks+=1
        checks=[]
        for method in base:
            check_lease(job['lease_path']);ev,tok,mem=execute(method,REQUEST_IDS[0],8,True)
            if len(ev)!=200 or len(tok)!=8:raise ValueError('Benchmark smoke coverage incomplete')
            checks.append({'method':method,'events':len(ev),'tokens':len(tok),'memory':mem})
        atomic_json(ROOT/'benchmark_smoke/complete.json',{'passed':True,'identity':config['identity'],
            'request_id':REQUEST_IDS[0],'checks':checks,'scope':'smoke only, not formal timing',
            'offline_and_online_state_assignment_checks':state_checks,
            'completed_at':now()})
        return
    if job.get('stage')!='benchmark':raise ValueError('Invalid benchmark stage')
    for method in base:
        check_lease(job['lease_path']);t=time.perf_counter_ns();execute(method,REQUEST_IDS[0],8,False)
        warm.append({'method':method,'steps':8,'wall_ms':(time.perf_counter_ns()-t)/1e6})
    timing=[];tokens=[];memories=[];order=[]
    for round_index in range(3):
        for ri,rid in enumerate(REQUEST_IDS):
            shift=(round_index+ri)%len(base);sequence=base[shift:]+base[:shift]
            for position,method in enumerate(sequence):
                check_lease(job['lease_path'])
                budget.run_budget(output=ROOT,execution=EXECUTION,additional=1<<20)
                trial=ROOT/'benchmark/trials'/(digest([rid,round_index,method])[:24]+'.json')
                if trial.exists():
                    data=read_json(trial)
                    if (not data.get('passed') or data['identity']!=config['identity'] or data['request_id']!=rid
                            or data['round']!=round_index or data['method']!=method
                            or data['trace_sha256']!=sha_file(byid[rid]['trace_file'])):
                        raise ValueError('Benchmark trial resume identity differs')
                    ev,tok,mem,whole=data['events'],data['tokens'],data['memory'],data['whole_ms']
                else:
                    t=time.perf_counter_ns();ev,tok,mem=execute(method,rid,64,True);whole=(time.perf_counter_ns()-t)/1e6
                    if len(ev)!=1600 or len(tok)!=64:raise ValueError('Benchmark event coverage incomplete')
                    atomic_json(trial,{'passed':True,'identity':config['identity'],'request_id':rid,'round':round_index,
                        'method':method,'trace_sha256':sha_file(byid[rid]['trace_file']),'events':ev,'tokens':tok,
                        'memory':mem,'whole_ms':whole,'completed_at':now()})
                timing.extend((rid,round_index,method,step,layer,ms) for step,layer,ms,_ in ev)
                tokens.extend((rid,round_index,method,step,ms) for step,ms in tok)
                memories.append({'request_id':rid,'round':round_index,'method':method,'whole_ms_including_setup':whole,**mem})
                order.append({'request_id':rid,'round':round_index,'position':position,'method':method})
                print('benchmark',rid,round_index,method,flush=True)
    profiling=[]
    for method in base:
        ev,_,_=execute(method,REQUEST_IDS[0],8,True,profile=True)
        profiling.extend((REQUEST_IDS[0],method,step,layer,cpu,gpu) for step,layer,cpu,gpu in ev)
    budget.run_budget(output=ROOT,execution=EXECUTION,additional=32<<20)
    write_start=time.perf_counter_ns()
    write_csv(ROOT/'benchmark/timing_events.csv',['request_id','round','method','decode_step','target_layer','cpu_ready_ms'],timing)
    write_csv(ROOT/'benchmark/timing_tokens.csv',['request_id','round','method','decode_step','token_wall_ms'],tokens)
    write_csv(ROOT/'benchmark/profiling_gpu_events.csv',['request_id','method','decode_step','target_layer','cpu_ready_ms','gpu_stream_elapsed_ms'],profiling)
    atomic_json(ROOT/'benchmark/setup_and_memory.json',{'setup':setup,'build_wall_ms':load_ms,'trace_load_ms':trace_load_ms,
        'warmup':warm,'base_order':base,'order':order,'runs':memories,
        'common_counts':{'offline_history_rows':len(ctx.gpu_history.index.coordinates),'target_layers':25,
                         'reference_states_per_target':32,'online_capacity_per_target':64},
        'scope':'offline replay; shared loaded model, M1 GPU history and Graphs retained for all methods; method-specific feature arrays and tables rebuilt individually',
        'profiling_note':'separate profiling run, CUDA events are stream elapsed time and may include host-induced stream idle; not kernel-only time',
        'no_real_decode':True})
    atomic_json(ROOT/'benchmark/write_timing.json',{'csv_and_setup_write_ms':(time.perf_counter_ns()-write_start)/1e6,
        'wall_to_before_receipt_ms':(time.perf_counter_ns()-start)/1e6,
        'note':'Excludes this timing receipt and final completion receipt; graph capture includes any first-use compilation.'})
    names=['timing_events.csv','timing_tokens.csv','profiling_gpu_events.csv','setup_and_memory.json','write_timing.json']
    atomic_json(ROOT/'benchmark/complete.json',{'passed':True,'identity':config['identity'],'requests':5,'rounds':3,
        'methods':list(METHODS),'events':len(timing),'tokens':len(tokens),
        'outputs':{name:sha_file(ROOT/'benchmark'/name) for name in names},'completed_at':now(),
        'limitation':'Common M1 index, model, and Graphs are resident for all configurations; storage is actual implementation storage, not minimum per-method deployment storage.'})


if __name__=='__main__':main()
