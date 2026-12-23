"""Diagnostic real-forward fused-Graph producer-event reuse parity helper.

Runs only when called by a guarded owner. No profiling or production timing is
claimed: native hooks, scalar audits, CPU snapshots and synchronizations run.
"""
from __future__ import annotations
import time

LAYERS=tuple(range(2,27))
MODES=('fused_original_event','fused_reuse_e0')


def run_smoke(model,tokenizer,spec,modules,graphs,coordinates,byid,prompts,items,model_stream,lease):
    import torch
    from .common import check_lease,read_json
    from .five_core_live import assemble_input,_load_diagnostic,run_trial
    from . import five_core_live as live
    from .five_core_prepare import TIMING_IDS
    from .local_single_benchmark import _diagnostic_callback
    from .local_single_pipeline import PRIOR
    from .local_single_graph_serial import SerialOrigin,SerialGraphRequest,origin_observer_class
    from .local_single_graph_fused_reuse import ReusableE0SerialGraphRequest
    from .local_single_graph_fused_stage_smoke import FIELDS,_same_bits,_snapshot
    if not lease or set(graphs)!=set(LAYERS):raise ValueError('Lease and all 25 graphs are required')
    if torch.cuda.current_stream(device=model_stream.device)!=model_stream:
        raise ValueError('Smoke must run on the native owning model stream')
    if any(g.stream!=model_stream or g.schedule.step is not None or g.current or g.poisoned
           or g.schedule.poisoned for g in graphs.values()):
        raise ValueError('Graph bank must be idle, unpoisoned and on the model stream')
    old_modes={layer:graphs[layer].mode for layer in LAYERS}
    original_observer=live.SerialMethodObserver;origin=SerialOrigin()
    reports=[];comparisons=0;total_snapshot_bytes=0;started=time.perf_counter_ns()
    class AuditedOriginal(SerialGraphRequest):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);self.e0_records=0;self.root_records=0
        def _marker(self):
            result=super()._marker();scope=self.origin.current
            if scope is not None and scope[0]=='norm_pre':self.e0_records+=1
            elif scope==('root_post',None):self.root_records+=1
            else:raise ValueError('Unexpected original producer marker scope')
            return result
    class AuditedReuse(ReusableE0SerialGraphRequest):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);self.e0_identity=id(self.e0_event);self.separate_root_markers=0
        def _marker(self):
            result=super()._marker();scope=self.origin.current
            if scope is not None and scope[0]=='norm_pre':
                if result is not self.e0_event or id(result)!=self.e0_identity:
                    raise RuntimeError('Reusable E0 marker identity changed')
            elif scope==('root_post',None):
                if result is self.e0_event:raise RuntimeError('Root marker must remain independent')
                self.separate_root_markers+=1
            else:raise ValueError('Unexpected reuse producer marker scope')
            return result
    try:
        live.SerialMethodObserver=origin_observer_class(original_observer,origin)
        for rid in TIMING_IDS[:2]:
            check_lease(lease);descriptor=byid[rid]
            if str(descriptor['id'])!=rid:raise ValueError('Frozen request descriptor mismatch')
            meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
            if plain['document_group']!=descriptor['document_group']:raise ValueError('Request group differs')
            record,extra=_load_diagnostic(items[rid],plain,PRIOR);snapshots={}
            for mode in MODES:
                check_lease(lease)
                if any(g.schedule.step is not None or g.current for g in graphs.values()):
                    raise RuntimeError('Cannot switch event mode during a token')
                for graph in graphs.values():graph.mode='fused'
                before={k:sum(g.stage_counts[k] for g in graphs.values()) for k in ('original','fused')}
                counts={'events':0,'mismatches':0};differences=[];callback=_diagnostic_callback(rid,8,differences,counts)
                cls=AuditedOriginal if mode==MODES[0] else AuditedReuse
                predictor=cls(graphs,coordinates,record,torch,model_stream,origin,audit_callback=callback)
                tick=time.perf_counter_ns()
                summary,events,tokens=run_trial(model,tokenizer,spec,modules,predictor,record,prompts[rid]['prompt'],
                    meta,'local_first',lease,maximum=9,verify=True,probabilities=extra['probabilities'],
                    embeddings=extra['embeddings'],probability_probe=True)
                if (summary['real_decode_forwards']!=8 or summary['prediction_calls']!=200
                        or summary['token_ids_equal'] is not True or counts!={'events':200,'mismatches':0}
                        or callback.seen!=set(callback.reference) or len(events)!=200 or len(tokens)!=8
                        or predictor.e0_records!=200 or predictor.root_records!=8):
                    raise ValueError('Real-forward reuse smoke mismatch for '+rid+' '+mode+': '+str(differences[:3]))
                if mode==MODES[1] and (predictor._event_inflight or predictor._expected_layer is not None
                        or predictor.separate_root_markers!=8 or id(predictor.e0_event)!=predictor.e0_identity):
                    raise RuntimeError('Reusable E0 identity or independent root-marker audit failed')
                delta={k:sum(g.stage_counts[k] for g in graphs.values())-before[k] for k in before}
                if delta!={'original':0,'fused':200}:raise RuntimeError('Smoke did not execute fused stage')
                snapshots[mode],snapshot_bytes=_snapshot(torch,graphs,model_stream);total_snapshot_bytes+=snapshot_bytes
                reports.append({'request_id':rid,'mode':mode,'decode_steps':8,'events':200,'mismatches':0,
                    'native_checks':summary['bitwise_native_checks'],'token_ids_equal':True,
                    'hook_boundary_counts':summary['hook_boundary_counts'],'reference_sha256':callback.source_sha,
                    'slot_snapshot_bytes':snapshot_bytes,'stage_call_delta':delta,'e0_marker_records':200,
                    'root_marker_records':8,'marker_evidence':({'e0_event_objects':1,'e0_records':200,
                        'root_records':8,'e0_inflight':False} if mode==MODES[1] else None),
                    'diagnostic_wall_ms':(time.perf_counter_ns()-tick)/1e6})
                del predictor
            for key in snapshots[MODES[0]]:
                if not _same_bits(torch,snapshots[MODES[0]][key],snapshots[MODES[1]][key]):
                    raise ValueError('Fused event-mode slot bit mismatch: '+rid+' '+repr(key))
                comparisons+=8
            del snapshots,record,extra
        if len(reports)!=4 or comparisons!=2*8*25*len(FIELDS):raise RuntimeError('Incomplete bitwise smoke')
        model_stream.synchronize()
        for layer in LAYERS:graphs[layer].mode=old_modes[layer]
        return {'passed':True,'reports':reports,'requests':2,'modes':list(MODES),'events_per_mode':400,
            'slot_field_rows_compared_bitwise':comparisons,'slot_mismatches':0,
            'slot_snapshot_logical_bytes_across_modes':total_snapshot_bytes,
            'elapsed_diagnostic_wall_ms':(time.perf_counter_ns()-started)/1e6,
            'scope':'Real native forward diagnostic with fused stage in both modes; not a timing result.'}
    except BaseException as original:
        errors=[]
        for graph in graphs.values():
            try:graph.poisoned=True;graph.schedule.poison()
            except BaseException as exc:errors.append(exc)
        try:model_stream.synchronize()
        except BaseException as exc:errors.append(exc)
        if errors:
            original.cleanup_errors=[repr(x) for x in errors]
            original.add_note('Graph reuse smoke cleanup failed: '+repr(errors));raise original from errors[0]
        raise
    finally:live.SerialMethodObserver=original_observer
