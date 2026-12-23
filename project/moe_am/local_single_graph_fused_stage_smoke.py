"""Independent diagnostic helper for real-forward Graph staging parity.

The caller owns all resource admission and model lifetime. This helper adds
native verification and synchronizing CPU snapshots; its timings are NOT
request-performance measurements. No source or prior result is modified.
"""
from __future__ import annotations

import time

LAYERS=tuple(range(2,27))
FIELDS=('attention_key','old_moe_key','attention_value','moe_value',
        'attention_valid','old_moe_valid','attention_value_valid','moe_value_valid')


def _same_bits(torch,a,b):
    if a.shape!=b.shape or a.dtype!=b.dtype:return False
    if a.dtype==torch.bfloat16:return torch.equal(a.view(torch.int16),b.view(torch.int16))
    if a.dtype==torch.float32:return torch.equal(a.view(torch.int32),b.view(torch.int32))
    return torch.equal(a,b)


def _snapshot(torch,graphs,stream):
    """Snapshot only published rows, diagnostic synchronization outside timing."""
    stream.synchronize();result={};total=0
    for layer in LAYERS:
        g=graphs[layer]
        if g.schedule.completed!=8 or g.schedule.step is not None or g.current:
            raise RuntimeError('Real forward did not publish exactly eight complete slots')
        for field in FIELDS:
            value=getattr(g.online,field)[:8].detach().cpu().contiguous()
            if value.shape[0]!=8:raise RuntimeError('Incomplete published slot snapshot')
            result[(layer,field)]=value;total+=value.numel()*value.element_size()
    return result,total


def run_smoke(model,tokenizer,spec,modules,graphs,coordinates,byid,prompts,items,model_stream,lease):
    """Verify both modes on first two frozen requests, then restore prior modes.

    Returns four summaries and a full 2×8×25×8 slot-bit comparison count.  On
    any mismatch or error, all graphs are poisoned and the model stream is
    drained; the original exception including BusinessBusy is preserved.
    """
    import torch
    from .common import check_lease,read_json
    from .five_core_live import assemble_input,_load_diagnostic,run_trial
    from . import five_core_live as live
    from .five_core_prepare import TIMING_IDS
    from .local_single_benchmark import _diagnostic_callback
    from .local_single_pipeline import PRIOR
    from .local_single_graph_serial import SerialOrigin,SerialGraphRequest,origin_observer_class
    if not lease or set(graphs)!=set(LAYERS):raise ValueError('Lease and all 25 graphs are required')
    if torch.cuda.current_stream(device=model_stream.device)!=model_stream:
        raise ValueError('Smoke must run on the native owning model stream')
    if any(g.stream!=model_stream or g.schedule.step is not None or g.current or g.poisoned
           or g.schedule.poisoned for g in graphs.values()):
        raise ValueError('Graph bank must be idle, unpoisoned and on model stream')
    modes={layer:graphs[layer].mode for layer in LAYERS}
    original_observer=live.SerialMethodObserver;origin=SerialOrigin()
    reports=[];comparisons=0;total_snapshot_bytes=0;started=time.perf_counter_ns()
    try:
        live.SerialMethodObserver=origin_observer_class(original_observer,origin)
        for rid in TIMING_IDS[:2]:
            check_lease(lease)
            descriptor=byid[rid]
            if str(descriptor['id'])!=rid:raise ValueError('Frozen request descriptor mismatch')
            meta=read_json(items[rid]['metadata_path'])
            plain=assemble_input(prompts[rid],items[rid],meta)
            if plain['document_group']!=descriptor['document_group']:
                raise ValueError('Request group differs')
            record,extra=_load_diagnostic(items[rid],plain,PRIOR)
            snapshots={}
            for mode in ('original','fused'):
                check_lease(lease)
                if any(g.schedule.step is not None or g.current for g in graphs.values()):
                    raise RuntimeError('Cannot switch staging mode during a token')
                for g in graphs.values():g.mode=mode
                before={k:sum(g.stage_counts[k] for g in graphs.values()) for k in ('original','fused')}
                counts={'events':0,'mismatches':0};differences=[]
                callback=_diagnostic_callback(rid,8,differences,counts)
                predictor=SerialGraphRequest(graphs,coordinates,record,torch,model_stream,origin,
                                             audit_callback=callback)
                tick=time.perf_counter_ns()
                summary,events,tokens=run_trial(model,tokenizer,spec,modules,predictor,record,
                    prompts[rid]['prompt'],meta,'local_first',lease,maximum=9,verify=True,
                    probabilities=extra['probabilities'],embeddings=extra['embeddings'],probability_probe=True)
                if (summary['real_decode_forwards']!=8 or summary['prediction_calls']!=200
                        or summary['token_ids_equal'] is not True or counts!={'events':200,'mismatches':0}
                        or callback.seen!=set(callback.reference) or len(events)!=200 or len(tokens)!=8):
                    raise ValueError('Real-forward smoke mismatch for '+rid+' '+mode+': '+str(differences[:3]))
                delta={k:sum(g.stage_counts[k] for g in graphs.values())-before[k] for k in before}
                if delta!={'original':200 if mode=='original' else 0,'fused':200 if mode=='fused' else 0}:
                    raise RuntimeError('Smoke did not execute its declared stage mode')
                snapshots[mode],snapshot_bytes=_snapshot(torch,graphs,model_stream)
                total_snapshot_bytes+=snapshot_bytes
                reports.append({'request_id':rid,'mode':mode,'decode_steps':8,'events':200,
                    'mismatches':0,'native_checks':summary['bitwise_native_checks'],
                    'token_ids_equal':True,'hook_boundary_counts':summary['hook_boundary_counts'],
                    'reference_sha256':callback.source_sha,'slot_snapshot_bytes':snapshot_bytes,'stage_call_delta':delta,
                    'diagnostic_wall_ms':(time.perf_counter_ns()-tick)/1e6})
                del predictor
            for key in snapshots['original']:
                if not _same_bits(torch,snapshots['original'][key],snapshots['fused'][key]):
                    raise ValueError('Original/fused stage row bit mismatch: '+rid+' '+repr(key))
                comparisons+=8
            del snapshots,record,extra
        if len(reports)!=4 or comparisons!=2*8*25*len(FIELDS):
            raise RuntimeError('Two requests and all bitwise slot fields required')
        model_stream.synchronize()
        for layer in LAYERS:graphs[layer].mode=modes[layer]
        return {'passed':True,'reports':reports,'requests':2,'modes':['original','fused'],
            'events_per_mode':400,'slot_field_rows_compared_bitwise':comparisons,
            'slot_mismatches':0,'slot_snapshot_logical_bytes_across_modes':total_snapshot_bytes,
            'elapsed_diagnostic_wall_ms':(time.perf_counter_ns()-started)/1e6,
            'scope':'Real native forward diagnostic, same model stream; CPU snapshot and sync excluded from formal timing.'}
    except BaseException as original:
        errors=[]
        for graph in graphs.values():
            try:graph.poisoned=True;graph.schedule.poison()
            except BaseException as exc:errors.append(exc)
        try:model_stream.synchronize()
        except BaseException as exc:errors.append(exc)
        if errors:
            original.cleanup_errors=[repr(x) for x in errors]
            original.add_note('Graph smoke cleanup failed: '+repr(errors));raise original from errors[0]
        raise
    finally:
        live.SerialMethodObserver=original_observer
