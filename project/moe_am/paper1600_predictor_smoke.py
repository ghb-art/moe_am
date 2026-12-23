"""Real Local/Fate integration smoke, separate from native capture smoke.

Each arm is an independent admitted worker. For each fixed reviewed prompt a
real native capture is scored causally, then the same initial expert cache is
physically restored and an actual asynchronous predictor request is run. Full
requests (up to 8 real decode steps) update both histories. No GPU work occurs
on import and the caller owns platform admission and terminal/release checks.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

from .common import atomic_json, check_lease, digest, read_json, sha_file
from .paper1600_smoke_worker import ROOT, EX, MODEL, REVISION


def _need(condition, message):
    if not condition: raise ValueError(message)


def _reference(quality, arm, steps):
    if arm not in ('local','fate') or quality.get('decode_steps') != steps:
        raise ValueError('Invalid predictor smoke reference scope')
    rows=quality.get(arm); hashes=quality.get('audit_state_hashes',{}).get(arm)
    if not isinstance(rows,list) or not isinstance(hashes,list) or len(rows)!=steps*26 or len(hashes)!=steps*26:
        raise ValueError('Every actual smoke event needs a native reference and state hash')
    result={}
    for index,(event,proof) in enumerate(zip(rows,hashes)):
        step, offset = divmod(index,26); key=(step,offset+1)
        if ((event.get('decode_step'),event.get('target_layer'))!=key
                or (proof.get('step'),proof.get('layer'))!=key
                or not isinstance(proof.get('state_sha256'),str) or len(proof['state_sha256'])!=64):
            raise ValueError('Smoke predictor event order or state hash differs')
        result[key] = dict(predicted_experts=event['predicted_experts'], candidate=event.get('candidate'),
            fallback_reason=event.get('fallback_reason'), candidate_source=event.get('candidate_source'),
            candidate_publish_seq=event.get('candidate_publish_seq'), legal_publish_cutoff=event.get('legal_publish_cutoff'),
            score=event.get('score'), predicted_state_sha256=proof['state_sha256'])
    return result


def _fine_fingerprint(history):
    """Hash only live fine records and identity/order; never copy the coarse bank."""
    state=history.state; slots=tuple(state.lru_slots)
    if state.capacity!=64 or getattr(state,'replacement_policy',None)!='lru' or len(slots)>64:
        raise ValueError('Expected actual LRU64 fine state')
    fields=[]
    for slot in slots:
        fields.append(dict(slot=int(slot),coordinate=state.coordinates[slot],
            publish_seq=int(state._published[slot]),generation=int(state._generation[slot]),
            prediction_uses=int(state._prediction_uses[slot]),
            similarity_refreshes=int(state._similarity_refreshes[slot]),
            active=bool(state._active[slot]),request_id=str(state._rids[slot]),
            document_group=str(state._groups[slot]),decode_step=int(state._steps[slot])))
    metadata=dict(sequence=int(state.sequence),last_seen=state._last_seen,slots=fields,
                  completed_requests=history.completed_requests,counters=dict(state.counters),
                  policy_scans=int(state.policy_scans),policy_second_chances=int(state.policy_second_chances))
    digestor=hashlib.sha256(json.dumps(metadata,sort_keys=True,ensure_ascii=False,
                                       separators=(',',':'),allow_nan=False).encode())
    for slot in slots:
        for key in ('values_a','values_m'):
            digestor.update(state.fine[key][slot].tobytes(order='C'))
        for key in ('keys_a','keys_m','flags'):
            digestor.update(state.fine[key][:,slot].tobytes(order='C'))
    return digestor.hexdigest()


def preflight(job):
    from .paper1600_smoke_worker import preflight as native_preflight
    from .paper1600_reference_worker import verify_smoke_owner
    from .paper1600_source_manifest import verify
    _need(job.get('arm') in ('local','fate'), 'Choose one independent predictor arm')
    rows,evaluation,old80,source_identity=native_preflight(job)
    cfg=read_json(job['config_path']);_need(verify(cfg)==source_identity,'Source identity differs')
    smoke_path=ROOT/'smoke'/'complete.json'
    _need(not smoke_path.is_symlink() and smoke_path.is_file(), 'Native smoke is not complete')
    smoke=read_json(smoke_path)
    _need(smoke.get('passed') is True and smoke.get('config_sha256')==job['config_sha256']
          and smoke.get('source_identity')==source_identity and smoke.get('old80_receipt_sha256')==old80['result_sha256']
          and smoke.get('generation_equal') is True and smoke.get('native_gate_equal') is True
          and smoke.get('real_branch_residual_verified') is True and smoke.get('actual_cache_and_input_verified') is True,
          'Native smoke is not bound to this study')
    verify_smoke_owner(smoke, job['config_sha256'], source_identity)
    selected=smoke.get('requests')
    _need(isinstance(selected,list) and 2<=len(selected)<=8 and
          [x.get('id') for x in selected]==[r['id'] for r in rows[:len(selected)]],
          'Native smoke request order differs')
    _need(sum(type(x.get('decode_steps')) is int and x['decode_steps']>0 for x in selected)>=2,
          'Need two smoke requests with real decode')
    return rows[:len(selected)], selected, evaluation, old80, source_identity


def run(job, guard):
    _need(callable(guard) and bool(job.get('lease_path')), 'An admitted business lease is required')
    guard();check_lease(job['lease_path'])
    rows,native_smokes,evaluation,old80,source_identity=preflight(job)
    arm=job['arm']
    output=ROOT/'smoke_predictor'/arm/'complete.json'
    _need(not output.exists() and not output.is_symlink(), 'Refuse to overwrite predictor smoke')
    import torch
    from . import paper1600_accuracy,paper1600_cache,paper1600_capture_live,paper1600_model,paper1600_live,paper1600_sealed_bank
    from . import prefetch_p75_cache as capacity,cache_transfer_probe as probe
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .layer_ahead_13g import execution
    from .cpu_shared_completion import installed as shared
    from .shared_during_copy import cache_binding,SharedDuringCopies
    from .prefetch_native_h2d import installed as native_h2d,load as h2d_load
    from .prefetch_transfer_finish import installed as transfer_finish
    from .prefetch_cache_fast import installed as cache_fast
    from .prefetch_hotpath import installed as hotpath
    from .prefetch_runtime_capture import installed as native_export
    from .prefetch_residual_native import load as residual_load
    from .wildchat_ready_cpu import load as scored_load
    from .wildchat_ready_schedule import installed as schedule_scope
    from .prefetch_full_policy import installed as full_policy
    from .wildchat_system_live import _prediction_scopes
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .paper1600_diagnostic_worker import _audit_instrumentation,_verify_reports
    from .paper1600_local import StreamHistory26
    from .paper1600_fate import ScoredFateGate
    from .paper1600_smoke_worker import _restore_start
    from .cache_ablation_gpu import _apply_precision
    from .coarse_replay import context
    from .paper_wildchat_supervisor import budget
    from .collector import json_native_info
    _need(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1,'Unexpected numerical environment')
    budget(0);guard();check_lease(job['lease_path']);_apply_precision(torch)
    external_guard=lambda:(guard(),check_lease(job['lease_path']))
    ctx=memory_guard=None; summaries=[]
    with ExitStack() as stack:
        banks,_,_,_,_=stack.enter_context(paper1600_sealed_bank.load_banks(guard=external_guard,budget=budget))
        arrays,coordinates,_=banks['candidate'];banks.pop('baseline',None)
        gate,matcher,provider=context(MODEL);scored=scored_load();residual=residual_load();h2d=h2d_load()
        bindings=dict(model_revision=REVISION,source_revision='264a684493dd7740541fa23a5310580a86b6f609',
            coarse_sha256=sha_file(paper1600_sealed_bank.SAMPLED/'selection/selection.json'))
        reference_history=StreamHistory26(arrays,coordinates,(gate,matcher,provider),lease=job['lease_path'],
                                          scored_module=scored,bindings=bindings)
        stack.enter_context(capacity.memory_target());stack.enter_context(paper1600_cache.installed());stack.enter_context(cache_binding())
        memory_guard=SampledMemoryGuard(probe.nvml_snapshot,probe.enforce_device_limit,job['lease_path'],
            interval=.5,stale_after=3.,fault_path=ROOT/'smoke_predictor'/arm/'memory_fault.json').start()
        try:
            records={r['id']:{k:r[k] for k in ('id','category','document_group','prompt')} for r in rows}
            metadata={r['id']:{'input_ids':r['input_ids']} for r in rows}
            with execution('l1',torch),shared():
                ctx,layout,plan,cap,move,_,_,setup=paper1600_model.build(job,memory_guard,arm=arm,
                    records=records,metadata=metadata,arrays=arrays,coordinates=coordinates,matcher=matcher,
                    provider=provider,scored=scored,bindings=bindings)
            fate_gate=ctx.fate_gate if arm=='fate' else ScoredFateGate({layer:gate.layers[layer][1] for layer in range(1,27)})
            compute=SharedDuringCopies(torch,ctx.model,ctx.modules,ctx.model_stream)
            ctx.expert_slot_engine.reset_stream()
            for row,native_smoke in zip(rows,native_smokes):
                external_guard();start=ctx.expert_slot_engine.snapshot_metadata()
                def common(scopes):
                    scopes.enter_context(native_h2d(ctx,module=h2d));scopes.enter_context(transfer_finish(True))
                    scopes.enter_context(cache_fast(True));scopes.enter_context(hotpath(True));scopes.enter_context(native_export())
                    scopes.enter_context(compute.installed(audit=False))
                with execution('demand',torch),shared(),ExitStack() as scopes:
                    from .paper1600_prefill import installed as prefill_installed
                    scopes.enter_context(prefill_installed())
                    common(scopes)
                    native=paper1600_capture_live.capture(ctx,layout,plan,cap,move,memory_guard,row,maximum=9)
                    compute.validate(native['decode_steps'])
                steps=native['decode_steps']
                _need(native['generated_token_ids']==native_smoke['generated_token_ids'] and
                      native['stop_reason']==native_smoke['stop_reason'] and steps==native_smoke['decode_steps'],
                      'Native captured smoke differs from the accepted native smoke')
                quality=paper1600_accuracy.evaluate(row,native['trace'],native['supplement'],native['source_norm'],
                    reference_history,fate_gate,audit_steps=steps,guard=external_guard)
                reference=_reference(quality,arm,steps)
                record=dict(row,**native['native']);record.update(embeddings=native['supplement']['embedding'],
                    embedding=native['supplement']['embedding'],z0=native['supplement']['residual_z0'],
                    source_norm=native['source_norm'])
                meta=dict(input_ids=row['input_ids'],generated_token_ids=native['generated_token_ids'],stop_reason=native['stop_reason'])
                _restore_start(ctx.expert_slot_engine,start,memory_guard)
                reports=[]
                with execution('l1',torch),shared(),ExitStack() as scopes:
                    scopes.enter_context(prefill_installed())
                    common(scopes)
                    if arm=='local':_prediction_scopes(scopes,ctx,residual)
                    else:scopes.enter_context(full_policy(k=6,pipeline=True,score_order=False))
                    scopes.enter_context(schedule_scope(enabled=True,score_order=True,gate_budget=False,copy_cap=2))
                    with _audit_instrumentation(arm,steps,reports):
                        observed=paper1600_live.run(ctx,layout,plan,cap,move,memory_guard,record,meta,
                                                   arm=arm,maximum=9,reference=reference,audit=True)
                    compute.validate(observed['decode_steps'])
                coverage=_verify_reports(observed,reports,arm,steps)
                _need(observed['generated_token_ids']==native['generated_token_ids'] and
                      observed['stop_reason']==native['stop_reason'] and observed['decode_steps']==steps,
                      'Predictor altered real generation')
                history_hash=None
                if arm=='local':
                    first,second=_fine_fingerprint(reference_history),_fine_fingerprint(ctx.cpu_history)
                    _need(first==second,'Live LRU64 order or raw payload differs from reference')
                    history_hash=first
                summaries.append(dict(id=row['id'],category=row['category'],decode_steps=steps,
                    start_state='cold' if start is None else 'warm',generated_token_ids=observed['generated_token_ids'],
                    stop_reason=observed['stop_reason'],prediction_events=len(observed['prediction_events']),
                    exact_candidate_state_ids_and_native_outputs=True,audit=coverage,lru64_history_sha256=history_hash))
            _need(len(summaries)>=2 and sum(r['decode_steps']>0 for r in summaries)>=2,
                  'Predictor smoke lacks two nonempty real decode requests')
            with memory_guard.lock:
                sampled=dict(sampled_peak_bytes=memory_guard.max_device_used_bytes,samples=memory_guard.samples,
                             sampled_target_bytes=24_000_000_000,hard_instantaneous_limit=False)
        finally:
            try:
                if ctx is not None:close_persistent_slots(ctx)
            finally:
                if memory_guard is not None:memory_guard.stop()
    from .paper1600_source_manifest import verify
    _need(verify(read_json(job['config_path']))==source_identity,'Frozen sources changed during smoke')
    result=dict(schema='paper1600-predictor-smoke-v1',passed=True,arm=arm,model_revision=REVISION,
        config_sha256=job['config_sha256'],source_identity=source_identity,
        evaluation_sha256=evaluation['evaluation_sha256'],old80_receipt_sha256=old80['result_sha256'],
        native_smoke_sha256=sha_file(ROOT/'smoke'/'complete.json'),request_count=len(summaries),requests=summaries,
        nonempty_decode_requests=sum(r['decode_steps']>0 for r in summaries),
        prediction_and_native_audit_passed=True,sampled_gpu=sampled,setup=json_native_info(setup),
        expert_slot_engine_closed_in_worker=True,
        container_exit_and_gpu_release='not proven by worker; supervisor must verify')
    budget(2<<20);atomic_json(output,result)
    return result
