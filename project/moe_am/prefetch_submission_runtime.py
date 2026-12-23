"""Reuse the sealed native Direct path, changing only copy admission deadlines."""
from contextlib import contextmanager
import time

from .common import atomic_json,sha_file
from .prefetch_stable_runtime import Bindings
from .prefetch_lossless_log import decode
from . import prefetch_direct_complete_runtime as retained

require=retained.require


def default_modes(plan):
    depth=plan['depth']
    require(type(depth) is int and depth in (2,3),'Fixed lookahead2/3 required')
    require(plan['methods']==[dict(name=name,lead=0 if name=='demand' else depth,
        k=0 if name=='demand' else 4,candidate=name!='demand') for name in ('demand','native')],
        'Same-layout LRU/native Top4 comparison required')
    return dict(demand=False,native=False)


def cutoff_proof(raw,*,method):
    """Proof is request metadata; this does not infer a physical cancellation."""
    if not method['lead']:
        require(raw['candidate_optimization'] is None,'LRU must not execute submission policy')
        return
    from . import prefetch_submission_cutoff as helper
    info=raw['candidate_optimization'];proof=info.get('submission_cutoff')
    require(method['name']=='native' and isinstance(proof,dict)
        and proof['enabled'] and proof['action']==helper.ACTION
        and proof['helper_source_sha256']==sha_file(helper.__file__)
        and proof['references']==helper.REFERENCES and proof['source_AST_reversion_verified']
        and proof['scope_restored'] and proof['score_loop_previous_gate_checks']==2
        and proof['actual_shared_deadline_callsites']==2
        and proof['CPU_progress_not_GPU_completion'] is True,
        'Actual restored submission-cutoff source and binding evidence required')
    require(all(proof[key] is True for key in ('nonresident_targets_only','real_target_Gate_action_has_priority',
        'future_Token_Gate_not_used','full_forecast_and_ranked_prefix_unchanged',
        'actual_demand_priority_unchanged','already_submitted_copies_unchanged'))
        and all(proof[key]==0 for key in ('new_GPU_or_pinned_storage_bytes','new_tensor_payload_bytes',
            'new_hooks','new_tables_or_indices','new_queues','per_event_wrapper_calls'))
        and proof['GPU_or_actor_drain_verified_by_this_scope'] is False,
        'Submission policy must not alter forecast, demand, in-flight copies or storage')
    require(info['live_bridge']['drained'],'Original request owner did not retire the real actor')


def validate_saved(raw,*,steps,method,depth,reference,truth,audit):
    value=decode(raw)
    result=retained.validate_saved(value,steps=steps,method=method,depth=depth,
        reference=reference,truth=truth,audit=audit)
    cutoff_proof(value,method=method)
    return result


def run(phase,lease,*,experiment,plan,manifest):
    """One native Direct implementation, two arms, no new model forward path.

    The retained runner enters its ranked budget before optimization_scopes,
    and retires the actor/multihop bridge before leaving it. The new helper
    therefore wraps exactly the existing caller-owned request lifetime.
    """
    from . import prefetch_fused_grid_gpu as runner
    from . import prefetch_submission_cutoff as helper
    started=time.perf_counter_ns();prepared=helper.prepare()
    setup=dict(identity=experiment.config()['identity'],prepare_calls=1,
        methods_from_actual_plan=[m['name'] for m in plan['methods']],
        helper_source_sha256=sha_file(helper.__file__),references=prepared['references'],
        source_AST_reversion_verified=prepared['source_AST_reversion_verified'],
        compiled_functions=2,new_tensor_payload_bytes=0,new_GPU_or_pinned_storage_bytes=0,
        meaning='Two small Python functions/globals prepared once; not zero CPU metadata cost',
        retained_maintenance_prose='The retained scope text says three methods; actual managed_by_method is the two-arm mapping and is checked. This wrapper does not change GC.',
        setup_ms=(time.perf_counter_ns()-started)/1e6)
    original_run,original_validate=runner.run,runner.validate_saved
    calls=scopes=restored=0

    def real_run(selected_phase,selected_lease,*,plan,optimization_scopes=None,profile_scopes=None):
        nonlocal calls
        calls+=1
        require(selected_phase==phase and selected_lease==lease and optimization_scopes is not None
            and profile_scopes is None,'Actual model runner wrapper crossed worker ownership')

        @contextmanager
        def admission(ctx,lead):
            nonlocal scopes,restored
            with optimization_scopes(ctx,lead) as info:
                with helper.installed(prepared=prepared) as proof:
                    scopes+=1;info['submission_cutoff']=proof
                    yield info
                require(proof['scope_restored'] and info['live_bridge']['drained'],
                    'Submission policy outlived the original actor drain')
                restored+=1

        return original_run(selected_phase,selected_lease,plan=plan,optimization_scopes=admission)

    def validate(value,row,identity,depth,reference,slot_count):
        result=original_validate(value,row,identity,depth,reference,slot_count)
        cutoff_proof(decode(value),method=row['method'])
        return result

    bindings=Bindings()
    try:
        bindings.set(retained,'default_modes',default_modes)
        bindings.set(runner,'run',real_run)
        bindings.set(runner,'validate_saved',validate)
        result=retained.run(phase,lease,experiment=experiment,plan=plan,manifest=manifest)
    finally:
        bindings.close()
    require(calls==1 and scopes==restored and scopes>0,'Actual ranked admission scopes were not installed/restored')
    setup.update(actual_model_runner_calls=calls,actual_candidate_scopes=scopes,actual_restored_scopes=restored)
    atomic_json(experiment.ROOT/phase/'submission_setup.json',setup)
    return result
