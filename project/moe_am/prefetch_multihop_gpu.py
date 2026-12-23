"""Same-worker CPU lookahead pilot and independent held-out confirmation.

All arms retain the optimized native-H2D LRU execution. The predictor alone
changes its legal lead and copying budget. Importing this module launches no
model, build, controller or experiment.
"""
from contextlib import ExitStack, contextmanager
from pathlib import Path
import json
import random
import time

from .common import atomic_json, check_lease, now, read_json, sha_file
from .prefetch_multihop_bench import (ROOT, EX, MODEL, ARMS, ARM_META, CONFIRMATION, budget,
                                    save, config, prediction_reference)
from .oneahead_top3_policy import ranked_history
from .prefetch_budget_policy import installed as policy
from .prefetch_serial_prefill import installed as serial_prefill
from .prefetch_light_producer import installed as light_producer
from .prefetch_native_h2d import installed as native_h2d, load as native_load, DEFAULT_BUILD
from .prefetch_transfer_finish import installed as transfer_finish
from .prefetch_lean_observer import dedicated_input
from .prefetch_direct_inputs import installed as direct_inputs
from .prefetch_twohop_inputs import installed as source0_inputs
from .prefetch_multihop_live import installed as multihop
from .prefetch_hotpath import installed as hotpath
from .prefetch_runtime_capture import installed as native_export, decode_visits
from .prefetch_actor_cleanup import installed as actor_cleanup
from .prefetch_cache_fast import installed as cache_fast
from .prefetch_fused_live import run as fused_run
from .prefetch_multihop_core import source_for

OLD_INPUTS = Path('/opt/moe/data/results/deepseek_speculating_experts_v1/inputs.json')
NATIVE_ROOT = Path('/opt/moe/data/results/deepseek_prefetch_native_h2d_v1')
NATIVE_AUDIT = Path('/opt/moe/data/execution/deepseek_prefetch_native_h2d_v1/completion_audit/final_independent_readback.json')


def arm_parameters(arm):
    if arm not in ARMS:
        raise ValueError('Unknown multi-hop system arm')
    if arm == 'demand':
        return 0,0
    value = ARM_META[arm]
    lead,k = value['lead'],value['k']
    if type(lead) is not int or lead not in (1,2,3,4) or type(k) is not int or k not in (3,4,6):
        raise ValueError('Invalid prediction lead/copying budget')
    return lead,k


def phase_plan(phase, *, items=None, arms=None, rounds=None):
    """Validate the caller's complete request scope before any model load."""
    if phase not in ('smoke','pilot','timing'):
        raise ValueError('Unknown GPU phase')
    if phase == 'timing' and (items is None or arms is None or rounds != 4):
        raise ValueError('Confirmation requires explicit held-out5, selected pair and four rounds')
    chosen_items = list(read_json(OLD_INPUTS)['requests'] if items is None else items)
    chosen_arms = tuple(ARMS if arms is None else arms)
    repeats = (1 if phase != 'timing' else 4) if rounds is None else rounds
    if (type(repeats) is not int or repeats != (4 if phase == 'timing' else 1)
            or len(chosen_items) != 5 or len({x['id'] for x in chosen_items}) != 5
            or any(not isinstance(x['id'],str) or not x['id'] for x in chosen_items)
            or len(set(chosen_arms)) != len(chosen_arms)):
        raise ValueError('Invalid frozen request/method plan')
    for arm in chosen_arms:
        arm_parameters(arm)
    if phase == 'timing':
        if len(chosen_arms) != 2 or 'demand' not in chosen_arms:
            raise ValueError('Confirmation compares exactly one selected predictor with optimized LRU')
        expected = read_json(CONFIRMATION)['request_ids']
        exploratory = {item['id'] for item in read_json(OLD_INPUTS)['requests']}
        if ([item['id'] for item in chosen_items] != expected
                or exploratory.intersection(expected)):
            raise ValueError('Confirmation must use its preselected unseen timing identities')
    elif chosen_arms != tuple(ARMS) or len(chosen_arms) != 13:
        raise ValueError('Smoke/pilot must cover all thirteen frozen arms')
    return chosen_items,chosen_arms,repeats


@contextmanager
def selected_input_ids(items):
    """Let the unchanged loader prepare chosen IDs from its full50 manifest."""
    from . import gamma_async_report as manifest
    previous = manifest.REQUEST_IDS
    manifest.REQUEST_IDS = tuple(item['id'] for item in items)
    try:
        yield
    finally:
        manifest.REQUEST_IDS = previous


def native_payload_evidence():
    """Reuse the prior real copy proof only for its identical built binary."""
    seal = read_json(NATIVE_ROOT/'final_complete.json')
    if not seal['passed'] or not seal['science_complete'] or seal['independent_readback_sha256'] != sha_file(NATIVE_AUDIT):
        raise ValueError('Prior native expert-copy proof is not sealed')
    audit = read_json(NATIVE_AUDIT)
    receipt = read_json(DEFAULT_BUILD/'build.json')
    paths = (DEFAULT_BUILD/'build.json', Path(receipt['extension']), NATIVE_ROOT/'smoke/native_h2d_bitwise.json')
    hashes = {}
    for path in paths:
        actual = sha_file(path)
        if audit['file_hashes'].get(str(path)) != actual:
            raise ValueError('Native H2D binary/build/bitwise evidence changed')
        hashes[str(path)] = actual
    if not read_json(paths[-1])['passed']:
        raise ValueError('Prior native payload comparison failed')
    return dict(reused=True, fresh_payload_copies=0, hashes=hashes,
                prior_final_sha256=sha_file(NATIVE_ROOT/'final_complete.json'),
                scope='Prior exact native binary and three complete real expert payload comparisons')


def validate_forecasts(result, arm, reference):
    """Outside timing: reconcile full6 predictions, hop ledgers and budgets."""
    lead,k = arm_parameters(arm)
    steps = result['decode_steps']
    predictions = {(row['step'],row['layer']):row for row in result['prediction_events']}
    if len(predictions) != len(result['prediction_events']):
        raise ValueError('Duplicate prediction event')
    if not lead:
        if predictions or result['gate_events']:
            raise ValueError('Demand LRU unexpectedly ran prediction')
        return
    if set(predictions) != {(t,l) for t in range(steps) for l in range(2,27)}:
        raise ValueError('Incomplete forecast coverage')
    pipeline = result['prefetch_pipeline']
    if (pipeline['requests'] != 1 or pipeline['capacity'] != 2
            or not 0 <= pipeline['observed_max_inflight'] <= 2):
        raise ValueError('Prefetch pipeline capacity/drain differs')
    for key,row in predictions.items():
        want = reference[key]
        if (row['candidate'] != want['candidate'] or row['fallback_reason'] != want['fallback_reason']
                or set(row['ids']) != set(want['predicted_experts'])):
            raise ValueError('Forecast differs from its frozen CPU reference')
        if lead >= 2:
            source = source_for(key[1],lead)
            expected_hops = want.get('hops',want.get('hop_records'))
            if (row['source_layer'] != source or row['distance'] != key[1]-source
                    or row.get('max_lead') != lead or expected_hops is None
                    or list(row['ids']) != list(want['predicted_experts'])
                    or list(row['hop_records']) != list(expected_hops)
                    or row.get('intermediate_candidate') != want.get('intermediate_candidate')
                    or row.get('intermediate_fallback_reason') != want.get('intermediate_fallback_reason')
                    or row.get('failed_hop') != want.get('failed_hop')):
                raise ValueError('Multi-hop source, ranked forecast or retrieval chain changed')
    gates = {(g['step'],g['target']):g for g in result['gate_events']}
    if len(gates) != len(result['gate_events']) or set(gates) != set(predictions):
        raise ValueError('Incomplete or duplicate real Gate coverage')
    for key,g in gates.items():
        row = predictions[key]
        if tuple(g['ranked_prediction_ids']) != tuple(row['ids']) or g['prefetch_top_k'] != k:
            raise ValueError('Ranked prefetch budget differs')
        copied = {int(e) for e,action in g['actions'].items() if action == 'started'}
        if len(copied) > k or not copied <= set(row['ids'][:k]):
            raise ValueError('Copy outside ranked prefetch prefix')
        if any(g['actions'].get(e,g['actions'].get(str(e))) != 'outside_budget' for e in row['ids'][k:]):
            raise ValueError('Unselected prediction rank was backfilled')


def run(phase, lease, *, items=None, arms=None, rounds=None):
    items,arms,rounds = phase_plan(phase,items=items,arms=arms,rounds=rounds)
    import os
    import torch
    from . import twoahead_resident_cache as cache_module, cpu_pooled_fences as pooled
    from .cache_ablation_gpu import _apply_precision
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .cache_transfer_probe import enforce_device_limit
    from .rolling_shared_observation import gpu_snapshot
    from .layer_ahead_13g import execution
    from .cpu_shared_completion import installed as shared
    from .cpu_background_model import build
    from .cache_ablation_live import run_request, boundary_scope
    from .cpu_executor_system import native_counter_capture
    from .cpu_incremental_live_audit import installed as evaluator
    from .five_core_evaluation import load_request_record
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .local_prediction_current import prepare_context
    from .shared_during_copy import cache_binding, SharedDuringCopies
    from .twoahead_resident_cache import installed as resident

    cfg = config()
    native_proof = native_payload_evidence()
    native_module = native_load()
    cache_module.os = os
    pooled.MAX_SLOTS = 310
    initialize = cache_module.initialize_persistent_slots
    def initialize_resident(*args,**kwargs):
        with torch.inference_mode():
            return initialize(*args,**kwargs)
    cache_module.initialize_persistent_slots = initialize_resident
    _apply_precision(torch)
    destination = ROOT/phase
    def sample():
        value = gpu_snapshot(lease)
        path = destination/'device_samples.jsonl'
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('a') as file:
            file.write(json.dumps(dict(at=now(),sample=value),separators=(',',':'))+'\n')
        return value
    samples = DeviceSamples(sample,maximum=500000)
    guard = SampledMemoryGuard(samples,enforce_device_limit,lease,
                              fault_path=destination/'memory_fault.json').start()
    ctx = None
    try:
        with resident(),cache_binding():
            started = time.perf_counter()
            with selected_input_ids(items),execution('l1',torch),shared():
                ctx,layout,plan,cap,move,records,prepared,setup = build(
                    dict(model_path=str(MODEL),mode='background',lease_path=lease),guard)
            if set(prepared) != {item['id'] for item in items} or len(records) != 50:
                raise ValueError('Selected preparation changed the full50 historical bank')
            ctx.layout,ctx.records,ctx.prepared = layout,records,prepared
            prepare_context(ctx)
            ranked_history(ctx)
            expert_stream = ctx.expert_slot_engine._transport_factory.stream
            streams = dict(model_M=int(ctx.model_stream.cuda_stream),prediction_P=int(ctx.prediction_stream.cuda_stream),
                original_input_C=int(ctx.copy_stream.cuda_stream),actual_expert_H2D=int(expert_stream.cuda_stream),
                expert_is_original_input=expert_stream is ctx.copy_stream)
            setup.update(actual_memory_plan=vars(plan),resident_initialization=ctx.resident_initialization,
                setup_wall_seconds=time.perf_counter()-started,resident_layer=1,actual_slot_count=310,
                stream_identities=streams,native_h2d_reused=native_proof,
                phase_request_ids=[item['id'] for item in items],phase_arms=list(arms),phase_rounds=rounds,
                scope='Exploratory pilot only' if phase == 'pilot' else 'Independent held-out confirmation' if phase == 'timing' else 'Actual native/forecast smoke')
            atomic_json(destination/'setup.json',setup)
            # Copying budget changes neither forecast identity nor CPU history.
            # Reuse each lead's single reference mapping across its three K arms.
            refs = {}
            for arm in arms:
                lead,_ = arm_parameters(arm)
                if lead and lead not in refs:
                    refs[lead] = {item['id']:prediction_reference(arm,item['id']) for item in items}
            engine = SharedDuringCopies(torch,ctx.model,ctx.modules,ctx.model_stream)

            def one(item, arm, maximum=65, audit=False):
                check_lease(lease)
                guard()
                descriptor,metadata = prepared[item['id']]
                record = load_request_record(descriptor)
                lead,k = arm_parameters(arm)
                with native_counter_capture(),execution('l1' if lead else 'demand',torch),shared(),ExitStack() as scopes:
                    h2d_metrics = scopes.enter_context(native_h2d(ctx,module=native_module))
                    scopes.enter_context(transfer_finish(True))
                    scopes.enter_context(cache_fast(True))
                    telemetry = scopes.enter_context(hotpath(True))
                    captured = scopes.enter_context(native_export())
                    scopes.enter_context(engine.installed(audit=audit))
                    if not lead:
                        result = run_request(ctx,layout,plan,cap,move,guard,record,metadata,
                                             arm='lru_demand',maximum=maximum,audit=audit)
                    else:
                        ctx.multihop_audit_record = record if audit and lead >= 2 else None
                        try:
                            with ExitStack() as prediction_scopes:
                                source0 = prediction_scopes.enter_context(source0_inputs(ctx)) if lead >= 2 else None
                                prediction_scopes.enter_context(dedicated_input(ctx,True))
                                prediction_scopes.enter_context(direct_inputs(ctx))
                                pipeline = prediction_scopes.enter_context(policy(k))
                                if lead == 1:
                                    prediction_scopes.enter_context(light_producer(ctx))
                                prefill = prediction_scopes.enter_context(serial_prefill(enabled=True))
                                if lead >= 2:
                                    prediction_scopes.enter_context(multihop(ctx,lead))
                                else:
                                    prediction_scopes.enter_context(evaluator(record,enabled=audit))
                                prediction_scopes.enter_context(actor_cleanup())
                                boundary = prediction_scopes.enter_context(boundary_scope(ctx,no_reuse=False))
                                result = fused_run(ctx,layout,plan,cap,move,guard,record,metadata,
                                    mode='background',maximum=maximum,reference=refs[lead][item['id']],audit=audit)
                                result.update(cache_boundaries=boundary.summary(result['decode_steps']),
                                    prefetch_pipeline=dict(pipeline),serial_prefill=dict(prefill),
                                    actual_input_D2H_stream=int(ctx.background_pool.stream.cuda_stream),
                                    light_producer_enabled=lead == 1)
                                if source0 is not None:
                                    result['source0_direct_inputs'] = dict(source0)
                        finally:
                            ctx.multihop_audit_record = None
                    if 'ids' not in captured:
                        raise ValueError('Actual native ID export missing')
                    if result['demand_events']:
                        raise ValueError('Disabled demand diagnostics still collected access data')
                    result.update(native_expert_ids=captured['ids'],demand_events=decode_visits(captured['ids']),
                        demand_diagnostics_enabled=False,cache_fast_enabled=True,diagnostic_scope=telemetry,
                        shared_copy=engine.validate(result['decode_steps']),native_h2d_enabled=True,
                        idempotent_transfer_finish=True,native_h2d=dict(h2d_metrics),
                        stream_identities=streams,prediction_distance=lead if lead else None,
                        prefetch_score_order=bool(lead),id=item['id'],method=arm,
                        resident_layer1=True,expert_slots=310)
                if any(row['layer'] == 1 for row in result['transfers']):
                    raise ValueError('Resident first-layer expert was transferred during a request')
                if (any(row.get('completion_event_count') != 2 for row in result['transfers'])
                        or h2d_metrics['submissions'] != len(result['transfers'])
                        or h2d_metrics['copier_handles'] != 1):
                    raise ValueError('Native H2D/unchanged Event submission coverage differs')
                validate_forecasts(result,arm,{} if not lead else refs[lead][item['id']])
                return result

            if phase == 'smoke':
                for item in items[:2]:
                    for arm in arms:
                        path = destination/(item['id'].split(':')[-1]+'_'+arm+'.json.gz')
                        if not path.exists():
                            save(path,one(item,arm,maximum=9,audit=True))
                        print(json.dumps(dict(stage=phase,id=item['id'],arm=arm,passed=True)),flush=True)
                count = 2*len(arms)
            else:
                for arm in arms:
                    save(destination/'warmup'/(arm+'_'+str(time.time_ns())+'.json.gz'),
                         one(items[0],arm,maximum=9,audit=True))
                order = list(arms)
                random.Random(17).shuffle(order)
                count = len(items)*len(arms)*rounds
                for repeat in range(rounds):
                    for index,item in enumerate(items):
                        shift = (repeat+index)%len(arms)
                        for arm in order[shift:]+order[:shift]:
                            path = destination/'requests'/f'{repeat}_{item["id"].split(":")[-1]}_{arm}.json.gz'
                            if path.exists():
                                continue
                            budget(3<<20)
                            guard()
                            torch.cuda.reset_peak_memory_stats()
                            value = one(item,arm)
                            value.update(round=repeat,phase_kind='exploratory_pilot' if phase == 'pilot' else 'heldout_confirmation')
                            save(path,value)
                            done = len(list((destination/'requests').glob('*.json.gz')))
                            atomic_json(ROOT/'progress.json',dict(stage=phase,complete=done,total=count,at=now()))
                            print(json.dumps(dict(stage=phase,complete=done,total=count,arm=arm,
                                                  request_ms=value['request_ms'])),flush=True)
            if config() != cfg:
                raise ValueError('Frozen multi-hop system configuration changed')
            return dict(passed=True,requests=count,slots=310,resident_layer1=True,
                        request_ids=[item['id'] for item in items],arms=list(arms),rounds=rounds,
                        inferential_scope='exploratory_only' if phase == 'pilot' else 'heldout_confirmation' if phase == 'timing' else 'smoke')
    finally:
        try:
            if ctx is not None:
                close_persistent_slots(ctx)
        finally:
            cache_module.initialize_persistent_slots = initialize
            guard.stop()
            atomic_json(destination/'memory.json',dict(sampled_peak=guard.max_device_used_bytes,samples=samples.samples))
