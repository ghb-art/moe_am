"""One real WildChat request over the existing layer-local expert engine.

Only the evaluator sees saved current-request traces. The background predictor
receives actual completed CUDA branch snapshots through the retained bounded
incremental D2H protocol. No current saved branch enters prediction.
"""
from contextlib import ExitStack, nullcontext, contextmanager
import functools
import hashlib
import random
import threading
import time
from collections import Counter

ARMS = ('demand', 'coarse', 'fifo')


@contextmanager
def transfer_wait_scope():
    """Same instrumentation in all arms; measure synchronous demand waits.

    The owner must be inside an actual cache acquire. Transport cleanup and
    the prefetch worker's waits do not enter this metric. CUDA stream elapsed
    time remains separate and is never added to overlapping CPU wall time.
    """
    from . import local_prefetch_13g_runtime_v2 as runtime
    from . import cpu_background_runtime as background
    from .local_prefetch_13g_pinned import TimedTransferToken
    owner=threading.get_ident(); active=threading.local()
    original_sync=TimedTransferToken.synchronize
    old_demand,old_background=runtime._cache_acquire,background._acquire
    def wrapper(original, request_index):
        @functools.wraps(original)
        def call(*args,**kwargs):
            request=args[request_index]()
            previous=getattr(active,'request',None)
            active.request=request
            try:return original(*args,**kwargs)
            finally:active.request=previous
        return call
    def synchronize(token):
        request=getattr(active,'request',None)
        if threading.get_ident()!=owner or request is None:
            return original_sync(token)
        started=time.perf_counter_ns()
        try:return original_sync(token)
        finally:
            elapsed=time.perf_counter_ns()-started
            from .local_prefetch_13g_runtime import _step
            step=_step(request.observer)
            record=token.record
            record['model_sync_wall_ns']=record.get('model_sync_wall_ns',0)+elapsed
            record['model_sync_calls']=record.get('model_sync_calls',0)+1
            record['model_sync_phase']='prefill' if step is None else 'decode'
            record['model_sync_step']=step
    runtime._cache_acquire=wrapper(old_demand,1)
    background._acquire=wrapper(old_background,0)
    TimedTransferToken.synchronize=synchronize
    try:yield
    finally:
        runtime._cache_acquire,background._acquire=old_demand,old_background
        TimedTransferToken.synchronize=original_sync


def trial_plan(request_ids, *, rounds=3, seed=17):
    """Every request sees each arm once at each order position in three rounds."""
    ids = list(request_ids)
    if len(ids) != len(set(ids)) or not ids or rounds < 1:
        raise ValueError('Distinct nonempty timing requests and positive rounds required')
    order = list(ARMS); random.Random(seed).shuffle(order)
    return [(rnd, rid, arm) for rnd in range(rounds) for position, rid in enumerate(ids)
            for arm in order[(rnd+position) % 3:] + order[:(rnd+position) % 3]]


def native_expected(record, branch, layer, step):
    """Physical coverage is a1..26, m0/dense plus m1..26 and z1..26."""
    if not 0 <= step < int(record['a'].shape[0]):
        raise ValueError('Native audit decode position outside its real trace')
    if branch == 'ffn' and layer == 0:
        return record['dense_m0'][step]
    if branch not in ('a', 'ffn', 'z') or not 1 <= layer <= 26:
        raise ValueError('No saved a0 or nonphysical branch may be invented')
    key = 'router_residual' if branch == 'z' else branch
    return record[key][step, layer-1]


class NativeAudit:
    """Smoke-only independent GPU truth observer, with explicit hook cleanup."""
    def __init__(self, ctx, observer, record):
        self.ctx, self.observer, self.record = ctx, observer, record
        self.handles, self.counts = [], {'a': 0, 'ffn': 0, 'dense0': 0, 'z': 0}
        self.before = None

    def __enter__(self):
        import torch
        from .local_single_no_clone import _hook_snapshot
        self.before = _hook_snapshot(self.ctx.model)
        def check(branch, layer, value):
            if self.observer.phase != 'decode':
                return
            if isinstance(value, tuple): value = value[0]
            step = getattr(self.observer, 'step', None)
            if step is None: step = self.observer.calls - 2
            expected = native_expected(self.record, branch, layer, step)
            actual = value.detach().reshape(-1).to('cpu')
            if actual.dtype != torch.bfloat16 or not torch.equal(actual.view(torch.uint16), expected.reshape(-1).view(torch.uint16)):
                raise ValueError(f'Live native {branch}{layer} differs at decode{step}')
            self.counts['dense0' if branch == 'ffn' and layer == 0 else branch] += 1
        for layer in range(27):
            _, attention, mlp, norm = self.ctx.modules[layer]
            if layer:
                self.handles.append(attention.register_forward_hook(
                    lambda _m, _a, out, l=layer: check('a', l, out)))
                self.handles.append(norm.register_forward_pre_hook(
                    lambda _m, args, l=layer: check('z', l, args[0])))
            self.handles.append(mlp.register_forward_hook(
                lambda _m, _a, out, l=layer: check('ffn', l, out)))
        if hasattr(self.observer, '_expected_hooks'):
            self.observer._expected_hooks = _hook_snapshot(self.ctx.model)
        return self

    def __exit__(self, *exc):
        from .local_single_no_clone import _hook_snapshot
        for handle in self.handles: handle.remove()
        if _hook_snapshot(self.ctx.model) != self.before:
            raise RuntimeError('WildChat smoke hooks did not cleanly detach')
        if hasattr(self.observer, '_expected_hooks'):
            self.observer._expected_hooks = self.before


def transfer_counts(result):
    """Count actual accesses/transfers; do not call an inflight entry ready."""
    demand = [r for r in result['demand_events'] if r['phase'] == 'decode']
    transfers = result['transfers']
    ready = sum(r['state_before_acquire'] == 'ready' for r in demand)
    inflight = sum(r['state_before_acquire'] == 'inflight' for r in demand)
    missing = sum(r['state_before_acquire'] == 'missing' for r in demand)
    useful_ready = sum(r['state_before_acquire'] == 'ready' and r.get('prefetch_origin') is not None for r in demand)
    useful_copies = {(tuple(r['prefetch_origin']),r['layer'],r['expert'])
                     for r in demand if r.get('prefetch_origin') is not None}
    gates = result.get('gate_events', [])
    prediction_states = Counter(state for row in gates
        for state in row.get('states_at_owner_ingest', {}).values())
    actions = Counter(action for row in gates for action in row.get('actions', {}).values())
    return {'decode_expert_accesses': len(demand), 'decode_ready_hits': ready,
        'decode_inflight_accesses': inflight, 'decode_missing_accesses': missing,
        'useful_prefetch_ready_accesses': useful_ready,
        'useful_prefetch_physical_transfers_used_in_decode':len(useful_copies),
        'prefetch_physical_transfers_without_decode_use':sum(r['kind']=='prefetch' for r in transfers)-len(useful_copies),
        'useful_transfer_scope':'Unique (original prediction step/target,layer,expert) origins observed in actual decode demand, including later-token reuse; not a Top6 prediction accuracy metric.',
        'prefetch_inflight_used_accesses': sum(r['state_before_acquire']=='inflight' and r.get('prefetch_origin') is not None for r in demand),
        'critical_acquire_wall_ms': sum(r['acquire_wall_ns'] for r in demand)/1e6,
        'critical_acquire_wall_scope': 'Actual synchronous acquire wall; includes cache coordination and transfer waits, not isolated GPU-only H2D time.',
        'physical_demand_transfers': sum(r['kind']=='demand' for r in transfers),
        'physical_prefetch_transfers': sum(r['kind']=='prefetch' for r in transfers),
        'prefill_demand_transfers': sum(r['kind']=='demand' and r.get('phase')=='prefill' for r in transfers),
        'decode_demand_transfers': sum(r['kind']=='demand' and r.get('phase')=='decode' for r in transfers),
        'decode_prefetch_transfers': sum(r['kind']=='prefetch' and r.get('phase')=='decode' for r in transfers),
        'physical_transfer_bytes': len(transfers)*17_301_504,
        'prediction_results': len(gates), 'prediction_expert_plans': len(gates)*6,
        'predicted_ready_at_background_admission': prediction_states['ready'],
        'predicted_inflight_at_background_admission': prediction_states['inflight'],
        'predicted_missing_at_background_admission': prediction_states['missing'],
        'predicted_admission_state_unobserved': len(gates)*6-sum(prediction_states.values()),
        'prediction_actions': dict(actions),
        'prediction_state_scope': 'Last recorded background admission observation; late/cancelled unsampled expert states remain unobserved, not assumed missing. CPU-ready is a different time boundary.',
        'model_decode_transfer_synchronize_wall_ms': sum(r.get('model_sync_wall_ns',0)
            for r in transfers if r.get('model_sync_phase')=='decode')/1e6,
        'model_decode_transfer_synchronize_calls': sum(r.get('model_sync_calls',0)
            for r in transfers if r.get('model_sync_phase')=='decode'),
        'transfer_synchronize_scope': 'Owner-thread TimedTransferToken.synchronize inside actual acquire; includes completion/query/record overhead. Cleanup and background waits excluded. GPU stream times reported separately.',
        'decode_different_experts': len({(r['layer'],r['expert']) for r in demand})}


def run_request(ctx, layout, plan, cap, move, guard, record, metadata, *, arm,
                maximum=65, reference=None, prepared_request=None, audit=False):
    import torch
    from .adapters import input_device, reset_request_state
    from .collector import generation_config
    from .gamma_13g_dispatch_v2 import LruDispatchHooks
    from .gamma_async_trial import CpuSinkRequest, NativeGateCapture
    from .history_live_b import PureDecodeObserver
    from .local_cross_layer_request import _stop_reason
    from .local_prefetch_13g_runtime_v2 import install_persistent_lru
    from .cpu_background_runtime import installed, checked_background_context
    from .cpu_incremental_live_audit import installed as evaluator_installed
    from .cpu_background_actor import PublishObserver
    from .five_core_evaluation import _tensor_sha
    if arm not in ARMS or not 2 <= maximum <= 65:
        raise ValueError('Invalid real-inference arm/length')
    rid = record['id']; M, C = ctx.model_stream, ctx.copy_stream
    actor = request = observer = None; cache_state = None
    ctx.claim()
    audit_count = 0
    def compare(step, layer, stage, value):
        nonlocal audit_count
        expected = reference[step, layer]
        candidate = value.get('candidate')
        coord = lambda v: None if v is None else (str(v['request_id']), int(v['decode_step']))
        if (stage != 'first' or coord(candidate) != coord(expected.get('candidate'))
                or value.get('fallback_reason') != expected.get('fallback_reason')
                or set(value['ids']) != set(expected['predicted_ids'])
                or _tensor_sha(value['state']) != expected['predicted_state_sha256']):
            raise ValueError(f'Live CPU prediction differs from its same-capacity reference at {step}/{layer}')
        audit_count += 1
    started = time.perf_counter_ns()
    try:
        ctx.sink.reset(rid)
        ids = ctx.tokenizer.encode(record['prompt'], add_special_tokens=True, truncation=False)
        if ids != metadata['input_ids']:
            raise ValueError('WildChat prompt re-encoding differs')
        inputs = torch.tensor([ids], dtype=torch.long, device=input_device(ctx.model))
        reset_request_state(ctx.model); torch.manual_seed(17)
        if arm == 'demand':
            observer = PureDecodeObserver(ctx.model, ctx.lease_path)
        else:
            if prepared_request is None or reference is None:
                raise ValueError('A prefix-restored live request and independent reference are required')
            request = prepared_request
            ctx.arena.begin_request(rid); ctx.background_pool.begin_request()
            predictor = CpuSinkRequest(request, ctx.sink, rid, audit_callback=compare)
            # The evaluator wrapper checks the incrementally reconstructed
            # true residual without exposing current saved truth to the core.
            with evaluator_installed(record, enabled=audit):
                from .cpu_background_actor import BackgroundActor
                if not audit:
                    predictor.audit_callback = None
                actor = BackgroundActor(predictor, ctx.background_pool, lease_path=ctx.lease_path)
            ctx.last_gpu_actor = actor
            observer = PublishObserver(ctx.model, ctx.spec, ctx.modules, actor,
                target_layers=tuple(range(2,27)), lease_path=ctx.lease_path,
                arena=ctx.arena, pool=ctx.background_pool)
        def actor_check(observed, _method, owner):
            if arm != 'demand' and (observed.actor is not actor or actor.worker.ident in (None,owner)
                    or not actor.worker.is_alive() or actor.closed):
                raise RuntimeError('Background actor ownership changed')
        runtime = installed(execution_context=torch.inference_mode) if arm != 'demand' else nullcontext()
        with runtime, torch.inference_mode(), ExitStack() as stack:
            def early(layer):
                def hook(_module,_args):
                    if observer.phase=='decode':
                        step=getattr(observer,'step',None)
                        if step is None: step=observer.calls-2
                        ctx.sink.arbiter.close_early(step,layer)
                return hook
            if arm!='demand':
                for layer in range(2,27):
                    stack.callback(ctx.modules[layer][2].gate.register_forward_pre_hook(early(layer),prepend=True).remove)
            stack.enter_context(observer)
            native_audit = stack.enter_context(NativeAudit(ctx, observer, record)) if audit else None
            native = stack.enter_context(NativeGateCapture(torch,ctx.model,ctx.modules,observer,ctx.native_ids,M))
            stack.enter_context(LruDispatchHooks(ctx.model,ctx.dispatch_proof,observer,
                'Pure' if arm=='demand' else 'B-A', actor_check=actor_check,
                **({'context_check':checked_background_context} if arm!='demand' else {})))
            cache_state = stack.enter_context(install_persistent_lru(ctx,layout,plan,cap,move,guard,
                mode='demand' if arm=='demand' else 'prefetch',request_id=rid))
            output = ctx.model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                                       generation_config=generation_config(ctx.model,maximum))
            generated = output.sequences[0,len(ids):].detach().cpu().tolist()
            M.synchronize(); model_done = time.perf_counter_ns()
            ctx.tokenizer.decode(generated,skip_special_tokens=True); text_ready = time.perf_counter_ns()
            steps = len(generated)-1
            rows, queue = [], None
            if actor is not None:
                rows,queue = actor.finish(); C.synchronize()
                ctx.background_pool.end_request(actor)
                ctx.arena.end_request(steps,actor=actor,consumer_streams=[C])
                request.end_request()
            ctx.release(); arb = ctx.sink.arbiter
            demands = list(arb.demand_events)
            gates = ctx.sink.release(expected_predictions=0 if arm=='demand' else steps*25)
            stack.close(); completed = time.perf_counter_ns()
            # All correctness-only D2H/SHA/label checks follow the production
            # lifetime endpoint, in every arm. Required queue/copy/cache drain
            # and hook removal are complete before this timestamp.
            native_sha = native.validate(record['expert_ids'],steps)
            stop = _stop_reason(generated,ctx.model.generation_config.eos_token_id,maximum)
            expected_generated = metadata['generated_token_ids'][:maximum]
            if generated != expected_generated or (maximum==65 and stop != metadata['stop_reason']):
                raise ValueError('Native generation or stop reason changed')
            checks = None if native_audit is None else dict(native_audit.counts)
            if audit and checks != {'a':26*steps,'ffn':26*steps,'dense0':steps,'z':26*steps}:
                raise ValueError('Incomplete explicitly covered native smoke branches')
            # Formal IDs/candidates are checked after the measured lifecycle;
            # the independent smoke additionally verifies the actual BF16
            # state. No current saved truth enters the prediction core.
            if arm!='demand':
                for row in rows:
                    expected=reference[row['step'],row['layer']]
                    coord=lambda v:None if v is None else(str(v['request_id']),int(v['decode_step']))
                    if (set(row['ids'])!=set(expected['predicted_ids'])
                            or coord(row['candidate'])!=coord(expected['candidate'])
                            or row['fallback_reason']!=expected['fallback_reason']):
                        raise ValueError('Formal live candidate/IDs differ from frozen CPU replay')
            begin = getattr(observer,'first_ready_ns',None) or getattr(observer,'decode_start_ns',None)
            result={'request_id':rid,'arm':arm,'decode_steps':steps,'generated_token_ids':generated,
                'stop_reason':stop,'native_expert_sha256':native_sha,'native_smoke_checks':checks,
                'prediction_smoke_checks':audit_count,'decode_ms':(model_done-begin)/1e6,
                'decode_wall_scope':'First real decode boundary through existing generate wrapper return and model-stream completion; includes cache teardown performed inside that wrapper, not pure GPU kernel execution.',
                'prefill_ms':(begin-observer.prefill_start_ns)/1e6,'text_ready_ms':(text_ready-started)/1e6,
                'tail_drain_ms':(completed-text_ready)/1e6,'request_ms':(completed-started)/1e6,
                'post_timing_validation_ms':(time.perf_counter_ns()-completed)/1e6,
                'queue':queue,'cache_stats':cache_state['cache_stats'],'transfers':cache_state['transfer_records'],
                'demand_events':demands,'gate_events':gates,'prediction_events':rows,
                'gpu_allocated_bytes':torch.cuda.memory_allocated(),'gpu_reserved_bytes':torch.cuda.memory_reserved(),
                'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved()}
            result['counts']=transfer_counts(result)
            return result
    except BaseException as error:
        if actor is not None:
            try: actor.finish()
            except BaseException as extra: error.add_note('CPU predictor drain: '+repr(extra))
        try:
            for stream in (ctx.model_stream,ctx.copy_stream,ctx.prediction_stream): stream.synchronize()
            if ctx.active: ctx.release()
            active=None if cache_state is None else cache_state.get('_request')
            if active is not None and not active.retired: active.abort()
        except BaseException as extra:
            error.add_note('Discard GPU worker after cleanup failure: '+repr(extra))
        raise
    finally:
        if ctx.active: ctx.release()
