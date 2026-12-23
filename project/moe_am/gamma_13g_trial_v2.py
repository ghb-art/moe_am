"""One request in the guarded five-arm gamma-only experiment.

The caller owns the already-loaded model, one GPU and one CPU history, captured
graphs, CUDA streams, provenance, budgets and the external business guard.
No GPU is initialized at import, no checkpoint is loaded and no work starts
until the caller invokes ``run_trial`` from its single model-owner thread.

Predicted outputs only reach a CPU sink. Every native gate is separately
captured in a preallocated GPU tensor in all five arms and verified after the
measured request; no per-token CPU route read is introduced by this module.
"""
from __future__ import annotations

from array import array
import contextlib
import threading
import time

from .common import check_lease
from .gamma_async_lifecycle import (
    FullRequestCpuActor, FullRequestCpuObserver, PinnedGraphRequest,
    rebind_graphs, stable_graph_observer_class,
)
from .local_single_graph_live import PacketLedger, REASONS, make_graph_actor

METHODS = ('Pure', 'A-S', 'B-S', 'B-A', 'B-C')
LAYERS = tuple(range(2, 27))
MAX_STEPS = 64


class CpuIdSink:
    """Identical bounded CPU consumer for serial, GPU and CPU predictions."""
    def __init__(self):
        self.request_id = None
        self.values = array('q', [0]) * (MAX_STEPS * len(LAYERS) * 6)
        self.seen = bytearray(MAX_STEPS * len(LAYERS))
        self.count = 0

    def reset(self, request_id):
        if not isinstance(request_id, str) or not request_id:
            raise ValueError('Request ID is required for CPU sink')
        self.request_id, self.seen, self.count = request_id, bytearray(len(self.seen)), 0

    def __call__(self, metadata, ids):
        step, layer = metadata.get('decode_step'), metadata.get('target_layer')
        if (metadata.get('request_id') != self.request_id or type(step) is not int
                or not 0 <= step < MAX_STEPS or layer not in LAYERS
                or not isinstance(ids, (list, tuple)) or len(ids) != 6
                or len(set(ids)) != 6 or any(type(v) is not int or not 0 <= v < 64 for v in ids)):
            raise ValueError('CPU sink received invalid request/step/expert IDs')
        index = step * len(LAYERS) + layer - LAYERS[0]
        if self.seen[index]:
            raise ValueError('CPU sink received a duplicate target')
        for i, expert in enumerate(ids): self.values[index*6+i] = expert
        self.seen[index] = 1
        self.count += 1

    def get(self, step, layer):
        index = step * len(LAYERS) + layer - LAYERS[0]
        if not self.seen[index]: raise ValueError('CPU sink result has not been delivered')
        return list(self.values[index*6:index*6+6])

    def check_complete(self, steps, *, expected):
        if self.count != expected or expected not in (0, steps*len(LAYERS)):
            raise ValueError('CPU sink count differs from real decode targets')
        if expected and any(not self.seen[t*len(LAYERS)+i] for t in range(steps) for i in range(len(LAYERS))):
            raise ValueError('A decode target is missing from the CPU sink')


class CpuSinkRequest:
    """Deliver CPU-computed IDs through the same sink as the GPU groups."""
    def __init__(self, inner, sink, request_id, *, audit_callback=None):
        self.inner, self.sink, self.request_id, self.step = inner, sink, request_id, None
        self.audit_callback = audit_callback
    def begin_token(self, step):
        self.inner.begin_token(step); self.step = step
    def reveal(self, *args, **kwargs): return self.inner.reveal(*args, **kwargs)
    def first(self, layer, z):
        result = self.inner.first(layer, z)
        self.sink({'request_id':self.request_id,'decode_step':self.step,'target_layer':layer}, result['ids'])
        if self.audit_callback is not None:
            self.audit_callback(self.step,layer,'first',result)
        return result
    def finish_token(self):
        result = self.inner.finish_token(); self.step = None; return result


class NativeGateCapture:
    """Capture the same native Gate IDs and GPU entry markers in every arm."""
    def __init__(self, torch, model, modules, observer, storage, stream):
        self.torch, self.model, self.modules = torch, model, modules
        self.observer, self.storage, self.stream = observer, storage, stream
        self.handles, self.seen, self.entries = [], set(), {}
        self.original_hook_snapshot = None

    def _step(self):
        if getattr(self.observer, 'phase', None) != 'decode': return None
        step = getattr(self.observer, 'step', None)
        if step is None: step = self.observer.calls - 2
        if type(step) is not int or not 0 <= step < MAX_STEPS:
            raise RuntimeError('Native Gate fired outside a decode position')
        return step

    def _pre(self, layer):
        def hook(module, args):
            step = self._step()
            if step is None: return None
            if self.torch.cuda.current_stream(device=self.stream.device) != self.stream:
                raise RuntimeError('Native Gate is not on the owning model stream')
            key = (step, layer)
            if key in self.entries: raise ValueError('Native Gate entry repeated')
            event = self.torch.cuda.Event(enable_timing=True); event.record(self.stream)
            self.entries[key] = event
            return None
        return hook

    def _post(self, layer):
        def hook(module, args, output):
            step = self._step()
            if step is None: return None
            key = (step, layer)
            if (key in self.seen or not isinstance(output, tuple) or len(output) != 3):
                raise ValueError('Native Gate output repeated or has changed shape')
            ids = output[2]
            if (not isinstance(ids, self.torch.Tensor) or ids.device != self.stream.device
                    or ids.dtype != self.torch.int64 or ids.numel() != 6):
                raise ValueError('Expected six native CUDA expert IDs')
            # Model stream, preallocated destination; no D2H or synchronization.
            self.storage[step,layer-1].copy_(ids.detach().reshape(-1), non_blocking=True)
            self.seen.add(key)
            return None
        return hook

    def __enter__(self):
        from .local_single_no_clone import _hook_snapshot
        expected = getattr(self.observer, '_expected_hooks', None)
        if expected is not None:
            before = _hook_snapshot(self.model)
            if before != expected: raise RuntimeError('Observer hooks changed before native audit')
            self.original_hook_snapshot = before
        try:
            owned = {}
            for layer in range(1,27):
                gate = self.modules[layer][2].gate
                pre,post = self._pre(layer),self._post(layer)
                pre_handle = gate.register_forward_pre_hook(pre);self.handles.append(pre_handle)
                post_handle = gate.register_forward_hook(post);self.handles.append(post_handle)
                if self.original_hook_snapshot is not None:
                    owned[(id(gate),'_forward_pre_hooks',pre_handle.id)] = id(pre)
                    owned[(id(gate),'_forward_hooks',post_handle.id)] = id(post)
            if self.original_hook_snapshot is not None:
                after = _hook_snapshot(self.model)
                if (any(after.get(k) != v for k, v in self.original_hook_snapshot.items())
                        or len(owned) != 52
                        or set(after)-set(self.original_hook_snapshot) != set(owned)
                        or any(after.get(k) != v for k,v in owned.items())):
                    raise RuntimeError('Unexpected hook changed during native audit installation')
                self.observer._expected_hooks = after
            return self
        except BaseException:
            for handle in self.handles: handle.remove()
            self.handles.clear()
            raise

    def __exit__(self, *unused):
        for handle in self.handles: handle.remove()
        self.handles.clear()
        if self.original_hook_snapshot is not None:
            from .local_single_no_clone import _hook_snapshot
            if _hook_snapshot(self.model) != self.original_hook_snapshot:
                raise RuntimeError('Native Gate audit hook cleanup differs')
            self.observer._expected_hooks = self.original_hook_snapshot

    def validate(self, expected_ids, steps):
        from .five_core_evaluation import _tensor_sha
        required = {(step, layer) for step in range(steps) for layer in range(1,27)}
        if self.seen != required or set(self.entries) != required:
            raise ValueError('Native expert path coverage is incomplete')
        actual = self.storage[:steps].detach().cpu()
        expected = expected_ids[:steps].detach().reshape(steps,26,6).cpu()
        if actual.dtype != expected.dtype or not self.torch.equal(actual,expected):
            raise ValueError('Native expert path differs from recorded generation')
        return _tensor_sha(actual)


def _rss():
    """Current host RSS/PSS; parsing stays outside the measured hot path."""
    from .five_core_live import _rss as read_rss
    data = read_rss()
    return data.get('VmRSS_bytes'), data.get('Pss_bytes')


class RssSampler:
    """Process RSS sampling; peak is explicitly a sampled lower bound."""
    def __init__(self, interval=.1):
        self.interval, self.samples, self.stop = interval, [], threading.Event()
        self.thread = threading.Thread(target=self._run, name='gamma-rss', daemon=True)
    def _run(self):
        try:
            while not self.stop.is_set():
                with open('/proc/self/status', encoding='utf-8') as file:
                    line = next((x for x in file if x.startswith('VmRSS:')), None)
                if line: self.samples.append((time.perf_counter_ns(), int(line.split()[1])*1024))
                self.stop.wait(self.interval)
        except BaseException as error:
            self.error = type(error).__name__ + ': ' + str(error)
    def start(self): self.error = None; self.thread.start()
    def finish(self):
        self.stop.set(); self.thread.join(timeout=10)
        if self.thread.is_alive(): raise RuntimeError('RSS sampler failed to stop')
        return {'peak_rss_sampled_bytes':max((x[1] for x in self.samples),default=None),
                'samples':len(self.samples), 'interval_ms':self.interval*1000, 'error':self.error}


class SharedTrialContext:
    """All common, preallocated model and prediction resources for five arms."""
    def __init__(self, *, torch, model, tokenizer, spec, modules, gpu_history, cpu_history,
                 graphs_a, graphs_b, arena, delivery, cpu_pool, model_stream, prediction_stream,
                 copy_stream, lease_path, revision, diagnostic_source_sha256):
        if (set(graphs_a) != set(LAYERS) or set(graphs_b) != set(LAYERS)
                or not lease_path or not revision or not diagnostic_source_sha256
                or model_stream.device != prediction_stream.device or model_stream.device != copy_stream.device
                or arena.stream != model_stream or delivery.stream != prediction_stream
                or cpu_pool.transfer_stream is not copy_stream):
            raise ValueError('Shared experiment resources/streams are incomplete')
        if any(graphs_a[l].online is not graphs_b[l].online for l in LAYERS):
            raise ValueError('A/B graphs must share one online GPU history')
        self.torch,self.model,self.tokenizer,self.spec,self.modules = torch,model,tokenizer,spec,modules
        self.gpu_history,self.cpu_history = gpu_history,cpu_history
        self.graphs_a,self.graphs_b = graphs_a,graphs_b
        self.arena,self.delivery,self.cpu_pool = arena,delivery,cpu_pool
        self.model_stream,self.prediction_stream,self.copy_stream = model_stream,prediction_stream,copy_stream
        self.lease_path,self.revision,self.diagnostic_source_sha256 = lease_path,revision,diagnostic_source_sha256
        self.owner = threading.get_ident();self.sink = CpuIdSink();delivery.consumer = self.sink
        self.last_gpu_actor = None;self.active = False
        with torch.cuda.stream(model_stream):
            self.native_ids = torch.empty((MAX_STEPS,26,6),dtype=torch.int64,device=model_stream.device)

    def claim(self):
        if threading.get_ident()!=self.owner or self.active:
            raise RuntimeError('Only the model owner may run one trial at a time')
        self.active = True

    def release(self): self.active = False


def _cpu_serial_observer_class(origin, model_stream):
    from .five_core_live import SerialMethodObserver
    from .local_single_graph_serial import origin_observer_class
    base = origin_observer_class(SerialMethodObserver, origin)
    class SerialWithE0(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);self.boundaries={};self.cpu_e0_ns={}
        def _first(self, layer, z, source_norm=None):
            key = (self.step,layer)
            if key in self.boundaries: raise ValueError('Duplicate serial E0')
            self.cpu_e0_ns[key] = time.perf_counter_ns()
            marker=self.torch.cuda.Event(enable_timing=True);marker.record(model_stream)
            self.boundaries[key]={'first_trigger':marker}
            return super()._first(layer,z,source_norm=source_norm)
    return SerialWithE0


def _event_offset(anchor, event):
    if event is None: return None
    value = anchor['event'].elapsed_time(event)
    return int(round(float(value)*1_000_000)) if value >= 0 else None


def _gpu_candidate(record, coordinates, request_id):
    area, index, reason = record['area'],record['index'],record['reason']
    if reason not in REASONS: raise ValueError('Unknown prediction fallback reason')
    if area == -1: candidate = None
    elif area == 0:
        if not 0 <= index < len(coordinates): raise ValueError('Invalid offline history selection')
        rid,u = coordinates[index];candidate={'request_id':rid,'decode_step':u}
    elif area == 1:
        if not 1 <= index < record['decode_step']: raise ValueError('Online selection is not causal')
        candidate={'request_id':request_id,'decode_step':index}
    else: raise ValueError('Unknown GPU history selection area')
    return candidate, REASONS[reason]


def run_trial(context, *, method, round_index, record, prompt, metadata, native_reference,
              maximum=65, diagnostic_trace=None, reference_predictions=None):
    """Run one real request and return (trial, events); no artifact is written.

    Exact a/m/z and Gate/weight bitwise checks require ``diagnostic_trace`` and
    are intentionally outside formal timing. ``reference_predictions`` should
    be the independently validated same-device stage's mapping (step, layer).
    """
    import torch
    from .adapters import input_device, reset_request_state
    from .collector import generation_config
    from .five_core_live import SerialMethodObserver
    from .history_live_b import PureDecodeObserver
    from .history_live_clock import GPUClockProbe, clock_origin_bounds, take_cuda_anchor
    from .local_cross_layer_request import _stop_reason, _text_sha
    from .local_single_graph_serial import SerialGraphRequest, SerialOrigin
    from .local_single_graph_live_smoke import cleanup_failed_request
    from .gamma_13g_dispatch_v2 import LruDispatchHooks

    ctx=context;check_lease(ctx.lease_path);ctx.claim()
    if (method not in METHODS or type(round_index) is not int or round_index < 0
            or type(maximum) is not int or not 2 <= maximum <= 65
            or not isinstance(record.get('id'),str) or not isinstance(prompt,str)):
        ctx.release();raise ValueError('Invalid real-request trial configuration')
    if ctx.torch is not torch or torch.cuda.current_stream(device=ctx.model_stream.device) != ctx.model_stream:
        ctx.release();raise RuntimeError('Expected original model-owner CUDA stream')
    rid=record['id']; M,P,C=ctx.model_stream,ctx.prediction_stream,ctx.copy_stream
    actor=predictor=observer=ledger=native_audit=lru_hooks=None;rows=[];queue_stats=None;error=None
    audited_predictions=set()
    def prediction_audit(step, layer, stage, result):
        from .five_core_evaluation import _tensor_sha
        key=(step,layer)
        if stage!='first' or key in audited_predictions or reference_predictions is None:
            raise ValueError('Invalid or unreferenced diagnostic prediction')
        expected=reference_predictions[key].get('predicted_state_sha256')
        if not expected or _tensor_sha(result['state']) != expected:
            raise ValueError('Diagnostic BF16 prediction residual differs from replay')
        audited_predictions.add(key)
    audit_callback=prediction_audit if diagnostic_trace is not None and method!='Pure' else None
    if audit_callback is not None and reference_predictions is None:
        ctx.release();raise ValueError('Diagnostic prediction requires audited state references')
    clock=sampler=None
    try:
        first_anchor=take_cuda_anchor(torch,M)
        clock=GPUClockProbe(torch,M.device,interval_seconds=.25)
        sampler=RssSampler();clock.start();sampler.start()
        torch.cuda.reset_peak_memory_stats(M.device)
    except BaseException as setup_error:
        for helper, cleanup in ((clock, 'close'), (sampler, 'finish')):
            if helper is not None and helper.thread.is_alive():
                try:getattr(helper,cleanup)()
                except BaseException as cleanup_error:
                    setup_error.add_note('Setup cleanup failed: '+repr(cleanup_error))
        ctx.release()
        raise
    peak_rss=None;clock_samples=[]
    started=time.perf_counter_ns()
    try:
        check_lease(ctx.lease_path);ctx.sink.reset(rid)
        ids=ctx.tokenizer.encode(prompt,add_special_tokens=True,truncation=False)
        if ids != metadata['input_ids'] or (_text_sha(prompt) != record['text_sha256']):
            raise ValueError('Actual input text or prompt IDs differ from frozen request')
        inputs=torch.tensor([ids],dtype=torch.long,device=input_device(ctx.model))
        reset_request_state(ctx.model);torch.manual_seed(17)
        if method in ('A-S','B-S','B-A'):
            target_stream = P if method == 'B-A' else M
            rebind_graphs([*ctx.graphs_a.values(),*ctx.graphs_b.values()],ctx.delivery,target_stream,
                          request_id=rid,mode='async' if method=='B-A' else 'serial',
                          previous_actor=ctx.last_gpu_actor)
            graphs=ctx.graphs_a if method=='A-S' else ctx.graphs_b
            if method=='B-A':
                ctx.arena.begin_request(rid)
                P.wait_stream(M)
                predictor=PinnedGraphRequest(graphs,ctx.gpu_history.index.coordinates,rid,
                                              record['document_group'],execution_context=torch.inference_mode,
                                              audit_callback=audit_callback)
                ledger=PacketLedger(rid,int(M.cuda_stream))
                actor=make_graph_actor(predictor,P,ledger,lease_path=ctx.lease_path,
                                       max_pending_bytes=64<<20,max_messages=8192)
                Observer=stable_graph_observer_class()
                observer=Observer(ctx.model,ctx.spec,ctx.modules,actor,target_layers=LAYERS,
                    prediction_stream=P,revision=ctx.revision,lease_path=ctx.lease_path,
                    diagnostic_source_sha256=ctx.diagnostic_source_sha256,audit_snapshots=False,
                    ledger=ledger,arena=ctx.arena)
                ctx.last_gpu_actor=actor
            else:
                origin=SerialOrigin()
                predictor=SerialGraphRequest(graphs,ctx.gpu_history.index.coordinates,record,torch,M,origin,
                                             audit_callback=audit_callback)
                Observer=_cpu_serial_observer_class(origin,M)
                observer=Observer(ctx.model,ctx.spec,ctx.modules,'local_first',predictor,
                                  ctx.lease_path,trigger='E0')
                ctx.last_gpu_actor=None
        elif method=='B-C':
            ctx.arena.begin_request(rid)
            request=ctx.cpu_history.for_request(record,audit=False)
            predictor=CpuSinkRequest(request,ctx.sink,rid,audit_callback=audit_callback)
            actor=FullRequestCpuActor(predictor,C,lease_path=ctx.lease_path,pool=ctx.cpu_pool)
            observer=FullRequestCpuObserver(ctx.model,ctx.spec,ctx.modules,actor,
                        target_layers=LAYERS,lease_path=ctx.lease_path,arena=ctx.arena)
        else:
            observer=PureDecodeObserver(ctx.model,ctx.lease_path)

        if diagnostic_trace is not None:
            native_audit=SerialMethodObserver(ctx.model,ctx.spec,ctx.modules,'pure',None,
                             ctx.lease_path,expected_trace=diagnostic_trace,verify_inputs=True)
        with torch.inference_mode(),contextlib.ExitStack() as stack:
            stack.enter_context(observer)
            if native_audit is not None:
                stack.enter_context(native_audit)
                if hasattr(observer,'authorize_readonly_diagnostic'):
                    observer.authorize_readonly_diagnostic(native_audit)
            native=stack.enter_context(NativeGateCapture(torch,ctx.model,ctx.modules,observer,
                                                         ctx.native_ids,M))
            lru_hooks=stack.enter_context(LruDispatchHooks(ctx.model,ctx.dispatch_proof,observer,method))
            output=ctx.model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                                       generation_config=generation_config(ctx.model,maximum))
            generated=output.sequences[0,len(ids):].detach().cpu().tolist()
            M.synchronize();model_finished=time.perf_counter_ns()
            text=ctx.tokenizer.decode(generated,skip_special_tokens=True)
            text_ready=time.perf_counter_ns()
        steps=len(generated)-1
        if steps < 1 or steps > MAX_STEPS:raise ValueError('Unexpected real decode length')
        if actor is not None:
            rows,queue_stats=actor.finish()
            consumer=P if method=='B-A' else C
            consumer.synchronize()
            if ledger is not None:ledger.complete()
            ctx.arena.end_request(steps,actor=actor,consumer_streams=[consumer])
            cpu_markers=dict(ctx.cpu_pool.timing_markers) if method=='B-C' else {}
            if method=='B-C':ctx.cpu_pool.reset_after_drain(previous_actor=actor)
        else:
            cpu_markers={}
        completed=time.perf_counter_ns()
        # Sample at the end of the measured request, before native-ID reads,
        # reference comparison or constructing detailed event reports.
        peak_rss=sampler.finish();rss,pss=_rss()
        measured_memory={'cpu_rss_bytes':rss,'cpu_pss_bytes':pss,
                      'cpu_sampled_peak_rss_bytes':peak_rss['peak_rss_sampled_bytes'],
                      'cpu_rss_sample_interval_ms':peak_rss['interval_ms'],
                      'cpu_rss_sampler_error':peak_rss['error'],
                      'gpu_allocated_bytes':torch.cuda.memory_allocated(M.device),
                      'gpu_reserved_bytes':torch.cuda.memory_reserved(M.device),
                      'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(M.device),
                      'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(M.device)}
        prediction_count=0 if method=='Pure' else steps*len(LAYERS)
        ctx.sink.check_complete(steps,expected=prediction_count)
        if audit_callback is not None and len(audited_predictions)!=prediction_count:
            raise ValueError('Diagnostic predicted residual coverage is incomplete')
        if generated!=metadata['generated_token_ids'][:maximum] or observer.calls!=len(generated):
            raise ValueError('Generated token sequence or decode count differs from the frozen request')
        dispatch_audit=lru_hooks.summary()
        if dispatch_audit['model_forwards_checked']!=len(generated):
            raise ValueError('Full dispatch audit did not cover every real forward')
        stop=_stop_reason(generated,ctx.model.generation_config.eos_token_id,maximum)
        if maximum==65 and stop!=metadata['stop_reason']:
            raise ValueError('Natural generation stop reason differs')
        native_sha=native.validate(native_reference,steps)
        if native_audit is not None:
            observed = torch.cat(native_audit.input_ids).cpu().tolist() if native_audit.input_ids else []
            if observed != generated[:-1]:
                raise ValueError('Observed decode input IDs differ from generated token sequence')
            wanted={k:steps*(27 if k in ('a','ffn') else 26) for k in native_audit.smoke_checks}
            if native_audit.smoke_checks!=wanted:
                raise ValueError('Diagnostic native branch/residual/Gate checks are incomplete')
        clock_samples=clock.close();last_anchor=take_cuda_anchor(torch,M)
        try:
            calibration=clock_origin_bounds(first_anchor,last_anchor,intermediate=clock_samples)
        except (ValueError,RuntimeError) as exc:
            calibration={'valid':False,'origin_low_ns':None,'origin_high_ns':None,
                         'failure_reason':type(exc).__name__+': '+str(exc)}
        if clock.error is not None:
            calibration={'valid':False,'origin_low_ns':None,'origin_high_ns':None,
                         'failure_reason':'clock_probe_failed: '+str(clock.error)}

        events=[];by_actor={(r['step'],r['layer']):r for r in rows}
        for step in range(steps):
            for layer in LAYERS:
                if method=='Pure':continue
                key=(step,layer);boundaries=observer.boundaries[key]
                if method in ('A-S','B-S','B-A'):
                    item=ctx.delivery.records[key]
                    predicted=item['ids'];candidate,fallback=_gpu_candidate(item,ctx.gpu_history.index.coordinates,rid)
                    ready=item['cpu_id_ready_ns'];queued=by_actor.get(key,{}).get('queue_wait_ns')
                    gpu_start=_event_offset(first_anchor,item['gpu_prediction_start'])
                    gpu_done=_event_offset(first_anchor,item['gpu_prediction_done'])
                    copy_done=_event_offset(first_anchor,item['gpu_id_copy_done'])
                    input_d2h=None;d2h_bytes=item['d2h_bytes']
                else:
                    item=by_actor[key];predicted=item['ids'];candidate=item['candidate']
                    fallback=item['fallback_reason'];ready=item['cpu_result_ready_ns'];queued=item['queue_wait_ns']
                    gpu_start=gpu_done=copy_done=None
                    input_d2h=_event_offset(first_anchor,cpu_markers.get(key));d2h_bytes=3*2048*2
                if predicted != ctx.sink.get(step,layer):raise ValueError('Delivered ID differs from common CPU sink')
                if reference_predictions is not None:
                    reference=reference_predictions[key]
                    if (set(predicted)!=set(reference['predicted_experts'])
                            or candidate!=reference.get('candidate')
                            or fallback!=reference.get('fallback_reason')):
                        raise ValueError('Live same-device candidate/fallback/Top6 differs from audited reference')
                events.append({'request_id':rid,'round':round_index,'method':method,
                    'decode_step':step,'target_layer':layer,'predicted_ids':predicted,
                    'candidate':candidate,'fallback_reason':fallback,
                    'cpu_e0_submit_ns':observer.cpu_e0_ns[key],'cpu_id_ready_ns':ready,
                    'gpu_e0_offset_ns':_event_offset(first_anchor,boundaries['first_trigger']),
                    'gpu_target_gate_offset_ns':_event_offset(first_anchor,native.entries[key]),
                    'gpu_prediction_start_offset_ns':gpu_start,'gpu_prediction_done_offset_ns':gpu_done,
                    'gpu_id_copy_done_offset_ns':copy_done,'gpu_input_d2h_done_offset_ns':input_d2h,
                    'd2h_bytes':d2h_bytes,'queue_wait_ns':queued,
                    # Includes packet preparation / any producer wait; this is
                    # worker occupation, not a claim of pure CPU compute time.
                    'cpu_worker_started_ns':by_actor.get(key,{}).get('worker_started_ns'),
                    'cpu_worker_finished_ns':by_actor.get(key,{}).get('cpu_result_ready_ns'),
                    'clock':{'valid':calibration.get('valid',False),
                             'origin_low_ns':calibration.get('origin_low_ns'),
                             'origin_high_ns':calibration.get('origin_high_ns')}})
        first_ready=getattr(observer,'first_ready_ns',None) or getattr(observer,'decode_start_ns',None)
        prefill_start=observer.prefill_start_ns
        if first_ready is None or prefill_start is None:raise ValueError('Prefill/decode boundary was not observed')
        trial={'request_id':rid,'round':round_index,'method':method,'passed':True,
            'generated_token_ids':generated,'stop_reason':stop,'native_expert_sha256':native_sha,
            'dispatch_audit':dispatch_audit,
            'decode_forwards':steps,'request_complete_ms':(completed-started)/1e6,
            'text_ready_ms':(text_ready-started)/1e6,'tail_drain_ms':(completed-text_ready)/1e6,
            'prefill_ms':(first_ready-prefill_start)/1e6,'decode_ms':(model_finished-first_ready)/1e6,
            'prediction_submitted':prediction_count,'prediction_completed':ctx.sink.count,
            'prediction_failed':0,'prediction_pending':0,
            'peak_pending':(queue_stats or {}).get('max_messages',0) if actor is not None else 0,
            'memory':measured_memory,
            # Existing actor begin/finish occupation only; snapshot submission
            # and serial per-token maintenance are not individually timed.
            'clock':calibration,'queue':queue_stats,
            'actor_maintenance':list(actor.maintenance) if actor is not None else None,
            'serial_maintenance_reason':('Not independently instrumented; included in request wall'
                                         if method in ('A-S','B-S') else None),
            'model_text_sha256':_text_sha(text),
            'cpu_input_d2h_copies':((queue_stats or {}).get('early_d2h') or {}).get('copies'),
            'cpu_input_d2h_bytes':(None if method!='B-C' else
                ((queue_stats or {}).get('early_d2h') or {}).get('copies',0)*2048*2),
            'diagnostic_prediction_state_checks':len(audited_predictions) if audit_callback else None,
            'diagnostic_only':diagnostic_trace is not None}
        return trial,events
    except BaseException as exc:
        error=exc
        if actor is not None or predictor is not None:
            cleanup_failed_request(actor,predictor if method=='B-A' else None,(M,P,C),exc)
        raise
    finally:
        if clock.thread.is_alive():
            try:clock.close()
            except BaseException as exc:
                if error is None:raise
                error.add_note('Clock cleanup failed: '+repr(exc))
        if sampler.thread.is_alive():
            try:sampler.finish()
            except BaseException as exc:
                if error is None:raise
                error.add_note('RSS cleanup failed: '+repr(exc))
        ctx.release()


from .local_single_packet import Packet

def packet_plan(steps):
    """Only reveal true vectors at their own E0/complete-token boundaries."""
    if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
        raise ValueError('Expected 1..64 real decode steps')
    for step in range(steps):
        yield (step,'begin',None,None,None,None)
        for target in LAYERS:
            # z is the norm input in physical source layer target-1.
            yield (step,'predict',target,target-2,target-1,target-1)
        yield (step,'finish',27,25,26,None)


def _upload(arena, step, source):
    """Copy one actual CPU trace vector into the existing stable GPU arena."""
    torch=arena.torch;arena._owner()
    if (arena.request_id is None or type(step) is not int or not 0 <= step < arena.max_steps
            or not isinstance(source,torch.Tensor) or source.device.type != 'cpu'
            or source.dtype != torch.bfloat16 or source.numel()!=2048):
        raise ValueError('Expected one original CPU BF16 trace vector')
    i=arena.counts[step]
    if i>=77:raise ValueError('Synthetic trace producer exhausted its fixed arena')
    dest=arena.storage[step,i].view(1,1,2048)
    dest.copy_(source.reshape(1,1,2048),non_blocking=True)
    arena.counts[step]+=1
    return dest


def replay_one(context, *, method, record, trace, references):
    """Replay one complete request; return audit receipt and actor results.

    ``method`` is B-A or B-C. ``references[(step, layer)]`` must contain
    predicted_experts, candidate, fallback_reason, and predicted_state_sha256
    from that same device's independently verified full_devices evaluation.
    ``trace`` supplies a, ffn and router_residual; only one current request is
    resident beyond the pre-existing shared history. No throughput is reported.
    """
    import torch
    from .five_core_evaluation import _tensor_sha
    from .local_single_graph_live_smoke import cleanup_failed_request
    ctx=context;check_lease(ctx.lease_path);ctx.claim()
    actor=predictor=ledger=None;error=None
    M,P,C=ctx.model_stream,ctx.prediction_stream,ctx.copy_stream
    try:
        if method not in ('B-A','B-C') or not isinstance(record.get('id'),str):
            raise ValueError('Expected one fixed request and asynchronous method')
        if torch.cuda.current_stream(device=M.device)!=M:
            raise ValueError('Replay must submit on the original producer stream')
        rid=record['id'];a=trace['a'];m=trace['ffn'];z=trace['router_residual']
        if (a.ndim!=3 or tuple(a.shape[1:])!=(27,2048) or tuple(m.shape)!=tuple(a.shape)
                or tuple(z.shape)!=(a.shape[0],26,2048) or any(
                    x.device.type!='cpu' or x.dtype!=torch.bfloat16 for x in (a,m,z))):
            raise ValueError('Native trace has incorrect branch/residual dimensions or dtype')
        steps=a.shape[0];expected={(s,l) for s in range(steps) for l in LAYERS}
        if not 1 <= steps <= MAX_STEPS or set(references)!=expected:
            raise ValueError('Reference must cover every actual decode target exactly once')
        ctx.sink.reset(rid);ctx.arena.begin_request(rid);seen=set()
        def audit(step,layer,stage,value):
            key=(step,layer)
            if key in seen or key not in expected or stage!='first':
                raise ValueError('Duplicate or unexpected asynchronous replay event')
            ref=references[key]
            if (_tensor_sha(value['state'])!=ref.get('predicted_state_sha256')
                    or set(value['ids'])!=set(ref['predicted_experts'])
                    or value.get('candidate')!=ref.get('candidate')
                    or value.get('fallback_reason')!=ref.get('fallback_reason')):
                raise ValueError('Async actor state/candidate/fallback/Top6 differs from same-device reference')
            seen.add(key)

        if method=='B-A':
            rebind_graphs([*ctx.graphs_a.values(),*ctx.graphs_b.values()],ctx.delivery,P,
                          request_id=rid,mode='async',previous_actor=ctx.last_gpu_actor)
            P.wait_stream(M)
            predictor=PinnedGraphRequest(ctx.graphs_b,ctx.gpu_history.index.coordinates,rid,
                record['document_group'],execution_context=torch.inference_mode,audit_callback=audit)
            ledger=PacketLedger(rid,int(M.cuda_stream))
            actor=make_graph_actor(predictor,P,ledger,lease_path=ctx.lease_path,
                                   max_pending_bytes=64<<20,max_messages=8192)
            ctx.last_gpu_actor=actor
        else:
            predictor=CpuSinkRequest(ctx.cpu_history.for_request(record,audit=False),ctx.sink,rid,
                                      audit_callback=audit)
            actor=FullRequestCpuActor(predictor,C,lease_path=ctx.lease_path,pool=ctx.cpu_pool)

        def publish(packet,hook):
            if ledger is not None:
                # This producer is synthetic and its receipt says so; these
                # ledger labels enforce sequence, not real-hook provenance.
                ledger.register(packet,hook=hook,producer_stream=int(M.cuda_stream))
            actor.submit(packet)
        def stage(step,branch,layer,value):
            dest=_upload(ctx.arena,step,value)
            if method=='B-C':
                return ctx.cpu_pool.schedule((step,branch,layer),dest,producer_stream=M,
                    transfer_stream=C,observer_token=ctx.cpu_pool.observer_token)
            return dest
        def event():
            e=torch.cuda.Event(enable_timing=False);e.record(M);return e
        with torch.inference_mode():
            for step,kind,target,ml,al,zl in packet_plan(steps):
                check_lease(ctx.lease_path)
                if kind=='begin':
                    publish(Packet('begin',step,enqueue_ns=time.perf_counter_ns()),'root_pre');continue
                mv=stage(step,'ffn',ml,m[step,ml]);av=stage(step,'a',al,a[step,al])
                zv=stage(step,'z',target,z[step,zl-1]) if kind=='predict' else None
                if method=='B-C':
                    root=None if kind=='predict' else ctx.cpu_pool.record_root(step=step,
                        producer_stream=M,observer_token=ctx.cpu_pool.observer_token)
                    ready=ctx.cpu_pool.marker(C,step=step,target=target,kind=kind,
                             observer_token=ctx.cpu_pool.observer_token,after=root)
                else:ready=event()
                publish(Packet(kind,step,layer=target if kind=='predict' else None,
                    m=mv,a=av,z=zv,ready=ready,enqueue_ns=time.perf_counter_ns(),
                    snapshot_bytes=12288 if kind=='predict' else 8192,branch_bytes=8192),
                    'source_norm' if kind=='predict' else 'root_post')
        rows,stats=actor.finish();consumer=P if method=='B-A' else C
        consumer.synchronize()
        if ledger is not None:ledger.complete()
        ctx.arena.end_request(steps,actor=actor,consumer_streams=[consumer])
        if method=='B-C':ctx.cpu_pool.reset_after_drain(previous_actor=actor)
        ctx.sink.check_complete(steps,expected=steps*len(LAYERS))
        if seen!=expected or len(rows)!=len(expected):
            raise ValueError('Asynchronous replay did not cover every reference event')
        for row in rows:
            key=(row['step'],row['layer']);ref=references[key]
            if method=='B-A':
                delivery=ctx.delivery.records[key]
                candidate,fallback=_gpu_candidate(delivery,ctx.gpu_history.index.coordinates,rid)
            else:candidate,fallback=row['candidate'],row['fallback_reason']
            if (set(ctx.sink.get(*key))!=set(ref['predicted_experts']) or candidate!=ref['candidate']
                    or fallback!=ref['fallback_reason']):
                raise ValueError('Delivered result differs from same-device event reference')
        return {'request_id':rid,'method':method,'passed':True,'decode_steps':steps,
                'prediction_events':len(seen),'candidate_state_and_top6_match':True,
                'source':'BF16 real trace, causal synthetic packet producer',
                'real_model_forward_executed':False,'real_model_hook_provenance':False,
                'actor_drained':True,'consumer_drained':True,'queue':stats},rows
    except BaseException as exc:
        error=exc
        if actor is not None or predictor is not None:
            cleanup_failed_request(actor,predictor if method=='B-A' else None,(M,P,C),exc)
        raise
    finally:
        ctx.release()
