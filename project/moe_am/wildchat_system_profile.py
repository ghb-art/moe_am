"""Independent block-envelope diagnostics for one real cached decode request.

Install before the existing request observer/dispatch hooks.  No block hook
synchronizes a CUDA event or stream, reads a CUDA scalar, or changes outputs.
Resolve all event durations only after the request.  This is a probe round,
never formal system timing.  Importing the module is Torch/CUDA inert.
"""
from pathlib import Path
import math
import threading
import time

LAYERS = tuple(range(27))
_ACTIVE = {}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite_ms(value):
    value = float(value)
    require(math.isfinite(value) and value >= 0, 'Invalid CUDA event interval')
    return value


def _duration_ms(start, end):
    if type(start) is not int or type(end) is not int or end < start:
        return None
    return (end-start)/1e6


def existing_components(result, n_decode, cpu_records=None):
    """Reference original actor/copy observations, without adding their clocks."""
    predictions, transfers, unknown_predictions, unknown_transfers = [], [], 0, 0
    for item in result.get('prediction_events', ()):
        step, layer = item.get('step'), item.get('layer')
        if type(step) is not int or not 0 <= step < n_decode or type(layer) is not int or not 2 <= layer <= 26:
            unknown_predictions += 1
            continue
        row = {key: item.get(key) for key in ('step', 'layer', 'stage', 'enqueued_ns',
            'worker_started_ns', 'cpu_result_ready_ns', 'queue_wait_ns')}
        row.update(cpu_enqueue_to_ready_ms=_duration_ms(row['enqueued_ns'], row['cpu_result_ready_ns']),
            cpu_worker_to_ready_ms=_duration_ms(row['worker_started_ns'], row['cpu_result_ready_ns']),
            queue_wait_ms=None if type(row['queue_wait_ns']) is not int or row['queue_wait_ns'] < 0
                else row['queue_wait_ns']/1e6,
            isolated_compute_ms=None,
            compute_unmeasured_reason='Worker interval includes native preparation/D2H waits; isolated compute is not recorded')
        row['cpu_ready_unmeasured_reason'] = (None if row['cpu_enqueue_to_ready_ms'] is not None
            and row['cpu_worker_to_ready_ms'] is not None else 'Actor did not export valid enqueue/start/ready boundaries')
        measured = (cpu_records or {}).get((step, layer), {})
        for prefix, source in (('core_cpu', 'core'), ('real_z_cpu', 'real_z')):
            row[prefix+'_start_ns'] = measured.get(source+'_start_ns')
            row[prefix+'_end_ns'] = measured.get(source+'_end_ns')
            row[prefix+'_ms'] = _duration_ms(row[prefix+'_start_ns'], row[prefix+'_end_ns'])
            row[prefix+'_unmeasured_reason'] = (None if row[prefix+'_ms'] is not None else
                'Actual CPU call was not observed in this diagnostic scope')
        row['core_cpu_scope'] = ('Actual CpuFineRequest.first entry through returned IDs; includes original '
            'query/match/compose/gamma Gate, validation and staging; excludes queue, D2H preparation and sink')
        row['real_z_cpu_scope'] = ('Actual RealResidual.accept call: target2 accepts its real z1 seed, '
            'later targets reconstruct native BF16 z; distinct from core and end-to-end ready')
        predictions.append(row)
    for item in result.get('transfers', ()):
        if item.get('phase') != 'decode':
            if item.get('phase') != 'prefill': unknown_transfers += 1
            continue
        row = {key: item.get(key) for key in ('phase', 'step', 'layer', 'expert', 'kind',
            'submit_ns', 'observed_complete_ns', 'gpu_stream_ms', 'model_sync_wall_ns',
            'model_sync_calls', 'model_sync_phase', 'model_sync_step')}
        if row['gpu_stream_ms'] is not None: row['gpu_stream_ms'] = _finite_ms(row['gpu_stream_ms'])
        row.update(cuda_start_offset_ms=None, cuda_end_offset_ms=None,
            cuda_endpoint_unmeasured_reason='Existing transfer receipt exports its CUDA start/end elapsed span only',
            host_submit_wall_ms=None,
            host_submit_unmeasured_reason='submit_ns is a CPU timestamp, not a host submission duration',
            transfer_device_unmeasured_reason=None if row['gpu_stream_ms'] is not None
                else 'Original transfer receipt has no resolved CUDA interval',
            gpu_scope='Original transfer CUDA start/end envelope; overlaps model/predictor work')
        transfers.append(row)
    return dict(predictions=predictions, transfers=transfers,
        unclassified_prediction_records=unknown_predictions, unclassified_transfer_records=unknown_transfers,
        component_overlap='Do not add block, prediction, transfer or CPU wait spans into total wall time')


class BlockProfile:
    """One request's27 physical blocks, with optional conditional clock bounds."""
    def __init__(self, ctx, *, enabled=False, request_id=None, calibrate_clock=False,
                 torch_module=None, event_factory=None, clock_ns=None,
                 anchor_factory=None, clock_probe_factory=None,
                 core_request_type=None, residual_type=None):
        require(type(enabled) is bool and type(calibrate_clock) is bool, 'Explicit boolean diagnostic flags required')
        self.ctx, self.enabled, self.request_id = ctx, enabled, request_id
        self.calibrate_clock = calibrate_clock
        self.torch = torch_module
        self.event_factory, self.clock_ns = event_factory, clock_ns or time.perf_counter_ns
        self.anchor_factory, self.clock_probe_factory = anchor_factory, clock_probe_factory
        self.owner = threading.get_ident()
        self.handles, self.entries, self.issues = [], {}, []
        self.calls, self.phase, self.step = 0, None, None
        self.active_forward = False; self.seen = set(); self.entered = False; self.closed = False
        self.clock_probe = None; self.first_anchor = None; self.intermediate = []
        self.clock = dict(valid=False, failure_reason='clock_calibration_disabled')
        self.resolved = None
        self.core_request_type, self.residual_type = core_request_type, residual_type
        self.cpu_records = {} if enabled else None
        self.cpu_patches = [] if enabled else None
        self.cpu_worker = None; self.cpu_thread_object = None; self.cpu_call_active = False
        self.cpu_implementations = {} if enabled else None

    def _owner(self):
        require(threading.get_ident() == self.owner, 'Only the model owner may execute diagnostic hooks')

    def _stream(self):
        current = self.torch.cuda.current_stream(device=self.ctx.model_stream.device)
        wanted = self.ctx.model_stream
        require(current.device == wanted.device and current.cuda_stream == wanted.cuda_stream,
                'Block operations escaped the explicitly profiled model stream')
        return wanted

    def __enter__(self):
        require(not self.entered and not self.closed, 'A profile scope may be entered once')
        self._owner(); self.entered = True
        if not self.enabled: return self
        require(id(self.ctx.model) not in _ACTIVE, 'Overlapping profiles on one model are unsupported')
        require(set(self.ctx.modules) == set(LAYERS), 'Profile requires all physical blocks0..26')
        require(self.request_id is None or isinstance(self.request_id, str) and bool(self.request_id),
                'Diagnostic request ID must be a nonempty string')
        if self.torch is None:
            self.torch = getattr(self.ctx, 'torch', None)
            if self.torch is None:
                import torch
                self.torch = torch
        if self.event_factory is None:
            self.event_factory = lambda: self.torch.cuda.Event(enable_timing=True)
        rows = self.ctx.spec['layers']
        require([row['layer'] for row in rows] == list(LAYERS), 'Decoder descriptions must be physical0..26')
        self.descriptions = {row['layer']: row for row in rows}
        _ACTIVE[id(self.ctx.model)] = self
        try:
            self._stream()
            self._install_cpu_probes()
            if self.calibrate_clock:
                from .history_live_clock import take_cuda_anchor, GPUClockProbe
                self.anchor_factory = self.anchor_factory or take_cuda_anchor
                self.clock_probe_factory = self.clock_probe_factory or GPUClockProbe
                self.first_anchor = self.anchor_factory(self.torch, self.ctx.model_stream)
                self.clock_probe = self.clock_probe_factory(self.torch, self.ctx.model_stream.device)
                self.clock_probe.start()
            self.handles.append(self.ctx.model.register_forward_pre_hook(self._root_pre, with_kwargs=True))
            self.handles.append(self.ctx.model.register_forward_hook(self._root_post, with_kwargs=True))
            for layer in LAYERS:
                block = self.ctx.modules[layer][0]
                path = self.descriptions[layer].get('block_path')
                if path and hasattr(self.ctx.model, 'get_submodule'):
                    require(self.ctx.model.get_submodule(path) is block, 'Actual block path differs: '+path)
                self.handles.append(block.register_forward_pre_hook(self._block_pre(layer), with_kwargs=True))
                self.handles.append(block.register_forward_hook(self._block_post(layer), with_kwargs=True))
            return self
        except BaseException:
            try:
                self._remove_hooks()
                self._close_probe()
            finally:
                try:
                    self._restore_cpu_probes()
                finally:
                    if _ACTIVE.get(id(self.ctx.model)) is self: _ACTIVE.pop(id(self.ctx.model))
                    self.closed = True
            raise

    def _remove_hooks(self):
        for handle in reversed(self.handles): handle.remove()
        self.handles.clear()

    def _install_cpu_probes(self):
        """Capture the CURRENT methods, including an outer native-z adapter."""
        if self.core_request_type is None:
            from .fifo_capacity_core import CpuFineRequest
            self.core_request_type = CpuFineRequest
        if self.residual_type is None:
            from .cpu_incremental_actor import RealResidual
            self.residual_type = RealResidual
        for kind, cls, name in (('core', self.core_request_type, 'first'),
                                ('real_z', self.residual_type, 'accept')):
            original = getattr(cls, name)
            self.cpu_implementations[kind] = original.__module__+'.'+original.__qualname__
            def measured(instance, target, *args, _kind=kind, _original=original, **kwargs):
                return self._measure_cpu(_kind, _original, instance, target, args, kwargs)
            self.cpu_patches.append((cls, name, original, measured))
            setattr(cls, name, measured)

    def _restore_cpu_probes(self):
        if not self.cpu_patches: return
        changed = []
        for cls, name, original, measured in reversed(self.cpu_patches):
            if getattr(cls, name) is not measured: changed.append(cls.__name__+'.'+name)
            setattr(cls, name, original)
        self.cpu_patches.clear()
        if self.cpu_call_active:
            self.issues.append('cpu_probe_call_not_drained_at_scope_exit')
        require(not changed, 'Diagnostic CPU method ownership changed: '+','.join(changed))

    def _measure_cpu(self, kind, original, instance, target, args, kwargs):
        """Only one background actor writes bounded numeric records."""
        worker = threading.get_ident()
        require(self.enabled and not self.closed and worker != self.owner,
                'Diagnostic CPU calls belong to the background single worker')
        if self.cpu_worker is None:
            self.cpu_worker, self.cpu_thread_object = worker, threading.current_thread()
        require(worker == self.cpu_worker and threading.current_thread() is self.cpu_thread_object
                and not self.cpu_call_active,
                'Overlapping or foreign CPU diagnostic worker')
        step = getattr(instance, 'step', None)
        require(type(step) is int and 0 <= step < 64 and type(target) is int and 2 <= target <= 26,
                'CPU diagnostic coordinate is outside real decode targets')
        if kind == 'core':
            rid = getattr(instance, 'ref', {}).get('id')
            require(isinstance(rid, str) and bool(rid) and (self.request_id is None or rid == self.request_id),
                    'CPU predictor belongs to a different diagnostic request')
            self.request_id = self.request_id or rid
        key = step, target
        if key not in self.cpu_records:
            require(len(self.cpu_records) < 1600, 'CPU diagnostic exceeds64x25 coordinates')
            self.cpu_records[key] = dict(step=step, layer=target, worker_thread_id=worker)
        record = self.cpu_records[key]
        require(kind+'_start_ns' not in record, 'Repeated CPU diagnostic coordinate: '+kind)
        record[kind+'_start_ns'] = self.clock_ns()
        self.cpu_call_active = True
        try:
            return original(instance, target, *args, **kwargs)
        except BaseException:
            record[kind+'_failed'] = 1
            self.issues.append(kind+'_cpu_call_failed')
            raise
        finally:
            record[kind+'_end_ns'] = self.clock_ns()
            self.cpu_call_active = False
            require(record[kind+'_end_ns'] >= record[kind+'_start_ns'], 'CPU diagnostic monotonic clock reversed')

    def _close_probe(self):
        if self.clock_probe is not None:
            self.intermediate = list(self.clock_probe.close())
            if self.clock_probe.error is not None:
                self.clock = dict(valid=False, failure_reason='independent_clock_probe_failed')
            self.clock_probe = None

    def __exit__(self, kind, error, traceback):
        self._owner()
        try:
            self._remove_hooks()
            self._close_probe()
        except BaseException as cleanup:
            if error is None: raise
            error.add_note('Layer diagnostic cleanup failed: '+repr(cleanup))
        finally:
            try:
                self._restore_cpu_probes()
            finally:
                if _ACTIVE.get(id(self.ctx.model)) is self: _ACTIVE.pop(id(self.ctx.model))
                self.closed = True
        if error is not None: self.issues.append('request_raised_'+type(error).__name__)

    def _root_pre(self, module, args, kwargs):
        self._owner(); require(self.resolved is None, 'A resolved profile cannot observe more forwards')
        require(not self.active_forward, 'Reentrant model forward in diagnostic')
        ids = kwargs.get('input_ids', args[0] if args else None)
        require(self.torch.is_tensor(ids) and ids.ndim == 2 and ids.shape[0] == 1,
                'Profile expects native batch1 input IDs')
        if self.calls == 0:
            require(ids.shape[1] >= 1, 'Empty prefill is invalid')
            self.phase, self.step = 'prefill', None
        else:
            require(ids.shape[1] == 1, 'Post-prefill profile must be real single-Token decode')
            self.phase, self.step = 'decode', self.calls-1
            require(self.step < 64, 'At most64 actual decode forwards are profiled')
        self.calls += 1; self.active_forward = True; self.seen = set()

    def _root_post(self, module, args, kwargs, output):
        self._owner()
        require(self.active_forward, 'Root profile post-hook has no matching forward')
        if self.phase == 'decode' and self.seen != set(LAYERS):
            self.issues.append('incomplete_physical_blocks_at_decode_'+str(self.step))
        self.active_forward = False

    def _block_pre(self, layer):
        def hook(module, args, kwargs):
            self._owner()
            if self.phase != 'decode': return
            require(self.active_forward and layer not in self.seen, 'Duplicate or unscoped block entry')
            self.seen.add(layer)
            entered = self.clock_ns()
            start, end = self.event_factory(), self.event_factory()
            start.record(self._stream())
            self.entries[self.step, layer] = dict(cpu_entry_ns=entered, cpu_return_ns=None,
                start=start, end=end, ended=False)
        return hook

    def _block_post(self, layer):
        def hook(module, args, kwargs, output):
            self._owner()
            if self.phase != 'decode': return
            value = self.entries.get((self.step, layer))
            require(value is not None and not value['ended'], 'Missing or duplicate block exit')
            value['cpu_return_ns'] = self.clock_ns()
            value['end'].record(self._stream()); value['ended'] = True
        return hook

    def _calibration(self):
        if not self.calibrate_clock: return self.clock
        self._close_probe()
        if self.clock.get('failure_reason') == 'independent_clock_probe_failed': return self.clock
        from .history_live_clock import clock_origin_bounds
        final = self.anchor_factory(self.torch, self.ctx.model_stream)
        try:
            self.clock = clock_origin_bounds(self.first_anchor, final, intermediate=self.intermediate)
            anchors = [self.first_anchor, *self.intermediate, final]
            self.clock['anchors'] = [dict(low_ns=a['low_ns'], high_ns=a['high_ns'],
                gpu_offset_ms=_finite_ms(self.first_anchor['event'].elapsed_time(a['event']))) for a in anchors]
        except ValueError as error:
            self.clock = dict(valid=False, failure_reason='invalid_clock_anchors', detail=str(error))
        return self.clock

    def resolve(self, *, result=None, n_decode=None, synchronize=True):
        """Resolve at one request boundary; never synchronizes individual blocks."""
        self._owner()
        if self.resolved is not None: return self.resolved
        if not self.enabled:
            return dict(passed=True, enabled=False, diagnostic_only=True, rows=[], predictions=[], transfers=[])
        require(self.entered and not self.active_forward, 'Resolve only after native request forward completion')
        result = result or {}
        reported_id = result.get('request_id')
        require(reported_id is None or self.request_id is None or reported_id == self.request_id,
                'Diagnostic and actual request identity differ')
        self.request_id = self.request_id or reported_id
        require(isinstance(self.request_id, str) and bool(self.request_id),
                'Actual diagnostic request ID is required at resolve')
        actual = max(0, self.calls-1)
        expected = result.get('decode_steps', actual) if n_decode is None else n_decode
        require(type(expected) is int and 0 <= expected <= 64, 'Invalid expected decode count')
        if expected != actual: self.issues.append('decode_count_mismatch')
        if self.calls == 0: self.issues.append('no_native_prefill_observed')
        if synchronize:
            self.ctx.model_stream.synchronize()  # one final boundary, not in any block hook
        calibration = self._calibration()
        generated = result.get('generated_token_ids')
        if generated is not None:
            require(isinstance(generated, list) and len(generated) == expected+1
                    and all(type(value) is int for value in generated), 'Actual generated Token labels do not align')
        rows = []
        for step in range(expected):
            for layer in LAYERS:
                entry = self.entries.get((step, layer)); description = self.descriptions[layer]
                row = dict(request_id=self.request_id, arm=result.get('arm'), decode_step=step, layer=layer,
                    input_token_id=generated[step] if generated is not None else None,
                    block_path=description.get('block_path'), attention_type=description.get('attention_type'),
                    ffn_type=description.get('ffn_type'), model_stream_handle=int(self.ctx.model_stream.cuda_stream),
                    cpu_entry_ns=None, cpu_return_ns=None, cpu_submit_ns=None, cpu_submit_ms=None,
                    block_device_elapsed_ms=None, gpu_end_host_low_ns=None, gpu_end_host_high_ns=None,
                    cpu_to_gpu_end_ready_ms=None, ready_low_ms=None, ready_high_ms=None,
                    clock_error_ms=None, clock_valid=False, ready_unmeasured_reason=calibration.get('failure_reason'),
                    device_unmeasured_reason=None)
                if entry is None or not entry['ended']:
                    row['device_unmeasured_reason'] = 'missing_decode_block_or_exit'
                    row['ready_unmeasured_reason'] = 'missing_decode_block_or_exit'
                    self.issues.append('missing_block_'+str(step)+'_'+str(layer))
                    if entry is not None: row['cpu_entry_ns'] = entry['cpu_entry_ns']
                else:
                    low, high = entry['cpu_entry_ns'], entry['cpu_return_ns']
                    require(type(low) is int and type(high) is int and high >= low, 'CPU monotonic block boundary reversed')
                    row.update(cpu_entry_ns=low, cpu_return_ns=high, cpu_submit_ns=high-low, cpu_submit_ms=(high-low)/1e6)
                    if entry['start'].query() is not True or entry['end'].query() is not True:
                        row['device_unmeasured_reason'] = 'events_not_complete_at_request_boundary'
                        row['ready_unmeasured_reason'] = row['device_unmeasured_reason']
                        self.issues.append('incomplete_cuda_event')
                    else:
                        row['block_device_elapsed_ms'] = _finite_ms(entry['start'].elapsed_time(entry['end']))
                        if calibration.get('valid'):
                            from .history_live_clock import deadline_delta
                            bounds = deadline_delta(self.first_anchor, entry['end'], calibration, low)
                            if bounds['delta_low_ns'] is not None and bounds['delta_high_ns'] >= 0:
                                lo, hi = max(0, bounds['delta_low_ns']), bounds['delta_high_ns']
                                row.update(gpu_end_host_low_ns=calibration['origin_low_ns']+
                                    round(_finite_ms(self.first_anchor['event'].elapsed_time(entry['end']))*1e6),
                                    gpu_end_host_high_ns=calibration['origin_high_ns']+
                                    round(_finite_ms(self.first_anchor['event'].elapsed_time(entry['end']))*1e6),
                                    cpu_to_gpu_end_ready_ms=(lo+hi)/2e6,
                                    ready_low_ms=lo/1e6, ready_high_ms=hi/1e6,
                                    clock_error_ms=(hi-lo)/2e6, clock_valid=True,
                                    ready_unmeasured_reason=None,
                                    ready_low_causality_clipped=bounds['delta_low_ns'] < 0)
                            else:
                                row['ready_unmeasured_reason'] = bounds.get('reason') or 'clock_bound_precedes_cpu_entry'
                rows.append(row)
        from .common import sha_file
        sources = {name: sha_file(Path(__file__).with_name(name)) for name in
                   ('wildchat_system_profile.py', 'history_live_clock.py')}
        components = existing_components(result, expected, self.cpu_records)
        measured_keys = {(row['step'], row['layer']) for row in components['predictions']}
        unassociated = sorted(set(self.cpu_records)-measured_keys)
        if unassociated: self.issues.append('cpu_measurements_without_actor_prediction')
        self.resolved = dict(passed=not self.issues, enabled=True, diagnostic_only=True,
            request_id=self.request_id, arm=result.get('arm'), n_decode=expected,
            observed_decode_steps=actual, root_forwards=self.calls, rows=rows,
            issues=list(dict.fromkeys(self.issues)), clock=calibration, source_sha256=sources,
            native_expert_sha256=result.get('native_expert_sha256'),
            input_token_label_source=('Actual run_request generated_token_ids[:-1]; no CUDA scalar read in hooks'
                if generated is not None else 'Unavailable: actual run_request did not supply generated Token labels'),
            native_gate_label_unmeasured_reason=None if result.get('native_expert_sha256') is not None
                else 'Actual run_request did not supply its native expert-label SHA',
            physical_layer_scope='Block0 dense FFN; blocks1..26 native MoE; text decoder only',
            prefill_excluded=True, no_per_layer_synchronize=True,
            cpu_scope='Monotonic block entry to forward-return submission envelope; includes probe overhead, not GPU completion',
            gpu_scope='Same-model-stream start/end whole-block envelope including attention, native FFN/MoE, stream waits and CPU launch gaps; not kernel-only',
            ready_scope='Conditional CPU-entry to GPU-end clock bounds, assuming checked nominal timebase/drift; unavailable if anchors fail',
            cpu_probe=dict(worker_thread_id=self.cpu_worker, max_coordinates=1600,
                captured_implementations=dict(self.cpu_implementations),
                coordinate_count=len(self.cpu_records),
                core_calls=sum('core_end_ns' in row for row in self.cpu_records.values()),
                real_z_calls=sum('real_z_end_ns' in row for row in self.cpu_records.values()),
                records=[dict(self.cpu_records[key]) for key in sorted(self.cpu_records)],
                unassociated_coordinates=[list(key) for key in unassociated],
                source='Diagnostic-only wrappers; no new tensors, queues or prediction algorithms',
                overlap='Core, z, worker, queue, device and transport spans remain separate; do not sum into ready wall'),
            timing_scope='Independent instrumented diagnostic; never formal timing', **components)
        return self.resolved


def profile(ctx, *, enabled=False, request_id=None, calibrate_clock=False, **dependencies):
    return BlockProfile(ctx, enabled=enabled, request_id=request_id,
                        calibrate_clock=calibrate_clock, **dependencies)
