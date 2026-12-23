"""Guarded real-model local prediction with one reusable CUDA worker stream.

Invoked by local_single_pipeline with an admitted GPU lease. Prediction is
observational: it never changes the model's actual MoE routing or token stream.
The complete request wall clock includes draining *all* predictor work.
Compared with v1, the worker stream is allocated once for the entire process;
every request has a separate predictor and actor and drains before reuse.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
from pathlib import Path
import random
import statistics
import time
import weakref

from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file
from .five_core_prepare import TIMING_IDS
from .five_core_live import SerialMethodObserver, _csv, _load_diagnostic, assemble_input
from .local_cross_layer_request import _stop_reason, _text_sha
from .local_single_benchmark import (_commit, _diagnostic_callback, _inputs, _receipt, _reference,
                                     _stage_receipt)
from .local_single_pipeline import PRIOR, REVISION, budget, check_worker_receipt

LAYERS = tuple(range(2, 27))
METHODS = ('pure_no_index', 'pure_index', 'device_async')
DEFAULT_WORKSPACE_BYTES = 8_519_680


class ReusablePredictionStream:
    """One CUDA stream, at most one active request; release waits for its work."""
    def __init__(self, torch, *, device='cuda:0'):
        self.stream = torch.cuda.Stream(device=device)
        self.busy = False

    def acquire(self):
        if self.busy:
            raise RuntimeError('Previous prediction request still owns the stream')
        self.busy = True
        return self.stream

    def release(self):
        if not self.busy:
            raise RuntimeError('Prediction stream was not acquired')
        self.stream.synchronize()
        self.busy = False

    def require_idle(self):
        if self.busy:
            raise RuntimeError('Prediction stream is still active')


def workspace_snapshot(torch):
    """Observe exact-size allocator blocks without changing allocator state."""
    states = {}
    for segment in torch.cuda.memory_snapshot():
        for block in segment.get('blocks', []):
            if int(block.get('size', 0)) == DEFAULT_WORKSPACE_BYTES:
                state = str(block.get('state', 'unknown'))
                states[state] = states.get(state, 0)+1
    return {'exact_size_bytes': DEFAULT_WORKSPACE_BYTES, 'block_counts': states,
            'allocated_bytes': int(torch.cuda.memory_allocated(0)),
            'reserved_bytes': int(torch.cuda.memory_reserved(0)),
            'interpretation': 'Exact-size allocator blocks are not by themselves proof of ownership.'}


class AuditPredictor:
    """Run expensive comparison only in diagnostic smoke, never main timing."""
    def __init__(self, predictor, callback):
        self.predictor, self.callback, self.step = predictor, callback, None

    def begin_token(self, step):
        self.predictor.begin_token(step)
        self.step = step

    def reveal(self, branch, layer, value):
        self.predictor.reveal(branch, layer, value)

    def first(self, layer, z):
        result = self.predictor.first(layer, z)
        self.callback(self.step, layer, 'first', result)
        return result

    def finish_token(self):
        self.predictor.finish_token()
        self.step = None


def design(rounds=3):
    if type(rounds) is not int or rounds < 3:
        raise ValueError('At least three independent repeated rounds are required')
    base = list(METHODS)
    random.Random(17).shuffle(base)
    return [(rid, method, rnd) for rnd in range(rounds)
            for i, rid in enumerate(TIMING_IDS)
            for method in (base[(rnd+i) % len(base):] + base[:(rnd+i) % len(base)])]


def _rss():
    fields = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmRSS:', 'VmHWM:')):
            fields[line.split(':', 1)[0]] = int(line.split()[1]) * 1024
    return fields


class HistorySwitcher:
    """Switch single shared device history on/off outside request timing.

    Every no-index trial verifies that all tensors belonging to the previous
    index and its separate GateBank are actually dead; allocator reservations
    are deliberately left alone. Small model-runtime allocations are reported
    relative to the initial pure baseline, with a strict 32 MiB upper bound.
    """
    def __init__(self, records, model_path, lease, *, baseline_allocated):
        self.records, self.model_path, self.lease = records, model_path, lease
        self.baseline_allocated = baseline_allocated
        self.gate = self.history = None
        self.history_manifest = None
        self.transitions = []

    def select(self, method):
        import torch
        from .history_capture_v2 import GateBank
        from .local_single_adapter import DeviceHistory

        if method not in METHODS:
            raise ValueError('Unexpected history selection method')
        check_lease(self.lease)
        started = time.perf_counter_ns()
        action = 'reuse' if self.history is not None else 'already_unloaded'
        if method == 'pure_no_index' and self.history is not None:
            tensors = [weakref.ref(value) for rows in self.history.index.layers.values()
                       for value in vars(rows).values()]
            tensors += [weakref.ref(param) for modules in self.gate.layers.values()
                        for module in modules for param in module.parameters()]
            self.history = self.gate = None
            gc.collect()
            torch.cuda.synchronize()
            if any(ref() is not None for ref in tensors):
                raise RuntimeError('An index or separate GateBank tensor is still live in a no-index trial')
            action = 'released'
        elif method != 'pure_no_index' and self.history is None:
            self.gate = GateBank.from_checkpoint(self.model_path, device='cuda:0')
            self.history = DeviceHistory(self.records, self.gate, layers=LAYERS,
                                         capacity=64, lease_path=self.lease)
            torch.cuda.synchronize()
            self.history_manifest = self.history.memory_manifest()
            action = 'built'
        allocated, reserved = torch.cuda.memory_allocated(0), torch.cuda.memory_reserved(0)
        if method == 'pure_no_index':
            if self.history is not None or self.gate is not None:
                raise RuntimeError('No-index baseline unexpectedly owns prediction history')
            if allocated > self.baseline_allocated + (32 << 20):
                raise RuntimeError('No-index allocated memory exceeds the model baseline by more than 32 MiB')
        transition = {'method': method, 'action': action,
                      'outside_request_wall_ms': (time.perf_counter_ns()-started)/1e6,
                      'index_resident': self.history is not None,
                      'model_only_initial_allocated_bytes': self.baseline_allocated,
                      'allocated_bytes': allocated, 'reserved_bytes': reserved,
                      'allocated_delta_from_model_only_bytes': allocated-self.baseline_allocated,
                      'history_memory': self.history_manifest if self.history is not None else None,
                      'no_index_live_reference_check': True if method == 'pure_no_index' else None,
                      'no_index_allocated_extra_limit_bytes': (32 << 20) if method == 'pure_no_index' else None}
        self.transitions.append(transition)
        return self.history, transition


def _summary(events):
    counts = {k: 0 for k in ('on_time', 'late', 'uncertain', 'unmeasured')}
    for row in events:
        counts[row['entry_classification']] += 1
    total = len(events)
    decided = counts['on_time'] + counts['late']
    return {'events': total, **{k+'_count': v for k, v in counts.items()},
            'on_time_fraction_of_all': counts['on_time']/total if total else None,
            'late_fraction_of_all': counts['late']/total if total else None,
            'decidable_fraction': decided/total if total else None,
            'on_time_fraction_of_decidable': counts['on_time']/decided if decided else None}


def compare_recorded_predictions(rid, events, steps):
    """Compare every sealed async CPU ID to the prior native truth and LocalFirst.

    This diagnostic is deliberately called after the request wall boundary.
    Candidate identity and BF16 state are only checked in diagnostic smoke.
    """
    reference, reference_sha = _reference(rid, steps)
    seen = set()
    for row in events:
        key = (row['decode_step'], row['target_layer'])
        if key in seen or key not in reference:
            raise ValueError('Async prediction coordinates differ from prior LocalFirst')
        seen.add(key)
        native = set(reference[key]['native_selected_experts'])
        old = set(reference[key]['predicted_experts'])
        new = set(json.loads(row['predicted_ids']))
        if len(new) != 6 or len(native) != 6 or len(old) != 6:
            raise ValueError('Expected six unique predicted and native experts')
        row['reference_top6_equal'] = new == old
        row['native_recall_at_6'] = len(new & native) / 6.0
        row['native_exact_match'] = new == native
    if seen != set(reference) or len(seen) != steps*len(LAYERS):
        raise ValueError('Async predictions do not cover every true decode and target layer')
    main = [r for r in events if r['scope'] == 'main']
    return {'reference_events_sha256': reference_sha, 'events': len(events),
            'mismatch_events_including_first': sum(not r['reference_top6_equal'] for r in events),
            'main_events': len(main),
            'main_recall_at_6': statistics.mean(r['native_recall_at_6'] for r in main) if main else None,
            'main_exact_match': statistics.mean(r['native_exact_match'] for r in main) if main else None,
            'main_top6_mismatch_events': sum(not r['reference_top6_equal'] for r in main),
            'candidates_and_states_compared': False,
            'weighting': 'event mean within request; decode zero excluded from main'}


def _rows(request_id, method, round_index, results, boundaries, first, calibration, *, details_audited):
    from .history_live_clock import deadline_delta
    rows = []
    for result in results:
        key = result['step'], result['layer']
        markers = boundaries[key]
        required = {'first_trigger', 'target_gate_entry', 'target_gate_ready'}
        if set(markers) != required:
            raise RuntimeError('Missing source trigger or native target gate boundary')
        ready = result['cpu_result_ready_ns']
        entry = deadline_delta(first, markers['target_gate_entry'], calibration, ready)
        exit_ = deadline_delta(first, markers['target_gate_ready'], calibration, ready)
        trigger = deadline_delta(first, markers['first_trigger'], calibration, ready)
        low, high = trigger['delta_low_ns'], trigger['delta_high_ns']
        rows.append({'request_id': request_id, 'method': method, 'round': round_index,
            'decode_step': result['step'], 'target_layer': result['layer'],
            'scope': 'cold_start' if result['step'] == 0 else 'main',
            'predicted_ids': json.dumps(result['ids']),
            'candidate': json.dumps(result['candidate']),
            'fallback_reason': result['fallback_reason'],
            'candidate_and_fallback_audited': bool(details_audited),
            'enqueue_ns': result['enqueued_ns'], 'worker_start_ns': result['worker_started_ns'],
            'cpu_id_ready_ns': ready, 'queue_wait_ms': result['queue_wait_ns']/1e6,
            'worker_wall_ms': (ready-result['worker_started_ns'])/1e6,
            'trigger_to_ready_low_ms': None if high is None else -high/1e6,
            'trigger_to_ready_high_ms': None if low is None else -low/1e6,
            'entry_classification': entry['classification'],
            'entry_delta_low_ms': None if entry['delta_low_ns'] is None else entry['delta_low_ns']/1e6,
            'entry_delta_high_ms': None if entry['delta_high_ns'] is None else entry['delta_high_ns']/1e6,
            'exit_classification': exit_['classification'],
            'exit_delta_low_ms': None if exit_['delta_low_ns'] is None else exit_['delta_low_ns']/1e6,
            'exit_delta_high_ms': None if exit_['delta_high_ns'] is None else exit_['delta_high_ns']/1e6,
            'clock_failure_reason': calibration.get('failure_reason'),
            'deadline': 'native target gate entry on model stream', 'consumer': 'CPU expert IDs'})
    return rows


def _trial(model, tokenizer, spec, modules, history, record, prompt, meta,
           *, method, maximum, lease, round_index, prediction_stream, diagnostic=False):
    import torch
    from .adapters import input_device, reset_request_state
    from .collector import generation_config
    from .history_live_b import PureDecodeObserver
    from .history_live_clock import GPUClockProbe, clock_origin_bounds, take_cuda_anchor
    from .local_single_async import SingleDecodeObserver, make_cuda_actor

    if method not in METHODS:
        raise ValueError('Unexpected method')
    check_lease(lease)
    before_rss = _rss()
    allocated_before = torch.cuda.memory_allocated(0)
    reserved_before = torch.cuda.memory_reserved(0)
    torch.cuda.reset_peak_memory_stats(0)
    predictor, actor, work_stream = None, None, None
    prediction_stream.require_idle()
    callback, differences = None, []
    counts = {'events': 0, 'mismatches': 0}
    model_stream = torch.cuda.current_stream()
    first_anchor = take_cuda_anchor(torch, model_stream)
    # Same clock probe policy for pure/async; smoke uses more frequent anchors
    # because a short request otherwise cannot calibrate the host/GPU clocks.
    probe = GPUClockProbe(torch, torch.device('cuda:0'), interval_seconds=0.05 if diagnostic else 0.25)
    probe.start()
    drained = generation_end = None
    intermediate = []
    started = time.perf_counter_ns()
    try:
        ids = tokenizer.encode(prompt, add_special_tokens=True, truncation=False)
        inputs = torch.tensor([ids], dtype=torch.long, device=input_device(model))
        reset_request_state(model)
        torch.manual_seed(17)
        # The request-local index, predictor stream and actor are created
        # within the request wall boundary; only the immutable shared history
        # and its initial construction are excluded from it.
        if method == 'device_async':
            predictor = history.for_request(record, audit=diagnostic)
            if diagnostic:
                callback = _diagnostic_callback(record['id'], maximum-1, differences, counts)
                predictor = AuditPredictor(predictor, callback)
            work_stream = prediction_stream.acquire()
            index_ready = torch.cuda.Event()
            index_ready.record(torch.cuda.current_stream())
            work_stream.wait_event(index_ready)
            actor = make_cuda_actor(predictor, work_stream, lease_path=lease,
                                    max_pending_bytes=1 << 30, max_messages=32768)
            observer = SingleDecodeObserver(model, spec, modules, actor,
                                            target_layers=LAYERS, lease_path=lease)
        else:
            observer = PureDecodeObserver(model, lease)
        diagnostic_observer = (SerialMethodObserver(model, spec, modules, 'pure', None, lease,
                               expected_trace=record, verify_inputs=True) if diagnostic else None)
        with torch.inference_mode(), contextlib.ExitStack() as stack:
            stack.enter_context(observer)
            if diagnostic_observer is not None:
                stack.enter_context(diagnostic_observer)
            output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                    generation_config=generation_config(model, maximum))
            generated = output.sequences[0, len(ids):].detach().cpu().tolist()
            torch.cuda.current_stream().synchronize()
            generation_end = time.perf_counter_ns()
        if actor is not None:
            results, queue_stats = actor.finish()
            if actor.worker.is_alive():
                raise RuntimeError('Prediction actor still running after drain')
            # Actor counts a conservative cumulative allowance for revealed
            # snapshots; this is a safety bound, not measured live storage.
            queue_stats['retained_snapshot_accounting_upper_bound_bytes'] = queue_stats.pop('retained_snapshot_bytes')
            queue_stats['max_pending_and_retained_accounting_bound_bytes'] = queue_stats.pop('max_pending_and_retained_bytes')
            # finish_token can enqueue final online-index copies after the last
            # CPU ID; include completion of this work in the request endpoint.
            prediction_stream.release()
        else:
            results, queue_stats = [], None
        drained = time.perf_counter_ns()
        text = tokenizer.decode(generated, skip_special_tokens=True)
        finished = time.perf_counter_ns()
    except BaseException as error:
        if actor is not None and not actor.closed:
            with actor.lock:
                if actor.error is None: actor.error = error
            try: actor.finish()
            except BaseException: pass
        if work_stream is not None and prediction_stream.busy:
            try: prediction_stream.release()
            except BaseException: pass
        raise
    finally:
        intermediate = probe.close()
    last_anchor = take_cuda_anchor(torch, model_stream)
    calibration = clock_origin_bounds(first_anchor, last_anchor, intermediate=intermediate)

    if ids != record['input_ids'] or _text_sha(prompt) != record['text_sha256']:
        raise ValueError('Input text or token IDs differ from the frozen request')
    if generated != meta['generated_token_ids'][:maximum] or observer.calls != len(generated):
        raise RuntimeError('Native generated token IDs or decode count differ')
    stop = _stop_reason(generated, model.generation_config.eos_token_id, maximum)
    if maximum == 65 and stop != meta['stop_reason']:
        raise RuntimeError('Native stop reason differs')
    steps = len(generated)-1
    if steps < 0:
        raise RuntimeError('Generation returned an empty token sequence')
    if actor is not None and (len(results) != steps*len(LAYERS)
                              or len(observer.boundaries) != steps*len(LAYERS)):
        raise RuntimeError('Missing single-stage prediction or target boundary')
    if diagnostic_observer is not None:
        wanted = {k: steps*(27 if k in ('a','ffn') else 26)
                  for k in diagnostic_observer.smoke_checks}
        if diagnostic_observer.smoke_checks != wanted:
            raise RuntimeError('Native forward branch/residual/router audit incomplete')
        consumed = (torch.cat(diagnostic_observer.input_ids).cpu().tolist()
                    if diagnostic_observer.input_ids else [])
        if consumed != generated[:-1]:
            raise RuntimeError('Consumed decode inputs differ from native generation')
    if callback is not None and (callback.seen != set(callback.reference) or counts['events'] != steps*len(LAYERS)):
        raise RuntimeError('Diagnostic comparison missed prediction events')

    events = [] if actor is None else _rows(record['id'], method, round_index, results,
                                            observer.boundaries, first_anchor, calibration,
                                            details_audited=diagnostic)
    first_ready = observer.first_ready_ns if actor else observer.decode_start_ns
    prefill_start = observer.prefill_start_ns
    gpu_start = observer.prefill_start_event if actor else observer.prefill_gpu_start
    gpu_end = observer.prefill_end_event if actor else observer.prefill_gpu_end
    deadline = _summary([r for r in events if r['scope'] == 'main'])
    out = {'request_id': record['id'], 'method': method, 'round': round_index,
        'diagnostic': diagnostic, 'real_decode_forwards': steps,
        'generated_token_ids': generated, 'token_ids_equal': True,
        'stop_reason': stop, 'stop_reason_equal': (stop == meta['stop_reason']) if maximum == 65 else None,
        'request_wall_ms': (finished-started)/1e6,
        'prefill_first_token_ready_wall_ms': (first_ready-prefill_start)/1e6 if first_ready else None,
        'prefill_gpu_ms': gpu_start.elapsed_time(gpu_end),
        'decode_wall_ms': (generation_end-first_ready)/1e6 if first_ready else None,
        'decode_including_drain_ms': (drained-first_ready)/1e6 if first_ready else None,
        'decode_ms_per_token': (drained-first_ready)/1e6/steps if first_ready and steps else None,
        'post_model_drain_wall_ms': (drained-generation_end)/1e6,
        'queue': queue_stats, 'deadline_main': deadline,
        'clock_calibrated': calibration['valid'], 'clock_failure_reason': calibration['failure_reason'],
        'gpu_allocated_before_bytes': allocated_before, 'gpu_reserved_before_bytes': reserved_before,
        'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(0),
        'gpu_peak_reserved_bytes': torch.cuda.max_memory_reserved(0),
        'rss_before': before_rss, 'rss_after': _rss(),
        'cpu_consumer': True, 'execution': 'single_fifo_worker' if actor else 'pure',
        'prediction_stream_handle': int(prediction_stream.stream.cuda_stream) if actor else None,
        'prediction_stream_reused_across_requests': True if actor else None,
        'timing_endpoint': 'tokenization start to native model and all predictions complete and text ready',
        'diagnostic_event_counts': counts if diagnostic and callback else None,
        'native_checks': diagnostic_observer.smoke_checks if diagnostic else None,
        'reference_prediction_differences': differences if diagnostic else None}
    anchors = [{'low_ns': a['low_ns'], 'high_ns': a['high_ns'],
                'gpu_ms_from_initial': float(first_anchor['event'].elapsed_time(a['event']))}
               for a in [first_anchor, *intermediate, last_anchor]]
    return out, events, {'calibration': calibration, 'anchors': anchors}


def run(job):
    import torch
    from .history_capture_v2 import validate_architecture
    from .history_live_b import _device_map
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native

    stage = job.get('stage')
    if stage not in ('async_smoke', 'async_benchmark'):
        raise ValueError('Unknown asynchronous stage')
    checked_job = dict(job, stage='smoke' if stage == 'async_smoke' else 'benchmark')
    records, gate, manifest, prompts, items, binding, precision, settings = _inputs(checked_job)
    root = Path(job['output_dir'])
    base = root / stage
    if stage == 'async_benchmark':
        smoke = read_json(check_worker_receipt(root, 'async_smoke', job['identity']))
        report = read_json(root / 'async_smoke/summary.json')
        if (smoke.get('trials') != 6 or report.get('prediction_reference_events') != 400
                or report.get('trial_count') != 6):
            raise ValueError('Real asynchronous smoke must complete first')
    started = time.perf_counter_ns()
    model, tokenizer, _, proof = load_native({'model_key': 'deepseek', 'model_path': job['model_path'],
                                              'revision': REVISION, 'lease_path': job['lease_path']})
    model_load_ms = (time.perf_counter_ns()-started)/1e6
    if proof != manifest['model_proof']:
        raise ValueError('Real model proof differs')
    spec, modules = decoder_spec(model, 'deepseek')
    validate_architecture(model, spec, modules)
    # _inputs creates a validation GateBank; release it before establishing a
    # genuine model-only allocation baseline. No allocator cache is cleared.
    gate = None
    gc.collect()
    torch.cuda.synchronize()
    model_only_allocated = torch.cuda.memory_allocated(0)
    model_only_reserved = torch.cuda.memory_reserved(0)
    prediction_stream = ReusablePredictionStream(torch, device='cuda:0')
    switcher = HistorySwitcher(records, job['model_path'], job['lease_path'],
                               baseline_allocated=model_only_allocated)
    setup = {'model_load_ms': model_load_ms, 'model_device_map': _device_map(model),
             'runtime_precision': precision, 'precision_settings': settings,
             'baseline_policy': {'pure_no_index': 'no separate GateBank or prediction index resident',
                                 'pure_index': 'same immutable GateBank and history resident as async',
                                 'device_async': 'shared history and target GateBank resident'},
             'model_only_initial_allocated_bytes': model_only_allocated,
             'model_only_initial_reserved_bytes': model_only_reserved,
             'allocator_cache_cleared': False,
             'prediction_stream_policy': 'one persistent CUDA stream, acquired by one request at a time',
             'prediction_stream_handle': int(prediction_stream.stream.cuda_stream),
             'fixed_workspace_reference_bytes': DEFAULT_WORKSPACE_BYTES,
             'initial_workspace_snapshot': workspace_snapshot(torch),
             'persistent_workspace_note': 'CUDA BLAS workspace may remain allocated on the prediction stream even when prediction history is unloaded.',
             'load_and_history_build_outside_request_timing': True,
             'probe_policy': 'independent GPU clock anchors for both pure and async trials',
             'consumer': 'CPU', 'decode_targets': list(LAYERS)}
    base.mkdir(parents=True, exist_ok=True)
    by_id = {str(r['id']): r for r in records}
    if stage == 'async_smoke':
        entries = [(rid, method, 0) for rid in TIMING_IDS[:2] for method in METHODS]
        maximum = 9
    else:
        entries = design(job.get('rounds', 3))
        maximum = 65
    rows, files, warmed = [], [base / 'setup.json'], set()
    for rid, method, rnd in entries:
        check_lease(job['lease_path']); budget(4 << 20)
        token = hashlib.sha256(json.dumps([rid, method, rnd], separators=(',', ':')).encode()).hexdigest()[:24]
        folder = base / 'trials' / token
        trial_identity = hashlib.sha256((job['identity'] + ':' + stage + ':' + token).encode()).hexdigest()
        done = _receipt(folder / 'complete.json', trial_identity)
        if done is None:
            # Do not keep an extra local reference while the switcher checks
            # that all device index tensors have been released.
            history = None
            history, transition = switcher.select(method)
            meta = read_json(items[rid]['metadata_path'])
            plain = assemble_input(prompts[rid], items[rid], meta)
            record = by_id[rid]
            if stage == 'async_smoke':
                record, _ = _load_diagnostic(items[rid], plain, PRIOR)
            else:
                record = dict(record, **plain)
                if (rid, method) not in warmed:
                    _trial(model, tokenizer, spec, modules, history, record, prompts[rid]['prompt'], meta,
                           method=method, maximum=9, lease=job['lease_path'], round_index=-1,
                           prediction_stream=prediction_stream)
                    warmed.add((rid, method))
            summary, events, clock = _trial(model, tokenizer, spec, modules, history, record,
                prompts[rid]['prompt'], meta, method=method, maximum=maximum,
                lease=job['lease_path'], round_index=rnd, prediction_stream=prediction_stream,
                diagnostic=stage == 'async_smoke')
            prediction_stream.require_idle()
            summary['workspace_snapshot_after_request'] = workspace_snapshot(torch)
            summary['history_transition_before_trial'] = transition
            if (method == 'pure_no_index' and
                    (switcher.history is not None or switcher.gate is not None or
                     not transition['no_index_live_reference_check'])):
                raise RuntimeError('No-index trial began with live predictor history')
            if stage == 'async_smoke' and summary['real_decode_forwards'] != 8:
                raise ValueError('Smoke requires eight real decode tokens per request')
            if stage == 'async_benchmark' and method == 'device_async':
                summary['reference_quality'] = compare_recorded_predictions(
                    rid, events, summary['real_decode_forwards'])
            folder.mkdir(parents=True, exist_ok=True)
            atomic_json(folder / 'request.json', summary)
            atomic_json(folder / 'clock_audit.json', clock)
            _csv(folder / 'events.csv', events)
            check_lease(job['lease_path']); budget(1 << 20)
            done = _commit(folder, trial_identity,
                {'request_id': rid, 'method': method, 'round': rnd},
                ['request.json', 'clock_audit.json', 'events.csv'])
        result = read_json(folder / 'request.json')
        rows.append(result)
        files.extend([folder / 'complete.json', folder / 'request.json',
                      folder / 'clock_audit.json', folder / 'events.csv'])
        gc.collect()
    if len(rows) != len(entries):
        raise RuntimeError('Incomplete asynchronous request stage')
    setup['current_attempt_transitions'] = switcher.transitions
    setup['last_history_memory'] = switcher.history_manifest
    atomic_json(base / 'setup.json', setup)
    comparisons = sum((r.get('diagnostic_event_counts') or {}).get('events', 0) for r in rows)
    mismatches = sum((r.get('diagnostic_event_counts') or {}).get('mismatches', 0) for r in rows)
    report = {'passed': True, 'stage': stage, 'trial_count': len(rows),
              'prediction_reference_events': comparisons, 'prediction_mismatches': mismatches,
              'exact_reference_equivalence': (mismatches == 0) if comparisons else None,
              'requests': rows, 'consumer': 'CPU', 'native_gate_entry_is_deadline': True,
              'request_end_includes_actor_drain': True,
              'deadline_note': 'Uncertain and unmeasured events are reported separately, never counted on time.'}
    if stage == 'async_benchmark':
        report['request_equal_mean_ms'] = {method: statistics.mean(
            statistics.mean(r['request_wall_ms'] for r in rows if r['request_id'] == rid and r['method'] == method)
            for rid in TIMING_IDS) for method in METHODS}
        report['request_equal_quality'] = {metric: statistics.mean(
            statistics.mean(r['reference_quality'][metric] for r in rows
                            if r['request_id'] == rid and r['method'] == 'device_async')
            for rid in TIMING_IDS) for metric in ('main_recall_at_6', 'main_exact_match')}
        report['all_async_top6_mismatches'] = sum(
            r['reference_quality']['mismatch_events_including_first']
            for r in rows if r['method'] == 'device_async')
    atomic_json(base / 'summary.json', report)
    files.append(base / 'summary.json')
    history = None
    switcher.select('pure_no_index')
    prediction_stream.require_idle()
    del switcher, model
    return _stage_receipt(job, files, trials=len(rows), prediction_mismatches=mismatches,
                          exact_reference_equivalence=report['exact_reference_equivalence'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True, type=Path)
    args = parser.parse_args()
    try:
        run(read_json(args.job))
    except BusinessBusy:
        raise SystemExit(75)


if __name__ == '__main__':
    main()
