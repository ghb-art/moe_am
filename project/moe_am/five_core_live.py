"""Serial, causal actual-model measurements for the five-core comparison.

This module never starts a container, changes a service, or admits itself to a
GPU.  The caller supplies the existing resource-limited worker and live lease.
All predictor IDs are delivered to the CPU before the model continues.  The
native model's outputs, router and cache are never replaced by predictions.
"""
from __future__ import annotations

import argparse
from array import array
import contextlib
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import time

from .common import atomic_json, check_lease, digest, now, read_json, sha_file

LAYERS = tuple(range(2, 27))
METHODS = ('pure', 'direct', 'fate_gpu', 'fate_cpu', 'finemoe', 'moe_infinity',
           'local_first', 'direct_dual', 'local_dual')
DUAL = frozenset(('direct_dual', 'local_dual'))
SUPPLEMENTS = (('fate_gpu', 'E1'), ('fate_cpu', 'E1'),
               ('finemoe', 'E2'), ('moe_infinity', 'E2'))


def _method(method, trigger):
    if method not in METHODS or trigger not in ('E0', 'E1', 'E2'):
        raise ValueError('Unknown five-core method or trigger')
    if trigger != 'E0' and (method, trigger) not in SUPPLEMENTS:
        raise ValueError('No such native-trigger supplement')
    return 2 if method in DUAL else (0 if method == 'pure' else 1)


def _cpu_ids(value):
    """The result endpoint is CPU-usable IDs, never a CUDA submission."""
    ids = value.get('ids') if isinstance(value, dict) else value
    if hasattr(ids, 'device'):
        if ids.device.type != 'cpu':
            raise ValueError('Predictor returned GPU IDs to a CPU consumer')
        ids = ids.reshape(-1).tolist()
    if not isinstance(ids, (list, tuple)) or len(ids) != 6:
        raise ValueError('CPU consumer requires six expert IDs')
    if len(set(ids)) != 6 or any(type(x) is not int or not 0 <= x < 64 for x in ids):
        raise ValueError('CPU expert IDs must be unique and in range')
    return ids


def assemble_input(prompt_row, item, metadata):
    """Join frozen public text and original *prompt* IDs, never decode IDs.

    The five-core prompt JSONL deliberately stores text plus an IDs digest;
    the original capture metadata owns the actual prompt input_ids.  A trace's
    ``input_token_ids`` instead denotes generated tokens consumed by decode.
    """
    ids=metadata.get('input_ids')
    if (not isinstance(ids,list) or not ids or any(type(x) is not int or x<0 for x in ids)
            or prompt_row.get('id')!=item.get('id') or metadata.get('id')!=item.get('id')
            or metadata.get('passed') is not True
            or metadata.get('document_group')!=item.get('document_group')
            or metadata.get('n_decode')!=item.get('n_decode')
            or metadata.get('trace_sha256')!=item.get('trace_sha256')
            or metadata.get('prompt_length')!=len(ids)
            or item.get('prompt_length',len(ids))!=len(ids)):
        raise ValueError('Prompt text, capture metadata and trace identity do not align')
    text=prompt_row.get('prompt')
    if not isinstance(text,str) or hashlib.sha256(text.encode()).hexdigest()!=prompt_row.get('text_sha256'):
        raise ValueError('Frozen prompt text SHA differs')
    ids_sha=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
    if ids_sha!=prompt_row.get('input_ids_sha256'):
        raise ValueError('Original metadata prompt IDs differ from frozen input digest')
    if 'input_ids' in prompt_row and prompt_row['input_ids']!=ids:
        raise ValueError('Prompt row and capture metadata contain conflicting input IDs')
    return dict(prompt_row,input_ids=list(ids),document_group=item['document_group'],
                prompt_length=len(ids),dataset='gsm8k')


class LiveTimer:
    """Fixed-capacity CPU storage, identical across methods including pure.

    ``token_predictor_active_wall_ms`` is an explicitly labelled sum of
    disjoint serial CPU-ready intervals. ``whole_token_wall_ms`` is measured
    independently and includes the native forward. They are not interchangeable.
    """
    MAINTENANCE = ('begin', 'branch_reveal', 'embedding_capture', 'gate_capture',
                   'commit')

    def __init__(self, capacity=64):
        if type(capacity) is not int or not 1 <= capacity <= 64:
            raise ValueError('Expected a positive decode capacity at most 64')
        self.capacity, self.step = capacity, None
        self.values = {s: array('d', [-1.0]) * (capacity * len(LAYERS))
                       for s in ('first', 'corrected')}
        self.maintenance = {k: array('d', [0.0]) * capacity for k in self.MAINTENANCE}
        self.counts = {k: array('i', [0]) * capacity for k in self.MAINTENANCE}
        self.token_wall = array('d', [-1.0]) * capacity

    def begin_step(self, step):
        if type(step) is not int or not 0 <= step < self.capacity:
            raise ValueError('Invalid timed decode position')
        if self.step is not None and step != self.step + 1:
            raise ValueError('Timed decode positions must be consecutive')
        self.step = step

    def event(self, stage, layer, started):
        if self.step is None or stage not in self.values or layer not in LAYERS:
            raise ValueError('Invalid prediction timer coordinate')
        i = self.step * len(LAYERS) + layer - 2
        if self.values[stage][i] >= 0:
            raise ValueError('Duplicate prediction timer coordinate')
        self.values[stage][i] = (time.perf_counter_ns() - started) / 1e6

    def add(self, kind, started):
        if self.step is None or kind not in self.maintenance:
            raise ValueError('Invalid state-maintenance timer coordinate')
        self.maintenance[kind][self.step] += (time.perf_counter_ns() - started) / 1e6
        self.counts[kind][self.step] += 1

    def rows(self, request_id, method, trigger, steps, round_index=None):
        stages = _method(method, trigger)
        if type(steps) is not int or not 0 <= steps <= self.capacity:
            raise ValueError('Invalid completed decode count')
        events, tokens = [], []
        base = {'request_id': request_id, 'method': method, 'trigger': trigger,
                'round': round_index, 'consumer': 'cpu', 'execution': 'serial'}
        for step in range(steps):
            calls = []
            for stage, enabled in (('first', stages >= 1), ('corrected', stages == 2)):
                for layer in LAYERS:
                    value = self.values[stage][step*len(LAYERS)+layer-2]
                    if enabled != (value >= 0):
                        raise ValueError('Prediction event timer coverage differs from method')
                    if enabled:
                        calls.append(value)
                        events.append(dict(base, decode_step=step, target_layer=layer,
                            stage=stage, predict_call_wall_ms=value,
                            timing_endpoint='legal query available to six CPU-usable expert IDs'))
            maintenance = {k: self.maintenance[k][step] for k in self.MAINTENANCE}
            tokens.append(dict(base, decode_step=step, first_calls=25 if stages else 0,
                corrected_calls=25 if stages == 2 else 0,
                predict_calls_wall_ms=sum(calls) if calls else None,
                token_predictor_active_wall_ms=sum(calls)+sum(maintenance.values()) if stages else None,
                whole_token_wall_ms=self.token_wall[step] if self.token_wall[step] >= 0 else None,
                token_predictor_wall_ms=None,
                token_predictor_wall_reason='independent predictor-only whole-token wall belongs to replay; live forward interleaves native work',
                **{k+'_ms': v if self.counts[k][step] else None for k,v in maintenance.items()},
                **{k+'_count': int(self.counts[k][step]) for k in self.MAINTENANCE}))
        return events, tokens


class TimedRequest:
    """One wrapper around one request; diagnostics run after measured calls."""
    def __init__(self, inner, timer, reference=None):
        self.inner, self.timer, self.reference = inner, timer, reference
        self.reference_checks = 0

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def _maintenance(self, name, kind, *args, **kwargs):
        start = time.perf_counter_ns()
        try:
            return getattr(self.inner, name)(*args, **kwargs)
        finally:
            self.timer.add(kind, start)

    def begin_token(self, step):
        return self._maintenance('begin_token', 'begin', step)

    def reveal(self, *args):
        return self._maintenance('reveal', 'branch_reveal', *args)

    def observe_embedding(self, value):
        return self._maintenance('observe_embedding', 'embedding_capture', value)

    def observe_gate(self, *args, **kwargs):
        return self._maintenance('observe_gate', 'gate_capture', *args, **kwargs)

    def finish_token(self):
        return self._maintenance('finish_token', 'commit')

    def _predict(self, stage, layer, *args, **kwargs):
        start = time.perf_counter_ns()
        result = getattr(self.inner, 'first' if stage == 'first' else 'correct')(
            layer, *args, **kwargs)
        _cpu_ids(result)
        self.timer.event(stage, layer, start)
        if self.reference is not None:
            self.reference(self.timer.step, layer, stage, result)
            self.reference_checks += 1
        return result

    def first(self, layer, z, **kwargs):
        return self._predict('first', layer, z, **kwargs)

    def correct(self, layer, z, m):
        return self._predict('corrected', layer, z, m)


class FullProbabilityCapture:
    """Smoke-only interception of the real Gate's actual full softmax output.

    A gate pre/post pair confines capture to that original model Gate. Replayed
    softmax is run only after capture is disarmed. Merely matching six selected
    weights is never accepted as a full-probability check.
    """
    def __init__(self):
        self.layer = None
        self.outputs = []
        self.checks = 0
        self.details = []

    def __enter__(self):
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode
        owner = self
        class Capture(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                value = func(*args, **(kwargs or {}))
                name = str(func)
                if owner.layer is not None and ('aten._softmax.' in name or 'aten.softmax.' in name):
                    if isinstance(value, torch.Tensor) and tuple(value.shape) == (1,64):
                        owner.outputs.append(value.detach())
                return value
        self.mode = Capture()
        self.mode.__enter__()
        return self

    def start(self, layer):
        if self.layer is not None:
            raise RuntimeError('Nested native router probability capture')
        self.layer, self.outputs = layer, []

    def finish(self, logits, ids, *, expected=None):
        import torch
        layer, outputs = self.layer, self.outputs
        self.layer, self.outputs = None, []
        if layer is None or len(outputs) != 1:
            raise RuntimeError('Could not uniquely intercept native full router softmax')
        native = outputs[0]
        if logits.dtype != torch.float32 or tuple(logits.shape) != (1,64) or native.dtype != torch.float32:
            raise RuntimeError('Native probability dtype or single-event shape differs')
        replay = torch.nn.functional.softmax(logits, dim=-1, dtype=torch.float32)
        if not torch.equal(native, replay):
            raise RuntimeError('Full native probabilities differ from same-device single-event softmax replay')
        if expected is not None and (expected.dtype != native.dtype or
                not torch.equal(native.reshape(-1).cpu(), expected.reshape(-1))):
            raise RuntimeError('Full native probabilities differ from fixed sidecar')
        selected = torch.topk(native, 6, dim=-1, sorted=False).indices
        if not torch.equal(selected.sort().values, ids.sort().values):
            raise RuntimeError('Captured full probabilities do not explain native greedy Top-6')
        self.checks += 1
        self.details.append({'layer':layer, 'dtype':str(native.dtype), 'shape':[1,64],
            'device':str(native.device), 'softmax_equal':True,
            'sidecar_equal':True if expected is not None else None, 'native_top6_equal':True})
        return native

    def __exit__(self, *args):
        self.layer, self.outputs = None, []
        return self.mode.__exit__(*args)


class SerialMethodObserver:
    """Legal E0/E1/E2/E3 events on the unmodified backbone only."""
    def __init__(self, model, spec, modules, method, predictor, lease, *,
                 trigger='E0', timer=None, expected_trace=None,
                 expected_embeddings=None, expected_probabilities=None,
                 probability_capture=None, verify_inputs=False):
        import torch
        from .adapters import hidden_input, tensor_output
        self.torch, self.hidden_input, self.tensor_output = torch, hidden_input, tensor_output
        self.model, self.spec, self.modules = model, spec, modules
        self.method, self.trigger, self.stages = method, trigger, _method(method, trigger)
        if (method == 'pure') != (predictor is None):
            raise ValueError('Exactly pure must have no predictor')
        self.predictor, self.lease, self.timer = predictor, lease, timer
        self.expected_trace = expected_trace
        self.expected_embeddings, self.expected_probabilities = expected_embeddings, expected_probabilities
        self.probability_capture, self.verify_inputs = probability_capture, verify_inputs
        self.handles, self.phase, self.calls, self.step = [], None, 0, -1
        self.z, self.ready = {}, {}
        self.norm_done, self.gate_done, self.m_done = set(), set(), set()
        self.input_ids, self.current_input_ids = [], None
        self.prediction_count = self.target_count = self.embedding_checks = 0
        self.boundary_counts = {k:0 for k in ('E0','E1','E2','E3','E4')}
        self.smoke_checks = {k:0 for k in ('a','ffn','residual','logits','weights','ids')}
        self.prefill_start_ns = self.first_ready_ns = None
        self.prefill_start_event = self.prefill_end_event = None
        self._predicting = 0
        self._token_start = None
        self.availability_events = [] if expected_trace is not None else None

    def _audit_event(self, boundary, layer):
        if self.availability_events is None: return
        source = layer if boundary != 'E4' else layer-1
        self.availability_events.append({'decode_step':self.step,'boundary':boundary,
            'layer':layer,'target_layer':layer+1 if boundary != 'E4' else layer,
            'source_norm_ready':source in self.norm_done,
            'source_gate_ready':source in self.gate_done,
            'source_moe_ready':source in self.m_done,
            'norm_path':f'model.layers.{source}.post_attention_layernorm',
            'source_gate_path':f'model.layers.{source}.mlp.gate',
            'source_moe_path':f'model.layers.{source}.mlp'})

    def mark(self):
        event = self.torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def _active(self):
        return self.phase == 'decode' and not self._predicting

    def pre(self, module, args, kwargs):
        check_lease(self.lease)
        ids = kwargs.get('input_ids', args[0] if args else None)
        if not isinstance(ids, self.torch.Tensor) or ids.ndim != 2 or ids.shape[0] != 1:
            raise RuntimeError('Native batch-one token IDs required')
        if self.calls == 0:
            self.phase = 'prefill'
            self.prefill_start_ns, self.prefill_start_event = time.perf_counter_ns(), self.mark()
        else:
            if ids.shape[1] != 1:
                raise RuntimeError('Only single-token forwards after prefill are decode')
            if self.calls == 1:
                self.torch.cuda.current_stream().synchronize()
                self.first_ready_ns = time.perf_counter_ns()
            self.phase, self.step = 'decode', self.calls - 1
            self.z, self.ready = {}, {}
            self.norm_done, self.gate_done, self.m_done = set(), set(), set()
            self.current_input_ids = ids.detach()
            if self.verify_inputs:
                self.input_ids.append(ids.detach().clone().reshape(-1))
            if self.timer is not None:
                self.timer.begin_step(self.step)
            self._token_start = time.perf_counter_ns()
            if self.predictor is not None:
                self.predictor.begin_token(self.step)
        self.calls += 1

    def post(self, module, args, kwargs, output):
        if self.phase == 'prefill':
            self.prefill_end_event = self.mark()
        elif self._active():
            if self.ready or self.z:
                raise RuntimeError('Native token ended with unconsumed prediction boundaries')
            if self.predictor is not None:
                self.predictor.finish_token()
            if self.timer is not None:
                self.timer.token_wall[self.step] = (time.perf_counter_ns()-self._token_start)/1e6

    def verify(self, kind, layer, value):
        if self.expected_trace is None:
            return
        keys = {'a':'a', 'ffn':'ffn', 'residual':'router_residual',
                'logits':'router_logits', 'weights':'expert_weights', 'ids':'expert_ids'}
        i = layer-1 if kind in ('residual','logits','weights','ids') else layer
        expected = self.expected_trace[keys[kind]][self.step,i].reshape(-1)
        actual = value.detach().reshape(-1).cpu()
        if actual.dtype != expected.dtype or not self.torch.equal(actual,expected):
            raise RuntimeError(f'Native smoke trace differs: {kind}, step={self.step}, layer={layer}')
        self.smoke_checks[kind] += 1

    def _first(self, layer, z, source_norm=None):
        if layer in self.ready:
            raise RuntimeError('Duplicate first prediction')
        self._predicting += 1
        try:
            if source_norm is None:
                result = self.predictor.first(layer,z)
            else:
                result = self.predictor.first(layer,z,source_norm=source_norm)
            _cpu_ids(result)
        finally:
            self._predicting -= 1
        self.ready[layer] = 1
        self.prediction_count += 1

    def embedding(self, module, args, output):
        if not self._active():
            return
        value = self.tensor_output(output).detach()
        if self.expected_embeddings is not None:
            expected = self.expected_embeddings[self.step].reshape(-1)
            if value.dtype != expected.dtype or not self.torch.equal(value.reshape(-1).cpu(),expected):
                raise RuntimeError('Real input-token embedding differs from checkpoint sidecar')
            # The native output must also be the embedding of THIS consumed ID.
            looked_up = module.weight.index_select(0,self.current_input_ids.reshape(-1))
            if not self.torch.equal(value.reshape_as(looked_up),looked_up):
                raise RuntimeError('Input embedding does not correspond to the currently consumed token')
            self.embedding_checks += 1
        if self.predictor is not None and self.method == 'finemoe':
            self.predictor.observe_embedding(value)

    def attention(self, layer):
        def hook(module, args, output):
            if not self._active(): return
            value = self.tensor_output(output).detach()
            self.verify('a',layer,value)
            if self.predictor is not None and self.method in ('local_first','local_dual') and layer>=1:
                self.predictor.reveal('a',layer,value)
        return hook

    def norm_pre(self, layer):
        def hook(module, args, kwargs):
            if not self._active(): return
            z = self.hidden_input(args,kwargs).detach()
            self.verify('residual',layer,z)
            if layer == 26 or self.predictor is None: return
            target = layer+1
            if layer in self.norm_done or layer in self.gate_done or layer in self.m_done:
                raise RuntimeError('E0 already crossed source Norm, Gate, or MoE')
            self.z[target] = z
            self.boundary_counts['E0'] += 1
            self._audit_event('E0',layer)
            if self.trigger == 'E0': self._first(target,z)
        return hook

    def norm_post(self, layer):
        def hook(module, args, output):
            if not self._active(): return
            self.norm_done.add(layer)
            if layer <= 25 and self.predictor is not None:
                if layer in self.gate_done or layer in self.m_done:
                    raise RuntimeError('E1 crossed source Gate or MoE')
                self.boundary_counts['E1'] += 1
                self._audit_event('E1',layer)
                if self.trigger == 'E1':
                    self._first(layer+1,self.z[layer+1],self.tensor_output(output).detach())
        return hook

    def gate_pre(self, layer):
        def hook(module, args):
            if self._active() and self.probability_capture is not None:
                self.probability_capture.start(layer)
        return hook

    def gate(self, layer):
        def hook(module, args, output):
            if not self._active(): return
            if not isinstance(output,tuple) or len(output) != 3:
                raise RuntimeError('Native Gate no longer returns logits, weights, IDs')
            logits,weights,ids = output
            self.verify('logits',layer,logits)
            self.verify('weights',layer,weights)
            self.verify('ids',layer,ids)
            if self.probability_capture is not None:
                expected = None if self.expected_probabilities is None else self.expected_probabilities[self.step,layer-1]
                self.probability_capture.finish(logits,ids,expected=expected)
            if layer in self.gate_done:
                raise RuntimeError('Native Gate ran twice for one decode position')
            self.gate_done.add(layer)
            if self.predictor is not None:
                if layer in LAYERS:
                    if self.ready.pop(layer,None) != self.stages:
                        raise RuntimeError('Native target Gate reached before all required predictions returned')
                    self.target_count += 1
                    self.boundary_counts['E4'] += 1
                    self._audit_event('E4',layer)
                if self.method in ('finemoe','moe_infinity'):
                    # FineMoE's additional full softmax and D2H and Infinity's
                    # native-ID transfer are charged inside this maintenance.
                    self.predictor.observe_gate(layer,logits=logits,weights=weights,ids=ids)
                if layer <= 25:
                    if layer in self.m_done:
                        raise RuntimeError('E2 crossed source MoE completion')
                    self.boundary_counts['E2'] += 1
                    self._audit_event('E2',layer)
                    if self.trigger == 'E2': self._first(layer+1,self.z[layer+1])
        return hook

    def moe(self, layer):
        def hook(module, args, output):
            if not self._active(): return
            value = self.tensor_output(output).detach()
            self.verify('ffn',layer,value)
            self.m_done.add(layer)
            if self.predictor is not None and self.method in ('local_first','local_dual') and layer<=25:
                self.predictor.reveal('m',layer,value)
            if 1 <= layer <= 25 and self.predictor is not None:
                target = layer+1
                z = self.z.pop(target)
                self.boundary_counts['E3'] += 1
                self._audit_event('E3',layer)
                if self.ready.get(target) != 1:
                    raise RuntimeError('E3 preceded first-stage CPU-ready result')
                if self.stages == 2:
                    self._predicting += 1
                    try: _cpu_ids(self.predictor.correct(target,z,value))
                    finally: self._predicting -= 1
                    self.ready[target] = 2
                    self.prediction_count += 1
        return hook

    def __enter__(self):
        self.handles = [self.model.register_forward_pre_hook(self.pre,with_kwargs=True),
                        self.model.register_forward_hook(self.post,with_kwargs=True)]
        diagnostic = self.expected_trace is not None
        if self.method == 'pure' and not diagnostic and self.probability_capture is None:
            return self
        embedding = self.model.model.embed_tokens
        if self.method == 'finemoe' or self.expected_embeddings is not None:
            self.handles.append(embedding.register_forward_hook(self.embedding))
        for layer,(_,attn,mlp,norm) in self.modules.items():
            if diagnostic or self.method in ('local_first','local_dual'):
                self.handles.append(attn.register_forward_hook(self.attention(layer)))
                self.handles.append(mlp.register_forward_hook(self.moe(layer)))
            elif 1<=layer<=25 and self.predictor is not None:
                self.handles.append(mlp.register_forward_hook(self.moe(layer)))
            if layer >= 1:
                if diagnostic or self.predictor is not None:
                    self.handles.append(norm.register_forward_pre_hook(self.norm_pre(layer),with_kwargs=True))
                    if diagnostic or self.trigger=='E1':
                        self.handles.append(norm.register_forward_hook(self.norm_post(layer)))
                if self.probability_capture is not None:
                    self.handles.append(mlp.gate.register_forward_pre_hook(self.gate_pre(layer)))
                if diagnostic or self.probability_capture is not None or layer>=2 or self.method in ('finemoe','moe_infinity'):
                    self.handles.append(mlp.gate.register_forward_hook(self.gate(layer)))
        return self

    def __exit__(self,*unused):
        for handle in self.handles:
            handle.remove()
        self.handles = []


def run_trial(model, tokenizer, spec, modules, predictor, row, prompt, meta,
              method, lease, *, trigger='E0', maximum=65, timer=None,
              verify=False, probabilities=None, embeddings=None,
              probability_probe=False, native_timer=None, round_index=None,
              prediction_reference=None):
    """One real greedy request; all validation/writes follow text readiness."""
    import torch
    from .adapters import input_device, reset_request_state
    from .collector import generation_config
    from .local_cross_layer_request import _stop_reason, _text_sha
    timer = timer or LiveTimer()
    wrapped = None if predictor is None else TimedRequest(predictor,timer,prediction_reference)
    capture = FullProbabilityCapture() if probability_probe else None
    started = time.perf_counter_ns()
    ids = tokenizer.encode(prompt,add_special_tokens=True,truncation=False)
    tensor = torch.tensor([ids],dtype=torch.long,device=input_device(model))
    reset_request_state(model)
    torch.manual_seed(17)
    observer = SerialMethodObserver(model,spec,modules,method,wrapped,lease,
        trigger=trigger,timer=timer,expected_trace=row if verify else None,
        expected_embeddings=embeddings if verify else None,
        expected_probabilities=probabilities if verify else None,
        probability_capture=capture,verify_inputs=verify)
    with torch.inference_mode(), contextlib.ExitStack() as stack:
        if capture is not None: stack.enter_context(capture)
        stack.enter_context(observer)
        if native_timer is not None:
            native_timer.observer = observer
            stack.enter_context(native_timer)
        output = model.generate(input_ids=tensor,attention_mask=torch.ones_like(tensor),
                                generation_config=generation_config(model,maximum))
        generated = output.sequences[0,len(ids):].detach().cpu().tolist()
        torch.cuda.current_stream().synchronize()
        generation_end = time.perf_counter_ns()
    text = tokenizer.decode(generated,skip_special_tokens=True)
    finished = time.perf_counter_ns()
    if ids != row['input_ids'] or _text_sha(prompt) != row['text_sha256']:
        raise ValueError('Actual request text or encoded IDs differ from the fixed input')
    observed = torch.cat(observer.input_ids).cpu().tolist() if observer.input_ids else []
    if (generated != meta['generated_token_ids'][:maximum] or observer.calls != len(generated)
            or (verify and observed != generated[:-1])):
        raise RuntimeError('Generated tokens or consumed decode inputs differ from original trace')
    stop = _stop_reason(generated,model.generation_config.eos_token_id,maximum)
    if maximum == 65 and stop != meta['stop_reason']:
        raise RuntimeError('Natural EOS or stop reason differs from original trace')
    steps = len(generated)-1
    stages = _method(method,trigger)
    if observer.prediction_count != steps*25*stages or observer.target_count != (steps*25 if stages else 0):
        raise RuntimeError('Real prediction/target boundary coverage is incomplete')
    if verify:
        wanted = {k:steps*(27 if k in ('a','ffn') else 26) for k in observer.smoke_checks}
        if observer.smoke_checks != wanted:
            raise RuntimeError('Bitwise native branch/residual/router diagnostic is incomplete')
        if embeddings is not None and observer.embedding_checks != steps:
            raise RuntimeError('Actual consumed-token embedding checks are incomplete')
    if capture is not None and capture.checks != steps*26:
        raise RuntimeError('Full64 native probability capture is incomplete')
    if verify and stages and observer.boundary_counts != {k:steps*25 for k in observer.boundary_counts}:
        raise RuntimeError('E0/E1/E2/E3/E4 availability boundary coverage is incomplete')
    prefill = (observer.first_ready_ns-observer.prefill_start_ns)/1e6 if observer.first_ready_ns else None
    decode = (generation_end-observer.first_ready_ns)/1e6 if observer.first_ready_ns else None
    summary = {'request_id':row['id'],'method':method,'trigger':trigger,'round':round_index,
        'generated_token_ids':generated,'stop_reason':stop,'real_decode_forwards':steps,
        'prediction_calls':observer.prediction_count,'native_target_calls':observer.target_count,
        'prefill_first_token_ready_wall_ms':prefill,
        'prefill_gpu_ms':observer.prefill_start_event.elapsed_time(observer.prefill_end_event),
        'decode_wall_ms':decode,'decode_ms_per_token':decode/steps if decode is not None and steps else None,
        'request_wall_ms':(finished-started)/1e6,
        'input_prepare_wall_ms':(observer.prefill_start_ns-started)/1e6,
        'output_text_prepare_wall_ms':(finished-generation_end)/1e6,
        'output_text_sha256':_text_sha(text),'consumer':'cpu','execution':'serial',
        'timing_endpoint':'tokenization start to GPU complete and CPU text ready',
        'prediction_deadline_fraction':None,'prediction_deadline_reason':'serial blocking does not measure asynchronous readiness',
        'token_ids_equal':True,'stop_reason_equal':True,
        'bitwise_native_checks':observer.smoke_checks if verify else None,
        'embedding_checks':observer.embedding_checks if verify else None,
        'native_probability_checks':capture.checks if capture is not None else None,
        'native_probability_details':capture.details if capture is not None else None,
        'hook_boundary_counts':observer.boundary_counts if stages else None,
        'event_availability_audit':observer.availability_events,
        'prediction_reference_checks':wrapped.reference_checks if wrapped is not None else 0,
        'diagnostic_trial':bool(verify or native_timer is not None),
        'boundary_synchronization':'one current-stream wait before first decode, identical for all methods'}
    events,tokens = timer.rows(row['id'],method,trigger,steps,round_index)
    return summary,events,tokens


class NativeModuleTimer:
    """Independent real-forward microbenchmark, one nonoverlapping scope/run.

    Hooks synchronize only the separately measured diagnostic forward, never a
    main timing trial. Block measurements therefore use the real growing cache.
    """
    def __init__(self, modules, scope, *, layers=(2,14,26), steps=(0,31,63)):
        if scope not in ('gate','moe','block'):
            raise ValueError('Native scope must be gate, moe, or block')
        self.modules,self.scope,self.layers,self.steps = modules,scope,tuple(layers),frozenset(steps)
        self.observer,self.handles,self.current,self.rows = None,[],{},[]

    def _start(self, layer):
        def hook(module,args,kwargs):
            import torch
            if self.observer is None or not self.observer._active() or self.observer.step not in self.steps:
                return
            if layer in self.current: raise RuntimeError('Overlapping native microbenchmark')
            torch.cuda.current_stream().synchronize()
            started = time.perf_counter_ns()
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.current[layer] = started,event
        return hook

    def _end(self, layer):
        def hook(module,args,output):
            import torch
            if layer not in self.current:return
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            end.synchronize()
            finished = time.perf_counter_ns()
            started,event = self.current.pop(layer)
            wall = (finished-started)/1e6
            gpu = event.elapsed_time(end)
            self.rows.append({'decode_step':self.observer.step,'target_layer':layer,
                'scope':self.scope,'gpu_event_ms':gpu,'gpu_event_us':gpu*1000,
                'gpu_complete_wall_ms':wall,'gpu_complete_wall_us':wall*1000,
                'boundary':{'gate':'normalized Gate input to native scores, selection and weights',
                    'moe':'pre-MoE RMSNorm residual to complete routed+shared MoE output',
                    'block':'native decoder block input to block output with original cache'}[self.scope],
                'includes_rmsnorm':self.scope=='moe','consumer':'gpu-complete',
                'standalone_diagnostic':True,'cache':'original generation cache, no replay mutation'})
        return hook

    def __enter__(self):
        for layer in self.layers:
            block,_,mlp,norm = self.modules[layer]
            start_module,end_module = {'gate':(mlp.gate,mlp.gate),'moe':(norm,mlp),'block':(block,block)}[self.scope]
            self.handles.append(start_module.register_forward_pre_hook(self._start(layer),with_kwargs=True))
            self.handles.append(end_module.register_forward_hook(self._end(layer)))
        return self

    def __exit__(self,*unused):
        for handle in self.handles:handle.remove()
        self.handles=[]
        if not unused[0] and self.current:raise RuntimeError('Native microbenchmark missing exit event')


def _csv(path, rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    names=sorted({key for row in rows for key in row})
    temporary=path.with_name('.'+path.name+'.partial')
    with temporary.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=names);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list,tuple)) else v for k,v in row.items()})
        stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


def _rss():
    result={}
    for path,keys in (('/proc/self/status',('VmRSS','VmHWM')),('/proc/self/smaps_rollup',('Pss',))):
        for line in Path(path).read_text().splitlines():
            if any(line.startswith(key+':') for key in keys):
                result[line.split(':')[0]+'_bytes']=int(line.split()[1])*1024
    return result


def _records(manifest, method, root):
    """Load only the method's representations; do not clone 50 leave-one-out banks."""
    from safetensors import safe_open
    records=[]
    for item in manifest['traces']:
        meta=read_json(item['metadata_path'])
        record={'id':item['id'],'dataset':'gsm8k','document_group':item['document_group'],
            'n_decode':item['n_decode'],'prompt_length':meta['prompt_length'],
            'trace_sha256':item['trace_sha256'],'input_ids':meta['input_ids']}
        if method in ('local_first','local_dual','moe_infinity'):
            wanted=('a','ffn') if method.startswith('local') else ('expert_ids',)
            with safe_open(item['trace_path'],framework='pt',device='cpu') as handle:
                for name in wanted:record[name]=handle.get_tensor(name)
        if method=='finemoe':
            stem=hashlib.sha256(item['id'].encode()).hexdigest()[:24]
            receipt=read_json(root/'sidecars'/(stem+'.json'))
            if receipt.get('request_id')!=item['id'] or sha_file(receipt['path'])!=receipt['sha256']:
                raise ValueError('Method sidecar changed')
            with safe_open(receipt['path'],framework='pt',device='cpu') as handle:
                record['probabilities']=handle.get_tensor('probabilities')
                record['embeddings']=handle.get_tensor('embeddings')
        records.append(record)
    return records


def _load_diagnostic(item, prompt_row, root):
    from safetensors.torch import load_file
    row=dict(prompt_row,**load_file(item['trace_path'],device='cpu'))
    stem=hashlib.sha256(item['id'].encode()).hexdigest()[:24]
    receipt=read_json(root/'sidecars'/(stem+'.json'))
    extra=load_file(receipt['path'],device='cpu')
    return row,extra


def _trial_key(rid, method, trigger, round_index, mode):
    return hashlib.sha256(json.dumps([rid,method,trigger,round_index,mode],separators=(',',':')).encode()).hexdigest()[:24]


def _prediction_reference(root, rid, method, maximum=8):
    import gzip
    from .five_core_evaluation import _tensor_sha
    base=Path(root)/'evaluation'
    complete=read_json(base/'complete.json')
    if complete.get('passed') is not True:
        raise ValueError('Completed replay accuracy required before live equivalence')
    marker=base/method/'requests'/hashlib.sha256(rid.encode()).hexdigest()[:24]/'complete.json'
    wanted=complete['request_receipts'].get(str(marker.relative_to(base)))
    if wanted is None or sha_file(marker)!=wanted:
        raise ValueError('Live reference request is absent or changed')
    receipt=read_json(marker);events=marker.parent/'events.jsonl.gz'
    if receipt.get('passed') is not True or receipt.get('request_id')!=rid or sha_file(events)!=receipt.get('events_sha256'):
        raise ValueError('Live reference event identity differs')
    expected={}
    with gzip.open(events,'rt',encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row['decode_step']>=maximum:continue
            coordinate=(row['decode_step'],row['target_layer'],row['stage'])
            if row.get('method')!=method or row.get('request_id')!=rid or coordinate in expected:
                raise ValueError('Live reference coordinates differ')
            expected[coordinate]=row
    seen=set()
    def compare(step,layer,stage,result):
        key=(step,layer,stage)
        if key in seen or key not in expected:
            raise ValueError('Unexpected or duplicate live prediction reference coordinate')
        reference=expected[key]
        if (set(_cpu_ids(result))!=set(reference['predicted_experts'])
                or result.get('candidate')!=reference.get('candidate')
                or result.get('fallback_reason')!=reference.get('fallback_reason')
                or result.get('raw_candidates')!=reference.get('raw_candidates')
                or result.get('valid_candidates')!=reference.get('valid_candidates')):
            raise RuntimeError('Live prediction row, masks/counts, fallback or Top-6 differs from replay')
        if method.startswith('local') and _tensor_sha(result['state'])!=reference.get('predicted_state_sha256'):
            raise RuntimeError('Live BF16 local prediction residual differs from replay')
        seen.add(key)
    compare.expected=expected
    compare.seen=seen
    compare.events_sha256=sha_file(events)
    return compare


def _receipt(folder, identity):
    path=Path(folder)/'complete.json'
    if not path.exists():return None
    result=read_json(path)
    if result.get('passed') is not True or result.get('identity')!=identity:
        raise ValueError('Previously committed live trial has another identity')
    for name,wanted in result.get('outputs',{}).items():
        if Path(name).name!=name or sha_file(Path(folder)/name)!=wanted:
            raise ValueError('Previously committed live trial output changed')
    if not result.get('outputs'):raise ValueError('Live trial output inventory missing')
    return result


def run(job):
    """Run one admitted smoke/request/native-time/profile worker, with receipts.

    ``mode`` is smoke, validate, requests, native or original_times. Main requests use
    exactly the frozen five-request/three-round rotating order (135 trials).
    Loading/building per-method history is outside each request boundary and
    is explicitly recorded. Only one predictor/history representation is live.
    """
    import torch
    from safetensors.torch import load_file
    from .five_core_prepare import ROOT,REVISION,TIMING_IDS,budget
    from .five_core_protocol import verify
    from .five_core_methods import FiveCoreHistory
    from .history_capture_v2 import GateBank,validate_architecture,runtime_precision
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    from .history_live_b import _device_map
    check_lease(job.get('lease_path'))
    root=Path(job['output_dir']).resolve()
    config=verify()
    if (root!=ROOT.resolve() or job.get('model_key')!='deepseek' or job.get('revision')!=REVISION
            or job.get('seed')!=17 or job.get('rounds')!=3 or job.get('result_limit_bytes')!=24<<30
            or job.get('run_config_sha256')!=sha_file(root/'run_config.json')
            or job.get('source_manifest_sha256')!=sha_file(root/'source_manifest.json')
            or job.get('sidecars_sha256')!=sha_file(root/'sidecars.complete.json')):
        raise ValueError('Live worker scientific identity differs')
    mode=job['mode']
    if mode not in ('smoke','validate','requests','native','original_times'):
        raise ValueError('Unknown live worker mode')
    started=time.perf_counter_ns()
    manifest=read_json(root/'source_manifest.json')
    prompts={str(x['id']):x for x in (json.loads(line) for line in Path(manifest['prompt_path']).read_text().splitlines() if line.strip())}
    items={x['id']:x for x in manifest['traces']}
    if len(items)!=50 or any(rid not in prompts for rid in TIMING_IDS):
        raise ValueError('The original fifty requests and fixed five timing IDs are required')
    for item in items.values():
        check_lease(job['lease_path'])
        if (sha_file(item['metadata_path'])!=item['metadata_sha256']
                or sha_file(item['trace_path'])!=item['trace_sha256']):
            raise ValueError('Original native trace or metadata SHA differs')
        assemble_input(prompts[item['id']],item,read_json(item['metadata_path']))
    if mode!='smoke':
        smoke=read_json(root/'smoke'/'complete.json')
        if any(smoke.get(k) is not True for k in ('passed','probabilities_equal','embedding_equal',
                'tokens_equal','native_routes_equal','hook_boundaries_equal')):
            raise ValueError('A real full-probability and native-boundary smoke is required')
        if smoke.get('source_manifest_sha256')!=job['source_manifest_sha256'] or smoke.get('sidecars_sha256')!=job['sidecars_sha256']:
            raise ValueError('Smoke source identities differ')
    if mode=='requests':
        validation=read_json(root/'live_validation'/'complete.json')
        if (validation.get('passed') is not True or validation.get('prediction_events_equal') is not True
                or validation.get('source_manifest_sha256')!=job['source_manifest_sha256']
                or validation.get('run_config_sha256')!=job['run_config_sha256']):
            raise ValueError('Real two-request per-event validation required before main timing')
    base=(root/'smoke' if mode=='smoke' else root/'live_validation' if mode=='validate'
          else root/'timing'/('requests' if mode=='requests' else mode))
    base.mkdir(parents=True,exist_ok=True)
    identity=digest({k:v for k,v in job.items() if k!='lease_path'})
    if _receipt(base,identity):return read_json(base/'complete.json')
    budget(64<<20)
    load_start=time.perf_counter_ns()
    model,tokenizer,loading,proof=load_native(job)
    model_load=(time.perf_counter_ns()-load_start)/1e9
    if proof!=manifest['model_proof']:raise ValueError('Loaded native model proof differs')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    gate=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
    setup={'mode':mode,'identity':identity,'model_load_seconds':model_load,
        'actual_parameter_device_counts':_device_map(model),'runtime_precision':runtime_precision(),
        'cpu_threads':torch.get_num_threads(),'cpu_interop_threads':torch.get_num_interop_threads(),
        'source_manifest_sha256':job['source_manifest_sha256'],'sidecars_sha256':job['sidecars_sha256'],
        'run_config_sha256':job['run_config_sha256'],'model_proof':proof,
        'consumer':'cpu','execution':'serial','histories_loaded_one_method_at_a_time':True,
        'phases':[],'initial_memory':dict(_rss(),gpu_allocated=torch.cuda.memory_allocated(),
            gpu_reserved=torch.cuda.memory_reserved())}
    if mode=='smoke':
        design=[(rid,method,'E0',0) for rid in TIMING_IDS[:2] for method in METHODS]
        maximum=9
    elif mode=='validate':
        design=[(rid,method,'E0',0) for rid in TIMING_IDS[:2] for method in METHODS if method!='pure']
        maximum=9
    elif mode=='requests':
        design=[(x['request_id'],method,'E0',x['round']) for x in config['timing_order'] for method in x['methods']]
        maximum=65
        if len(design)!=135:raise ValueError('The frozen main request design must have 135 trials')
    elif mode=='original_times':
        design=[(rid,method,trigger,0) for rid in TIMING_IDS[:2] for method,trigger in SUPPLEMENTS]
        maximum=9
    else:
        design=[(rid,'pure','E0',r*3+s) for r in range(3) for rid in TIMING_IDS for s in range(3)]
        maximum=65
    summaries=[];all_events=[];all_tokens=[];micro_rows=[];commits={}
    # No map, count bank and local index coexist. Histories/indices are rebuilt
    # only on a method switch; their setup cost is recorded, never hidden.
    current_method=None;history=None;records=None;record=None;request=None;warm=set()
    for rid,method,trigger,round_index in design:
        check_lease(job['lease_path']);budget(8<<20)
        token=_trial_key(rid,method,trigger,round_index,mode);folder=base/'trials'/token
        trial_identity=digest({'identity':identity,'request_id':rid,'method':method,'trigger':trigger,'round':round_index})
        done=_receipt(folder,trial_identity)
        if done:
            summaries.append(read_json(folder/'request.json'))
            with (folder/'predictor_latency.csv').open() as f:all_events.extend(csv.DictReader(f))
            with (folder/'token_predictor_cost.csv').open() as f:all_tokens.extend(csv.DictReader(f))
            if (folder/'native_moe_latency.csv').exists():
                with (folder/'native_moe_latency.csv').open() as f:micro_rows.extend(csv.DictReader(f))
            commits[token]=sha_file(folder/'complete.json');continue
        switch=(method,trigger)
        if current_method!=switch:
            # A previous Local record also owns raw a/m. Release that loop
            # reference before building/sampling another method's history.
            record=None;request=None;history=None;records=None;gc.collect()
            before=time.perf_counter_ns()
            records=_records(manifest,method,root) if method!='pure' else []
            disk=(time.perf_counter_ns()-before)/1e9
            before=time.perf_counter_ns()
            history=FiveCoreHistory(records,gate,method,layers=LAYERS,capacity=64,
                lease_path=job['lease_path'],trigger=trigger) if method!='pure' else None
            if method in ('finemoe','moe_infinity'):
                # The method has consumed the raw loading inputs. Keep only
                # its one required representation, not a second source copy.
                for record in records:
                    for name in ('probabilities','embeddings','expert_ids'):record.pop(name,None)
            setup['phases'].append({'method':method,'trigger':trigger,'history_load_seconds':disk,
                'history_build_seconds':(time.perf_counter_ns()-before)/1e9,
                'history_representation':history.memory_manifest() if history is not None else None,'memory':dict(_rss(),
                    gpu_allocated=torch.cuda.memory_allocated(),gpu_reserved=torch.cuda.memory_reserved())})
            current_method=switch
        prompt=prompts[rid]['prompt'];meta=read_json(items[rid]['metadata_path'])
        row=assemble_input(prompts[rid],items[rid],meta)
        record=next((r for r in records or [] if r['id']==rid),row)
        if (method,trigger) not in warm and mode not in ('smoke','validate'):
            before=time.perf_counter_ns()
            request=history.for_request(record) if history is not None else None
            run_trial(model,tokenizer,spec,modules,request,row,prompt,meta,method,job['lease_path'],
                trigger=trigger,maximum=9)
            request=None
            setup['phases'].append({'method':method,'trigger':trigger,'warmup_decode':8,
                                   'warmup_seconds':(time.perf_counter_ns()-before)/1e9})
            warm.add((method,trigger))
        extra={}; diagnostic=mode=='smoke'
        if diagnostic:row,extra=_load_diagnostic(items[rid],row,root)
        construct=time.perf_counter_ns()
        request=history.for_request(record,audit=diagnostic) if history is not None else None
        construct_ms=(time.perf_counter_ns()-construct)/1e6
        native=NativeModuleTimer(modules,('gate','moe','block')[round_index%3]) if mode=='native' else None
        reference=_prediction_reference(root,rid,method) if mode=='validate' else None
        torch.cuda.reset_peak_memory_stats()
        summary,events,tokens=run_trial(model,tokenizer,spec,modules,request,row,prompt,meta,method,
            job['lease_path'],trigger=trigger,maximum=maximum,verify=diagnostic,
            probabilities=extra.get('probabilities'),embeddings=extra.get('embeddings'),
            probability_probe=diagnostic,native_timer=native,round_index=round_index,
            prediction_reference=reference)
        if reference is not None:
            if reference.seen!=set(reference.expected):
                raise RuntimeError('Live per-event verification did not cover its complete reference prefix')
            summary['prediction_reference_events_sha256']=reference.events_sha256
        summary['request_constructor_ms']=construct_ms
        summary['memory'] = dict(_rss(),gpu_allocated=torch.cuda.memory_allocated(),
            gpu_reserved=torch.cuda.memory_reserved(),gpu_peak_allocated=torch.cuda.max_memory_allocated(),
            gpu_peak_reserved=torch.cuda.max_memory_reserved())
        request=None;row=None;extra={};gc.collect()
        summary['memory_after_release']=dict(_rss(),gpu_allocated=torch.cuda.memory_allocated(),gpu_reserved=torch.cuda.memory_reserved())
        folder.mkdir(parents=True,exist_ok=True)
        atomic_json(folder/'request.json',summary);_csv(folder/'predictor_latency.csv',events);_csv(folder/'token_predictor_cost.csv',tokens)
        names=['request.json','predictor_latency.csv','token_predictor_cost.csv']
        if native is not None:
            rows=[dict(r,request_id=rid,method=method,round=round_index//3) for r in native.rows]
            if len(rows)!=9:raise RuntimeError('Native shallow/middle/deep × early/middle/late sampling incomplete')
            _csv(folder/'native_moe_latency.csv',rows);micro_rows.extend(rows);names.append('native_moe_latency.csv')
        complete={'passed':True,'identity':trial_identity,'request_id':rid,'method':method,
            'trigger':trigger,'round':round_index,'outputs':{n:sha_file(folder/n) for n in names},'completed_at':now()}
        check_lease(job['lease_path']);budget(8<<20);atomic_json(folder/'complete.json',complete)
        commits[token]=sha_file(folder/'complete.json');summaries.append(summary);all_events.extend(events);all_tokens.extend(tokens)
    names=['request_latency.csv','predictor_latency.csv','token_predictor_cost.csv','setup_and_memory.json']
    _csv(base/'request_latency.csv',summaries);_csv(base/'predictor_latency.csv',all_events);_csv(base/'token_predictor_cost.csv',all_tokens)
    if micro_rows:
        _csv(base/'native_moe_latency.csv',micro_rows);names.append('native_moe_latency.csv')
    setup['worker_wall_seconds']=(time.perf_counter_ns()-started)/1e9
    atomic_json(base/'setup_and_memory.json',setup)
    result={'passed':True,'identity':identity,'mode':mode,'trials':len(summaries),
        'request_count':len({x['request_id'] for x in summaries}),
        'source_manifest_sha256':job['source_manifest_sha256'],'sidecars_sha256':job['sidecars_sha256'],
        'run_config_sha256':job['run_config_sha256'],'trial_receipts':commits,
        'outputs':{name:sha_file(base/name) for name in names},'completed_at':now()}
    if mode=='smoke':
        if len(summaries)!=2*len(METHODS) or any(x['real_decode_forwards']!=8 for x in summaries):
            raise RuntimeError('Real-method smoke needs two requests × nine groups × eight actual decode steps')
        result.update(probabilities_equal=all(x['native_probability_checks']==8*26 for x in summaries),
            embedding_equal=all(x['embedding_checks']==8 for x in summaries),
            tokens_equal=all(x['token_ids_equal'] for x in summaries),
            native_routes_equal=all(x['bitwise_native_checks']=={k:8*(27 if k in ('a','ffn') else 26)
                for k in ('a','ffn','residual','logits','weights','ids')} for x in summaries),
            hook_boundaries_equal=all(x['hook_boundary_counts']=={k:8*25 for k in ('E0','E1','E2','E3','E4')}
                for x in summaries if x['method']!='pure'))
        if not all(result[k] for k in ('probabilities_equal','embedding_equal','tokens_equal','native_routes_equal','hook_boundaries_equal')):
            raise RuntimeError('Real-model smoke contract did not pass')
        availability={'schema':'five-core-real-event-availability-v1','passed':True,
            'source_manifest_sha256':job['source_manifest_sha256'],'sidecars_sha256':job['sidecars_sha256'],
            'probability_capture':'TorchDispatchMode intercepted actual aten._softmax in each original Gate; full64 bitwise vs same-device single-event replay and sidecar',
            'request_trials':[{'request_id':x['request_id'],'method':x['method'],
                'hook_boundary_counts':x['hook_boundary_counts'],'events':x['event_availability_audit'],
                'probability_details':x['native_probability_details']} for x in summaries],
            'diagnostic_only':True,'no_main_timing_claim':True}
        atomic_json(base/'event_availability_audit.json',availability)
        result['outputs']['event_availability_audit.json']=sha_file(base/'event_availability_audit.json')
    elif mode=='validate':
        if len(summaries)!=16 or any(x.get('prediction_reference_checks')!=8*25*(2 if x['method'] in DUAL else 1) for x in summaries):
            raise RuntimeError('Live per-event verification design is incomplete')
        result.update(prediction_events_equal=True,evaluation_complete_sha256=sha_file(root/'evaluation'/'complete.json'))
    check_lease(job['lease_path']);budget(8<<20);atomic_json(base/'complete.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',required=True)
    args=parser.parse_args()
    result=run(read_json(args.job))
    print(json.dumps({'passed':result['passed'],'mode':result['mode'],'trials':result['trials']}),flush=True)


if __name__=='__main__':main()
