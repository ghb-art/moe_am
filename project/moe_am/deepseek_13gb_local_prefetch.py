"""Research-only LocalFirst prefetch observer for the bounded expert cache.

Nothing starts a model or a CUDA context at import.  The caller must already
have completed the guarded native-cache smoke, pinned all artifacts, installed
the process GPU budget and constructed ``LocalRequest`` and ``ExpertSlotCache``
on this same owner thread.  This adapter never substitutes predicted IDs for
the model's native Gate output.  Its measurements are not a throughput claim.
"""
from __future__ import annotations

import threading
import time
import hashlib


def verify_gatebank_against_native(model, bank, *, observe=lambda: None):
    """Bitwise audit the separate on-device prediction modules before use.

    This is setup/diagnostic work, never part of the steady-state timer.
    No weights are moved to another device for the comparison; CPU bytes are
    used only to preserve a checksum receipt after the GPU bitwise equality.
    """
    import torch
    if not callable(observe) or len(model.model.layers) != 27:
        raise ValueError('Expected the fixed model and resource observer')
    signatures = {}
    for layer in range(2, 27):
        observe()
        original = model.model.layers[layer]
        norm, gate = bank.layers[layer]
        actual_norm, actual_gate = original.post_attention_layernorm, original.mlp.gate
        if (norm is actual_norm or gate is actual_gate or type(norm) is not type(actual_norm)
                or type(gate) is not type(actual_gate)):
            raise ValueError('Predictor must use separate native-class Norm/Gate objects')
        if getattr(norm, 'variance_epsilon', None) != getattr(actual_norm, 'variance_epsilon', None):
            raise ValueError('Prediction/native Norm epsilon differs')
        for field in ('top_k', 'num_experts', 'hidden_dim', 'routed_scaling_factor',
                      'topk_method', 'num_group', 'topk_group'):
            if not hasattr(gate, field) or getattr(gate, field) != getattr(actual_gate, field, None):
                raise ValueError('Prediction/native Gate setting differs: ' + field)
        checksums = {}
        for name, left, right, shape in (('norm', norm.weight, actual_norm.weight, (2048,)),
                                         ('gate', gate.weight, actual_gate.weight, (64, 2048))):
            if (left.dtype != torch.bfloat16 or right.dtype != torch.bfloat16
                    or left.device.type != 'cuda' or left.device != right.device
                    or tuple(left.shape) != shape or tuple(right.shape) != shape
                    or not torch.equal(left.detach().view(torch.int16), right.detach().view(torch.int16))):
                raise ValueError('Prediction/native weight mismatch: ' + name)
            checksums[name] = hashlib.sha256(left.detach().view(torch.int16).cpu().numpy().tobytes()).hexdigest()
        signatures[str(layer)] = {'norm_sha256': checksums['norm'], 'gate_sha256': checksums['gate'],
                                  'epsilon': float(norm.variance_epsilon), 'device': str(norm.weight.device)}
    observe()
    return {'passed': True, 'target_layers': 25, 'weights_bitwise_equal': True, 'layers': signatures}


class LocalFirstPrefetch:
    """One owner, real decode only, strict online frequency publication."""
    def __init__(self, predictor, cache, *, limit, observe=lambda: None, check_prediction=None):
        if type(limit) is not int or limit not in (0, 1, 2, 3):
            raise ValueError('Prefetch limit must be 0, 1, 2 or 3')
        if limit and predictor is None:
            raise ValueError('A LocalRequest is required for predicted prefetch')
        if not callable(observe) or (check_prediction is not None and not callable(check_prediction)):
            raise TypeError('Admission observer must be callable')
        self.predictor, self.cache, self.limit, self.observe = predictor, cache, limit, observe
        self.check_prediction = check_prediction
        self.owner = threading.get_ident()
        self.step = None; self.next_step = 0
        self.counts = {layer: [0]*64 for layer in range(2, 27)}
        self.pending = {}; self.events = {}; self.handles = []

    def _owner(self):
        if threading.get_ident() != self.owner:
            raise RuntimeError('Prediction and cache must stay on the cache owner thread')
        self.observe()
        self.cache._check()

    @staticmethod
    def _ids(value):
        if hasattr(value, 'detach'):
            value = value.detach().reshape(-1).cpu().tolist()
        if (not isinstance(value, (list, tuple)) or len(value) != 6
                or any(type(x) is not int or not 0 <= x < 64 for x in value)
                or len(set(value)) != 6):
            raise ValueError('A native unique six-expert selection is required')
        return list(value)

    def begin_decode(self, step):
        self._owner()
        if self.step is not None or type(step) is not int or step != self.next_step:
            raise ValueError('Decode tokens must begin consecutively')
        self.step = step; self.pending = {}; self.events = {}
        if self.limit:
            self.predictor.begin_token(step)

    def attention(self, layer, value):
        if self.step is not None and self.limit and 1 <= layer <= 26:
            self._owner(); self.predictor.reveal('a', layer, value)

    def moe(self, layer, value):
        if self.step is not None and self.limit and 0 <= layer <= 25:
            self._owner(); self.predictor.reveal('m', layer, value)

    def first(self, target, z):
        if self.step is None or not self.limit:
            return None
        self._owner()
        if target not in self.counts or target in self.events:
            raise ValueError('Unexpected or duplicate prediction layer')
        start = time.perf_counter_ns()
        result = self.predictor.first(target, z)
        if self.check_prediction is not None:
            self.check_prediction(self.step, target, 'first', result)
        self.predictor.discard(target)
        ids = self._ids(result['ids'])
        predicted_ns = time.perf_counter_ns()
        # Native TopK is sorted=False.  Its list order has no rank meaning.
        # Frequency counts include only tokens committed before this one.
        ranked = sorted(ids, key=lambda expert: (-self.counts[target][expert], expert))
        nonresident = [expert for expert in ranked if (target, expert) not in self.cache._by_key]
        choices = nonresident[:self.limit]
        actions = []
        for expert in choices:
            self._owner()
            started = self.cache.prefetch((target, expert))
            actions.append({'expert': expert, 'started': bool(started),
                            'status': 'started_not_proven_complete' if started else 'skipped'})
        event = {'step': self.step, 'layer': target, 'predicted_ids': ids,
                 'candidate': result.get('candidate'), 'fallback_reason': result.get('fallback_reason'),
                 'prediction_origin': 'direct_fallback' if result.get('fallback_reason') else 'local_history',
                 'ranked_by_past_frequency': ranked, 'chosen_nonresident': choices,
                 # A key in the map can still have a copy in flight.  It must
                 # not be described as a completed cache hit.
                 'already_present_or_inflight': [x for x in ranked if x not in nonresident],
                 'actions': actions, 'prediction_cpu_ready_ns': predicted_ns-start,
                 'prefetch_submission_ns': time.perf_counter_ns()-predicted_ns}
        self.events[target] = event
        return event

    def native_gate(self, layer, ids):
        if self.step is None or layer not in self.counts:
            return
        self._owner()
        if layer in self.pending:
            raise ValueError('Native Gate ran twice for one token')
        ids = self._ids(ids)
        if self.limit:
            if layer not in self.events:
                raise ValueError('Target native Gate ran before LocalFirst')
            self.events[layer]['native_ids'] = ids
            self.events[layer]['predicted_overlap'] = len(set(ids) & set(self.events[layer]['predicted_ids']))
        self.pending[layer] = ids

    def finish_decode(self):
        self._owner()
        expected = set(self.counts)
        if self.step is None or set(self.pending) != expected or (self.limit and set(self.events) != expected):
            raise RuntimeError('Incomplete target Gate/prediction coverage')
        if self.limit:
            self.predictor.finish_token()
        # Publish current-token routing only after the complete decode forward.
        for layer, experts in self.pending.items():
            for expert in experts:
                self.counts[layer][expert] += 1
        result = [self.events[layer] for layer in sorted(self.events)]
        self.step = None; self.pending = {}; self.events = {}; self.next_step += 1
        return result

    def attach(self, model):
        """Attach reviewed hooks to an actual model; caller brackets decode.

        The LocalRequest GateBank must use separate Norm/Gate module objects;
        otherwise prediction would recursively trigger the native hooks.
        """
        from .adapters import hidden_input, tensor_output
        self._owner()
        layers = model.model.layers
        if len(layers) != 27 or self.handles:
            raise ValueError('Expected an uninstrumented 27-layer text model')
        if self.limit:
            for layer in range(2, 27):
                norm, gate = self.predictor.bank.gate.layers[layer]
                if norm is layers[layer].post_attention_layernorm or gate is layers[layer].mlp.gate:
                    raise ValueError('Prediction GateBank must not be the hooked native modules')
        try:
            for layer, block in enumerate(layers):
                if self.limit and 1 <= layer <= 26:
                    def attention(_mod, _args, out, _l=layer): self.attention(_l, tensor_output(out).detach())
                    self.handles.append(block.self_attn.register_forward_hook(attention))
                if self.limit and 0 <= layer <= 25:
                    def moe(_mod, _args, out, _l=layer): self.moe(_l, tensor_output(out).detach())
                    self.handles.append(block.mlp.register_forward_hook(moe))
                if self.limit and 1 <= layer <= 25:
                    def pre(_mod, args, kwargs, _l=layer): self.first(_l+1, hidden_input(args, kwargs).detach())
                    self.handles.append(block.post_attention_layernorm.register_forward_pre_hook(pre, with_kwargs=True))
                if layer >= 2:
                    def gate(_mod, _args, out, _l=layer):
                        if not isinstance(out, tuple) or len(out) != 3:
                            raise ValueError('Native Gate output signature changed')
                        self.native_gate(_l, out[2])
                    self.handles.append(block.mlp.gate.register_forward_hook(gate))
        except BaseException:
            self.detach()
            raise
        return self

    def detach(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
