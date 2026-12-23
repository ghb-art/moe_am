"""Pinned master expert weights and directly timed H2D transport.

The caller must run only inside the admitted 13 GB worker, preserve the
original model revision and discard the worker after any partial pin failure.
No model, GPU context or allocation is created when this module is imported.
"""
from __future__ import annotations

import time

from .expert_cache_runtime import TorchExpertTransfer, _key


def pin_routed_parameters(model, layout, *, observe=lambda: None):
    """Replace each audited CPU expert parameter with one pinned CPU copy.

    The source model and layout own the original references. Both registrations
    are replaced before the next parameter is pinned so no full second model is
    retained.  Inspection must be repeated/validated by the enclosing assembly.
    """
    import torch
    from .deepseek_13gb_assembly_v2 import _get_state, _set_state
    if not callable(observe) or getattr(model, 'training', True):
        raise ValueError('Eval model and resource observer are required')
    groups = [g for g in layout['groups'] if g['routed']]
    if len(groups) != 52 or len(layout['experts']) != 26:
        raise ValueError('Expected two routed parameter tensors per MoE layer')
    pinned_bytes = 0
    receipts = []
    for group in groups:
        observe()
        source = group['value']
        if (group['kind'] != 'parameter' or len(group['names']) != 1
                or source.device.type != 'cpu' or source.dtype != torch.bfloat16
                or not source.is_contiguous() or source.is_pinned()):
            raise ValueError('Expected one ordinary CPU BF16 expert parameter')
        name = group['names'][0]
        owner_name, _, part = name.rpartition('.')
        owner = model.get_submodule(owner_name)
        layer = int(owner_name.split('.')[2])
        if (part not in ('gate_up_proj', 'down_proj') or layout['experts'][layer][part] is not source
                or _get_state(model, name, 'parameter') is not source):
            raise ValueError('Expert parameter or layout changed before pinning')
        pinned = source.detach().pin_memory()
        if (not pinned.is_pinned() or pinned.dtype != source.dtype or pinned.shape != source.shape
                or pinned.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()):
            raise RuntimeError('Expected distinct pinned master storage')
        replacement = torch.nn.Parameter(pinned, requires_grad=source.requires_grad)
        _set_state(model, name, 'parameter', replacement, expected=source)
        group['value'] = replacement
        layout['experts'][layer][part] = replacement
        if owner._parameters[part] is not replacement:
            raise RuntimeError('Pinned parameter registration failed')
        size = replacement.numel() * replacement.element_size()
        pinned_bytes += size
        receipts.append({'layer': layer, 'part': part, 'bytes': size})
        del source, pinned, replacement
        observe()
    if pinned_bytes != 26 * 64 * 17_301_504:
        raise ValueError('Pinned expert payload size differs')
    return {'pinned_expert_bytes': pinned_bytes, 'parameters': receipts,
            'retained_pageable_expert_copy': False}


class TimedTransferToken:
    def __init__(self, inner, start, end, record):
        self.inner, self.start, self.end, self.record = inner, start, end, record
        self.finished = False

    def query(self):
        return self.end.query()

    def synchronize(self):
        self.end.synchronize()
        self.inner.synchronize()
        if not self.finished:
            self.record['gpu_stream_ms'] = float(self.start.elapsed_time(self.end))
            self.record['observed_complete_ns'] = time.perf_counter_ns()
            self.finished = True


class DirectPinnedTransfer(TorchExpertTransfer):
    """Direct pinned source, one bounded speculative copy, shared H2D stream."""

    def __init__(self, lookup, stream, *, metadata=lambda: {}):
        super().__init__(lookup, stream)
        if not callable(metadata):
            raise TypeError('Transfer metadata must be callable')
        self.metadata = metadata
        self.prefetch_token = None
        self.records = []
        self.closed = False

    def _submit(self, slot, key, kind):
        import torch
        if self.closed:
            raise RuntimeError('Transfer is closed')
        key = _key(key)
        record = {'layer': key[0], 'expert': key[1], 'kind': kind,
                  'submit_ns': time.perf_counter_ns(), 'gpu_stream_ms': None}
        extra = self.metadata()
        if not isinstance(extra, dict) or set(extra) & set(record):
            raise ValueError('Invalid transfer metadata')
        record.update(extra)
        with torch.cuda.stream(self.stream):
            start = torch.cuda.Event(enable_timing=True)
            start.record(self.stream)
            inner = super().start(slot, key)
            end = torch.cuda.Event(enable_timing=True)
            end.record(self.stream)
        token = TimedTransferToken(inner, start, end, record)
        self.records.append((record, token))
        return token

    def start(self, slot, key):
        return self._submit(slot, key, 'demand')

    def try_start(self, slot, key):
        if self.prefetch_token is not None and not self.prefetch_token.query():
            return None
        token = self._submit(slot, key, 'prefetch')
        self.prefetch_token = token
        return token

    def close(self):
        if self.closed:
            raise RuntimeError('Transfer already closed')
        self.stream.synchronize()
        for _, token in self.records:
            token.synchronize()
        self.closed = True

    def abort(self):
        try:
            super().abort()
        finally:
            self.closed = True
