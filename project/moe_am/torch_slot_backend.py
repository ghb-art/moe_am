"""Explicit Torch allocation/transfer backend for admitted single-device runs.

Import is device-free. CUDA use requires an external live admission proof and
observer; this module neither starts a GPU service nor replaces the site guard.
CPU execution exists for native synthetic correctness tests, not GPU timing.
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

from .multi_pool_engine import PoolResources


PRIOR_GPU_BARRIER = Path('/opt/moe/data/execution/deepseek_local_prefetch_13g_v1/gpu_inflight_or_unknown.json')


class _Complete:
    def query(self): return True
    def synchronize(self): return None


class _CPUTransfer:
    def __init__(self, lookup): self.lookup, self.closed = lookup, False
    def start(self, slot, key):
        if self.closed:
            raise RuntimeError('CPU expert transport is closed')
        sources = self.lookup(key)
        if len(sources) != len(slot):
            raise ValueError('Expert tensor count changed')
        for source, target in zip(sources, slot):
            if source.device.type != 'cpu' or target.device.type != 'cpu':
                raise ValueError('CPU transport requires CPU tensors')
            if source.shape != target.shape or source.dtype != target.dtype:
                raise ValueError('Expert shape or precision changed')
            target.copy_(source)
        return _Complete()
    def close(self): self.closed, self.lookup = True, None
    def abort(self): self.close()


def _parameter_groups(model, descriptor):
    routed = tuple(layer.experts_path + '.' for layer in descriptor.moe_layers)
    groups = {}
    for kind, values in (('parameter', model.named_parameters(remove_duplicate=False)),
                         ('buffer', model.named_buffers(remove_duplicate=False))):
        for name, value in values:
            if value.device.type == 'meta':
                raise ValueError('Metadata-only models cannot execute cached experts')
            storage = value.untyped_storage()
            marker = str(value.device), storage.data_ptr()
            group = groups.setdefault(marker, {'value': value, 'names': [], 'kind': kind,
                                               'routed': name.startswith(routed)})
            if group['value'] is not value or group['kind'] != kind or group['routed'] != name.startswith(routed):
                raise ValueError('Unsupported parameter views or routed/non-routed storage aliases')
            group['names'].append(name)
    return tuple(groups.values())


def inspect_storage(model, descriptor):
    groups = _parameter_groups(model, descriptor)
    return {'fixed_nonrouted_bytes': sum(g['value'].untyped_storage().nbytes() for g in groups if not g['routed']),
        'routed_payload_bytes': sum(g['value'].untyped_storage().nbytes() for g in groups if g['routed']),
        'cpu_pageable_payload_bytes': sum(g['value'].untyped_storage().nbytes() for g in groups
            if g['value'].device.type == 'cpu' and not g['value'].is_pinned()),
        'cpu_pinned_payload_bytes': sum(g['value'].untyped_storage().nbytes() for g in groups
            if g['value'].device.type == 'cpu' and g['value'].is_pinned()),
        'scope': 'unique tensor storage payload; allocator reservation is additional'}


class _PoolFactory:
    def __init__(self, backend, lookup, staging, stream):
        self.device, self.lookup, self.staging, self.stream = backend.device, lookup, staging, stream
    def __call__(self, request_id):
        if self.lookup is None:
            raise RuntimeError('Expert pool transport factory is closed')
        if self.device == 'cpu':
            return _CPUTransfer(self.lookup)
        from .expert_cache_runtime import TorchBoundedPinnedTransfer
        return TorchBoundedPinnedTransfer(self.lookup, self.stream, self.staging)
    def close(self):
        if self.stream is not None:
            self.stream.synchronize()
        self.lookup = self.staging = self.stream = None


class TorchSlotBackend:
    def __init__(self, device='cpu', *, observe=None, admission=None, staging_slots=1):
        if device != 'cpu' and not (isinstance(device, str) and device.startswith('cuda:')
                                     and device[5:].isdigit()):
            raise ValueError('Only explicit CPU or single CUDA device backends are implemented')
        if type(staging_slots) is not int or staging_slots < 1:
            raise ValueError('Positive bounded staging capacity is required')
        if device != 'cpu' and (not callable(observe) or not callable(admission)):
            raise ValueError('CUDA requires the existing live admission proof and memory observer')
        self.device, self.observe, self.admission = device, observe, admission
        self.staging_slots, self.factories = staging_slots, []
        self.storage_receipt = self.lookup = None

    def _check(self):
        if self.device != 'cpu':
            if PRIOR_GPU_BARRIER.is_symlink() or PRIOR_GPU_BARRIER.exists():
                raise RuntimeError('Unresolved prior GPU ownership barrier prohibits CUDA allocation')
            if self.admission() is not True:
                raise RuntimeError('Platform GPU admission revoked or unknown')
            self.observe()

    def _admit_storage(self, receipt, plan):
        cpu_slots = plan.cache_payload_bytes if self.device == 'cpu' else 0
        if receipt['fixed_nonrouted_bytes'] > plan.budget.fixed_nonrouted_bytes:
            raise ValueError('Actual fixed model storage exceeds declared GPU reserve')
        if (receipt['cpu_pageable_payload_bytes'] + cpu_slots > plan.budget.cpu_pageable_bytes
                or receipt['cpu_pinned_payload_bytes'] > plan.budget.cpu_pinned_reserved_bytes):
            raise ValueError('CPU masters and CPU execution slots exceed declared CPU reserves')
        return cpu_slots

    def prepare_model(self, model, descriptor, plan, adapter):
        import torch
        self._check()
        groups = _parameter_groups(model, descriptor)
        receipt = inspect_storage(model, descriptor)
        cpu_slots = self._admit_storage(receipt, plan)
        if any(group['routed'] and group['value'].device.type != 'cpu' for group in groups):
            raise ValueError('Routed expert masters must remain on CPU')
        staging_estimate = 0
        if self.device != 'cpu':
            layouts = {layer.expert_layout.pool_key: layer.expert_layout for layer in descriptor.moe_layers}
            staging_estimate = self.staging_slots * sum(
                1 << (part.payload_bytes - 1).bit_length()
                for layout in layouts.values() for part in layout.parts)
            if receipt['cpu_pinned_payload_bytes'] + staging_estimate > plan.budget.cpu_pinned_reserved_bytes:
                raise ValueError('Bounded pinned staging plus masters exceeds declared pinned reservation')
        with torch.inference_mode():
            for group in groups:
                value = group['value']
                if group['routed'] or str(value.device) == self.device:
                    continue
                if value.device.type != 'cpu':
                    raise ValueError('Unexpected existing non-routed device placement')
                self._check()
                moved = value.to(device=self.device)
                replacement = (torch.nn.Parameter(moved, requires_grad=value.requires_grad)
                               if group['kind'] == 'parameter' else moved)
                for name in group['names']:
                    prefix, _, member = name.rpartition('.')
                    parent = model.get_submodule(prefix) if prefix else model
                    mapping = parent._parameters if group['kind'] == 'parameter' else parent._buffers
                    if mapping[member] is not value:
                        raise RuntimeError('Model parameter ownership changed during placement')
                    mapping[member] = replacement
                group['value'] = None
                del value, moved, replacement
                self._check()
        self.lookup = (adapter.source_lookup(model, descriptor) if hasattr(adapter, 'source_lookup') else
                       partial(adapter.expert_sources, model, descriptor=descriptor))
        self.storage_receipt = dict(receipt, backend=self.device,
            cpu_execution_slot_payload_bytes=cpu_slots,
            pinned_staging_reservation_estimate_bytes=staging_estimate,
            staging_estimate_scope='conservative power-of-two part reservation, not measured host allocator peak')

    def allocate_pool(self, layout, pool_plan):
        import torch
        if self.lookup is None or pool_plan.slot_bytes != layout.payload_bytes:
            raise RuntimeError('Prepare the inspected model and capacity plan before allocation')
        self._check()
        slots, staging = [], []
        with torch.inference_mode():
            for _ in range(pool_plan.slots):
                parts = []
                for part in layout.parts:
                    self._check()
                    parts.append(torch.empty(part.shape, dtype=getattr(torch, part.dtype), device=self.device))
                slots.append(tuple(parts))
            if self.device != 'cpu':
                for _ in range(self.staging_slots):
                    staging.append(tuple(torch.empty(part.shape, dtype=getattr(torch, part.dtype),
                        device='cpu', pin_memory=True) for part in layout.parts))
                stream = torch.cuda.Stream(device=self.device)
            else:
                stream = None
        factory = _PoolFactory(self, self.lookup, tuple(staging), stream)
        self.factories.append(factory)
        self._check()
        return PoolResources(tuple(slots), factory, factory.close, pool_plan.payload_bytes)

    def close(self):
        for factory in self.factories:
            if factory.lookup is not None:
                factory.close()
        self.factories.clear()
        closer = getattr(self.lookup, 'close', None)
        if closer is not None:
            closer()
        self.lookup = None
