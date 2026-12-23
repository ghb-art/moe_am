"""Architecture-aware cache preparation and native request integration.

The CLI only inspects a meta model and plans capacity. Actual device execution
is an API for the existing guarded worker, never an unguarded model launcher.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path

from .architecture_contracts import ArchitectureDescriptor, Capabilities, ExpertLayout, LayerSpec, ModelIdentity, TensorPart
from .expert_capacity import CapacityBudget, plan_capacity
from .multi_pool_engine import ExpertCacheEngine


def descriptor_from_dict(data):
    data = dict(data)
    identity = ModelIdentity(**data.pop('identity'))
    caps = dict(data.pop('capabilities'))
    for name in ('validation_receipts', 'limitations'):
        caps[name] = tuple(caps[name])
    layers = []
    for raw in data.pop('layers'):
        raw = dict(raw)
        layout = raw.get('expert_layout')
        if layout is not None:
            parts = tuple(TensorPart(**dict(part, shape=tuple(part['shape']))) for part in layout['parts'])
            raw['expert_layout'] = ExpertLayout(parts, layout['execution_abi'])
        layers.append(LayerSpec(**raw))
    return ArchitectureDescriptor(identity=identity, layers=tuple(layers),
                                  capabilities=Capabilities(**caps), **data)


class CacheRuntime:
    def __init__(self, model, adapter, descriptor, plan, engine, backend):
        self.model, self.adapter, self.descriptor = model, adapter, descriptor
        self.plan, self.engine, self.backend = plan, engine, backend

    @contextmanager
    def request(self, request_id, *, drain_predictor, policy='cold'):
        if not callable(drain_predictor):
            raise TypeError('A callable external drain proof is required before request start')
        session = self.engine.begin_request(request_id, policy=policy)
        proof_state = [None]
        def drain_once():
            if proof_state[0] is True:
                return True
            if proof_state[0] is False:
                raise RuntimeError('External drain failed previously; do not retry a non-idempotent callback')
            proof_state[0] = False
            if drain_predictor() is not True:
                return False
            proof_state[0] = True
            return True
        try:
            with self.adapter.install_dispatch(self.model, self.engine, self.descriptor):
                yield session
            session.finish(drain_predictor=drain_once)
        except BaseException as error:
            if not session.retired:
                try:
                    session.abort(drain_predictor=drain_once)
                except BaseException as cleanup:
                    error.add_note('Cache request teardown unknown; discard worker: ' + repr(cleanup))
            raise

    def close(self):
        self.engine.close()
        self.backend.close()

    def audit(self):
        return {'descriptor': self.descriptor.as_dict(), 'capacity': self.plan.to_dict(),
                'engine': self.engine.audit(), 'backend': getattr(self.backend, 'storage_receipt', None),
                'gpu_equivalence_validated': False,
                'validation_receipts': self.descriptor.capabilities.validation_receipts}


def prepare_runtime(model, identity, budget, backend, *, registry=None, explicit_slots=None):
    if registry is None:
        from .model_adapters import builtin_registry
        registry = builtin_registry()
    adapter = registry.pick(model, identity)
    descriptor = adapter.describe(model, identity=identity)
    if descriptor.identity != identity:
        raise ValueError('Adapter changed the audited model identity')
    if not descriptor.capabilities.lru:
        raise ValueError('This architecture has no implemented native LRU adapter')
    plan = plan_capacity(descriptor, budget, explicit_slots=explicit_slots)
    resources = {}
    engine = None
    try:
        backend.prepare_model(model, descriptor, plan, adapter)
        layouts = {layer.expert_layout.pool_key: layer.expert_layout for layer in descriptor.moe_layers}
        for pool in plan.pools:
            resources[pool.pool_key] = backend.allocate_pool(layouts[pool.pool_key], pool)
        engine = ExpertCacheEngine(descriptor, resources, plan=plan)
        engine.bind_model(model)
        return CacheRuntime(model, adapter, descriptor, plan, engine, backend)
    except BaseException as error:
        # No request was submitted. A failing backend must drain its own partial
        # allocation before declaring close success, otherwise discard worker.
        try:
            if engine is not None:
                engine.close()
            backend.close()
        except BaseException as cleanup:
            error.add_note('Backend setup teardown unknown; discard worker: ' + repr(cleanup))
        raise


def inspect_local(model_path, revision):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    from .model_adapters import default_adapters
    from .architecture_registry import AdapterRegistry
    path = Path(model_path).resolve()
    cuda_before = torch.cuda.is_initialized()
    config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    candidates = [(name, adapter) for name, adapter in default_adapters()
                  if adapter.profile.model_type == config.model_type]
    if len(candidates) != 1:
        raise ValueError('No unique source-pinned adapter for this local configuration')
    # The pinned library otherwise chooses its grouped/fused experts default.
    # This adapter explicitly supports the original eager expert operation.
    config._experts_implementation = 'eager'
    with torch.device('meta'):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=False,
            dtype=torch.bfloat16, attn_implementation='eager').eval()
    if any(value.device.type != 'meta' for value in model.parameters()):
        raise RuntimeError('Metadata inspection unexpectedly materialized model weights')
    adapter = candidates[0][1]
    identity = adapter.identity(model, revision=revision)
    registry = AdapterRegistry()
    registry.register(candidates[0][0], adapter)
    descriptor = registry.describe(model, identity)
    return {'descriptor': descriptor.as_dict(), 'scope': 'meta-only shape/source inspection',
            'weights_loaded': False, 'weights_sha256_verified': False,
            'inspection_runtime': {'attention': 'eager', 'experts': 'eager', 'dtype': 'bfloat16'},
            'gpu_initialized': torch.cuda.is_initialized(),
            'gpu_context_created': torch.cuda.is_initialized() and not cuda_before}


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    inspect = commands.add_parser('inspect')
    inspect.add_argument('--model-path', required=True)
    inspect.add_argument('--revision', required=True)
    inspect.add_argument('--output', required=True)
    plan = commands.add_parser('plan')
    plan.add_argument('--descriptor', required=True)
    plan.add_argument('--budget', required=True)
    plan.add_argument('--slots', help='JSON mapping of every pool fingerprint to slot count')
    plan.add_argument('--output', required=True)
    commands.add_parser('status')
    args = parser.parse_args()
    if args.command == 'inspect':
        output = inspect_local(args.model_path, args.revision)
    elif args.command == 'plan':
        raw = json.loads(Path(args.descriptor).read_text())
        descriptor = descriptor_from_dict(raw.get('descriptor', raw))
        budget = CapacityBudget(**json.loads(Path(args.budget).read_text()))
        slots = json.loads(Path(args.slots).read_text()) if args.slots else None
        output = plan_capacity(descriptor, budget, explicit_slots=slots).to_dict()
    else:
        from .model_adapters import default_adapters
        from .torch_slot_backend import PRIOR_GPU_BARRIER
        print(json.dumps({'adapters': [name for name, _ in default_adapters()],
            'prior_gpu_barrier_present': PRIOR_GPU_BARRIER.exists() or PRIOR_GPU_BARRIER.is_symlink(),
            'actual_model_execution_launched': False, 'cross_model_gpu_validated': False}))
        return
    path = Path(args.output)
    if path.exists() or path.is_symlink():
        raise FileExistsError('Preserve existing architecture/planning output: ' + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
