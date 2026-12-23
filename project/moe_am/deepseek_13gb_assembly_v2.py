"""Research-only DeepSeek BF16 expert-cache assembly primitives.

Import and CPU inspection never initialize CUDA or load a model.  The caller
must use the existing site/GPU-priority guard, provide an admitted device, and
explicitly call the CUDA functions.  No code here is installed in production.

For this pinned Transformers implementation, routed experts are two packed
3-D parameters per MoE layer.  A safe assembly must load *everything* on CPU,
keep those packed experts there, migrate only non-routed state, preallocate
bounded expert slots, and only then install a temporary instance-level forward.
Neither Accelerate's weight-placement ``max_memory`` nor NVML polling is a
hard instantaneous bound on all GPU memory.  A conservative allocator cap,
external/context reserve, fixed pools and per-process telemetry are required.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import importlib.metadata
import math
import os
from pathlib import Path
import re
import types


MAX_GPU_PROCESS_BYTES = 13_000_000_000
EXPERT_PARAMETER = re.compile(r'^model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$')
MODEL_REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
NATIVE_SOURCE_SHA256 = '6d0689ec7fe1953718825f6911ae781b107606eb4da46e72d027f43738e3431f'
ALLOCATOR_HEADROOM_BYTES = 1 << 20


@dataclass(frozen=True)
class AllocatorReceipt:
    """Process-local evidence of setting (not universally enforcing) a cap."""
    device: str
    process_id: int
    physical_bytes: int
    fraction: float
    allocator_limit_bytes: int
    total_process_target_bytes: int
    external_context_reserve_bytes: int
    plan_identity: int
    requested_fraction: float
    stored_limit_bytes: int
    torch_git_commit: str
    allocator_backend: str
    hard_process_limit: bool = False


@dataclass(frozen=True)
class NonRoutedMoveReceipt:
    process_id: int
    device: str
    layout_identity: int
    unique_groups: int
    fixed_nonrouted_bytes: int
    cpu_expert_layers: int


def _check_cpu_construction_preconditions(torch_module, *, plan, allocator_receipt):
    """Refuse CUDA defaults or an absent pre-existing allocator cap."""
    if (not isinstance(plan, MemoryPlan) or not isinstance(allocator_receipt, AllocatorReceipt)
            or allocator_receipt.process_id != os.getpid()
            or allocator_receipt.plan_identity != id(plan)
            or allocator_receipt.total_process_target_bytes != plan.total_gpu_limit
            or allocator_receipt.allocator_limit_bytes != plan.allocator_limit):
        raise ValueError('A process-local allocator cap must be installed before model loading')
    default = torch_module.get_default_device()
    if getattr(default, 'type', None) != 'cpu':
        raise RuntimeError('Default device must already be CPU before model construction')
    device = torch_module.device(allocator_receipt.device)
    if device.type != 'cuda' or device.index is None:
        raise ValueError('Allocator receipt must identify a specific CUDA device')
    _check_live_allocator(torch_module, device, plan, allocator_receipt)
    if torch_module.cuda.memory_allocated(device) or torch_module.cuda.memory_reserved(device):
        raise RuntimeError('CUDA allocator must be empty before CPU model loading')
    return device


def _check_asset_proof(proof, directory):
    """Bind the official verifier result to this exact local checkpoint."""
    directory = Path(directory).resolve()
    if (not isinstance(proof, dict) or proof.get('repo') != 'deepseek-ai/DeepSeek-V2-Lite'
            or proof.get('revision') != MODEL_REVISION
            or Path(proof.get('receipt_path', '')).resolve() != directory/'.moe_am_verified.json'):
        raise ValueError('Official receipt is not bound to this checkpoint and revision')


def load_fixed_deepseek_cpu(model_path, *, revision, plan, allocator_receipt):
    """Load the fixed original BF16 checkpoint entirely on CPU, offline.

    Uses the existing official checkpoint/SHA receipt verifier, explicitly
    bound to this path and pinned revision both before and after loading.
    The caller must first set the GPU allocator cap using conservative
    checkpoint-header estimates.  It must also protect host memory and terminate
    the experiment worker on failures.  A CUDA context may already exist for
    the cap; the model and tokenizer are constructed in a verified CPU context.
    """
    import torch
    device = _check_cpu_construction_preconditions(torch, plan=plan, allocator_receipt=allocator_receipt)
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers.models.deepseek_v2.modeling_deepseek_v2 as native
    from .joint_collector import verify_official_assets
    if (revision != MODEL_REVISION or torch.__version__ != '2.11.0+cu130'
            or transformers.__version__ != '5.14.1'
            or importlib.metadata.version('transformers') != '5.14.1'):
        raise ValueError('Pinned model/runtime and asset verifier are required')
    directory = Path(model_path).resolve(strict=True)
    if not directory.is_dir():
        raise ValueError('A real local checkpoint directory is required')
    asset_job = {'model_key': 'deepseek', 'revision': revision, 'model_path': str(directory)}
    path = Path(native.__file__)
    if hashlib.sha256(path.read_bytes()).hexdigest() != NATIVE_SOURCE_SHA256:
        raise RuntimeError('Installed DeepSeek source is not the audited implementation')
    before = verify_official_assets(asset_job)
    _check_asset_proof(before, directory)
    # Deliberately omit device_map and do not call model.to(cuda).  The explicit
    # CPU context constrains ordinary PyTorch default-device allocations.
    with torch.device('cpu'):
        model, loading = AutoModelForCausalLM.from_pretrained(
            str(directory), dtype=torch.bfloat16, attn_implementation='eager',
            experts_implementation='eager', local_files_only=True, output_loading_info=True)
    after = verify_official_assets(asset_job)
    if after != before:
        raise RuntimeError('Checkpoint asset identity changed during CPU load')
    unexpected = [key for key in loading.get('unexpected_keys', [])
                  if not (key.startswith('mtp.') or '.mtp.' in key)]
    if (loading.get('missing_keys') or unexpected or loading.get('mismatched_keys')
            or loading.get('error_msgs') or getattr(model, 'is_quantized', False)):
        raise ValueError('Fixed unquantized checkpoint did not load exactly')
    model.eval()
    if (getattr(model.config, '_attn_implementation', None) != 'eager'
            or getattr(model.config, '_experts_implementation', None) != 'eager'
            or type(model) is not native.DeepseekV2ForCausalLM
            or getattr(model.config, 'n_routed_experts', None) != 64
            or getattr(model.config, 'num_experts_per_tok', None) != 6
            or getattr(model.config, 'first_k_dense_replace', None) != 1):
        raise ValueError('Pinned eager attention and experts are mandatory')
    layout = inspect_cpu_model(model)
    for mlp, module, gate, shared, *_ in layout['module_invariants'].values():
        if (type(mlp) is not native.DeepseekV2Moe or type(module) is not native.DeepseekV2Experts
                or type(gate) is not native.DeepseekV2TopkRouter or type(shared) is not native.DeepseekV2MLP):
            raise ValueError('Native MoE/Gate/shared module class differs')
    with torch.device('cpu'):
        tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True)
    _check_cpu_construction_preconditions(torch, plan=plan, allocator_receipt=allocator_receipt)
    return model, tokenizer, layout, {'revision': revision, 'native_source_sha256': NATIVE_SOURCE_SHA256,
                                       'asset_identity': before, 'resolved_model_path': str(directory),
                                       'allocator_cap_preceded_load': True,
                                       'torch_default_device': 'cpu', 'load_device_context': 'cpu',
                                       'all_state_on_cpu': True,
                                       'nonrouted_bytes': layout['fixed_nonrouted_bytes'],
                                       'per_expert_bytes': layout['per_expert_bytes']}


@dataclass(frozen=True)
class MemoryPlan:
    """Conservative payload and reserve accounting in bytes, not a GPU limit.

    ``external_context_reserve`` covers CUDA context and all expected GPU
    allocations outside PyTorch's allocator, including measurement overhead.
    ``kv_reserve`` and ``workspace_reserve`` cover future model use; predictor
    allocations are a separate explicit reserve.  Pinned CPU staging is
    bounded separately and is not counted as GPU device memory.
    """
    fixed_nonrouted_bytes: int
    per_expert_bytes: int
    expert_slots: int
    pinned_staging_slots: int
    external_context_reserve: int
    kv_reserve: int
    workspace_reserve: int
    prediction_reserve: int
    allocator_slack: int
    total_gpu_limit: int = MAX_GPU_PROCESS_BYTES

    def __post_init__(self):
        values = vars(self)
        if any(type(x) is not int or x < 0 for x in values.values()):
            raise ValueError('Memory plan must use nonnegative integer bytes/counts')
        if (not 0 < self.total_gpu_limit <= MAX_GPU_PROCESS_BYTES or
                not self.fixed_nonrouted_bytes or not self.per_expert_bytes or
                not self.expert_slots or not self.pinned_staging_slots or
                not self.external_context_reserve or not self.kv_reserve or not self.workspace_reserve or
                not self.prediction_reserve or
                not self.allocator_slack):
            raise ValueError('Required positive capacity/reserves are missing')
        if self.planned_allocator_bytes > self.allocator_limit:
            raise ValueError('Planned allocator allocations and reserves exceed the 13 GB budget')

    @property
    def allocator_limit(self):
        return self.total_gpu_limit - self.external_context_reserve

    @property
    def cache_payload_bytes(self):
        return self.per_expert_bytes * self.expert_slots

    @property
    def pinned_staging_payload_bytes(self):
        return self.per_expert_bytes * self.pinned_staging_slots

    @property
    def planned_allocator_bytes(self):
        return (self.fixed_nonrouted_bytes + self.cache_payload_bytes + self.kv_reserve
                + self.workspace_reserve + self.prediction_reserve + self.allocator_slack)

    def allocator_fraction(self, physical_device_bytes):
        if type(physical_device_bytes) is not int or physical_device_bytes <= 0:
            raise ValueError('Device total must be a positive byte count')
        if self.allocator_limit > physical_device_bytes:
            raise ValueError('Planned allocator limit exceeds physical GPU capacity')
        # Round toward zero so floating-point conversion never enlarges a cap.
        return math.nextafter(self.allocator_limit / physical_device_bytes, 0.0)


def is_routed_expert_parameter(name):
    """Classify packed routed weights; shared experts remain non-routed."""
    if not isinstance(name, str):
        raise TypeError('Parameter name must be a string')
    return EXPERT_PARAMETER.fullmatch(name) is not None


def _storage_key(value):
    storage = value.untyped_storage()
    device = str(value.device)
    return device, int(storage.data_ptr()), int(storage.nbytes())


def inspect_cpu_model(model, *, layer_count=27, first_moe_layer=1, num_experts=64,
                      hidden_size=2048, intermediate_size=1408):
    """Audit an already-loaded CPU model without constructing a CUDA context.

    Refuses unrecognised expert tensors, views shared across distinct tensor
    objects, parameter/buffer aliasing, existing Accelerate hooks or already
    installed instance forwards.  These strict restrictions avoid silently
    changing tied-weight semantics or triggering automatic whole-layer moves.
    """
    if getattr(model, 'training', True):
        raise ValueError('Model must be in eval mode before assembly')
    layers = getattr(getattr(model, 'model', None), 'layers', None)
    if layers is None or len(layers) != layer_count:
        raise ValueError('Physical decoder layer count differs')
    if any(getattr(mod, '_hf_hook', None) is not None for mod in model.modules()):
        raise ValueError('Accelerate hooks are unsupported for expert-slot assembly')
    named = []
    for kind, values in (('parameter', model.named_parameters(remove_duplicate=False)),
                         ('buffer', model.named_buffers(remove_duplicate=False))):
        for name, value in values:
            if getattr(getattr(value, 'device', None), 'type', None) != 'cpu':
                raise ValueError('Every parameter/buffer must initially be on CPU')
            if '.mlp.experts.' in name and not is_routed_expert_parameter(name):
                raise ValueError('Unexpected routed-expert state: ' + name)
            if kind == 'buffer' and is_routed_expert_parameter(name):
                raise ValueError('Packed routed weights must be parameters')
            named.append((kind, name, value))
    if not named:
        raise ValueError('Model has no inspectable state')
    grouped, experts = {}, {}
    for kind, name, value in named:
        storage = _storage_key(value)
        entry = grouped.setdefault(storage, {'value': value, 'kind': kind, 'names': [],
                                              'routed': is_routed_expert_parameter(name)})
        if entry['value'] is not value or entry['kind'] != kind or entry['routed'] != is_routed_expert_parameter(name):
            raise ValueError('Unsupported cross-tensor, parameter/buffer or expert alias')
        entry['names'].append(name)
        match = EXPERT_PARAMETER.fullmatch(name)
        if match:
            if kind != 'parameter' or str(value.dtype) != 'torch.bfloat16':
                raise ValueError('Routed expert parameters must remain original BF16')
            layer, part = int(match.group(1)), match.group(2)
            if part in experts.setdefault(layer, {}):
                raise ValueError('Duplicate expert weight')
            experts[layer][part] = value
    # Reject potentially overlapping sub-storages even when their base pointer
    # and nbytes are not identical; aliases are preserved only for the exact
    # same object.  Empty storages carry no payload and are ignored here.
    ranges = sorted((key[0], key[1], key[1]+key[2]) for key in grouped if key[2])
    for previous, current in zip(ranges, ranges[1:]):
        if previous[0] == current[0] and current[1] < previous[2]:
            raise ValueError('Overlapping distinct tensor storage is unsupported')
    expected = set(range(first_moe_layer, layer_count))
    if set(experts) != expected:
        raise ValueError('Routed expert layer coverage differs')
    per_expert_bytes = None
    module_invariants = {}
    for layer in sorted(expected):
        parts = experts[layer]
        if set(parts) != {'gate_up_proj', 'down_proj'}:
            raise ValueError('Missing packed routed expert tensors')
        gate, down = parts['gate_up_proj'], parts['down_proj']
        if (tuple(gate.shape) != (num_experts, 2*intermediate_size, hidden_size)
                or tuple(down.shape) != (num_experts, hidden_size, intermediate_size)
                or not gate.is_contiguous() or not down.is_contiguous()):
            raise ValueError('Packed routed expert geometry differs')
        mlp = layers[layer].mlp
        module, gate_module, shared_module = mlp.experts, mlp.gate, mlp.shared_experts
        if any('forward' in vars(item) for item in (mlp, module, gate_module, shared_module)):
            raise ValueError('An existing MoE, expert, Gate or shared forward override is unsupported')
        if (getattr(module, 'gate_up_proj', None) is not gate or
                getattr(module, 'down_proj', None) is not down):
            raise ValueError('Packed expert registration differs from actual module')
        module_invariants[layer] = (mlp, module, gate_module, shared_module,
                                    getattr(type(mlp), 'forward', None),
                                    getattr(type(module), 'forward', None),
                                    getattr(type(gate_module), 'forward', None),
                                    getattr(type(shared_module), 'forward', None))
        size = (gate.numel() // num_experts * gate.element_size()
                + down.numel() // num_experts * down.element_size())
        if per_expert_bytes is None:
            per_expert_bytes = size
        elif size != per_expert_bytes:
            raise ValueError('Nonuniform expert slots need a different allocator')
    fixed = sum(storage[2] for storage, entry in grouped.items() if not entry['routed'])
    return {'groups': list(grouped.values()), 'experts': experts, 'module_invariants': module_invariants,
            'fixed_nonrouted_bytes': fixed, 'per_expert_bytes': per_expert_bytes,
            'layer_count': layer_count, 'first_moe_layer': first_moe_layer,
            'num_experts': num_experts, 'hidden_size': hidden_size,
            'intermediate_size': intermediate_size}


def _native_cap_values(total, limit, margin=ALLOCATOR_HEADROOM_BYTES):
    if (type(total) is not int or type(limit) is not int or type(margin) is not int
            or not 0 < margin < limit < total):
        raise ValueError('Invalid native allocator cap/headroom')
    requested = math.nextafter((limit-margin)/total, 0.0)
    # Pinned native CUDA allocator uses size_t(double * totalGlobalMem).
    stored = int(requested * float(total))
    expected = stored / float(total)
    exact_reported = Fraction.from_float(expected) * total
    reported_ceiling = -(-exact_reported.numerator // exact_reported.denominator)
    if not 0 < stored <= limit-margin or reported_ceiling > limit:
        raise ValueError('Calculated native allocator cap is not conservative')
    return requested, stored, expected, reported_ceiling


def configure_allocator_cap(torch_module, device, plan, *, admitted, expected_torch_git):
    """Set PyTorch's cap before model/slot GPU allocation in this process.

    The caller's guard/admission must already be active and must continue to
    run.  This does not cap CUDA context, non-PyTorch allocations, other
    processes, or instantaneous NVML usage.  A separate process-usage observer
    must fail closed and enforce a conservative external/context reserve.
    """
    if (admitted is not True or not isinstance(plan, MemoryPlan)
            or not isinstance(expected_torch_git, str)
            or re.fullmatch('[0-9a-f]{40}', expected_torch_git) is None):
        raise ValueError('Fresh GPU admission and a validated plan are required')
    device = torch_module.device(device)
    if device.type != 'cuda' or device.index is None:
        raise ValueError('A specific admitted CUDA device is required')
    cuda = torch_module.cuda
    if (getattr(getattr(torch_module, 'version', None), 'git_version', None) != expected_torch_git
            or cuda.get_allocator_backend() != 'native'):
        raise RuntimeError('Audited Torch git commit and native allocator backend are required')
    # The parent can initialize a CUDA context for telemetry; it cannot have
    # already allocated a model or any CUDA tensor via this allocator.
    if cuda.memory_allocated(device) or cuda.memory_reserved(device):
        raise RuntimeError('Allocator must be empty before setting the cap')
    total = int(cuda.get_device_properties(device).total_memory)
    fraction, stored, expected, _ = _native_cap_values(total, plan.allocator_limit,
                                                         ALLOCATOR_HEADROOM_BYTES)
    if plan.planned_allocator_bytes > stored:
        raise ValueError('Allocator headroom leaves less than planned model budget')
    cuda.set_per_process_memory_fraction(fraction, device=device)
    getter = getattr(cuda, 'get_per_process_memory_fraction', None)
    if not callable(getter):
        raise RuntimeError('Set allocator cap cannot be independently verified')
    observed = float(getter(device=device))
    if not math.isfinite(observed) or observed != expected:
        raise RuntimeError('Set allocator cap cannot be independently verified')
    if cuda.memory_allocated(device) or cuda.memory_reserved(device):
        raise RuntimeError('Unexpected allocator use while configuring the cap')
    return AllocatorReceipt(str(device), os.getpid(), total, expected, plan.allocator_limit,
        plan.total_gpu_limit, plan.external_context_reserve, id(plan), fraction, stored,
        expected_torch_git, 'native')


def _get_state(model, name, kind):
    prefix, _, field = name.rpartition('.')
    owner = model.get_submodule(prefix) if prefix else model
    mapping = owner._parameters if kind == 'parameter' else owner._buffers
    if field not in mapping:
        raise RuntimeError('Model registration changed during state transfer: ' + name)
    return mapping[field]


def _set_state(model, name, kind, value, *, expected):
    prefix, _, field = name.rpartition('.')
    owner = model.get_submodule(prefix) if prefix else model
    mapping = owner._parameters if kind == 'parameter' else owner._buffers
    if field not in mapping or mapping[field] is not expected:
        raise RuntimeError('Model state changed since CPU inspection: ' + name)
    mapping[field] = value


def _check_live_allocator(torch_module, device, plan, receipt):
    """Detect changed PyTorch caps; cannot inspect non-PyTorch GPU allocators."""
    cuda = torch_module.cuda
    getter = getattr(cuda, 'get_per_process_memory_fraction', None)
    if (not callable(getter) or not math.isfinite(receipt.fraction) or not 0 < receipt.fraction <= 1
            or getattr(getattr(torch_module, 'version', None), 'git_version', None) != receipt.torch_git_commit
            or cuda.get_allocator_backend() != receipt.allocator_backend or receipt.allocator_backend != 'native'):
        raise RuntimeError('Per-process PyTorch allocator cap is absent or enlarged')
    observed = float(getter(device=device))
    if not math.isfinite(observed) or observed != receipt.fraction:
        raise RuntimeError('Per-process PyTorch allocator cap is absent or enlarged')
    allocated = int(cuda.memory_allocated(device))
    reserved = int(cuda.memory_reserved(device))
    if allocated < 0 or reserved < allocated or reserved > receipt.stored_limit_bytes:
        raise RuntimeError('Observed PyTorch allocator use exceeds the planned limit')


def move_nonrouted_to_cuda(model, layout, device, *, plan, allocator_receipt, observe):
    """Move only audited non-routed state; preserve exact tied object aliases.

    ``observe`` must be a fresh, fail-closed process GPU-budget observer invoked
    before and after each transfer; it must raise on missing/stale state or a
    violated 13 GB envelope.  The function does not call ``model.to(cuda)``.
    On failure the partially migrated model must be discarded by the caller.
    """
    import torch
    if (not isinstance(plan, MemoryPlan) or not isinstance(allocator_receipt, AllocatorReceipt)
            or allocator_receipt.process_id != os.getpid()
            or allocator_receipt.plan_identity != id(plan)
            or allocator_receipt.total_process_target_bytes != plan.total_gpu_limit
            or allocator_receipt.allocator_limit_bytes != plan.allocator_limit
            or not callable(observe)):
        raise ValueError('Validated plan, allocator cap and live observer are mandatory')
    device = torch.device(device)
    if device.type != 'cuda' or str(device) != allocator_receipt.device:
        raise ValueError('Destination differs from the admitted CUDA device')
    if (layout['fixed_nonrouted_bytes'] > plan.fixed_nonrouted_bytes or
            layout['per_expert_bytes'] != plan.per_expert_bytes):
        raise ValueError('CPU model layout exceeds the pre-load budget')
    _check_live_allocator(torch, device, plan, allocator_receipt)
    moved = 0
    for group in layout['groups']:
        if group['routed']:
            continue
        source = group['value']
        if source.device.type != 'cpu':
            raise ValueError('Model state changed after CPU inspection')
        observe(); _check_live_allocator(torch, device, plan, allocator_receipt)
        transferred = source.detach().to(device=device, non_blocking=False)
        value = (torch.nn.Parameter(transferred, requires_grad=source.requires_grad)
                 if group['kind'] == 'parameter' else transferred)
        for name in group['names']:
            _set_state(model, name, group['kind'], value, expected=source)
        moved += 1
        _check_live_allocator(torch, device, plan, allocator_receipt); observe()
    # Packed expert values must remain original CPU tensors, unmodified.
    for layer, parts in layout['experts'].items():
        for part, value in parts.items():
            current = model.get_submodule(f'model.layers.{layer}.mlp.experts')._parameters[part]
            if current is not value or current.device.type != 'cpu':
                raise RuntimeError('CPU expert master changed during assembly')
    return NonRoutedMoveReceipt(os.getpid(), str(device), id(layout), moved,
                               layout['fixed_nonrouted_bytes'], len(layout['experts']))


def allocate_expert_cache(model, layout, device, *, plan, allocator_receipt, move_receipt, observe):
    """Allocate fixed BF16 GPU slots and a bounded pinned CPU staging pool.

    Only call after allocator-cap setup and CPU model inspection.  No bulk model
    pinning is performed.  This is not a proof that GPU process memory stays
    under 13 GB during unobserved transients; caller must retain a conservative
    reserve and an independent, fail-closed process-memory observer.
    """
    import torch
    from .deepseek_expert_cache_adapter import HostPackedExperts
    from .expert_cache_runtime import ExpertSlotCache, TorchBoundedPinnedTransfer
    device = torch.device(device)
    if (not isinstance(plan, MemoryPlan) or not isinstance(allocator_receipt, AllocatorReceipt)
            or allocator_receipt.process_id != os.getpid()
            or allocator_receipt.plan_identity != id(plan)
            or allocator_receipt.device != str(device) or device.type != 'cuda'
            or allocator_receipt.total_process_target_bytes != plan.total_gpu_limit
            or allocator_receipt.allocator_limit_bytes != plan.allocator_limit
            or not isinstance(move_receipt, NonRoutedMoveReceipt)
            or move_receipt.process_id != os.getpid() or move_receipt.device != str(device)
            or move_receipt.layout_identity != id(layout)
            or move_receipt.fixed_nonrouted_bytes != layout['fixed_nonrouted_bytes']
            or not callable(observe)):
        raise ValueError('Validated device, cap, plan and live observer are required')
    if (layout['fixed_nonrouted_bytes'] > plan.fixed_nonrouted_bytes or
            layout['per_expert_bytes'] != plan.per_expert_bytes):
        raise ValueError('Plan does not match inspected model weights')
    _check_live_allocator(torch, device, plan, allocator_receipt)
    # Refuse stale model mutation and verify both placement and tied aliases.
    for group in layout['groups']:
        values = [_get_state(model, name, group['kind']) for name in group['names']]
        if (not values or any(value is not values[0] for value in values)
                or (group['routed'] and (values[0] is not group['value'] or values[0].device.type != 'cpu'))
                or (not group['routed'] and values[0].device != device)):
            raise RuntimeError('Routed CPU or tied non-routed CUDA placement changed')
    # Detached CPU views share the original BF16 storage without introducing
    # per-prefetch autograd graphs on a separate predictor/actor thread.
    host = HostPackedExperts({layer: (parts['gate_up_proj'].detach(), parts['down_proj'].detach())
                              for layer, parts in layout['experts'].items()})
    first_layer = min(layout['experts'])
    examples = host((first_layer, 0))
    slots, staging = [], []
    try:
        with torch.inference_mode():
            for _ in range(plan.expert_slots):
                values = []
                for example in examples:
                    observe(); _check_live_allocator(torch, device, plan, allocator_receipt)
                    values.append(torch.empty(tuple(example.shape), dtype=example.dtype, device=device))
                    _check_live_allocator(torch, device, plan, allocator_receipt); observe()
                slots.append(tuple(values))
            for _ in range(plan.pinned_staging_slots):
                # This is a bounded host pinned allocation, not a second pinned
                # copy of all 29+ GiB model weights.
                staging.append(tuple(torch.empty(tuple(example.shape), dtype=example.dtype,
                                                 device='cpu', pin_memory=True)
                                     for example in examples))
            _check_live_allocator(torch, device, plan, allocator_receipt); observe()
            stream = torch.cuda.Stream(device=device)
            transfer = TorchBoundedPinnedTransfer(host, stream, staging)
            cache = ExpertSlotCache(slots, slot_bytes=plan.per_expert_bytes,
                                    cache_budget_bytes=plan.cache_payload_bytes, transport=transfer)
            observe()
        return cache, {'gpu_slot_count': plan.expert_slots,
                       'gpu_slot_payload_bytes': cache.payload_bytes,
                       'pinned_staging_slot_count': plan.pinned_staging_slots,
                       'pinned_staging_payload_bytes': transfer.pinned_payload_bytes,
                       'hard_process_limit': False}
    except BaseException:
        # Caller must discard this worker if device allocation or the observer
        # fails; reserved allocator memory/context need not be immediately freed.
        slots.clear()
        staging.clear()
        raise


class CachedExpertForwardContext:
    """Temporarily replace instance expert dispatch, preserving Gate/shared MLP.

    The bound runner sees only the *actual* Gate outputs already passed by the
    original MoE.  It cannot safely be used across threads or concurrent model
    forwards: the underlying cache has a single owner.  Cleanup synchronizes
    all cache fences and copies.  If drain or method-integrity checking fails,
    the model remains poisoned and its wrappers retain cache/source references.
    """
    def __init__(self, model, cache, *, layout, first_moe_layer=1, layer_count=27, runner=None):
        if runner is None:
            from .deepseek_expert_cache_adapter import cached_experts_forward
            runner = cached_experts_forward
        if not callable(runner) or first_moe_layer < 1 or layer_count <= first_moe_layer:
            raise ValueError('Invalid cached expert runner or physical layer range')
        self.model, self.cache, self.runner, self.layout = model, cache, runner, layout
        self.layers = tuple(range(first_moe_layer, layer_count))
        self.patched = []
        self.bound_by_layer = {}
        self.entered = False

    def _check_layer(self, layer, module):
        blocks = self.model.model.layers
        mlp, original, gate, shared, mlp_forward, expert_forward, gate_forward, shared_forward = self.layout['module_invariants'][layer]
        if (blocks[layer].mlp is not mlp or module is not original or mlp.experts is not original
                or mlp.gate is not gate or mlp.shared_experts is not shared
                or getattr(type(mlp), 'forward', None) is not mlp_forward
                or getattr(type(module), 'forward', None) is not expert_forward
                or getattr(type(gate), 'forward', None) is not gate_forward
                or getattr(type(shared), 'forward', None) is not shared_forward
                or any('forward' in vars(item) for item in (mlp, gate, shared))
                or vars(module).get('forward') is not self.bound_by_layer.get(layer)):
            raise RuntimeError('Native MoE, Gate, shared branch or cached expert binding changed')

    def __enter__(self):
        if self.entered or getattr(self.model, '_expert_cache_poisoned', False):
            raise RuntimeError('Cached expert context cannot be reused')
        blocks = self.model.model.layers
        if len(blocks) <= max(self.layers):
            raise ValueError('Model does not contain all target layers')
        invariants = self.layout.get('module_invariants') if isinstance(self.layout, dict) else None
        if not isinstance(invariants, dict) or set(invariants) != set(self.layers):
            raise ValueError('Expert installation requires the matching inspected CPU layout')
        modules = [(layer, blocks[layer].mlp.experts) for layer in self.layers]
        for layer, module in modules:
            mlp, original, gate, shared, mlp_forward, expert_forward, gate_forward, shared_forward = invariants[layer]
            if (blocks[layer].mlp is not mlp or module is not original or mlp.gate is not gate
                    or mlp.shared_experts is not shared or getattr(type(mlp), 'forward', None) is not mlp_forward
                    or getattr(type(module), 'forward', None) is not expert_forward
                    or getattr(type(gate), 'forward', None) is not gate_forward
                    or getattr(type(shared), 'forward', None) is not shared_forward):
                raise ValueError('Inspected native MoE, Gate or shared branch changed')
        if len({id(module) for _, module in modules}) != len(modules):
            raise ValueError('Expert modules must be distinct across layers')
        if any('forward' in vars(module) or getattr(module, '_hf_hook', None) is not None
               for _, module in modules):
            raise ValueError('Existing forward overrides/Accelerate hooks are unsupported')
        try:
            for layer, module in modules:
                def wrapped(bound, hidden_states, top_k_index, top_k_weights, _layer=layer):
                    import torch
                    if not torch.is_inference_mode_enabled():
                        raise RuntimeError('Expert cache assembly requires torch.inference_mode')
                    self._check_layer(_layer, bound)
                    return self.runner(bound, _layer, hidden_states, top_k_index, top_k_weights, self.cache)
                bound = types.MethodType(wrapped, module)
                module.forward = bound
                self.patched.append((layer, module, bound))
                self.bound_by_layer[layer] = bound
            self.entered = True
            return self
        except BaseException:
            for _, module, bound in reversed(self.patched):
                if vars(module).get('forward') is bound:
                    delattr(module, 'forward')
            self.patched.clear()
            self.bound_by_layer.clear()
            raise

    def __exit__(self, exc_type, exc, traceback):
        if not self.entered:
            raise RuntimeError('Cached expert context is not active')
        integrity_error = None
        try:
            for layer, module, _ in self.patched:
                self._check_layer(layer, module)
        except BaseException as error:
            integrity_error = error
        try:
            if exc is not None or integrity_error is not None or getattr(self.cache, 'poisoned', False):
                self.cache.abort()
            else:
                self.cache.close()
        except BaseException as cleanup:
            self.model._expert_cache_poisoned = True
            if exc is not None:
                exc.add_note('Cached expert cleanup failed: ' + repr(cleanup))
                raise exc from cleanup
            raise
        if integrity_error is not None:
            # Drain first, then remove only our own bindings; never delete an
            # unrelated foreign override.  The mixed-placement model is invalid.
            self.model._expert_cache_poisoned = True
            for _, module, bound in reversed(self.patched):
                if vars(module).get('forward') is bound:
                    delattr(module, 'forward')
            self.patched.clear()
            self.bound_by_layer.clear()
            self.entered = False
            if exc is not None:
                exc.add_note('Expert binding integrity failed: ' + repr(integrity_error))
                raise exc from integrity_error
            raise integrity_error
        # Restore only methods we installed, after expert weights are no longer
        # in use.  The model is CPU/GPU mixed and must not be used natively
        # until the caller restores a compatible placement or discards it.
        for _, module, bound in reversed(self.patched):
            if vars(module).get('forward') is not bound:
                self.model._expert_cache_poisoned = True
                raise RuntimeError('Expert forward changed during cleanup')
            delattr(module, 'forward')
        self.entered = False
        self.patched.clear()
        self.bound_by_layer.clear()
        return False
