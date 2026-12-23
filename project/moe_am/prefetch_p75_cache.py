"""Explicit24e9 sampled target and560 fixed layer slots for the p75 trial.

The native model, persistent arena, per-layer victim selection, reservations,
leases, generations, demand priority and transfer streams are reused. Physical
MoE1..3 are initialized once and never evicted; only layer4..26 metadata is
cold at each request. This module does not select or submit prediction IDs.

Enter memory_target() around the COMPLETE runner, including guard creation and
guard.stop(). The runner's resident_layout binding must use installed(). Neither
scope imports Torch, allocates a tensor or starts a worker on entry.
"""
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import FunctionType
import ast
import inspect
import textwrap

from . import prefetch_fused_grid_cache as previous
from .cpu_incremental_24g_capacity import CapacityMemoryPlan

DEPTH = 3
SLOTS = 560
SLOT_BYTES = previous.SLOT_BYTES
CACHE_BYTES = 9_688_842_240
GPU_LIMIT = 24_000_000_000
ALLOCATOR_LIMIT = 22_000_000_000
EXTERNAL_CONTEXT_RESERVE = GPU_LIMIT - ALLOCATOR_LIMIT
FIXED_NONROUTED_BYTES = previous.FIXED_NONROUTED_BYTES
KV_RESERVE = previous.KV_RESERVE
WORKSPACE_RESERVE = previous.WORKSPACE_RESERVE
PREDICTION_RESERVE = previous.PREDICTION_RESERVE
ALLOCATOR_SLACK = previous.ALLOCATOR_SLACK
MAX_INPUT_TOKENS = previous.MAX_INPUT_TOKENS
MAX_NEW_TOKENS = previous.MAX_NEW_TOKENS
REFERENCES = {
    'prefetch_fused_grid_cache.py': '6aa104c4991662b19f64ee90a6833b21ffba88af85d617b03b6d6e7f7e98df4c',
    'twoahead_resident_cache.py': 'a7bfa9b65339697ec063bff917b59b8a6abe40d1779c99e433530fdb9f96f254',
    'cpu_incremental_24g_capacity.py': 'a35bb289caa11c376e5c497b36b7df73c43f614324f93c579cc8c602d64f4765',
}
_PREPARED = None


def _depth(depth):
    if type(depth) is not int or depth != DEPTH:
        raise ValueError('The p75 trial requires exactly three resident MoE layers')
    return depth


def slot_counts(depth=DEPTH):
    _depth(depth)
    return {layer: 64 if layer <= DEPTH else 16 for layer in range(1, 27)}


def slots(depth=DEPTH):
    _depth(depth)
    return SLOTS


def expected_resident_keys(depth=DEPTH):
    _depth(depth)
    return previous.expected_resident_keys(depth)


def memory_plan(depth=DEPTH):
    _depth(depth)
    return CapacityMemoryPlan(fixed_nonrouted_bytes=FIXED_NONROUTED_BYTES,
        per_expert_bytes=SLOT_BYTES, expert_slots=SLOTS, pinned_staging_slots=2,
        external_context_reserve=EXTERNAL_CONTEXT_RESERVE, kv_reserve=KV_RESERVE,
        workspace_reserve=WORKSPACE_RESERVE, prediction_reserve=PREDICTION_RESERVE,
        allocator_slack=ALLOCATOR_SLACK, total_gpu_limit=GPU_LIMIT)


def validate_plan(plan, depth=DEPTH):
    expected = memory_plan(depth)
    if (type(plan) is not type(expected) or vars(plan) != vars(expected)
            or plan.expert_slots != SLOTS or plan.cache_payload_bytes != CACHE_BYTES
            or plan.allocator_limit != ALLOCATOR_LIMIT
            or plan.planned_allocator_bytes > ALLOCATOR_LIMIT - (1 << 20)):
        raise ValueError('Explicit560-slot24 GB memory plan differs')
    return True


def memory_accounting(depth=DEPTH):
    _depth(depth)
    namespace = dict(previous.memory_accounting.__globals__, slots=slots,
        GPU_LIMIT=GPU_LIMIT, ALLOCATOR_LIMIT=ALLOCATOR_LIMIT)
    account = FunctionType(previous.memory_accounting.__code__, namespace)(depth)
    account.update(resident_layers=[1, 2, 3], layer_slot_counts=slot_counts(),
        planned_allocator_bytes=memory_plan().planned_allocator_bytes,
        external_context_reserve=EXTERNAL_CONTEXT_RESERVE,
        hard_gpu_isolation=False,
        source='Retained fixed checkpoint and expanded-KV geometry; unchanged empirical reserves. '
               'Explicit560 slots,22e9 allocator and24e9 sampled device target.')
    return account


def memory_evidence():
    evidence = previous.memory_evidence()
    evidence.update(reserve_interpretation='Old310-slot measurement establishes checkpoint and '
        'dynamic geometry only; new560-slot memory is not yet measured. '
        'Retain reserves and enforce22e9 allocator/24e9 sampled device target.')
    return evidence


def enforce_device_limit(snapshot, *, initial=False):
    from .cache_transfer_probe import MAX_INITIAL_DEVICE_USED_BYTES
    required = ('total_bytes', 'used_bytes', 'free_bytes')
    if any(type(snapshot.get(key)) is not int or snapshot[key] < 0 for key in required):
        raise ValueError('Unknown or invalid device memory reading')
    if snapshot['used_bytes'] + (1 << 20) > GPU_LIMIT:
        raise RuntimeError('24 GB sampled device target exceeded')
    if initial and snapshot['used_bytes'] > MAX_INITIAL_DEVICE_USED_BYTES:
        raise RuntimeError('Initial device memory exceeds admission ceiling')
    return True


@contextmanager
def memory_target():
    """Cover sampling guard construction, all model work, and final sampling."""
    from . import cache_transfer_probe as probe
    before = probe.enforce_device_limit, probe.TOTAL_LIMIT_BYTES
    probe.enforce_device_limit, probe.TOTAL_LIMIT_BYTES = enforce_device_limit, GPU_LIMIT
    try:
        yield dict(GPU_sample_target=GPU_LIMIT, allocator_limit=ALLOCATOR_LIMIT,
            finite_rate_sampling=True, hard_gpu_isolation=False)
    finally:
        probe.enforce_device_limit, probe.TOTAL_LIMIT_BYTES = before


def _clone(function, **bindings):
    namespace = dict(function.__globals__, **bindings)
    copied = FunctionType(function.__code__, namespace, function.__name__,
        function.__defaults__, function.__closure__)
    copied.__kwdefaults__ = function.__kwdefaults__
    return copied


def _references():
    from .common import sha_file
    parent = Path(__file__).parent
    sources = {str(parent / name): sha_file(parent / name) for name in REFERENCES}
    if any(sources[str(parent / name)] != value for name, value in REFERENCES.items()):
        raise RuntimeError('Frozen560-slot cache reference changed')
    return sources


def prepare():
    """Once per worker: isolated Python code/globals; no Tensor or CUDA work."""
    global _PREPARED
    sources = _references()
    if _PREPARED is not None:
        return _PREPARED
    original = previous.previous.allocate_expert_cache
    source = textwrap.dedent(inspect.getsource(original))
    replacements = (
        ('plan.total_gpu_limit != 13_000_000_000', 'plan.total_gpu_limit != 24_000_000_000'),
        ('fixed 13 GB DeepSeek layout', 'fixed 24 GB DeepSeek p75 layout'),
    )
    changed = source
    for old, new in replacements:
        if changed.count(old) != 1:
            raise RuntimeError('Expected the exact original contiguous allocator budget check')
        changed = changed.replace(old, new, 1)
    restored = changed
    for old, new in reversed(replacements):
        restored = restored.replace(new, old, 1)
    if restored != source or ast.dump(ast.parse(restored)) != ast.dump(ast.parse(source)):
        raise RuntimeError('Allocator changed outside its explicit24 GB capacity contract')
    # The allocator's os reference was also explicitly supplied by the prior
    # resident-grid adapter. Preserve that exact original owner check.
    namespace = dict(original.__globals__, os=previous.os,
        SLOT_COUNT=SLOTS, LAYER_SLOT_COUNTS=slot_counts())
    exec(compile(changed, __file__ + '<allocator24GB-only>', 'exec'), namespace)
    allocator = namespace['allocate_expert_cache']
    seed = _clone(previous.resident_seed_class, _depth=_depth, slots=slots)(DEPTH)
    initialize = _clone(previous._initialize, slots=slots, validate_plan=validate_plan)
    request = contextmanager(_clone(previous._request.__wrapped__, slots=slots,
        expected_resident_keys=expected_resident_keys))
    from .common import sha_file
    _PREPARED = dict(allocator=allocator, seed=seed, initialize=initialize,
        request=request, references=sources, helper_source_sha256=sha_file(__file__),
        allocator_budget_AST_reversion_verified=True,
        initializer_body_unchanged=initialize.__code__ is previous._initialize.__code__,
        request_body_unchanged=request.__wrapped__.__code__ is previous._request.__wrapped__.__code__,
        resident_seed_body_unchanged=True)
    return _PREPARED


@contextmanager
def installed(depth=DEPTH, *, prepared=None):
    """Resident-layout injection; call inside outer memory_target().

    The identical scope is used by demand LRU, Top6 and p75. Expert identity,
    original full cache checks, and common transfer/lease lifecycle are kept.
    """
    _depth(depth)
    from . import gamma_13g_experiment_v2 as gamma, cpu_fast_runtime as fast
    from . import layer_lru_13g_cache as layer, cpu_pooled_fences as pooled
    from . import cache_transfer_probe as probe
    from .common import sha_file
    if probe.enforce_device_limit is not enforce_device_limit or probe.TOTAL_LIMIT_BYTES != GPU_LIMIT:
        raise RuntimeError('Enter memory_target around the complete runner and its guard')
    value = prepare() if prepared is None else prepared
    if (not isinstance(value, dict) or value.get('references') != _references()
            or value.get('helper_source_sha256') != sha_file(__file__)
            or value.get('allocator_budget_AST_reversion_verified') is not True):
        raise RuntimeError('Use this560-slot adapter prepare() result')
    allocator, seed, old_class = value['allocator'], value['seed'], layer.cache_class

    def cache_class(base, policy='layer'):
        if policy != 'layer':
            raise ValueError('The p75 experiment requires per-layer LRU')
        selected = old_class(base, policy)
        return type('P75Resident' + selected.__name__, (seed, selected), {'__module__': __name__})

    bindings = ((gamma, 'memory_plan', memory_plan), (gamma, 'validate_plan', validate_plan),
        (fast, 'checked_context', partial(previous._checked_context, SLOTS)),
        (previous.runtime, 'initialize_persistent_slots', partial(value['initialize'], DEPTH, allocator)),
        (previous.runtime, 'install_persistent_lru', partial(value['request'], DEPTH)),
        (layer, 'allocate_expert_cache', allocator), (layer, 'SLOT_COUNT', SLOTS),
        (layer, 'LAYER_SLOT_COUNTS', slot_counts()), (layer, 'cache_class', cache_class),
        (pooled, 'MAX_SLOTS', SLOTS))
    before = [(module, name, getattr(module, name)) for module, name, _ in bindings]
    for module, name, selected in bindings:
        setattr(module, name, selected)
    try:
        yield dict(depth=DEPTH, slots=SLOTS, layer_slot_counts=slot_counts(),
            memory=memory_accounting(), helper_source_sha256=value['helper_source_sha256'],
            references=dict(value['references']), allocator_budget_AST_reversion_verified=True,
            initializer_body_unchanged=value['initializer_body_unchanged'],
            request_body_unchanged=value['request_body_unchanged'],
            physical_allocation='one persistent arena; request metadata reset only',
            resident_initialization_experts=192, dense_layer0_remains_GPU=True)
    finally:
        for module, name, selected in reversed(before):
            setattr(module, name, selected)


resident_layout = installed
