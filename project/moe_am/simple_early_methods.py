"""Fixed, training-free early-routing estimates from explicitly revealed data.

The first event occurs after physical layer ``l-1`` attention and before its
FFN/MoE or layer ``l`` attention.  ``z`` is that pre-FFN residual, equivalent
to ``router_residual[t, l-2]`` in the existing trace.  The module accepts no
complete trace, target-layer real state, or current unknown branch.

Frozen records protect metadata, not tensor storage. Tensors are borrowed
read-only: callers must keep them stable through consumption of the returned
state by native RMSNorm/Gate, including the relevant GPU stream dependency.
No input is mutated or retained by a method. No persistent key/buffer/cache is
created. Required branches already on z's device reuse their storage; a needed
branch on another device is moved to z's device, preserving its BF16 dtype.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from types import MappingProxyType
from typing import Any, Mapping


METHODS = ('zero', 'previous_ids', 'previous_branches', 'local_copy', 'delta_full')
TOP_K = 6
EXPERTS = 64


class CausalContractError(ValueError):
    """A supplied coordinate was unavailable at the declared event boundary."""


def _identity(request_id, decode_step, layer):
    if (not isinstance(request_id, str) or not request_id
            or type(decode_step) is not int or decode_step < 0
            or type(layer) is not int or not 0 <= layer <= 26):
        raise CausalContractError('Invalid request, decode step or physical layer')


@dataclass(frozen=True, slots=True)
class BranchValue:
    request_id: str
    decode_step: int
    layer: int
    kind: str
    value: Any

    def __post_init__(self):
        _identity(self.request_id, self.decode_step, self.layer)
        if self.kind not in ('a', 'm'):
            raise CausalContractError('Branch kind must be a or m (dense m0 is valid)')


@dataclass(frozen=True, slots=True)
class PreviousToken:
    request_id: str
    decode_step: int
    target_layer: int
    completed: bool
    m_previous_layer: BranchValue | None = None
    a_target_layer: BranchValue | None = None
    m_two_layers_back: BranchValue | None = None
    a_previous_layer: BranchValue | None = None
    expert_ids: tuple[int, ...] | None = None

    def __post_init__(self):
        _identity(self.request_id, self.decode_step, self.target_layer)
        if not 2 <= self.target_layer <= 26 or type(self.completed) is not bool:
            raise CausalContractError('Invalid previous-token target or completion flag')
        # Do not inspect optional branches or IDs here. Each method has its own
        # required inputs, and unused invalid numeric data must stay irrelevant.


@dataclass(frozen=True, slots=True)
class RevealedEvent:
    request_id: str
    decode_step: int
    target_layer: int
    z: Any
    current_a: BranchValue | None = None
    current_m: BranchValue | None = None
    previous: PreviousToken | None = None

    def __post_init__(self):
        _identity(self.request_id, self.decode_step, self.target_layer)
        if not 2 <= self.target_layer <= 26:
            raise CausalContractError('Targets are physical MoE layers 2 through 26')


@dataclass(frozen=True, slots=True)
class Prediction:
    method: str
    stage: str
    state: Any | None
    direct_ids: tuple[int, ...] | None
    estimated_m: Any | None
    estimated_a: Any | None
    fallback_reason: str | None
    invalid_source: bool
    metadata: Mapping[str, Any]

    def __post_init__(self):
        if self.invalid_source:
            if self.state is not None or self.direct_ids is not None:
                raise ValueError('An invalid source cannot provide routeable predictions')
        elif (self.state is None) == (self.direct_ids is None):
            raise ValueError('Exactly one of state or direct_ids is required')


def _branch(value, event, name, kind, layer, *, previous=False):
    step = event.decode_step-1 if previous else event.decode_step
    if (not isinstance(value, BranchValue) or value.request_id != event.request_id
            or value.decode_step != step or value.layer != layer or value.kind != kind):
        raise CausalContractError('Unavailable or mismatched required branch: '+name)
    if value.value is None:
        raise CausalContractError('Required branch value is missing: '+name)
    return value


def _previous(event):
    value = event.previous
    if event.decode_step == 0:
        if value is not None:
            raise CausalContractError('No previous decode token exists at t=0')
        return None
    if (not isinstance(value, PreviousToken) or value.request_id != event.request_id
            or value.decode_step != event.decode_step-1
            or value.target_layer != event.target_layer or value.completed is not True):
        raise CausalContractError('Previous data must be this request complete token t-1')
    return value


def _resolve(method, event, stage, real_m):
    if method not in METHODS:
        raise ValueError('Unknown fixed simple method: '+str(method))
    if not isinstance(event, RevealedEvent) or stage not in ('first', 'corrected'):
        raise CausalContractError('An explicit revealed event and valid stage are required')
    if stage == 'first' and real_m is not None:
        raise CausalContractError('A first-stage interface cannot receive current real_m')
    l = event.target_layer
    required = {}
    cold = False
    if stage == 'corrected':
        required['real_m'] = _branch(real_m, event, 'real_m', 'm', l-1)
    needs_previous = method in ('previous_branches', 'delta_full') or (method == 'previous_ids' and stage == 'first')
    previous = _previous(event) if needs_previous else None
    if needs_previous and previous is None:
        cold = True
    if method == 'local_copy' or (method == 'delta_full' and not cold):
        required['current_a'] = _branch(event.current_a, event, 'current_a', 'a', l-1)
        if stage == 'first':
            required['current_m'] = _branch(event.current_m, event, 'current_m', 'm', l-2)
    if method in ('previous_branches', 'delta_full') and not cold:
        required['previous_a_target'] = _branch(previous.a_target_layer, event, 'previous_a_target', 'a', l, previous=True)
        if stage == 'first':
            required['previous_m_target'] = _branch(previous.m_previous_layer, event, 'previous_m_target', 'm', l-1, previous=True)
        if method == 'delta_full':
            required['previous_a_old'] = _branch(previous.a_previous_layer, event, 'previous_a_old', 'a', l-1, previous=True)
            if stage == 'first':
                required['previous_m_old'] = _branch(previous.m_two_layers_back, event, 'previous_m_old', 'm', l-2, previous=True)
    if not (method == 'previous_ids' and stage == 'first' and not cold) and event.z is None:
        raise CausalContractError('Required known residual z is missing')
    return required, previous, cold


def validate_causal_inputs(method, event, *, stage='first', real_m=None):
    """Audit required coordinates without importing torch or reading tensors."""
    required, previous, cold = _resolve(method, event, stage, real_m)
    sources = tuple((name, value.request_id, value.decode_step, value.layer, value.kind)
                    for name, value in required.items())
    if method == 'previous_ids' and stage == 'first' and not cold:
        sources += (('previous_native_experts', previous.request_id, previous.decode_step,
                     previous.target_layer, 'ids'),)
    return sources


class _TorchOps:
    def __init__(self):
        import torch
        self.torch = torch
        self.moves = []

    def vector(self, value, name, *, reference=None):
        torch = self.torch
        if (not isinstance(value, torch.Tensor) or value.dtype != torch.bfloat16
                or value.ndim < 1 or value.ndim > 3 or value.shape[-1] < 1
                or any(size != 1 for size in value.shape[:-1])):
            raise CausalContractError('Expected one native BF16 branch vector: '+name)
        result = value.detach().reshape(-1)
        if reference is not None:
            if result.numel() != reference.numel():
                raise CausalContractError('Required branch hidden size differs: '+name)
            if result.device != reference.device:
                self.moves.append((name, str(result.device), str(reference.device), result.numel()*result.element_size()))
                result = result.to(device=reference.device)
        return result

    def add(self, left, right):
        return left + right

    def subtract(self, left, right):
        return left - right

    def finite(self, value):
        return bool(self.torch.isfinite(value).all().item())


def _get_ops():
    return _TorchOps()


def _metadata(method, event, stage, required, previous, cold, ops=None, *, direct=False,
              invalid_source=False, state_formula):
    sources = tuple((name, value.request_id, value.decode_step, value.layer, value.kind)
                    for name, value in required.items())
    if direct:
        sources = (('previous_native_experts', previous.request_id, previous.decode_step,
                    previous.target_layer, 'ids'),)
    else:
        sources = (('z', event.request_id, event.decode_step, event.target_layer-1, 'pre_ffn_residual'),) + sources
        if method == 'previous_ids' and stage == 'first' and not cold:
            sources += (('previous_native_experts', previous.request_id, previous.decode_step,
                         previous.target_layer, 'ids'),)
    return MappingProxyType({'request_id': event.request_id, 'decode_step': event.decode_step,
        'target_layer': event.target_layer, 'cold_start': event.decode_step == 0,
        'history_cold_fallback': cold,
        'source_coordinates': sources,
        'arithmetic': 'native_bf16_sequential; delta=subtract, add_previous; state=(z+m)+a',
        'state_formula': state_formula,
        'trigger': 'after_a_lminus1_before_m_lminus1_and_a_l' if stage == 'first' else 'after_true_m_lminus1_before_a_l',
        'direct_expert_ids': direct, 'native_route_required': not direct and not invalid_source,
        'dense_m0_used': any(value.kind == 'm' and value.layer == 0 for value in required.values()),
        'transfers': tuple(getattr(ops, 'moves', ()))})


def _ids(value):
    if value is None:
        raise CausalContractError('Previous native expert IDs were not revealed')
    if not isinstance(value, tuple):
        raise CausalContractError('Previous native IDs must already be a CPU tuple')
    if (len(value) != TOP_K or any(isinstance(x, bool) or not isinstance(x, Integral) for x in value)
            or any(x < 0 or x >= EXPERTS for x in value) or len(set(value)) != TOP_K):
        return None
    return tuple(int(x) for x in value)


def _prediction(method, event, stage, required, previous, cold, *, ops=None,
                state=None, direct_ids=None, estimated_m=None, estimated_a=None,
                fallback_reason=None, invalid_source=False):
    formula = ('previous_native_top6' if direct_ids is not None else 'invalid_source_no_route' if invalid_source
               else 'z' if stage == 'first' and estimated_a is None
               else '(z+real_m)' if stage == 'corrected' and estimated_a is None
               else '(z+m_hat)+a_hat' if stage == 'first' else '(z+real_m)+a_hat')
    return Prediction(method, stage, state, direct_ids, estimated_m, estimated_a,
        fallback_reason, invalid_source,
        _metadata(method, event, stage, required, previous, cold, ops,
                  direct=direct_ids is not None, invalid_source=invalid_source, state_formula=formula))


def _run(method, event, stage, real_m):
    required, previous, cold = _resolve(method, event, stage, real_m)
    if method == 'previous_ids' and stage == 'first' and not cold:
        selected = _ids(previous.expert_ids)
        if selected is not None:
            # In particular, do not touch z or unrelated branch tensors here.
            return _prediction(method, event, stage, required, previous, cold, direct_ids=selected)
        fallback = 'invalid_previous_expert_ids'
    else:
        fallback = 'cold_start' if cold else None
    if event.z is None:
        raise CausalContractError('Fallback baseline requires the known residual z')
    ops = _get_ops()
    z = ops.vector(event.z, 'z')
    baseline = z
    if stage == 'corrected':
        true_m = ops.vector(required['real_m'].value, 'real_m', reference=z)
        baseline = ops.add(z, true_m)
    if method in ('zero', 'previous_ids') or cold:
        if not ops.finite(baseline):
            return _prediction(method, event, stage, required, previous, cold, ops=ops,
                fallback_reason='nonfinite_known_baseline', invalid_source=True)
        return _prediction(method, event, stage, required, previous, cold, ops=ops,
                           state=baseline, fallback_reason=fallback)

    def vector(name):
        return ops.vector(required[name].value, name, reference=z)

    estimated_m = None
    if method == 'local_copy':
        estimated_a = vector('current_a')
        if stage == 'first':
            estimated_m = vector('current_m')
    elif method == 'previous_branches':
        estimated_a = vector('previous_a_target')
        if stage == 'first':
            estimated_m = vector('previous_m_target')
    else:
        if stage == 'first':
            delta_m = ops.subtract(vector('current_m'), vector('previous_m_old'))
            estimated_m = ops.add(vector('previous_m_target'), delta_m)
        delta_a = ops.subtract(vector('current_a'), vector('previous_a_old'))
        estimated_a = ops.add(vector('previous_a_target'), delta_a)
    state = ops.add(ops.add(z, estimated_m), estimated_a) if stage == 'first' else ops.add(baseline, estimated_a)
    # With nonzero coefficients and eager BF16 operations, an invalid required
    # input or overflow propagates to this state. One ordinary finite check is
    # sufficient; only failure needs an additional baseline check.
    if not ops.finite(state):
        if not ops.finite(baseline):
            return _prediction(method, event, stage, required, previous, cold, ops=ops,
                fallback_reason='nonfinite_known_baseline', invalid_source=True)
        return _prediction(method, event, stage, required, previous, cold, ops=ops,
            state=baseline, fallback_reason='nonfinite_compensation_or_state')
    return _prediction(method, event, stage, required, previous, cold, ops=ops,
        state=state, estimated_m=estimated_m, estimated_a=estimated_a)


def predict(method, event):
    """Return a first prediction before m[t,l-1] and a[t,l] are available."""
    return _run(method, event, 'first', None)


def predict_corrected(method, event, real_m):
    """Replace unknown m with its real output; only estimate the still-unknown a.

    This stage is independent of the first result. ``zero`` and
    ``previous_ids`` both use the native corrected baseline ``z+real_m``.
    Other methods keep their original a estimate formula; no m estimate is
    reused, added twice, or used to change the a estimate.
    """
    return _run(method, event, 'corrected', real_m)
