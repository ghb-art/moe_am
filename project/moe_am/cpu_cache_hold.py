"""Optional causal cache-hold mode over the unchanged local CPU predictor.

The runtime, not this module, certifies which previous native routes have a
stable cache footprint and are still completely mapped. It passes an immutable
snapshot of a completed earlier Token. A held target only projects real query
keys for future online history and returns those previous native IDs. It does
not claim to execute matching, compensation or a gamma-only Gate.

No worker, build, Tensor bank, GPU allocation or installation runs on import.
"""
from dataclasses import dataclass
from collections.abc import Mapping

from .cpu_borrowed_inputs import BorrowedNativeCpuRequest
from .cpu_native_core import _area

TARGETS=tuple(range(2,27))


def _ids(values):
    try:values=tuple(values)
    except TypeError as error:raise ValueError('A hold needs six prior native expert IDs') from error
    if len(values)!=6 or len(set(values))!=6 or any(type(e) is not int or not 0<=e<64 for e in values):
        raise ValueError('A hold needs six distinct prior native expert IDs0..63')
    return tuple(sorted(values))


@dataclass(frozen=True)
class HoldSnapshot:
    """Deeply immutable metadata; residency/eligibility are runtime contracts.

    ``ids_by_layer`` accepts a mapping or pair iterable at construction and is
    frozen as sorted pairs. The CPU core can verify identity and causal age;
    it cannot independently certify what the runtime observed in its cache.
    """
    request_id:str
    source_step:int
    ids_by_layer:tuple

    def __post_init__(self):
        if not isinstance(self.request_id,str) or not self.request_id or type(self.source_step) is not int or not 0<=self.source_step<63:
            raise ValueError('A hold snapshot must identify a completed prior Token')
        supplied=self.ids_by_layer.items() if isinstance(self.ids_by_layer,Mapping) else self.ids_by_layer
        entries=[];seen=set()
        try:
            for target,values in supplied:
                if type(target) is not int or target not in TARGETS or target in seen:
                    raise ValueError('Invalid or duplicated hold target')
                entries.append((target,_ids(values)));seen.add(target)
        except (TypeError,ValueError) as error:
            raise ValueError('Invalid prior native hold-route map') from error
        object.__setattr__(self,'ids_by_layer',tuple(sorted(entries)))


class KeyOnly:
    """The exact existing Matcher, registered with zero-capacity area views.

    Projection and normalization are its original implementation. Both area
    lengths are zero, so it cannot perform historical SGEMV or choose a row.
    Parameters and ndarray storage are shared; only bounded view/Layer metadata
    is new. There is no native-source edit, weight copy or compiled extension.
    """
    def __init__(self,history,allowed):
        self.native=history.native_module.Matcher(*history.numpy_blas)
        self.layers=frozenset(history.layers);self.closed=False
        for target in history.layers:
            part=history.keys[target]
            small={name:tuple(value[:0] for value in part[name]) for name in ('a','old')}
            small.update(value_a=part['value_a'][:0],value_m=part['value_m'][:0])
            zero=_area(small,allowed[:0])
            self.native.add_layer(target,*history.gate.layers[target],zero,zero)

    def match(self,target,query_a,query_m):
        if self.closed or target not in self.layers:raise RuntimeError('KeyOnly matcher is closed or unregistered')
        result=self.native.match(target,query_a,query_m,0)
        if result.valid_candidates!=0 or len(result.winners)!=2 or any(w.index>=0 for w in result.winners):
            raise RuntimeError('KeyOnly unexpectedly searched historical candidates')
        return result

    def close(self):self.native=None;self.closed=True


class CacheHoldHistory:
    """A metadata view over one existing CPU key/value history."""
    def __init__(self,base,*,verify_hold=None):
        if tuple(base.layers)!=TARGETS or str(base.gate.device)!='cpu':
            raise ValueError('Cache hold requires the existing CPU physical targets2..26')
        if verify_hold is not None and not callable(verify_hold):raise ValueError('Residency verifier must be callable')
        self.base,self.verify_hold=base,verify_hold
    def __getattr__(self,name):return getattr(self.base,name)
    def for_request(self,record,*,audit=False):return CacheHoldRequest(self,record,audit=audit)


def make_history(base,*,verify_hold=None):return CacheHoldHistory(base,verify_hold=verify_hold)


class CacheHoldRequest(BorrowedNativeCpuRequest):
    def __init__(self,history,record,*,audit=False):
        super().__init__(history,record,audit=audit)
        self.key_only=KeyOnly(history,self.allowed)
        self.hold_ids={};self.hold_source_step=None

    def begin_token(self,step,hold_ids=None):
        if hold_ids is not None:
            if (not isinstance(hold_ids,HoldSnapshot) or type(step) is not int or step<=0
                    or hold_ids.request_id!=self.ref['id'] or hold_ids.source_step!=step-1):
                raise ValueError('Hold IDs must be frozen from this request\'s immediately prior completed Token')
            ids=dict(hold_ids.ids_by_layer)
        else:ids={}
        super().begin_token(step)
        self.hold_ids=ids;self.hold_source_step=None if hold_ids is None else hold_ids.source_step

    @staticmethod
    def _finite_source(z):
        import torch
        return bool(torch.isfinite(z).all())

    def first(self,target,z):
        if target not in self.hold_ids:return super().first(target,z)
        required=(('a',target-1),('ffn',target-2))
        if (self.closed or self.step is None or target not in self.bank.layers or target in self.predicted
                or any(key not in self.current for key in required)):
            raise ValueError('Expected one causal E0 prediction or cache hold')
        if self.bank.verify_hold is not None:
            verified=self.bank.verify_hold(self.step,target,self.hold_ids[target])
            if type(verified) is not bool:raise RuntimeError('Hold residency verifier returned an unknown state')
            if not verified:
                result=super().first(target,z)
                result.update(cache_hold=False,cache_hold_requested=True,cache_hold_rejected='residency_changed')
                return result
        self._cpu_vector(z);z=self._borrow(z,'residual')
        matched=self.key_only.match(target,self.current[required[0]],self.current[required[1]])
        # Invalid queries preserve the original local fallback, including the
        # native Gate and its validation. No cached IDs hide invalid truth.
        if not all(matched.valid) or not self._finite_source(z):
            result=super().first(target,z)
            result.update(cache_hold=False,cache_hold_requested=True,cache_hold_rejected='invalid_query_or_source')
            return result
        keys=matched.keys.numpy()
        if self.step>=1:
            for name,index in (('a',0),('old',1)):
                destination=self.online[target][name]
                destination[0][self.step]=keys[index]
                destination[1][self.step]=matched.valid[index]
                destination[2][self.step]=matched.zero[index]
        self.predicted.add(target)
        result=dict(ids=list(self.hold_ids[target]),state=z,candidate=None,fallback_reason=None,
            raw_candidates=self.allowed_count+max(0,self.step-1),valid_candidates=None,score=None,
            mode='cache_hold',trigger='E0',cache_hold=True,cache_hold_requested=True,
            previous_native_step=self.hold_source_step,projection_performed=True,
            matching_performed=False,route_performed=False,
            state_kind='real_source_residual_no_compensation',
            policy_reason='runtime_verified_prior_native_route_and_stable_cache_footprint')
        if self.return_audit:
            import numpy as np
            result.update(query_keys=keys.copy(),query_valid=np.asarray(matched.valid,dtype=bool),
                          query_zero=np.asarray(matched.zero,dtype=bool))
        return result

    predict=first

    def commit_token(self):
        # Resolve the current parent method so an explicitly installed finite
        # helper still supplies the same existing publication implementation.
        result=super().commit_token()
        self.hold_ids={};self.hold_source_step=None
        return result

    finish_token=commit_token

    def end_request(self):
        result=super().end_request();self.key_only.close()
        self.hold_ids={};self.hold_source_step=None
        return result
