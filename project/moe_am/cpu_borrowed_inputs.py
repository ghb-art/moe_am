"""Opt-in borrowed CPU inputs for the existing request-exclusive input store.

This is an internal adapter, not a general zero-copy Tensor API. The caller
must have completed D2H before reveal/first, keep the source CPU rows stable
and read-only until the actor has drained, and only then permit input-slot
reuse. Current InputSlots satisfies that whole-request lifetime contract.
Non-contiguous inputs get an explicit contiguous copy; logical negative or
conjugate views are materialized before native const-data reads. These fallback
categories are counted separately. No InputSlots, cache, new history, or weight
copy is retained here.

The native matcher/router read z/m/a through const inputs and construct their
own outputs. Matching, BF16 arithmetic, routing, eligibility and online commit
are unchanged. A returned fallback state may alias its borrowed input: seal
audit results before end_request/reusing the external input store.

Installation scopes both existing factory symbols and the native request
symbol, so old direct replay imports and predictor_installed() can be nested
inside it without overwriting the
candidate. Import/install are Torch-lazy and neither starts an experiment nor
changes any frozen implementation.
"""
from contextlib import contextmanager
from pathlib import Path

from .cpu_native_core import NativeCpuHistory, NativeCpuRequest

REFERENCE_SHA256 = {
    'cpu_native_core.py': 'c0fac78c05e089ed99bdd4ae72ec589e70f9cda530b5919072805a14f44093b3',
    'cpu_prefetch_core.py': 'ad0d6455c8e1993c353708daff7a600ed35cfabeaf52b7e094c2b4d1c0099abd',
    'gamma_async_cpu_index.py': '1eaaff6285286103788693cf9580341c4ef1a5427dd7a89c53547431107ba28c',
    'cpu_native_kernel.cpp': '1a7cd995ca610470ee721dac165b571ec5ebbb671043cab10804cd579d63d056',
}


def verify_sources():
    from .common import sha_file
    for name, expected in REFERENCE_SHA256.items():
        if sha_file(Path(__file__).with_name(name)) != expected:
            raise RuntimeError('Borrowed-input reference source changed: ' + name)


class BorrowedNativeCpuHistory(NativeCpuHistory):
    def for_request(self, record, *, audit=False):
        return BorrowedNativeCpuRequest(self, record, audit=audit)


class BorrowedNativeCpuRequest(NativeCpuRequest):
    def __init__(self, history, record, *, audit=False):
        super().__init__(history, record, audit=audit)
        self.input_stats = {'borrowed_reveal_vectors': 0, 'borrowed_residual_vectors': 0,
                            'noncontiguous_reveal_copies': 0, 'noncontiguous_residual_copies': 0,
                            'logical_view_reveal_copies': 0, 'logical_view_residual_copies': 0}

    def _borrow(self, value, kind):
        # _cpu_vector already validated type/device/dtype/size at both call
        # sites. detach/view do not write the stable external input buffer.
        value = value.detach()
        negative, conjugate = value.is_neg(), value.is_conj()
        copied = negative or conjugate
        if negative:
            value = value.resolve_neg()
        if conjugate:
            value = value.resolve_conj()
        if copied:
            counter = 'logical_view_reveal_copies' if kind == 'reveal' else 'logical_view_residual_copies'
            self.input_stats[counter] += 1
        if not value.is_contiguous():
            value = value.contiguous()
            counter = 'noncontiguous_reveal_copies' if kind == 'reveal' else 'noncontiguous_residual_copies'
            self.input_stats[counter] += 1
        elif not copied:
            counter = 'borrowed_reveal_vectors' if kind == 'reveal' else 'borrowed_residual_vectors'
            self.input_stats[counter] += 1
        return value.view(-1)

    def reveal(self, branch, layer, value):
        import torch
        if self.closed:
            raise RuntimeError('Request already ended')
        self._cpu_vector(value)
        branch = 'ffn' if branch == 'm' else branch
        key = branch, layer
        if (self.step is None or branch not in ('a', 'ffn') or type(layer) is not int or layer < 0
                or key in self.current or not isinstance(value, torch.Tensor)
                or value.dtype != torch.bfloat16 or value.numel() != 2048):
            raise ValueError('Expected one new true BF16 branch')
        self.current[key] = self._borrow(value, 'reveal')

    def first(self,layer,z):
        import torch
        required=(('a',layer-1),('ffn',layer-2))
        if (self.step is None or layer not in self.bank.layers or layer in self.predicted
                or any(key not in self.current for key in required)):
            raise ValueError('Expected one causal E0 prediction')
        self._cpu_vector(z)
        z=self._borrow(z,'residual')
        matched=self.native.match(layer,self.current[required[0]],self.current[required[1]],self.step)
        valid,zero,winners=matched.valid,matched.zero,matched.winners
        reason=None
        for i in range(2):
            if not valid[i]:
                reason='zero_query' if zero[i] else 'nonfinite_query';break
        best=None
        if reason is None:
            for area,winner in zip(('offline','online'),winners):
                if winner.index<0:continue
                coordinate=(self.bank.coordinates[winner.index] if area=='offline'
                            else (self.ref['id'],winner.index))
                row=(float(winner.score),coordinate,area)
                if best is None or row[0]>best[0] or (row[0]==best[0] and row[1]<best[1]):best=row
        raw=self.allowed_count+max(0,self.step-1)
        if reason is None and best is None:reason='no_history' if raw==0 else 'no_valid_candidate'
        candidate=None;m=a=z
        if best is not None:
            rid,u=best[1]
            source=self.bank.records[rid] if best[2]=='offline' else self.completed[u]
            m=source['ffn'][u,layer-1] if best[2]=='offline' else source['ffn',layer-1]
            a=source['a'][u,layer] if best[2]=='offline' else source['a',layer]
            candidate={'request_id':rid,'decode_step':u}
        state,ids,finite=self.native.route(layer,z,m,a,best is not None)
        if not finite:
            reason='nonfinite_composed_state';candidate=None;best=None
        values=ids.tolist()
        if len(values)!=6 or len(set(values))!=6 or any(type(i) is not int or not 0<=i<64 for i in values):
            raise ValueError('Prediction routing returned invalid Top-K')
        self.predicted.add(layer)
        keys=matched.keys.numpy()
        if self.step>=1:
            for name,i in (('a',0),('old',1)):
                dest=self.online[layer][name]
                dest[0][self.step]=keys[i];dest[1][self.step]=valid[i];dest[2][self.step]=zero[i]
        result={'ids':values,'state':state,'candidate':candidate,'fallback_reason':reason,
                'raw_candidates':raw,'valid_candidates':matched.valid_candidates,
                'score':best[0] if best is not None else None,'mode':'local_cpu_gamma','trigger':'E0'}
        if self.return_audit:
            import numpy as np
            result.update(query_keys=keys.copy(),query_valid=np.asarray(valid,dtype=bool),
                          query_zero=np.asarray(zero,dtype=bool))
        return result

    predict = first

    def end_request(self):
        super().end_request()
        # Called only after the actor has completed and no prediction can read
        # these rows. Drop borrowed views before external input slots reset.
        self.completed.clear()
        self.current.clear()


@contextmanager
def installed():
    from . import cpu_prefetch_core as core
    from . import cpu_native_core as native
    verify_sources()
    original = core.CpuHistory, native.NativeCpuHistory, native.NativeCpuRequest
    core.CpuHistory = BorrowedNativeCpuHistory
    native.NativeCpuHistory = BorrowedNativeCpuHistory
    native.NativeCpuRequest = BorrowedNativeCpuRequest
    try:
        yield
    finally:
        core.CpuHistory, native.NativeCpuHistory, native.NativeCpuRequest = original
