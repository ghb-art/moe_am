"""Prediction-only K5/K6 and one/two-layer CPU local retrieval.

The native model always routes Top6. Prediction K changes exactly the final
CPU topk cardinality; matching, query keys, BF16 state, history eligibility
and two-hop semantics reuse their frozen implementations. No GPU computation
or prediction buffers are introduced by this module.
"""
from pathlib import Path
import importlib.util
import os

from .cpu_native_core import NativeCpuHistory
from .cpu_borrowed_inputs import BorrowedNativeCpuRequest
from .cpu_twoahead_core import TwoAheadCpuRequest

NAME = 'moe_cpu_klook_v1'
DEFAULT_BUILD = Path('/opt/moe/data/execution/deepseek_cpu_klook_24g_v1/native_build')


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension, BuildExtension
    from .common import atomic_json, now, sha_file
    if torch.cuda.is_initialized():
        raise RuntimeError('K-look compilation must remain CPU-only')
    directory = Path(directory).resolve(); directory.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name('cpu_klook_kernel.cpp')
    previous = Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME, packages=[], py_modules=[], ext_modules=[CppExtension(
            NAME, [str(source)], extra_compile_args=['-O2','-g0','-ffp-contract=off'],
            extra_link_args=['-ldl'])],
            cmdclass={'build_ext': BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(directory),'--build-temp',str(directory/'objects')])
    finally:
        os.chdir(previous)
    files = list(directory.glob(NAME+'*.so'))
    if len(files) != 1 or torch.cuda.is_initialized():
        raise RuntimeError('Expected one CPU-built K-look extension')
    result = {'passed': True, 'torch': torch.__version__, 'source_sha256': sha_file(source),
              'extension': str(files[0]), 'extension_sha256': sha_file(files[0]),
              'cuda_initialized': False, 'at': now()}
    atomic_json(directory/'build.json', result)
    return result


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json, sha_file
    directory = Path(directory).resolve(); receipt = read_json(directory/'build.json')
    source = Path(__file__).with_name('cpu_klook_kernel.cpp')
    artifact = Path(receipt['extension']).resolve()
    if (not receipt.get('passed') or receipt.get('torch') != torch.__version__
            or receipt.get('cuda_initialized') is not False
            or receipt.get('source_sha256') != sha_file(source)
            or artifact.parent != directory or receipt.get('extension_sha256') != sha_file(artifact)):
        raise RuntimeError('K-look CPU extension identity differs')
    spec = importlib.util.spec_from_file_location(NAME, artifact)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def _configuration(distance, k):
    if type(distance) is not int or distance not in (1, 2):
        raise ValueError('Prediction distance must be1 or2')
    if type(k) is not int or k not in (5, 6):
        raise ValueError('Prediction K must be5 or6')
    return distance, k


class _ConfiguredModule:
    def __init__(self, module, k):
        self.module, self.k = module, k

    def Matcher(self, path, symbol):
        return self.module.Matcher(path, symbol, self.k)


class KLookOneAheadRequest(BorrowedNativeCpuRequest):
    def __init__(self, history, record, *, audit=False):
        self.prefetch_k = history.prefetch_k
        super().__init__(history, record, audit=audit)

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
        if len(values)!=self.prefetch_k or len(set(values))!=self.prefetch_k or any(type(i) is not int or not 0<=i<64 for i in values):
            raise ValueError('Prediction routing returned invalid configured Top-K')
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


class KLookTwoAheadRequest(TwoAheadCpuRequest, KLookOneAheadRequest):
    """Use the frozen two-hop generator; its super.first resolves K-look first.

    In this MRO, TwoAheadCpuRequest.advance's super() resolves through
    KLookOneAheadRequest before the old NativeCpuRequest. Thus target2's
    one-hop boundary uses the same configured K without a second Gate call.
    """
    def match_pair(self, layer, z, query_a, query_m, *, route=True, publish_real=False):
        """One stateless match; ``publish_real`` is only for the real packet.

        Return ``(record, estimated_m, estimated_a)``. A missing/illegal pair
        returns None estimates and falls back to the supplied preceding state.
        The caller must not publish an estimated query to the online table.
        """
        import torch
        if self.step is None or layer not in self.bank.layers:
            raise ValueError('An active token and registered target are required')
        for value in (z, query_a, query_m): self._cpu_vector(value)
        matched = self.native.match(layer, query_a, query_m, self.step)
        reason = None
        for i in range(2):
            if not matched.valid[i]:
                reason = 'zero_query' if matched.zero[i] else 'nonfinite_query'
                break
        best = None
        if reason is None:
            for area, winner in zip(('offline', 'online'), matched.winners):
                if winner.index < 0: continue
                coordinate = (self.bank.coordinates[winner.index] if area == 'offline'
                              else (self.ref['id'], winner.index))
                row = float(winner.score), coordinate, area
                if best is None or row[0] > best[0] or (row[0] == best[0] and row[1] < best[1]):
                    best = row
        raw = self.allowed_count + max(0, self.step-1)
        if reason is None and best is None:
            reason = 'no_history' if raw == 0 else 'no_valid_candidate'
        candidate = None; m = a = None
        if best is not None:
            candidate = {'request_id': best[1][0], 'decode_step': best[1][1]}
            m, a = self._values(layer, candidate)
        if route:
            state, ids, finite = self.native.route(layer, z, z if m is None else m,
                                                 z if a is None else a, best is not None)
            ids = ids.tolist()
            if len(ids) != self.prefetch_k or len(set(ids)) != self.prefetch_k or any(type(i) is not int or not 0 <= i < 64 for i in ids):
                raise ValueError('Invalid two-ahead configured Top-K')
        else:
            # Identical ATen operators and BF16 residual order as native.route;
            # the intermediate router is unnecessary and is not executed.
            with torch.inference_mode():
                state = z if best is None else (z + m) + a
                finite = bool(torch.isfinite(state).all()) if best is not None else True
            ids = None
            if not finite: state = z
        if not finite:
            reason = 'nonfinite_composed_state'; candidate = None; best = None
            m = a = None
        if publish_real: self._publish_real_keys(layer, matched)
        result = {'ids': ids, 'state': state, 'candidate': candidate,
                  'fallback_reason': reason, 'raw_candidates': raw,
                  'valid_candidates': matched.valid_candidates,
                  'score': None if best is None else best[0],
                  'mode': 'local_cpu_gamma_twoahead', 'trigger': 'E0'}
        if self.return_audit:
            import numpy as np
            result.update(query_keys=matched.keys.numpy().copy(),
                          query_valid=np.asarray(matched.valid, dtype=bool),
                          query_zero=np.asarray(matched.zero, dtype=bool))
        return result, m, a


def history_type(distance, k, *, native_module=None, directory=DEFAULT_BUILD):
    """Return a history class with one fixed prediction distance and K.

    Module loading is deferred until history construction, so importing this
    file or creating a factory does not initialize Torch/CUDA or create tasks.
    The gate retains native top_k=6 for shared index construction; only this
    history's native matcher uses configured prediction K.
    """
    distance, k = _configuration(distance, k)
    request_type = KLookOneAheadRequest if distance == 1 else KLookTwoAheadRequest

    class History(NativeCpuHistory):
        prediction_distance = distance
        prefetch_k = k

        def __init__(self, *args, **kwargs):
            if 'native_module' in kwargs:
                raise ValueError('Pass native_module to history_type, not history construction')
            module = native_module if native_module is not None else load(directory)
            super().__init__(*args, native_module=_ConfiguredModule(module, k), **kwargs)

        def for_request(self, record, *, audit=False):
            return request_type(self, record, audit=audit)

    History.__name__ = f'CpuKLookHistoryD{distance}K{k}'
    return History
