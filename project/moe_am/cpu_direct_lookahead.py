"""Single exact search for a same-row one/two/three-layer residual path.

Only actual source branches form a query. The target Gate supplies its metric
at every distance. No predicted state enters the real residual or true online
history. Key storage is rebuilt in place between drained requests, not copied
into another full library. This module starts no build, job or GPU operation.
"""
from pathlib import Path
import importlib.util
import math
import os

from .common import check_lease
from .cpu_borrowed_inputs import BorrowedNativeCpuRequest

NAME='moe_cpu_direct_lookahead_v1'
DEFAULT_BUILD=Path('/opt/moe/data/execution/deepseek_cpu_direct_lookahead_v1/native')
SOURCE=Path(__file__).with_suffix('.cpp')


def source_for(target,lead):
    if type(target) is not int or not 2<=target<=26 or type(lead) is not int or lead not in (1,2,3):
        raise ValueError('Direct lookahead requires physical targets2..26 and distance1..3')
    return max(0,target-lead)


def targets_at_source(source,lead):
    source_for(2,lead)
    if type(source) is not int or not 0<=source<=25:raise ValueError('Expected physical source0..25')
    return tuple(target for target in range(2,27) if source_for(target,lead)==source)


def path_for(target,lead):
    return tuple(key for layer in range(source_for(target,lead),target)
                 for key in (('ffn',layer),('a',layer+1)))


def compose_reference(source,values,output=None):
    """Independent ATen reference; native composition is explicit opt-in."""
    import torch
    def vector(value):
        if (not isinstance(value,torch.Tensor) or value.device.type!='cpu'
                or value.dtype!=torch.bfloat16 or value.numel()!=2048):
            raise ValueError('Direct paths require CPU BF16[2048] vectors')
        return value.detach().reshape(-1)
    z=vector(source)
    if not values:return z,True
    if len(values)%2 or len(values)>6:raise ValueError('Expected one to three ordered m/a pairs')
    increments=[vector(value) for value in values]
    with torch.inference_mode():
        if output is None:
            state=z
            for increment in increments:state=state+increment
        else:
            if (not isinstance(output,torch.Tensor) or not output.is_contiguous()
                    or output.is_neg() or output.is_conj()):
                raise ValueError('Direct output must be a dedicated contiguous BF16 row')
            state=vector(output)
            lo,hi=state.data_ptr(),state.data_ptr()+state.numel()*state.element_size()
            for value in (z,*increments):
                start=value.data_ptr();end=start+((value.numel()-1)*value.stride(0)+1)*value.element_size()
                if lo<end and start<hi:raise ValueError('Direct output must not overwrite real or historical inputs')
            torch.add(z,increments[0],out=state)
            for increment in increments[1:]:torch.add(state,increment,out=state)
        finite=bool(torch.isfinite(state).all())
        return (state if finite else z),finite


def _rebuild_keys(base,lead):
    """Replace contents of the existing two matrices and two value masks."""
    import torch
    from .history_evaluation import _normalized_projected
    records=sorted(base.records.values(),key=lambda record:str(record['id']))
    coordinates=[(str(record['id']),u) for record in records for u in range(1,len(record['a']))]
    if coordinates!=base.coordinates:raise ValueError('Direct keys require unchanged canonical row identities')
    if lead>1:
        for record in records:
            embeddings=record.get('embeddings')
            if (not isinstance(embeddings,torch.Tensor) or embeddings.device.type!='cpu'
                    or embeddings.dtype!=torch.bfloat16 or embeddings.shape!=record['a'][:,0].shape):
                raise ValueError('Source0 needs caller-owned original CPU BF16 embedding sidecars')
    for target in base.layers:
        check_lease(base.lease_path);source=source_for(target,lead);part=base.keys[target]
        if any(part[name][0].shape!=(len(coordinates),64) for name in ('a','old')):
            raise ValueError('Direct key capacity differs from the existing library')
        for name in ('a','old'):
            chunks=[]
            for record in records:
                if name=='a':value=record['a'][:,source]
                elif source:value=record['ffn'][:,source-1]
                else:
                    value=record['embeddings']
                chunks.append(value)
            projected,valid,zero=_normalized_projected(base.gate,target,torch.cat(chunks),64)
            full_offset=eligible_offset=0
            for chunk in chunks:
                n=len(chunk);destination=slice(eligible_offset,eligible_offset+n-1)
                origin=slice(full_offset+1,full_offset+n)
                for out,value in zip(part[name],(projected,valid,zero)):out[destination]=value[origin]
                full_offset+=n;eligible_offset+=n-1
        offset=0
        for record in records:
            n=len(record['a'])-1;destination=slice(offset,offset+n)
            part['value_a'][destination]=True;part['value_m'][destination]=True
            for layer in range(source,target):
                part['value_m'][destination]&=torch.isfinite(record['ffn'][1:,layer]).all(-1).numpy()
                part['value_a'][destination]&=torch.isfinite(record['a'][1:,layer+1]).all(-1).numpy()
            offset+=n


class DirectHistory:
    """A shared metadata view; it owns no second history/key/value bank."""
    def __init__(self,base,lead,*,composer=None,finite=None):
        self.base,self.lead,self.composer,self.finite=base,lead,composer,finite
    def __getattr__(self,name):return getattr(self.base,name)
    def for_request(self,record,*,audit=False):return DirectRequest(self,record,audit=audit)


def make_history(base,lead,*,composer=None,finite=None):
    """Call between fully drained requests; the old base cannot run in parallel.

    ``composer`` is the explicitly loaded native module, or None for the
    independent Python/ATen reference. ``finite`` may reuse the validated
    finite_batch helper; None preserves ATen finite checks at true commit.
    """
    source_for(2,lead)
    if tuple(base.layers)!=tuple(range(2,27)) or str(base.gate.device)!='cpu':
        raise ValueError('Direct history requires the existing CPU targets2..26 bank')
    if getattr(base,'_direct_active_requests',0):raise RuntimeError('Cannot rebuild keys under an active request')
    previous=getattr(base,'_direct_key_lead',None)
    # The untouched D1 matrices are the original M1 matrices bit for bit.
    if not (lead==1 and previous is None) and previous!=lead:
        # A failed build can have overwritten part of a matrix. Never let an
        # older view, or the untouched-D1 fast path, use a partially new plan.
        base._direct_key_lead=0
        _rebuild_keys(base,lead)
    base._direct_key_lead=lead
    return DirectHistory(base,lead,composer=composer,finite=finite)


class DirectRequest(BorrowedNativeCpuRequest):
    def __init__(self,history,record,*,audit=False):
        if getattr(history.base,'_direct_key_lead',None)!=history.lead:
            raise RuntimeError('This history view no longer owns the current key plan')
        super().__init__(history,record,audit=audit)
        history.base._direct_active_requests=getattr(history.base,'_direct_active_requests',0)+1
        self.next_source=None;self._open=self._broken=self._retired=False

    def begin_token(self,step):
        if self._open or self._broken:raise RuntimeError('Previous direct event did not drain')
        super().begin_token(step);self.next_source=0

    def reveal(self,branch,layer,value):
        branch='ffn' if branch=='m' else branch
        self._cpu_vector(value);key=branch,layer
        if (self.closed or self.step is None or branch not in ('a','ffn','e')
                or type(layer) is not int or layer<0 or (branch=='e' and layer!=0)
                or (branch=='a' and layer>26) or (branch=='ffn' and layer>25) or key in self.current):
            raise ValueError('Expected one newly revealed true direct-query branch')
        self.current[key]=self._borrow(value,'reveal')

    def _choose(self,matched):
        reason=next(('zero_query' if matched.zero[i] else 'nonfinite_query'
                     for i in (0,1) if not matched.valid[i]),None)
        best=None
        if reason is None:
            for area,winner in zip(('offline','online'),matched.winners):
                if winner.index<0:continue
                coordinate=(self.bank.coordinates[winner.index] if area=='offline'
                            else (self.ref['id'],winner.index))
                score=float(winner.score)
                if math.isfinite(score) and (best is None or score>best[0] or (score==best[0] and coordinate<best[1])):
                    best=score,coordinate,area
        raw=self.allowed_count+max(0,self.step-1)
        if reason is None and best is None:reason='no_history' if raw==0 else 'no_valid_candidate'
        return best,reason,raw

    def _values(self,target,best):
        _,(rid,u),area=best
        if area=='online':
            if rid!=self.ref['id'] or not 1<=u<self.step:raise ValueError('Direct online value crossed its causal cutoff')
            row=self.completed[u];return [row[key] for key in path_for(target,self.bank.lead)]
        row=self.bank.records[rid]
        if rid==self.ref['id'] or row['document_group']==self.ref['document_group'] or not 1<=u<len(row['a']):
            raise ValueError('Direct offline value crossed request/group isolation')
        return [row[branch][u,layer] for branch,layer in path_for(target,self.bank.lead)]

    def _one(self,target,source,z,query_a,query_m):
        matched=self.native.match(target,query_a,query_m,self.step)
        best,reason,raw=self._choose(matched);candidate=None;state=z
        if best is not None:
            values=self._values(target,best)
            compose=compose_reference if self.bank.composer is None else self.bank.composer.compose
            state,finite=compose(z,values)
            if finite:candidate=dict(request_id=best[1][0],decode_step=best[1][1])
            else:state=z;reason='nonfinite_composed_state';best=None
        state,ids,_=self.native.route(target,state,state,state,False)
        ids=ids.tolist()
        if len(ids)!=6 or len(set(ids))!=6 or any(type(i) is not int or not 0<=i<64 for i in ids):
            raise ValueError('Direct prediction returned invalid ranked Top6')
        if target in self.predicted:raise RuntimeError('A direct target was predicted twice')
        self.predicted.add(target)
        if self.step>=1:
            keys=matched.keys.numpy()
            for name,i in (('a',0),('old',1)):
                destination=self.online[target][name]
                destination[0][self.step]=keys[i];destination[1][self.step]=matched.valid[i];destination[2][self.step]=matched.zero[i]
        result=dict(ids=ids,state=state,candidate=candidate,fallback_reason=reason,
            target_layer=target,source_layer=source,distance=target-source,max_lead=self.bank.lead,
            raw_candidates=raw,valid_candidates=matched.valid_candidates,score=None if best is None else best[0],
            history_path=path_for(target,self.bank.lead),matching_calls=1,
            composition_backend='ATen_reference' if self.bank.composer is None else 'native',
            mode='direct_local_cpu_gamma',trigger='real_source_attention_E0')
        if self.return_audit:
            import numpy as np
            result.update(query_keys=matched.keys.numpy().copy(),query_valid=np.asarray(matched.valid,dtype=bool),
                          query_zero=np.asarray(matched.zero,dtype=bool))
        return result

    def advance(self,source,z):
        """Consume physical source0..25; exhaust the generator before advancing."""
        if (self.step is None or self._open or self._broken or type(source) is not int or not 0<=source<=25):
            raise ValueError('Invalid direct source event')
        if self.bank.lead==1 and self.next_source==0 and source==1:self.next_source=1
        if source!=self.next_source:raise ValueError('Direct sources must be consumed in physical order')
        self._cpu_vector(z);z=self._borrow(z,'residual')
        targets=targets_at_source(source,self.bank.lead)
        if targets:
            keys=(('a',source),('e',0) if source==0 else ('ffn',source-1))
            if any(key not in self.current for key in keys):raise ValueError('A direct source query has not been revealed')
            qa,qm=(self.current[key] for key in keys)
        self._open=True;complete=False;self.next_source+=1
        try:
            for target in targets:yield self._one(target,source,z,qa,qm)
            complete=True
        finally:
            self._open=False
            if not complete:self._broken=True

    def first(self,target,z):
        if self.bank.lead!=1:raise ValueError('Use advance(source,z) for multi-layer direct prediction')
        source_for(target,1);values=tuple(self.advance(target-1,z))
        if len(values)!=1 or values[0]['target_layer']!=target:raise RuntimeError('D1 direct boundary differs')
        return values[0]
    predict=first

    def finish_token(self):
        check_lease(self.bank.lease_path)
        required={('a',l) for l in range(1,27)}|{('ffn',l) for l in range(26)}
        if self.bank.lead>1:required|={('a',0),('e',0)}
        if (self.step is None or self._open or self._broken or self.next_source!=26
                or not required.issubset(self.current) or self.predicted!=set(self.bank.layers)):
            raise ValueError('Cannot publish an incomplete direct true token')
        step,completed=self.step,self.current
        if step>=1:
            start=source_for(2,self.bank.lead)
            names=tuple(key for layer in range(start,26) for key in (('ffn',layer),('a',layer+1)))
            values=[completed[key] for key in names]
            if self.bank.finite is None:
                import torch
                flags=[bool(torch.isfinite(value).all()) for value in values]
            else:flags=self.bank.finite.finite_batch(values)
            if len(flags)!=len(names) or any(type(flag) is not bool for flag in flags):
                raise RuntimeError('Direct path finite flags are incomplete')
            valid=dict(zip(names,flags))
            for target in self.bank.layers:
                source=source_for(target,self.bank.lead)
                self.online[target]['value_a'][step]=all(valid['a',layer] for layer in range(source+1,target+1))
                self.online[target]['value_m'][step]=all(valid['ffn',layer] for layer in range(source,target))
        self.completed.append(completed);self.version+=1
        self.step,self.current,self.next_source=None,{},None
    commit_token=finish_token

    def end_request(self):
        if self._retired:raise RuntimeError('Direct request already retired')
        super().end_request();self._retired=True
        self.bank.base._direct_active_requests-=1


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension,BuildExtension
    from .common import atomic_json,now,sha_file
    if torch.cuda.is_initialized():raise RuntimeError('Direct composition build must remain CPU-only')
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True);previous=Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME,packages=[],py_modules=[],ext_modules=[CppExtension(NAME,[str(SOURCE)],
            extra_compile_args=['-O2','-g0','-ffp-contract=off'])],
            cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(directory),'--build-temp',str(directory/'objects')])
    finally:os.chdir(previous)
    files=list(directory.glob(NAME+'*.so'))
    if len(files)!=1 or torch.cuda.is_initialized():raise RuntimeError('Direct CPU build output differs')
    result=dict(passed=True,torch=torch.__version__,source_sha256=sha_file(SOURCE),extension=str(files[0]),
        extension_sha256=sha_file(files[0]),cuda_initialized=False,at=now())
    atomic_json(directory/'build.json',result);return result


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json,sha_file
    directory=Path(directory).resolve();receipt=read_json(directory/'build.json');artifact=Path(receipt['extension']).resolve()
    if (not receipt.get('passed') or receipt['torch']!=torch.__version__ or receipt['cuda_initialized'] is not False
            or receipt['source_sha256']!=sha_file(SOURCE) or artifact.parent!=directory
            or receipt['extension_sha256']!=sha_file(artifact)):
        raise ValueError('Direct composition binary identity differs')
    spec=importlib.util.spec_from_file_location(NAME,artifact)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
