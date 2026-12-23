"""Experimental native MoE-only SGEMV using NumPy's existing attention score."""
from __future__ import annotations
import ctypes
from pathlib import Path
from .local_single_cpu_blas_search import Search


class CachedSearch(Search):
    def __init__(self,library,**kwargs):
        super().__init__(library,**kwargs)
        p=ctypes.c_void_p; i=ctypes.c_int; n=ctypes.c_int64
        self.library.search_area_cached.argtypes=[p,n,p,p,p,p,p,p,p,i,i,i,p,p,p,p,p,p]
        self.library.search_area_cached.restype=i

    def area_cached(self,m,qm,sa,va,vm,value_a,value_m,*,a_valid,m_valid,online):
        import numpy as np
        if not self.context:raise RuntimeError('Closed search context')
        if not isinstance(m,np.ndarray) or m.ndim!=2 or m.shape[1]!=64:
            raise ValueError('Expected [rows,64] MoE matrix')
        n=m.shape[0]
        arrays=(m,qm,va,vm,value_a,value_m)
        if any(not isinstance(x,np.ndarray) or not x.flags.aligned or not x.flags.c_contiguous for x in arrays):
            raise ValueError('Expected aligned contiguous NumPy arrays')
        if m.dtype!=np.float32 or qm.shape!=(64,) or qm.dtype!=np.float32:
            raise ValueError('Expected FP32 MoE matrix and query')
        if any(x.shape!=(n,) or x.dtype!=np.bool_ for x in (va,vm,value_a,value_m)):
            raise ValueError('Expected boolean masks')
        if any(type(x) is not bool for x in (a_valid,m_valid,online)):
            raise ValueError('Query validity and area must be booleans')
        if a_valid and (not isinstance(sa,np.ndarray) or sa.shape!=(n,) or sa.dtype!=np.float32
                        or not sa.flags.aligned or not sa.flags.c_contiguous):
            raise ValueError('Cached attention score must be contiguous FP32 [rows]')
        sm=np.empty(n,np.float32);scores=np.empty(n,np.float32);mask=np.empty(n,np.bool_)
        count=ctypes.c_int64();index=ctypes.c_int64();best=ctypes.c_float()
        args=[self.context,n,m.ctypes.data,qm.ctypes.data,sa.ctypes.data if a_valid else None,
              *[x.ctypes.data for x in (va,vm,value_a,value_m)],int(a_valid),int(m_valid),int(online),
              sm.ctypes.data,scores.ctypes.data,mask.ctypes.data,ctypes.byref(count),ctypes.byref(index),ctypes.byref(best)]
        code=self.library.search_area_cached(*args)
        if code:raise RuntimeError('Native cached search rejected inputs: '+str(code))
        return {'attention_scores':sa if a_valid else None,'moe_scores':sm if m_valid else None,
            'masked_scores':scores if a_valid and m_valid else None,'valid_mask':mask,
            'valid_count':count.value,'best_index':index.value,'best_score':best.value if index.value>=0 else None,
            'scratch_bytes':int(sm.nbytes+scores.nbytes+mask.nbytes)}
