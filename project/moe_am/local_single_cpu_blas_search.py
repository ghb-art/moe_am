"""Isolated CPU search audit against NumPy's already-loaded ILP64 OpenBLAS.

This is NOT wired into inference. It borrows existing contiguous FP32 key
matrices, performs two 64-D SGEMVs independently, then masks/arbitrates with
the current first-stage rules. No historical matrix is constructed or copied.
C++/NumPy score or selection equality is never presumed: use the audits.
"""
from __future__ import annotations
import contextlib
import ctypes
import hashlib
import io
import os
from pathlib import Path
import subprocess

SOURCE=Path(__file__).parent/'native/local_single_cpu_blas_search.cpp'
ROOT=Path('/opt/moe/data/execution/local_single_cpu_blas_search_v1')


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def loaded_numpy_openblas(maps_text):
    paths=set()
    for line in maps_text.splitlines():
        fields=line.split(maxsplit=5)
        if len(fields)==6 and '/numpy.libs/' in fields[5] and 'openblas64_' in fields[5].lower():
            paths.add(fields[5])
    if len(paths)!=1:raise RuntimeError('Expected exactly one loaded NumPy ILP64 OpenBLAS instance')
    path=Path(next(iter(paths)))
    if not path.is_file():raise RuntimeError('Loaded NumPy OpenBLAS path is unavailable')
    return path


def build(output_directory=ROOT/'build'):
    """Explicit compile step; caller must run inside an admitted CPU guard."""
    folder=Path(output_directory).resolve()
    if not folder.is_relative_to(ROOT.resolve()):raise ValueError('Build must remain inside dedicated execution directory')
    folder.mkdir(parents=True,exist_ok=True)
    src_sha=sha256(SOURCE);library=folder/'libmoe_cpu_blas_search.so'
    compiler=os.environ.get('CXX','c++')
    flags=['-std=c++17','-O2','-fPIC','-shared','-fno-fast-math','-ffp-contract=off']
    command=[compiler,*flags,str(SOURCE),'-o',str(library),'-ldl']
    subprocess.run(command,check=True,capture_output=True,text=True)
    if sha256(SOURCE)!=src_sha or not library.is_file() or library.is_symlink():
        raise RuntimeError('Source changed or compiled library unavailable')
    version=subprocess.run([compiler,'--version'],check=True,capture_output=True,text=True).stdout.splitlines()[0]
    return library,{'source_sha256':src_sha,'library_sha256':sha256(library),
                    'compiler':version,'flags':flags,'library':str(library)}


class Search:
    """Own a reference to the already-mapped NumPy OpenBLAS; no implicit build."""
    def __init__(self,library,*,expected_openblas_sha256=None):
        import numpy as np
        # Ensure NumPy has loaded its own backend without introducing a new BLAS.
        np.ones((1,1),np.float32) @ np.ones((1,),np.float32)
        path=loaded_numpy_openblas(Path('/proc/self/maps').read_text())
        digest=sha256(path)
        if expected_openblas_sha256 is not None and digest!=expected_openblas_sha256:
            raise ValueError('Mapped NumPy OpenBLAS SHA differs from audit binding')
        config_capture=io.StringIO()
        with contextlib.redirect_stdout(config_capture):np.show_config()
        numpy_config=config_capture.getvalue()
        provider=ctypes.CDLL(str(path),mode=os.RTLD_NOW|os.RTLD_NOLOAD)
        getter=None;getter_name=None
        for candidate in ('scipy_openblas_get_config64_','openblas_get_config64_'):
            try:getter=getattr(provider,candidate);getter_name=candidate;break
            except AttributeError:continue
        if getter is None:raise RuntimeError('Mapped OpenBLAS ILP64 config symbol unavailable')
        getter.argtypes=[];getter.restype=ctypes.c_char_p
        raw_config=getter()
        if not raw_config:raise RuntimeError('Mapped OpenBLAS configuration unavailable')
        openblas_config=raw_config.decode('utf-8','strict')
        if 'USE64BITINT' not in openblas_config.upper():
            raise RuntimeError('Mapped OpenBLAS does not report ILP64')
        self.library=ctypes.CDLL(str(Path(library).resolve()))
        self.library.search_open_loaded.argtypes=[ctypes.c_char_p];self.library.search_open_loaded.restype=ctypes.c_void_p
        self.library.search_symbol.argtypes=[ctypes.c_void_p];self.library.search_symbol.restype=ctypes.c_char_p
        self.library.search_resolved_path.argtypes=[ctypes.c_void_p];self.library.search_resolved_path.restype=ctypes.c_char_p
        self.library.search_close.argtypes=[ctypes.c_void_p];self.library.search_close.restype=None
        p=ctypes.c_void_p; i=ctypes.c_int; n=ctypes.c_int64; f=ctypes.c_float
        self.library.search_area.argtypes=[p,n,p,p,p,p,p,p,p,p,i,i,i,p,p,p,p,p,p,p]
        self.library.search_area.restype=i
        self.library.search_choose.argtypes=[n,f,ctypes.c_char_p,n,n,f,ctypes.c_char_p]
        self.library.search_choose.restype=i
        self.context=self.library.search_open_loaded(os.fsencode(path))
        if not self.context:raise RuntimeError('Existing NumPy ILP64 OpenBLAS SGEMV symbol unavailable')
        resolved=Path(os.fsdecode(self.library.search_resolved_path(self.context)))
        original_stat=path.stat();resolved_stat=resolved.stat()
        if (original_stat.st_dev,original_stat.st_ino)!=(resolved_stat.st_dev,resolved_stat.st_ino):
            self.close();raise RuntimeError('Resolved SGEMV address belongs to a different mapped object')
        self.description={'mapped_openblas_path':str(path),'mapped_openblas_sha256':digest,
                          'resolved_symbol_object_path':str(resolved),
                          'resolved_object_sha256':sha256(resolved),
                          'mapped_device':original_stat.st_dev,'mapped_inode':original_stat.st_ino,
                          'resolved_device':resolved_stat.st_dev,'resolved_inode':resolved_stat.st_ino,
                          'openblas_config_symbol':getter_name,'openblas_config':openblas_config,
                          'numpy_build_config':numpy_config,
                          'numpy_build_config_mentions_ilp64':('USE64BITINT' in numpy_config.upper() or 'ILP64' in numpy_config.upper()),
                          'symbol':self.library.search_symbol(self.context).decode('ascii'),
                          'numpy_version':np.__version__,
                          'requested_symbol_abi':'ILP64 symbol and provider reports USE64BITINT; NumPy matmul binding remains untraced',
                          'linkage':'RTLD_NOLOAD on a NumPy-packaged mapped object; NumPy matmul binding address not independently traced'}

    def close(self):
        if self.context:
            self.library.search_close(self.context);self.context=None
    def __enter__(self):return self
    def __exit__(self,*unused):self.close()

    def area(self,a,m,qa,qm,va,vm,value_a,value_m,*,a_valid=True,m_valid=True,online=False):
        import numpy as np
        if not self.context:raise RuntimeError('Closed search context')
        if any(not isinstance(x,np.ndarray) for x in (a,m,qa,qm,va,vm,value_a,value_m)):
            raise TypeError('Inputs must be existing NumPy arrays')
        if a.ndim!=2 or a.shape[1]!=64:raise ValueError('Expected [rows,64] first key matrix')
        n=a.shape[0]
        for x in (a,m,qa,qm,va,vm,value_a,value_m):
            if not x.flags.aligned or x.ctypes.data % x.dtype.alignment:
                raise ValueError('Inputs must satisfy native dtype alignment')
        for x in (a,m):
            if x.shape!=(n,64) or x.dtype!=np.float32 or not x.flags.c_contiguous:
                raise ValueError('Key matrices must be contiguous FP32 [rows,64]')
        for x in (qa,qm):
            if x.shape!=(64,) or x.dtype!=np.float32 or not x.flags.c_contiguous:
                raise ValueError('Queries must be contiguous FP32 [64]')
        for x in (va,vm,value_a,value_m):
            if x.shape!=(n,) or x.dtype!=np.bool_ or not x.flags.c_contiguous:
                raise ValueError('Validity masks must be contiguous NumPy bool vectors')
        if any(type(x) is not bool for x in (a_valid,m_valid,online)):
            raise ValueError('Query validity and area must be explicit booleans')
        sa=np.empty(n,np.float32);sm=np.empty(n,np.float32);scores=np.empty(n,np.float32);mask=np.empty(n,np.bool_)
        valid=ctypes.c_int64();index=ctypes.c_int64();best=ctypes.c_float()
        args=[self.context,n,*[x.ctypes.data for x in (a,m,qa,qm,va,vm,value_a,value_m)],
              int(a_valid),int(m_valid),int(online),*[x.ctypes.data for x in (sa,sm,scores,mask)],
              ctypes.byref(valid),ctypes.byref(index),ctypes.byref(best)]
        code=self.library.search_area(*args)
        if code:raise RuntimeError('Native search rejected inputs: '+str(code))
        return {'attention_scores':sa if a_valid else None,'moe_scores':sm if m_valid else None,
                'masked_scores':scores if a_valid and m_valid else None,'valid_mask':mask,
                'valid_count':valid.value,'best_index':index.value,'best_score':best.value if index.value>=0 else None,
                'scratch_bytes':int(sa.nbytes+sm.nbytes+scores.nbytes+mask.nbytes)}

    def choose(self,off,on,offline_coordinates,request_id):
        """Resolve two area maxima with current exact coordinate tie policy."""
        oi,ni=off['best_index'],on['best_index']
        rid,step=offline_coordinates[oi] if oi>=0 else ('',0)
        if not isinstance(rid,str) or not isinstance(request_id,str):raise TypeError('Request IDs must be strings')
        try:rid_b=rid.encode('ascii');request_b=request_id.encode('ascii')
        except UnicodeEncodeError as exc:raise ValueError('Audit restricts request IDs to ASCII') from exc
        if b'\0' in rid_b or b'\0' in request_b:raise ValueError('NUL in coordinate')
        area=self.library.search_choose(oi,off['best_score'] if oi>=0 else 0.0,rid_b,step,
                                        ni,on['best_score'] if ni>=0 else 0.0,request_b)
        if area not in (-1,0,1):raise RuntimeError('Native coordinate selection failed')
        return None if area<0 else ('offline',offline_coordinates[oi],oi) if area==0 else ('online',(request_id,ni),ni)


def numpy_area(a,m,qa,qm,va,vm,value_a,value_m,*,a_valid=True,m_valid=True,online=False):
    """Reference operation sequence from LocalRequest._predict/first."""
    import numpy as np
    n=a.shape[0]
    valid=va & vm & value_a & value_m
    if online and n:valid[0]=False
    sa=a @ qa if a_valid else None
    sm=m @ qm if m_valid else None
    scores=None;idx=-1;best=None
    if a_valid and m_valid:
        scores=np.float32(.5)*(sa+sm)
        scores[~valid]=-np.inf
        if n and np.isfinite(scores).any():idx=int(np.argmax(scores));best=float(scores[idx])
    return {'attention_scores':sa,'moe_scores':sm,'masked_scores':scores,'valid_mask':valid,
            'valid_count':int(valid.sum()),'best_index':idx,'best_score':best}


def compare_area(left,right):
    """Explicit bit audit, not a tolerance-based equivalence claim."""
    import math
    import numpy as np
    differences={}
    for field in ('attention_scores','moe_scores','masked_scores'):
        a,b=left[field],right[field]
        if (a is None)!=(b is None):differences[field]='presence'
        elif a is not None:
            if a.shape!=b.shape:differences[field]='shape'
            else:
                count=int(np.count_nonzero(a.view(np.uint32)!=b.view(np.uint32)))
                if count:differences[field]=count
    if not np.array_equal(left['valid_mask'],right['valid_mask']):differences['valid_mask']='mismatch'
    for field in ('valid_count','best_index'):
        if left[field]!=right[field]:differences[field]=[left[field],right[field]]
    a,b=left['best_score'],right['best_score']
    if not (a==b or (isinstance(a,float) and isinstance(b,float) and math.isnan(a) and math.isnan(b))):
        differences['best_score']='mismatch'
    return differences
