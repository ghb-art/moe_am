"""Offline decode-only replay at a fixed number of expert slots, with one warm cache per policy."""
from __future__ import annotations

from pathlib import Path
import shutil
import struct
import subprocess

STANDARD_LAYOUT = (64,) + (34,)*6 + (33,)*19
POLICIES = ('lru','lfu','recent16','recent16_prob','shared_lru2','static_lru')
FIELDS = ('events','hits','misses','all6_hits','evictions','shared_hits','cross_layer_evictions',
          'shared_occupancy_sum','max_occupied')
ROW = struct.Struct('<'+'Q'*len(FIELDS))
HEADER = struct.Struct('<II')
U64 = struct.Struct('<Q')


def compile_sim(directory):
    """Compile the standard-library-only worker in the caller's output/scratch directory."""
    source = Path(__file__).with_name('cache_replay.cpp')
    out = Path(directory)/'cache_replay'
    out.parent.mkdir(parents=True,exist_ok=True)
    compiler = shutil.which('g++')
    if compiler is None:
        raise RuntimeError('g++ is required for cache replay')
    subprocess.run([compiler,'-std=c++17','-O2','-Wall','-Wextra','-pedantic',str(source),'-o',str(out)],check=True)
    return out


def _layout(override):
    if override is None:
        return STANDARD_LAYOUT
    if isinstance(override,dict):
        if set(override) not in (set(range(1,27)),set(range(2,27))):
            raise ValueError('Expected every physical layer, or all 25 nonresident layers')
        override = [override.get(i,64) for i in range(1,27)]
    sizes = tuple(override)
    if len(sizes)==25:
        sizes=(64,)+sizes
    if (len(sizes)!=26 or sizes[0]!=64 or sum(sizes)!=895 or
            any(type(value) is not int or not 6<=value<=64 for value in sizes)):
        raise ValueError('Layout must keep layer 1 resident, six or more per layer and 895 slots total')
    return sizes


def _validate_request(item, need_prob):
    import numpy as np
    rid, ids, probs = item
    ids = np.asarray(ids)
    if (not isinstance(rid,str) or not rid or ids.ndim!=3 or ids.shape[1:]!=(26,6)
            or not 0<=len(ids)<=64 or not np.issubdtype(ids.dtype,np.integer)
            or (ids.size and not (0<=ids.min() and ids.max()<64))):
        raise ValueError('Expected a request ID and 0..64 steps of integer [D,26,6] DeepSeek expert IDs')
    if need_prob and probs is None and len(ids)>1:
        raise ValueError('Previous-gate mixture requires the archived full gate probability rows')
    packed = None
    if need_prob and probs is not None:
        if np.shape(probs)!=(len(ids),26,64):
            raise ValueError('Expected [D,26,64] full gate probabilities')
        packed = np.ascontiguousarray(probs,dtype='<f4')
    return rid, np.ascontiguousarray(ids,dtype=np.uint8), packed


def iter_replay(binary, policies, requests, *, window=16, shared_per_layer=2, slots_override=None):
    """Yield (id, {policy: per-request result}). Caches and access history survive request boundaries.

    Each input is (id, native_ids[D,26,6], full_native_probabilities[D,26,64] or None).
    Native IDs within a layer are simultaneously protected, as in the live cache. Only the
    native probability vector of t-1 in the *same request* is used by recent16_prob.
    The sliding frequency window tracks completed earlier visits on the warm stream,
    including earlier requests. No prefill, prefetch, DMA, or queue timing is inferred.
    """
    policies = tuple(policies)
    if not policies or len(set(policies))!=len(policies) or set(policies)-set(POLICIES):
        raise ValueError(f'Expected distinct policies from {POLICIES}')
    if (type(window)!=int or not 1<=window<=512 or type(shared_per_layer)!=int or
            not 0<=shared_per_layer<=10 or ('static_lru' in policies and slots_override is None)):
        raise ValueError('Invalid window, shared quota or missing fixed layout')
    args=[str(binary),str(window),str(shared_per_layer),','.join(map(str,_layout(slots_override))),*policies]
    need_prob = 'recent16_prob' in policies
    size=(U64.size+len(STANDARD_LAYOUT)*ROW.size)*len(policies)
    seen=set()
    with subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as proc:
        try:
            for item in requests:
                rid,ids,probs = _validate_request(item, need_prob)
                if rid in seen:
                    raise ValueError(f'Duplicate request ID {rid}')
                seen.add(rid)
                proc.stdin.write(HEADER.pack(len(ids),int(probs is not None)))
                proc.stdin.write(ids.tobytes(order='C'))
                if probs is not None:
                    proc.stdin.write(probs.tobytes(order='C'))
                proc.stdin.flush()
                data=proc.stdout.read(size)
                if len(data)!=size:
                    raise RuntimeError('Metadata replay failed: '+proc.stderr.read().decode(errors='replace'))
                offset=0
                result={}
                for policy in policies:
                    elapsed,=U64.unpack_from(data,offset)
                    offset+=U64.size
                    layers={}
                    for i in range(1,27):
                        metrics=dict(zip(FIELDS,ROW.unpack_from(data,offset),strict=True))
                        offset+=ROW.size
                        if metrics['events']!=len(ids) or metrics['hits']+metrics['misses']!=6*len(ids):
                            raise RuntimeError('Native demand counts do not reconcile')
                        layers[i]=metrics
                    result[policy]=dict(request_id=rid,metadata_ns=elapsed,layers=layers)
                yield rid,result
            proc.stdin.close()
            if proc.wait()!=0:
                raise RuntimeError(proc.stderr.read().decode(errors='replace'))
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def replay(binary, policy, requests, **kwargs):
    """Return request records for one policy; iter_replay avoids retaining large studies."""
    return [result[policy] for _,result in iter_replay(binary,[policy],requests,**kwargs)]
