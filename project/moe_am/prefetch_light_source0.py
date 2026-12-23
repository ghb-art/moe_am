"""Optional existing lean producer extended to source0's56-vector contract."""
from contextlib import contextmanager
import threading
import types


def snapshot(arena,step,tensor):
    if (threading.get_ident()!=arena.owner or arena.poisoned or arena.request_id is None
            or type(step) is not int or not 0<=step<arena.max_steps):
        raise RuntimeError('Invalid light source0 owner/request')
    if tuple(tensor.shape)!=(1,1,2048):
        arena.poisoned=True;raise ValueError('Expected one native BF16 vector shape')
    if arena.counts[step]>=56:
        arena.poisoned=True;raise RuntimeError('Native source0 capacity exhausted')
    key=id(tensor);arena._live[key]=arena._live.get(key,0)+1
    arena.counts[step]+=1
    arena.peak_retained_bytes=max(arena.peak_retained_bytes,len(arena._live)*4096)
    return tensor,4096


@contextmanager
def installed(ctx,enabled=True):
    if not enabled:yield dict(enabled=False);return
    from . import prefetch_direct_inputs as direct
    from .prefetch_light_producer import installed as lean
    if direct.VECTORS_PER_STEP!=56:
        raise RuntimeError('Source0 light producer requires the existing56-vector shim')
    with lean(ctx,enabled=True) as arena:
        before=arena.snapshot
        arena.snapshot=types.MethodType(snapshot,arena)
        try:yield dict(enabled=True,vectors_per_token=56,new_tensor_storage_bytes=0)
        finally:arena.snapshot=before
