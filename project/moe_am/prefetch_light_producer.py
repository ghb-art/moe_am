"""Optional lean publication of immutable native vectors and fixed packets.

The native direct-input copier still validates byte geometry/device/dtype
before DMA. The producer retains the explicit shape, owner and capacity
contracts, and returns original inference tensors without detach or copying.
No stream/Event/storage capacity or prediction mathematics changes.
"""
from collections import Counter
from contextlib import contextmanager
import threading,time,types


def snapshot(arena,step,tensor):
    if (threading.get_ident()!=arena.owner or arena.poisoned or arena.request_id is None
            or type(step) is not int or not 0<=step<arena.max_steps):
        raise RuntimeError('Invalid light native-source owner/request')
    # Shape rank remains explicit; the native copier rechecks contiguous
    #2048-element BF16 storage/offset/device and rejects before submitting DMA.
    if tuple(tensor.shape)!=(1,1,2048):
        arena.poisoned=True;raise ValueError('Expected one native BF16 vector shape')
    if arena.counts[step]>=53:
        arena.poisoned=True;raise RuntimeError('Native-source capacity exhausted')
    key=id(tensor);arena._live[key]=arena._live.get(key,0)+1
    arena.counts[step]+=1
    arena.peak_retained_bytes=max(arena.peak_retained_bytes,len(arena._live)*4096)
    return tensor,4096


def release_sources(arena,sources):
    # Identical Tensor objects may legitimately fill multiple source fields.
    # Packet/native Tensor owners remain live through the completed D2H call.
    counts=Counter(map(id,sources))
    if any(arena._live.get(key,0)<count for key,count in counts.items()):
        raise RuntimeError('Unowned native-source reference release')
    for key,count in counts.items():
        remaining=arena._live[key]-count
        if remaining:arena._live[key]=remaining
        else:del arena._live[key]


def initialize_packets(pool):
    """One-time metadata preparation, outside any active request."""
    if getattr(pool,'_light_packet_initialized',False):return
    if pool.active or len(pool.packets)!=pool.max_steps*27:
        raise RuntimeError('Prepare fixed packets between requests')
    for index,packet in enumerate(pool.packets):
        step,offset=divmod(index,27)
        kind='begin' if offset==0 else 'finish' if offset==26 else 'predict'
        layer=offset+1 if kind=='predict' else None
        for name,value in (('kind',kind),('step',step),('layer',layer),('slot_index',index)):
            object.__setattr__(packet,name,value)
    pool._light_packet_initialized=True


def publish(pool,kind,step,*,model_stream,**fields):
    if (not pool.active or threading.get_ident()!=pool.owner or type(step) is not int
            or not 0<=step<pool.max_steps or kind not in ('begin','predict','finish')):
        raise ValueError('Invalid light input publication')
    layer=fields.get('layer')
    if kind=='predict' and (type(layer) is not int or not 2<=layer<=26):
        raise ValueError('Invalid target layer')
    if kind!='predict' and layer is not None:raise ValueError('Unexpected target layer')
    # Actual causal callers only publish these fields. Reject attempts to
    # replace fixed packet coordinates or protocol/Event ownership metadata.
    if set(fields)-{'layer','m','a','z','snapshot_bytes','branch_bytes'}:
        raise ValueError('Unsupported publication field')
    offset=0 if kind=='begin' else 26 if kind=='finish' else layer-1
    index=step*27+offset
    if index in pool.used:raise ValueError('Request packet reused before drain')
    packet=pool.packets[index]
    if (packet.kind!=kind or packet.step!=step or packet.layer!=layer or packet.slot_index!=index):
        raise RuntimeError('Fixed packet coordinates changed')
    pool.used.add(index)
    object.__setattr__(packet,'m',fields.get('m'))
    object.__setattr__(packet,'a',fields.get('a'))
    object.__setattr__(packet,'z',fields.get('z'))
    object.__setattr__(packet,'snapshot_bytes',fields.get('snapshot_bytes',0))
    object.__setattr__(packet,'branch_bytes',fields.get('branch_bytes',0))
    object.__setattr__(packet,'enqueue_ns',time.perf_counter_ns())
    object.__setattr__(packet,'generation',pool.generation)
    ready=None
    if kind!='begin':
        ready=pool.producer[index];ready.record(model_stream)
    object.__setattr__(packet,'ready',ready)
    return packet


@contextmanager
def installed(ctx,enabled=True,*,static_packets=True):
    if not enabled:yield;return
    from .cpu_background_actor import InputSlots
    from .prefetch_direct_inputs import BorrowedArena
    arena,pool=ctx.arena,ctx.background_pool
    if (not isinstance(arena,BorrowedArena) or ctx.active or pool.active
            or arena.request_id is not None or arena._live or arena.stream is not ctx.model_stream):
        raise RuntimeError('Install light producer between direct-input requests')
    previous={name:vars(arena).get(name) for name in ('snapshot','release_sources')}
    before=InputSlots.publish,InputSlots.stats
    if static_packets:initialize_packets(pool)
    arena.snapshot=types.MethodType(snapshot,arena)
    arena.release_sources=types.MethodType(release_sources,arena)
    def replacement(value,kind,step,**fields):
        if value is not pool:raise RuntimeError('Foreign light input pool')
        return publish(value,kind,step,model_stream=ctx.model_stream,**fields)
    def stats(value):
        result=before[1](value)
        if value is pool:
            result.update(light_native_snapshot=True,light_static_packets=static_packets,
                source_reference_tracking='per-object counts; native byte/device checks precede DMA')
        return result
    if static_packets:InputSlots.publish=replacement
    InputSlots.stats=stats
    try:yield arena
    finally:
        InputSlots.publish,InputSlots.stats=before
        for name,value in previous.items():
            if value is None:vars(arena).pop(name,None)
            else:setattr(arena,name,value)
