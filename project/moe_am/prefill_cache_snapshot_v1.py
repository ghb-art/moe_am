"""Read-only prefill-cache metadata snapshots and idealized CPU replay.

No model/GPU is initialized by import. Snapshotting does not reap events,
touch recency, allocate expert tensors, or add a device synchronization. Event
queries are non-atomic observations; replay assumes all events were ready and
does not model timing after the snapshot. The original decoder cache classes
and original replay code are not modified on disk.
"""
import time
from unittest.mock import patch

from .expert_cache_runtime import ExpertSlotCache
from .expert_cache_segmented192 import SegmentedExpertSlotCache
from .expert_cache_layer_distance import LayerDistanceExpertSlotCache
from . import cache_layer_distance_exploration_v1 as sim
from . import cache_order_diagnostic_v1 as order

POLICIES=('lru_first1','segmented192_first1','distance_first1')
SIM_POLICY={'lru_first1':'lru_first1','segmented192_first1':'segmented192_first1',
            'distance_first1':'distance_lru_first1'}


def _key(value):
    if (not isinstance(value,(tuple,list)) or len(value)!=2 or
            any(type(x) is not int for x in value) or not 1<=value[0]<=26 or not 0<=value[1]<64):
        raise ValueError('Invalid physical expert identity')
    return tuple(value)


def capture_metadata(cache,phase,observer,*,policy,request_id,prompt_length,first_token,kv_length):
    """Observe the actual owner-thread cache at the prefill/decode boundary."""
    if (policy not in POLICIES or not isinstance(request_id,str) or not request_id or
            type(prompt_length) is not int or prompt_length<1 or type(kv_length) is not int or
            kv_length!=prompt_length or type(first_token) is not int or first_token<0):
        raise ValueError('Invalid prefill identity')
    expected={'lru_first1':ExpertSlotCache,'segmented192_first1':SegmentedExpertSlotCache,
              'distance_first1':LayerDistanceExpertSlotCache}[policy]
    if type(cache) is not expected:raise ValueError('Cache class does not match policy')
    cache._check()
    if (len(cache._slots)!=320 or cache.poisoned or cache.closed or cache._untracked_transfer or
            phase.active is not None or not phase.prefill_complete or phase.decode_forwards!=0 or
            phase.awaiting is not None or phase.gate_started or phase.in_gate or phase.window_open or
            getattr(cache,'_batch_keys',None) is not None or
            observer.step is not None or observer.next_step!=0 or observer.pending or observer.events or
            set(observer.counts)!=set(range(2,27)) or any(len(values)!=64 or any(values) for values in observer.counts.values()) or
            cache.stats['prefetch_started'] or cache.stats['prefetch_skipped']):
        raise ValueError('Not a complete no-prefetch prefill boundary')
    if (not hasattr(observer.predictor,'completed') or observer.predictor.completed or observer.predictor.step is not None
            or observer.predictor.events or observer.predictor.current or observer.predictor.version!=0):
        raise ValueError('Online predictor history is not empty')
    start=time.monotonic_ns();tokens=[]
    def token_id(token):
        if token is None:return None
        for i,old in enumerate(tokens):
            if old is token:return i
        tokens.append(token);return len(tokens)-1
    slots=[]
    for i,slot in enumerate(cache._slots):
        slots.append({'index':i,'key':None if slot.key is None else list(_key(slot.key)),
            'touched':slot.touched,'generation':slot.generation,'pins':slot.pins,
            'transfer_token':token_id(slot.transfer),'fence_tokens':[token_id(x) for x in slot.fences]})
    pending=[token_id(token) for token in cache.transport.pending]
    if len(pending)!=2:raise ValueError('Expected exactly two staging slots')
    observations=[{'id':i,'ready':bool(token.query())} for i,token in enumerate(tokens)]
    end=time.monotonic_ns()
    index={id(slot):i for i,slot in enumerate(cache._slots)}
    mapping=[{'key':list(_key(key)),'slot_index':index[id(slot)]} for key,slot in cache._by_key.items()]
    metadata={'schema':'prefill-cache-metadata-v1','policy':policy,'request_id':request_id,
        'prompt_length':prompt_length,'kv_length':kv_length,'first_generated_token_id':first_token,
        'decode_step':0,'online_completed':0,'frequency_nonzero':0,'capacity':320,
        'snapshot_monotonic_start_ns':start,'snapshot_monotonic_end_ns':end,
        'observations_not_atomic':True,'slots':slots,'mapping':mapping,'clock':cache._clock,
        'cache_stats':dict(cache.stats),'transport':{'started':cache.transport.started,
            'waits':cache.transport.waits,'skipped':cache.transport.skipped,'pending_tokens':pending},
        'events':observations,'phase':{'active':phase.active,'prefill_complete':phase.prefill_complete,
            'decode_forwards':phase.decode_forwards,'expected':phase.expected,'awaiting':phase.awaiting,
            'gate_started':phase.gate_started,'in_gate':phase.in_gate,'window_open':phase.window_open}}
    if policy=='segmented192_first1':
        metadata['replacement']={'kind':'segmented192','protected_limit':cache.protected_limit,
            'probation':[list(x) for x in cache.probation], 'protected':[list(x) for x in cache.protected],
            'batch_order':[list(x) for x in cache._batch_order], 'batch_offset':cache._batch_offset}
    elif policy=='distance_first1':
        metadata['replacement']={'kind':'distance','buckets':{str(k):[list(x) for x in v] for k,v in cache.buckets.items()},
            'cursor':cache.cursor,'phase_layer':cache.phase_layer,'gate_known':cache.gate_known,
            'batch_order':[list(x) for x in cache._batch_order], 'batch_offset':cache._batch_offset,
            'starting_key':cache._starting_key}
    else:metadata['replacement']={'kind':'lru'}
    validate_metadata(metadata)
    return metadata


def validate_metadata(snapshot):
    if (not isinstance(snapshot,dict) or snapshot.get('schema')!='prefill-cache-metadata-v1'
            or snapshot.get('policy') not in POLICIES or snapshot.get('capacity')!=320
            or not isinstance(snapshot.get('request_id'),str) or not snapshot['request_id']
            or type(snapshot.get('prompt_length')) is not int or snapshot['prompt_length']<1
            or snapshot.get('kv_length')!=snapshot['prompt_length']
            or type(snapshot.get('first_generated_token_id')) is not int or snapshot['first_generated_token_id']<0
            or snapshot.get('decode_step')!=0 or snapshot.get('online_completed')!=0
            or snapshot.get('frequency_nonzero')!=0 or snapshot.get('observations_not_atomic') is not True):
        raise ValueError('Malformed prefill snapshot identity')
    start,end=snapshot.get('snapshot_monotonic_start_ns'),snapshot.get('snapshot_monotonic_end_ns')
    if type(start) is not int or type(end) is not int or not 0<start<=end:raise ValueError('Invalid observation interval')
    phase=snapshot.get('phase',{})
    if (phase.get('active') is not None or phase.get('prefill_complete') is not True or phase.get('decode_forwards')!=0
            or phase.get('expected')!=27 or phase.get('awaiting') is not None or phase.get('gate_started') is not False
            or phase.get('in_gate') is not False or phase.get('window_open') is not False):
        raise ValueError('Invalid prefill phase')
    events=snapshot.get('events');slots=snapshot.get('slots');mapping=snapshot.get('mapping')
    if (not isinstance(events,list) or any(not isinstance(x,dict) or x.get('id')!=i or type(x.get('ready')) is not bool
            for i,x in enumerate(events)) or not isinstance(slots,list) or len(slots)!=320
            or not isinstance(mapping,list)):
        raise ValueError('Invalid event or slot inventory')
    token_ids=set(range(len(events)));key_to_slot={};touches=[]
    for i,slot in enumerate(slots):
        if not isinstance(slot,dict) or slot.get('index')!=i or type(slot.get('pins')) is not int or slot['pins']!=0:
            raise ValueError('Invalid slot index or active lease')
        for field in ('generation','touched'):
            if type(slot.get(field)) is not int or slot[field]<0:raise ValueError('Invalid slot recency or generation')
        refs=slot.get('fence_tokens');transfer=slot.get('transfer_token')
        if (not isinstance(refs,list) or any(type(x) is not int or x not in token_ids for x in refs)
                or transfer is not None and (type(transfer) is not int or transfer not in token_ids)):
            raise ValueError('Invalid slot event references')
        key=slot.get('key')
        if key is None:
            if transfer is not None or refs:raise ValueError('Empty slot has outstanding work')
        else:
            key=_key(key)
            if key in key_to_slot or slot['touched']==0 or slot['generation']==0:raise ValueError('Invalid resident identity')
            key_to_slot[key]=i;touches.append(slot['touched'])
    if len(touches)!=len(set(touches)) or type(snapshot.get('clock')) is not int or snapshot['clock']<max(touches,default=0):
        raise ValueError('Recency clock is inconsistent')
    mapped={}
    for item in mapping:
        if not isinstance(item,dict):raise ValueError('Invalid mapping row')
        key=_key(item.get('key'));idx=item.get('slot_index')
        if key in mapped or type(idx) is not int or not 0<=idx<320:raise ValueError('Invalid mapping')
        mapped[key]=idx
    if mapped!=key_to_slot or len(key_to_slot)==0:raise ValueError('Slot and mapping identities differ')
    transport=snapshot.get('transport',{});pending=transport.get('pending_tokens')
    if (not isinstance(pending,list) or len(pending)!=2 or
            any(x is not None and (type(x) is not int or x not in token_ids) for x in pending) or
            any(type(transport.get(x)) is not int or transport[x]<0 for x in ('started','waits','skipped'))):
        raise ValueError('Invalid staging metadata')
    stats=snapshot.get('cache_stats',{})
    if (any(type(v) is not int or v<0 for v in stats.values()) or stats.get('prefetch_started')!=0
            or stats.get('prefetch_skipped')!=0 or stats.get('demand_misses')!=transport['started']):
        raise ValueError('Invalid prefill copy counters')
    replacement=snapshot.get('replacement',{});kind=replacement.get('kind')
    expected={'lru_first1':'lru','segmented192_first1':'segmented192','distance_first1':'distance'}[snapshot['policy']]
    if kind!=expected:raise ValueError('Replacement strategy differs')
    if kind=='segmented192':
        if replacement.get('protected_limit')!=192 or replacement.get('batch_order')!=[] or replacement.get('batch_offset')!=0:
            raise ValueError('Segment metadata invalid')
        keys=[_key(x) for name in ('probation','protected') for x in replacement[name]]
        if len(replacement['protected'])>192 or len(keys)!=len(set(keys)) or set(keys)!=set(key_to_slot):
            raise ValueError('Segments do not cover residents')
    if kind=='distance':
        buckets=replacement.get('buckets')
        if (not isinstance(buckets,dict) or set(buckets)!={str(x) for x in range(1,27)}
                or replacement.get('phase_layer')!=26 or replacement.get('cursor')!=1
                or replacement.get('gate_known') is not True or replacement.get('batch_order')!=[]
                or replacement.get('batch_offset')!=0 or replacement.get('starting_key') is not None):
            raise ValueError('Distance phase or buckets invalid')
        keys=[_key(key) for layer,values in buckets.items() for key in values if _key(key)[0]==int(layer)]
        if len(keys)!=sum(len(v) for v in buckets.values()) or len(keys)!=len(set(keys)) or set(keys)!=set(key_to_slot):
            raise ValueError('Distance buckets do not cover residents')
    return True


def replay_from_snapshot(snapshot,item,events,ordering='sorted_all'):
    """Replay decode from restored logical metadata with ideal ready copies."""
    validate_metadata(snapshot)
    if snapshot['request_id']!=item['rid']:raise ValueError('Snapshot request differs')
    if any(not x['ready'] for x in snapshot['events']):
        raise ValueError('Unready snapshot cannot be called an all-ready restoration')
    policy=snapshot['policy'];name=SIM_POLICY[policy];slots=snapshot['slots'];rep=snapshot['replacement']
    cls={'lru_first1':sim.DemandLRU,'segmented192_first1':sim.SegmentedLRU,
         'distance_first1':sim.LayerDistanceLRU}[policy]
    original=cls.__init__
    def initialize(cache,*args,**kwargs):
        original(cache,*args,**kwargs)
        if policy=='lru_first1':
            for slot in sorted((x for x in slots if x['key'] is not None),key=lambda x:(x['touched'],x['index'])):
                cache.entries[_key(slot['key'])]=None
        elif policy=='segmented192_first1':
            for key in rep['probation']:cache.probation[_key(key)]=None
            for key in rep['protected']:cache.protected[_key(key)]=None
        else:
            for layer,keys in rep['buckets'].items():
                for key in keys:cache.buckets[int(layer)][_key(key)]=None
            cache.size=sum(len(v) for v in cache.buckets.values());cache.cursor=rep['cursor']
    with patch.object(cls,'__init__',initialize):
        total,selection=order.replay(item,events,name,ordering)
    return total,selection
