"""Guarded tiny CUDA safety smoke for bounded cache, not an inference test.

Synthetic integer payloads and routes only; no model weights are loaded. A
real CUDA Event must be observed pending before each in-flight case is accepted.
No elapsed-time or speed conclusion is produced.
"""
import argparse
import gc
import weakref
from pathlib import Path

from .common import atomic_json,check_lease,now,read_json,sha_file
from .local_single_pipeline import REVISION,budget,validate_config,verify
from .deepseek_13gb_native_smoke_v5 import (EXPERT_BYTES,TOTAL_LIMIT_BYTES,SampledMemoryGuard,
    nvml_compute_processes,validate_cap_probe_prior)

ROOT=Path('/opt/moe/data/results/bounded_wait_tiny_cuda_v1')
STAGE='bounded_wait_tiny_cuda'
SLEEP_CYCLES=100_000_000
SHAPE=(1024,)


def validate_job(job):
    if (job.get('stage')!=STAGE or job.get('gpu') is not True or not job.get('lease_path')
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve() or ROOT.is_symlink()
            or job.get('model_revision')!=REVISION or not job.get('identity') or not job.get('run_config_path')):
        raise ValueError('Expected dedicated guarded tiny bounded CUDA job')
    return True


def validate_cpu_prior(inputs):
    from .bounded_wait_tiny_cuda_tests_v1 import NAMES,PROJECT,RECEIPT,TEST_COUNT
    if RECEIPT.is_symlink() or not RECEIPT.is_file() or inputs.get(str(RECEIPT))!=sha_file(RECEIPT):
        raise ValueError('Tiny CPU receipt not bound')
    receipt=read_json(RECEIPT);sources=receipt.get('source_sha256')
    if (receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or type(TEST_COUNT) is not int or TEST_COUNT<1 or receipt.get('test_count')!=TEST_COUNT
            or not isinstance(sources,dict) or set(sources)!={str(PROJECT/name) for name in NAMES}):
        raise ValueError('Tiny CPU contracts incomplete')
    for path,want in sources.items():
        if sha_file(path)!=want:raise ValueError('Tiny CPU-tested source changed: '+path)
    log=Path(receipt['attempt'])/'worker.log'
    if (log.is_symlink() or not log.is_file() or inputs.get(str(log))!=sha_file(log)
            or receipt.get('worker_log_sha256')!=sha_file(log)):
        raise ValueError('Tiny CPU contract log differs')
    return {'receipt_sha256':sha_file(RECEIPT),'test_count':TEST_COUNT}


def validate_case(value):
    name=value.get('name') if isinstance(value,dict) else None
    required={'compute_fence','transfer_inflight','staging_exhaustion_abort'}
    if name not in required or value.get('pending_before_speculation') is not True:
        raise ValueError('Missing real pending CUDA boundary')
    for key in ('prefetch_skipped','mapping_unchanged','all_events_completed','cache_closed','transport_closed','all_leases_returned'):
        if value.get(key) is not True:raise ValueError('Tiny CUDA safety check failed: '+key)
    if name in ('compute_fence','transfer_inflight'):
        for key in ('chosen_victim_was_busy','native_demand_synchronized','native_data_exact','full_top6_pinned',
                    'token_history_committed','pending_immediately_before_demand'):
            if value.get(key) is not True:raise ValueError('Tiny demand/fence check failed: '+key)
        if type(value.get('actual_wait_sync_calls')) is not int or value['actual_wait_sync_calls']<1:
            raise ValueError('No actual demand synchronization observed')
        if type(value.get('pending_at_sync_count')) is not int or value['pending_at_sync_count']<1:
            raise ValueError('Demand sync did not observe pending CUDA work immediately before synchronization')
        if name=='compute_fence' and value.get('old_compute_snapshot_exact') is not True:
            raise ValueError('Delayed reader did not retain old data')
    elif (value.get('both_stages_pending') is not True or value.get('injected_exception_drained') is not True
          or value.get('native_demand_synchronized') is not None):
        raise ValueError('Tiny staging/exception drain differs')
    return True


def _event(torch,stream=None):
    event=torch.cuda.Event(enable_timing=False);event.record(stream or torch.cuda.current_stream('cuda:0'));return event


class PendingWitness:
    """Count waits while delegating every query/sync to the actual CUDA token."""
    def __init__(self,token):self.token=token;self.sync_count=0;self.pending_at_sync_count=0
    def query(self):return self.token.query()
    def synchronize(self):
        if not self.token.query():self.pending_at_sync_count+=1
        self.token.synchronize();self.sync_count+=1


def _release(cache,lease,event):
    if cache.poisoned:cache.release_after_poison(lease,event)
    else:cache.release(lease,event)


def _value(key):return key[0]*100+key[1]


def _check_value(torch,tensor,key):
    host=tensor.detach().to('cpu')
    if tuple(host.shape)!=SHAPE or host.dtype!=torch.int32 or not bool(torch.all(host==_value(key))):
        raise ValueError('Real transferred tensor value differs: '+repr(key))


def _release_immediate(torch,cache,lease):
    _release(cache,lease,_event(torch))


def make_cache(torch,tracker):
    from .expert_cache_bounded_wait_v1 import BoundedExpertSlotCache
    from .expert_cache_runtime import TorchBoundedPinnedTransfer
    slots=[(torch.empty(SHAPE,dtype=torch.int32,device='cuda:0'),) for _ in range(8)]
    stages=[(torch.empty(SHAPE,dtype=torch.int32,device='cpu',pin_memory=True),) for _ in range(2)]
    if not all(stage[0].is_pinned() for stage in stages):raise RuntimeError('Pinned staging unavailable')
    stream=torch.cuda.Stream(device='cuda:0')
    def lookup(key):return (torch.full(SHAPE,_value(key),dtype=torch.int32,device='cpu'),)
    transfer=TorchBoundedPinnedTransfer(lookup,stream,stages)
    cache=BoundedExpertSlotCache(slots,slot_bytes=4096,cache_budget_bytes=8*4096,transport=transfer,
        protected_limit=4,prior0=[[.1]*64 for _ in range(26)])
    tracker.extend(weakref.ref(x) for x in (cache,transfer,*[s[0] for s in slots],*[s[0] for s in stages]))
    if cache.transport is not transfer or any(cache._slots[i].value is not slots[i] for i in range(8)):
        raise RuntimeError('Tiny payload ownership differs')
    return cache,transfer,stream,slots


def warm_native_history(torch,cache,guard):
    """Construct 16 genuine completed synthetic token histories via public API."""
    for step in range(16):
        guard();cache.begin_decode_token(step)
        for layer in range(1,27):
            cache.set_phase(layer,gate_known=False);cache.set_phase(layer,gate_known=True)
            keys=[(layer,i) for i in range(6)];cache.begin_demand(keys)
            for key in keys:
                lease=cache.acquire(key);_release_immediate(torch,cache,lease)
            cache.end_demand()
        if cache.completed_tokens!=step:raise RuntimeError('History published before whole token')
        cache.commit_native_token()
    if cache.completed_tokens!=16 or len(cache.history)!=16 or cache.counts[0]!=16:
        raise RuntimeError('Synthetic history warmup incomplete')


def _populate_seven(torch,cache):
    # The first five misses in the next real batch must protect this last hit.
    for key in ((1,5),(2,0),(3,0),(4,0),(5,0),(6,0),(7,0)):
        lease=cache.acquire(key);_release_immediate(torch,cache,lease)


def _begin_waited_demand(torch,cache,guard,pending):
    cache.set_phase(1,gate_known=True);keys=[(1,i) for i in range(6)];cache.begin_demand(keys)
    old=set(cache._by_key)&set(keys);first=None
    if old!={(1,5)}:raise RuntimeError('Expected future native batch hit missing')
    for key in keys:
        guard()
        if key==(1,0) and pending.query():raise RuntimeError('Busy event completed before actual native demand')
        lease=cache.acquire(key)
        try:
            _check_value(torch,lease.slot[0],key)
            if key==(1,0):first=key not in old and (20,0) not in cache._by_key
            if not old<=set(cache._by_key):raise RuntimeError('Known native Top6 was evicted')
            old.add(key)
        finally:_release_immediate(torch,cache,lease)
    if not set(keys)<=set(cache._by_key):raise RuntimeError('Full native Top6 pin lost')
    cache.end_demand();return first


def _finish_token(torch,cache,guard):
    for layer in range(2,27):
        guard();cache.set_phase(layer,gate_known=False);cache.set_phase(layer,gate_known=True)
        keys=[(layer,i) for i in range(6)];cache.begin_demand(keys)
        for key in keys:
            lease=cache.acquire(key)
            try:_check_value(torch,lease.slot[0],key)
            finally:_release_immediate(torch,cache,lease)
        cache.end_demand()
    if cache.completed_tokens!=16:raise RuntimeError('Current token history published too early')
    cache.commit_native_token()
    if cache.completed_tokens!=17:raise RuntimeError('Native history commit missing')


def exercise_busy(torch,guard,*,kind,tracker):
    if kind not in ('compute_fence','transfer_inflight'):raise ValueError('Unknown busy case')
    cache,transfer,copy_stream,slots=make_cache(torch,tracker);held=None;held_event=None;compute=None;events=[]
    try:
        warm_native_history(torch,cache,guard);_populate_seven(torch,cache)
        torch.cuda.synchronize('cuda:0');target=(20,0);checksum=None
        if kind=='transfer_inflight':
            with torch.cuda.stream(copy_stream):torch.cuda._sleep(SLEEP_CYCLES)
            if not cache.prefetch(target):raise RuntimeError('Could not create pending target copy')
            token=cache._by_key[target].transfer
            if token is None or token.query():raise RuntimeError('Target copy is not actually pending')
            witness=PendingWitness(token);cache._by_key[target].transfer=witness;events.append(witness)
        else:
            held=cache.acquire(target);compute=torch.cuda.Stream(device='cuda:0')
            with torch.cuda.stream(compute):
                torch.cuda._sleep(SLEEP_CYCLES);checksum=held.slot[0].clone();held_event=PendingWitness(_event(torch,compute))
            tracker.append(weakref.ref(checksum))
            cache.release(held,held_event);held=None
            if held_event.query():raise RuntimeError('Compute fence is not actually pending')
            events.append(held_event)
        cache.begin_decode_token(16);cache.set_phase(1,gate_known=False)
        before={key:next(i for i,s in enumerate(cache._slots) if s is slot) for key,slot in cache._by_key.items()}
        attempts=cache.stats['bounded_chosen_different_victim_attempts'];waits=cache.stats['transfer_waits']
        if events[0].query():raise RuntimeError('Busy event completed before actual prefetch')
        if cache.prefetch((2,1)):raise RuntimeError('Busy chosen victim was overwritten by speculation')
        after={key:next(i for i,s in enumerate(cache._slots) if s is slot) for key,slot in cache._by_key.items()}
        if before!=after or cache.stats['bounded_chosen_different_victim_attempts']!=attempts+1:
            raise RuntimeError('Busy victim mapping or selected-victim accounting differs')
        first=_begin_waited_demand(torch,cache,guard,events[0])
        if not first or not events[0].query() or events[0].sync_count<1 or events[0].pending_at_sync_count<1:
            raise RuntimeError('Demand did not wait for and replace chosen victim')
        if kind=='transfer_inflight' and cache.stats['transfer_waits']<=waits:
            raise RuntimeError('Native demand transfer wait not counted')
        old_exact=None
        if checksum is not None:_check_value(torch,checksum,target);old_exact=True
        _finish_token(torch,cache,guard);cache.assert_consistent();cache.close()
        result={'name':kind,'pending_before_speculation':True,'prefetch_skipped':True,'mapping_unchanged':True,
            'chosen_victim_was_busy':True,'native_demand_synchronized':True,'native_data_exact':True,'full_top6_pinned':True,
            'pending_immediately_before_demand':True,'actual_wait_sync_calls':events[0].sync_count,
            'pending_at_sync_count':events[0].pending_at_sync_count,
            'token_history_committed':True,'old_compute_snapshot_exact':old_exact,
            'all_events_completed':all(e.query() for e in events),'cache_closed':cache.closed,'transport_closed':transfer.closed,
            'all_leases_returned':all(s.pins==0 for s in cache._slots)}
        validate_case(result);return result
    finally:
        if held is not None and not held._released:
            cache.poisoned=True
            # If recording the reader's event failed, drain that stream before
            # attaching a recovery fence; the default stream is not a proxy.
            if held_event is None and compute is not None:compute.synchronize()
            fence=held_event if held_event is not None else _event(torch)
            cache.release_after_poison(held,fence)
        if not cache.closed:cache.abort()


def exercise_staging_abort(torch,guard,tracker):
    cache,transfer,stream,slots=make_cache(torch,tracker);tokens=[]
    try:
        warm_native_history(torch,cache,guard);_populate_seven(torch,cache)
        lease=cache.acquire((20,0));_release_immediate(torch,cache,lease);torch.cuda.synchronize('cuda:0')
        scratch=[(torch.empty(SHAPE,dtype=torch.int32,device='cuda:0'),) for _ in range(2)]
        tracker.extend(weakref.ref(s[0]) for s in scratch)
        with torch.cuda.stream(stream):torch.cuda._sleep(SLEEP_CYCLES)
        for key,slot in zip(((3,63),(4,63)),scratch):
            token=transfer.try_start(slot,key)
            if token is None:raise RuntimeError('Could not fill both staging slots')
            tokens.append(token)
        if len(tokens)!=2 or any(token.query() for token in tokens):raise RuntimeError('Both staging copies must be pending')
        cache.begin_decode_token(16);cache.set_phase(1,gate_known=False)
        before={key:next(i for i,s in enumerate(cache._slots) if s is slot) for key,slot in cache._by_key.items()}
        if any(t.query() for t in tokens):raise RuntimeError('Staging completed before actual prefetch')
        if cache.prefetch((2,1)):raise RuntimeError('Full staging incorrectly admitted speculation')
        after={key:next(i for i,s in enumerate(cache._slots) if s is slot) for key,slot in cache._by_key.items()}
        if before!=after:raise RuntimeError('Full staging changed the cache mapping')
        try:raise RuntimeError('synthetic exception with pending H2D')
        except RuntimeError:cache.abort()
        for key,slot in zip(((3,63),(4,63)),scratch):_check_value(torch,slot[0],key)
        result={'name':'staging_exhaustion_abort','pending_before_speculation':True,'both_stages_pending':True,
            'prefetch_skipped':True,'mapping_unchanged':True,'injected_exception_drained':True,
            'native_demand_synchronized':None,'all_events_completed':all(t.query() for t in tokens),
            'cache_closed':cache.closed,'transport_closed':transfer.closed,
            'all_leases_returned':all(s.pins==0 for s in cache._slots)}
        validate_case(result);return result
    finally:
        if not cache.closed:cache.abort()


def run_released_case(torch,guard,*,kind):
    tracker=[]
    if kind=='staging_exhaustion_abort':result=exercise_staging_abort(torch,guard,tracker)
    else:result=exercise_busy(torch,guard,kind=kind,tracker=tracker)
    gc.collect()
    alive=sum(ref() is not None for ref in tracker)
    result['tracked_object_count']=len(tracker)
    result['tracked_objects_alive_after_scope']=alive
    if len(tracker)!=(14 if kind=='staging_exhaustion_abort' else 13 if kind=='compute_fence' else 12):
        raise RuntimeError('Tiny case resource tracking incomplete')
    if alive:raise RuntimeError('Tiny case leaked cache/transfer/slot/staging tensor references')
    result['tracked_objects_released']=True
    return result


def run(job):
    validate_job(job);record=read_json(job['run_config_path']);verify(record,ROOT)
    if record.get('identity')!=job['identity']:raise ValueError('Frozen tiny CUDA identity differs')
    from .bounded_wait_tiny_cuda_config_v1 import SPEC,validate_spec
    if record.get('inputs',{}).get(str(SPEC))!=validate_spec():raise ValueError('Tiny specification not bound')
    _,execution,_,_=validate_config(record['config']);check_lease(job['lease_path']);budget(16<<20,execution=execution)
    cpu_prior=validate_cpu_prior(record['inputs']);cap_prior=validate_cap_probe_prior(record)
    from .cache_transfer_probe import nvml_snapshot,enforce_device_limit
    from .deepseek_13gb_assembly_v2 import MemoryPlan,configure_allocator_cap
    from .cuda_driver_uuid import verify_current_cuda_uuid
    guard=SampledMemoryGuard(nvml_snapshot,enforce_device_limit,job['lease_path'],
        process_snapshot=nvml_compute_processes,fault_path=ROOT/(STAGE+'_fatal.json')).start()
    try:
        import torch
        if torch.__version__!='2.11.0+cu130' or torch.version.cuda!='13.0' or not callable(getattr(torch.cuda,'_sleep',None)):
            raise ValueError('Pinned runtime or CUDA sleep unavailable')
        plan=MemoryPlan(fixed_nonrouted_bytes=3_000_000_000,per_expert_bytes=EXPERT_BYTES,expert_slots=320,
            pinned_staging_slots=2,external_context_reserve=2_000_000_000,kv_reserve=900_000_000,
            workspace_reserve=800_000_000,prediction_reserve=300_000_000,allocator_slack=400_000_000,
            total_gpu_limit=TOTAL_LIMIT_BYTES)
        cap=configure_allocator_cap(torch,'cuda:0',plan,admitted=True,expected_torch_git=cap_prior['torch_git_commit'])
        torch.cuda.current_stream(device='cuda:0');torch.cuda.synchronize('cuda:0')
        binding=verify_current_cuda_uuid(torch,guard.latest['uuid'])
        if cap.physical_bytes!=cap_prior['device_total_bytes'] or binding['cuda_uuid']!=cap_prior['cuda_uuid']:
            raise ValueError('CUDA device differs from allocator probe')
        torch.cuda.reset_peak_memory_stats(0)
        cases=[run_released_case(torch,guard,kind=name) for name in
               ('compute_fence','transfer_inflight','staging_exhaustion_abort')]
        torch.cuda.synchronize('cuda:0');guard()
        peaks={'allocated':int(torch.cuda.max_memory_allocated(0)),'reserved':int(torch.cuda.max_memory_reserved(0))}
        if peaks['reserved']>cap.stored_limit_bytes:raise RuntimeError('Allocator bound exceeded')
        sampled=guard.stop();output=ROOT/STAGE/'summary.json'
        atomic_json(output,{'passed':True,'identity':job['identity'],'completed_at':now(),'cases':cases,
            'cpu_prior':cpu_prior,'allocator_probe_prior':cap_prior,'allocator_cap':vars(cap),
            'cuda_nvml_device_binding':binding,'torch_peaks':peaks,'sampled_memory':sampled,
            'scope':'tiny synthetic CUDA route and integer payload safety only; no real model weights, prediction or performance',
            'memory_scope':'13e9 device-wide sampled target; finite samples do not prove instantaneous hard peak'})
        check_lease(job['lease_path']);budget(1<<20,execution=execution)
        atomic_json(ROOT/'receipts'/(STAGE+'.json'),{'passed':True,'stage':STAGE,'identity':job['identity'],
            'completed_at':now(),'outputs':{str(output.relative_to(ROOT)):sha_file(output)}})
    finally:
        guard.stop_event.set()
        if guard.thread is not None:guard.thread.join(timeout=10)
        if guard.watchdog is not None:guard.watchdog.join(timeout=10)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True)
    run(read_json(parser.parse_args().job))
