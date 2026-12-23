"""Optional bounded two-copy prefetch pipeline over the existing one H2D FIFO.

Not imported or enabled by any campaign. Enter AFTER existing execution and
BEFORE constructing a request cache/arbiter; drain the request before leaving.
No tensor, stream or completion Event is allocated here. Small token-reference
lists track at most two already-required physical speculative copies. Demand
always wins admission over unsubmitted speculation; queued CUDA copies remain
non-preemptible and can delay a later demand. This tradeoff requires measurement.
"""
from contextlib import contextmanager
import time
from .expert_cache_runtime import _key
from .cpu_special_scheduler import CompletionWaitArbiter,COUNTERS

CAPACITY=2


def unfinished(owner,name):
    tokens=getattr(owner,name,None)
    if tokens is None:
        tokens=[];setattr(owner,name,tokens)
    tokens[:]=[token for token in tokens if not token.query()]
    return tokens


def deadline_passed(cache,key):
    arbiter=getattr(cache,'coordinator',None)
    if arbiter is None:return False
    intent=arbiter._admitted
    # No new origin can be inferred from merely an expert key.
    if intent is None or tuple(intent[1:])!=tuple(key):
        raise RuntimeError('Speculation requires its admitted intent')
    return arbiter.stopping or intent[:2] in arbiter.closed_gates


def prefetch(self,key,*,protected=()):
    key=_key(key);protected=frozenset(_key(x) for x in protected)
    if not self._metadata_lock.acquire(blocking=False):return False
    ticket=None;started=False
    try:
        self._check_open_locked()
        tokens=unfinished(self,'_two_copy_tokens')
        pending=getattr(self,'_two_copy_pending',0)
        if (self._demand_waiters or not self._batch_ready_locked() or deadline_passed(self,key)
                or key in self._starting or key in self._by_key or len(tokens)+pending>=CAPACITY):
            return False
        ticket=self._reserve_locked(key,protected|self._active_demand,True)
        if ticket is None:
            self.stats['prefetch_skipped']+=1;return False
        self._two_copy_pending=pending+1
    finally:self._metadata_lock.release()
    try:
        self._drain_victim(ticket)
        started=self._submit_reserved(ticket)
        return started
    except BaseException as error:
        with self._metadata_lock:
            self.poisoned=True
            if self._starting.get(key) is ticket:self._rollback_locked(ticket,error)
        raise
    finally:
        with self._metadata_lock:
            self._two_copy_pending-=1
            if started:
                # One shared submission lock orders actual start and mapping.
                # Retain this ticket's committed token, never mutable mapping or last submission.
                token=getattr(ticket,'_two_copy_token',None)
                if token is None:
                    self.poisoned=True;raise RuntimeError('Committed speculative token disappeared')
                tokens=unfinished(self,'_two_copy_tokens');tokens.append(token)
                if len(tokens)>CAPACITY:
                    self.poisoned=True;raise RuntimeError('More than two speculative transfers')


def try_start(self,slot,key):
    # Cache submission lock serializes this method with all native starts.
    tokens=unfinished(self,'_two_copy_tokens')
    if len(tokens)>=CAPACITY:return None
    token=self._submit(slot,key,'prefetch')
    self.prefetch_token=token;tokens.append(token)
    return token


def submit_reserved(self, ticket):
    # Demands can wait for the submission lock; speculation never does.
    acquired = self._submission_lock.acquire(blocking=not ticket.speculative)
    if not acquired:
        with self._metadata_lock:self._rollback_locked(ticket)
        return False
    previous = None
    try:
        with self._metadata_lock:
            self._check_open_locked()
            if ticket.speculative and (self._demand_waiters or not self._batch_ready_locked() or deadline_passed(self,ticket.key)):
                self._rollback_locked(ticket)
                return False
        starter = self.transport.try_start if ticket.speculative else self.transport.start
        token = starter(ticket.slot.value, ticket.key)
        if token is None and ticket.speculative:
            with self._metadata_lock:self._rollback_locked(ticket)
            return False
        self._fence(token)
        with self._metadata_lock:
            slot = ticket.slot
            previous = (slot.key, slot.generation) if slot.key is not None else None
            if slot.key is not None:
                if self._by_key.get(slot.key) is not slot:
                    raise RuntimeError('Victim mapping changed while reserved')
                del self._by_key[slot.key]
                self.stats['evictions'] += 1
            slot.key = ticket.key
            slot.generation += 1
            slot.transfer = token
            self._by_key[ticket.key] = slot
            self._touch(slot)
            if ticket.speculative:
                self._speculative_token = token
                self.last_prefetch_submission = (ticket.key, slot.generation, token)
                ticket._two_copy_token = token
                self.stats['prefetch_started'] += 1
            self._rollback_locked(ticket)
    except BaseException as error:
        with self._metadata_lock:
            self.poisoned = self._untracked_transfer = True
            if self._starting.get(ticket.key) is ticket:
                self._rollback_locked(ticket, error)
        raise
    finally:
        self._submission_lock.release()
    if previous is not None and self.eviction_callback is not None:
        self.eviction_callback(*previous)
    return True

def run_two(self):
    inflight=[]
    try:
        while True:
            wait_token=None
            with self.condition:
                if self.stopping:return
                inflight[:]=[(token,record) for token,record in inflight if not token.query()]
                self.inflight=inflight[-1][0] if inflight else None
                if len(inflight)>=CAPACITY:
                    wait_token,inflight_record=inflight[0]
                    self._count(inflight_record,COUNTERS[0])
                else:
                    if not self.pending:
                        self.condition.wait();continue
                    intent=min(self.pending);step,target,expert=intent;record=self.pending[intent]
                    if (step,target) in self.closed_gates:
                        record['actions'][expert]='deadline_before_start'
                        del self.pending[intent];continue
            if wait_token is not None:
                # Actual demand is submitted independently by the model.
                # Neither the accounting condition nor cache metadata lock
                # is held while this speculative transfer finishes.
                self._wait_copy_completion(wait_token)
                continue
            key=target,expert;state=self.cache.resident(key)
            with self.condition:
                if self.stopping:return
                record['owner_ingest_ns']=record['owner_ingest_ns'] or time.perf_counter_ns()
                record['states_at_owner_ingest'][expert]=state
                if (step,target) in self.closed_gates:
                    record['actions'][expert]='deadline_before_start'
                    del self.pending[intent];continue
                if state!='missing':
                    record['actions'][expert]='merged_'+state
                    del self.pending[intent];continue
                # This records an attempt, exactly as in the reference.
                # Physical submit_ns remains the actual-copy timestamp.
                record.setdefault('admitted_ns',{})[expert]=time.perf_counter_ns()
                self._admitted=intent
                self._count(record,COUNTERS[2])
            started=self.cache.prefetch(key,protected=tuple((target,e) for e in record['predicted_ids']))
            submission=self.cache.last_prefetch_submission if started else None
            if started and (submission is None or submission[0]!=key):
                raise RuntimeError('Specialized copy submission identity changed')
            generation=None if submission is None else submission[1]
            token=None if submission is None else submission[2]
            with self.condition:
                if started:
                    record['actions'][expert]='started'
                    record.setdefault('started_generations',{})[expert]=generation
                    inflight.append((token,record));self.inflight=token
                    self.max_prefetch_inflight=max(getattr(self,'max_prefetch_inflight',0),len(inflight))
                    if generation is not None:self.origins[key,generation]=(step,target,0)
                    del self.pending[intent]
                self._admitted=None
                if not started and not self.stopping:
                    self._count(record,COUNTERS[1])
                    # Native demand progress notifies this condition. The
                    # timeout also covers a compute fence finishing without
                    # any new Python publication. Never busy-spin or wait
                    # indefinitely on a cache condition lacking a notifier.
                    self.condition.wait(self.RETRY_SECONDS)
    except BaseException as error:
        import traceback
        traceback.print_exception(error)
        with self.condition:
            self.error=error;self.stopping=True;self.condition.notify_all()

@contextmanager
def installed(enabled=True):
    """Scoped opt-in; no CUDA initialization, threads or work at installation."""
    if not enabled:yield;return
    from . import cpu_background_runtime as runtime
    from .cpu_background_cache import ConcurrentExpertSlotCache
    from .local_prefetch_13g_pinned import DirectPinnedTransfer
    base=runtime.BackgroundArbiter
    previous=(ConcurrentExpertSlotCache.prefetch,ConcurrentExpertSlotCache._submit_reserved,
              DirectPinnedTransfer.try_start)
    class Arbiter(base):
        RETRY_SECONDS=CompletionWaitArbiter.RETRY_SECONDS
        _count=staticmethod(CompletionWaitArbiter._count)
        _wait_copy_completion=staticmethod(CompletionWaitArbiter._wait_copy_completion)
        _run=run_two
    ConcurrentExpertSlotCache.prefetch=prefetch
    ConcurrentExpertSlotCache._submit_reserved=submit_reserved
    DirectPinnedTransfer.try_start=try_start
    runtime.BackgroundArbiter=Arbiter
    try:yield
    finally:
        (ConcurrentExpertSlotCache.prefetch,ConcurrentExpertSlotCache._submit_reserved,
         DirectPinnedTransfer.try_start)=previous
        runtime.BackgroundArbiter=base
