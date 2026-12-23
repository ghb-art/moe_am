"""Specialized admission and completion waits for CPU-predicted prefetch.

The native model, predictor, LRU policy, slots and transfer capacity are not
changed. Actual demand keeps priority. A speculative copy may join the same
H2D FIFO once all experts in the current native batch have been submitted;
their copies need not all have completed before that queue admission.

The background worker waits on its own in-flight copy outside every metadata
and accounting lock. A bounded retry remains for failed admission where no
single completion event proves progress; this is not a fully event-driven
replacement for all cache conditions.
"""
from contextlib import contextmanager
import time

from .cpu_background_runtime import BackgroundArbiter
from .cpu_stream_cache import StreamConcurrentExpertSlotCache
from .cpu_stream_runtime import StreamManagedCache
from .local_prefetch_13g_pinned import TimedTransferToken


COUNTERS=('scheduler_waited_for_inflight_events',
          'scheduler_failure_poll_count','scheduler_prefetch_submit_attempts')


class SubmittedBatchAdmission:
    """Native copies already in the FIFO retain precedence over speculation."""
    def _batch_ready_locked(self):
        # _by_key is published only after transport.start has submitted and
        # recorded its completion token. An old mapping under reservation is
        # not sufficient: it must be neither busy nor starting under any key.
        for key in self._active_demand:
            slot=self._by_key.get(key)
            if slot is None or key in self._starting or id(slot) in self._busy_slots:
                return False
        return True

    def end_demand(self):
        super().end_demand()
        coordinator=getattr(self,'coordinator',None)
        if coordinator is not None:
            # end_demand has already left its metadata critical section.
            # This notification cannot hold the model on a CUDA completion.
            coordinator.pump()


class SubmittedStreamConcurrentCache(SubmittedBatchAdmission,StreamConcurrentExpertSlotCache):
    pass


class SubmittedStreamManagedCache(SubmittedBatchAdmission,StreamManagedCache):
    pass


class CompletionWaitArbiter(BackgroundArbiter):
    """Same ordered intent queue; direct event wait on the background thread."""
    RETRY_SECONDS=.0005

    @staticmethod
    def _count(record,name):
        if record is not None:record[name]=record.get(name,0)+1

    @staticmethod
    def _wait_copy_completion(token):
        if type(token) is TimedTransferToken:
            # The immutable end event proves that H2D has completed. Wrapper
            # finalization writes timing and releases source references; keep
            # that work with the existing model/teardown path so two threads
            # cannot concurrently finalize the same timed transfer.
            token.end.synchronize()
        else:
            token.synchronize()

    def _run(self):
        inflight_record=None
        try:
            while True:
                wait_token=None
                with self.condition:
                    if self.stopping:return
                    if self.inflight is not None and not self.inflight.query():
                        wait_token=self.inflight
                        self._count(inflight_record,COUNTERS[0])
                    else:
                        self.inflight=None;inflight_record=None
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
                        self.inflight=token;inflight_record=record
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

    def finish(self,*,expected_predictions):
        records=super().finish(expected_predictions=expected_predictions)
        for record in records:
            for name in COUNTERS:record.setdefault(name,0)
        return records


@contextmanager
def installed(torch=None):
    """Compose the frozen stream integration; remain Torch/CUDA-lazy.

    Put this around the existing worker instead of stream_runtime.installed.
    The frozen fast integration creates its exact bound cache classes later,
    when model placement and thread configuration have already completed.
    """
    from . import cpu_stream_runtime as stream
    from . import cpu_background_runtime as background
    previous=(stream.StreamConcurrentExpertSlotCache,stream.StreamManagedCache,
              background.BackgroundArbiter)
    stream.StreamConcurrentExpertSlotCache=SubmittedStreamConcurrentCache
    stream.StreamManagedCache=SubmittedStreamManagedCache
    background.BackgroundArbiter=CompletionWaitArbiter
    try:
        with stream.installed(torch):yield
    finally:
        (stream.StreamConcurrentExpertSlotCache,stream.StreamManagedCache,
         background.BackgroundArbiter)=previous
