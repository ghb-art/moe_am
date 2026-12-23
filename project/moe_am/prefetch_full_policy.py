"""Full six-expert admission with the existing bounded prefetch scheduler.

Enter inside execution('l1'), before constructing the request arbiter. Forecast
math and full six-ID delivery remain unchanged. All six predicted IDs remain
eligible. Optional score ordering changes only submission order within one
Token/target; the default retains expert-ID ordering. Callers
must drain requests before leaving this scope. This file launches no GPU work.
"""
from contextlib import contextmanager
import time

from .cpu_special_scheduler import CompletionWaitArbiter, COUNTERS


def _intent_priority(self, intent):
    """Do not let score outrank the nearest Token/target deadline.

    The forecast already carries ranked IDs; no extra rank map or queue is
    materialized. Native expert IDs and all six eligible intents are unchanged.
    """
    step, target, expert = intent
    ranked = self.pending[intent]['ranked_prediction_ids']
    return step, target, ranked.index(expert), expert


def _run_score_two(self):
    inflight=[]
    try:
        while True:
            wait_token=None
            with self.condition:
                if self.stopping:return
                inflight[:]=[(token,record) for token,record in inflight if not token.query()]
                self.inflight=inflight[-1][0] if inflight else None
                if len(inflight)>=2:
                    wait_token,inflight_record=inflight[0]
                    self._count(inflight_record,COUNTERS[0])
                else:
                    if not self.pending:
                        self.condition.wait();continue
                    intent=min(self.pending, key=self._intent_priority);step,target,expert=intent;record=self.pending[intent]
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
def installed(k=6,pipeline=True,score_order=False):
    if (type(k) is not int or k != 6 or type(pipeline) is not bool
            or type(score_order) is not bool):
        raise ValueError('Expected full Top6 and explicit pipeline/score-order flags')
    if score_order and not pipeline:
        raise ValueError('Score ordering requires the bounded two-copy pipeline')
    from . import cpu_background_runtime as runtime
    from .prefetch_two_copy import installed as two_copy
    metrics={'capacity':2 if pipeline else 1,'observed_max_inflight':0,'requests':0,
             'score_order':score_order}
    with two_copy(pipeline):
        base=runtime.BackgroundArbiter
        class Arbiter(base):
            def submit(self,metadata,ids):
                if len(ids)!=6 or len(set(ids))!=6:
                    raise ValueError('Expected a complete ranked six-expert forecast')
                # Parent notify happens inside the same RLock. The copy worker
                # sees all six IDs and their rank metadata atomically.
                with self.condition:
                    super().submit(metadata,ids)
                    key=metadata['decode_step'],metadata['target_layer']
                    record=self.events[key]
                    record['ranked_prediction_ids']=tuple(ids)
                    record['prefetch_top_k']=k
                    record['prefetch_order']='score' if score_order else 'expert_id'

            def finish(self,*,expected_predictions):
                rows=super().finish(expected_predictions=expected_predictions)
                started=any(action=='started' for row in rows for action in row['actions'].values())
                observed=getattr(self,'max_prefetch_inflight',0) if pipeline else int(started)
                if (type(observed) is not int or not 0<=observed<=metrics['capacity']
                        or bool(observed)!=started):
                    raise RuntimeError('Observed speculative in-flight count violates its capacity')
                metrics['observed_max_inflight']=max(metrics['observed_max_inflight'],observed)
                metrics['requests']+=1
                return rows
        if score_order:
            Arbiter._intent_priority=_intent_priority
            Arbiter._run=_run_score_two
            Arbiter._count=staticmethod(CompletionWaitArbiter._count)
            Arbiter._wait_copy_completion=staticmethod(CompletionWaitArbiter._wait_copy_completion)
            Arbiter.RETRY_SECONDS=CompletionWaitArbiter.RETRY_SECONDS
        runtime.BackgroundArbiter=Arbiter
        try:yield metrics
        finally:runtime.BackgroundArbiter=base
