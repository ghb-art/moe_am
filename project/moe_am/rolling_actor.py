"""Single-worker causal coordinator for rolling inference predictions.

The executor is injected: it must own the prediction stream, separate prompt
submission from CPU-ready completion, and preserve result buffers. Model
hooks only enqueue immutable true snapshots. No code here touches the model or
the expert-cache LRU.
"""
from collections import deque
from dataclasses import dataclass
from queue import Empty, Full, Queue
import threading
import time

from .common import check_lease
from .rolling_state_live import RebuildJob,RollingState,SingleStageState


@dataclass(frozen=True)
class Message:
    kind: str
    step: int
    layer: int | None = None
    branch: str | None = None
    value: object | None = None
    ready: object | None = None
    observed_ns: int = 0


class RollingActor:
    """Bounded real-event queue and one synchronous-to-this-worker forecast."""
    def __init__(self, request_id, *, launch, await_result, commit, deliver, invalidate, release,
                 acknowledge=lambda *_:None, shutdown=lambda:None, lease_path=None, audit_single_stage=False,
                 max_messages=8192):
        if (not request_id or any(not callable(x) for x in
                (launch,await_result,commit,deliver,invalidate,release,acknowledge,shutdown))
                or type(max_messages) is not int or not 1<=max_messages<=8192):
            raise ValueError('Invalid rolling actor contract')
        self.request_id=request_id;self.launch=launch;self.await_result=await_result;self.commit=commit
        self.deliver=deliver;self.invalidate=invalidate;self.release=release
        self.acknowledge=acknowledge;self.shutdown=shutdown
        self.lease_path=lease_path
        if type(audit_single_stage) is not bool:raise ValueError('Invalid actor audit mode')
        self.state_class=SingleStageState if audit_single_stage else RollingState
        self.queue=Queue(maxsize=max_messages);self.lock=threading.Lock();self.queue_lock=threading.Lock()
        self.deadlines=set();self.deadline_layers=[set() for _ in range(64)]
        self.deadline_ns={};self.deadline_lock_wait_ns={}
        self.trigger_ns={}
        self.closed=False;self.error=None
        self.abort_requested=threading.Event()
        self.max_pending=0;self.pending_count=0;self.max_messages=max_messages
        self.jobs=0;self.rebuilds=0;self.stale=0;self.commits=0
        self.worker=threading.Thread(target=self._run,name='rolling-prediction',daemon=True)
        self.worker.start()

    def offer(self,kind,step,*,kind_of_value=None,layer=None,value=None,ready=None,observed_ns=0):
        if (kind not in ('begin','real','finish') or type(step) is not int or not 0<=step<64
                or (kind=='real' and (kind_of_value not in ('a','m','z') or type(layer) is not int
                                      or value is None or ready is None))
                or (kind=='finish' and ready is None)):
            raise ValueError('Invalid actual model message')
        message=Message(kind,step,layer,kind_of_value,value,ready,observed_ns)
        with self.queue_lock:
            if self.closed:raise RuntimeError('Rolling actor is closed')
            if self.error is not None:raise RuntimeError('Rolling actor failed') from self.error
            if self.pending_count>=self.max_messages:
                self.error=RuntimeError('Real-event capacity exhausted; request is invalid')
                raise self.error
            try:self.queue.put_nowait(message)
            except Full as error:
                self.error=RuntimeError('Real-event capacity exhausted; request is invalid')
                raise self.error from error
            self.pending_count+=1
            self.max_pending=max(self.max_pending,self.pending_count)

    def close_gate(self,step,layer):
        if type(step) is not int or not 0<=step<64 or type(layer) is not int or not 2<=layer<=26:
            raise ValueError('Invalid native Gate deadline')
        started=time.perf_counter_ns()
        with self.lock:
            key=(step,layer)
            if self.closed or key in self.deadlines:raise ValueError('Duplicate or late native Gate deadline')
            self.deadlines.add(key)
            self.deadline_layers[step].add(layer)
            self.deadline_ns[key]=time.perf_counter_ns()
            self.deadline_lock_wait_ns[key]=self.deadline_ns[key]-started

    def _apply_deadlines(self,state):
        with self.lock:
            closed=[l for l in self.deadline_layers[state.token] if l not in state.closed]
        for layer in closed:state.close_gate(layer)

    def _reveal(self,state,message):
        affected=max(2,message.layer if message.branch=='a' else message.layer+1)
        invalidated=([target for target in state.predictions if target>=affected and target not in state.closed]
                     if self.state_class is RollingState else [])
        state.reveal(message.branch,message.layer,message.value,message.ready)
        if message.observed_ns:
            for target in range(affected,state.final_layer+1):
                key=(state.token,target)
                self.trigger_ns[key]=max(self.trigger_ns.get(key,0),message.observed_ns)
        for target in invalidated:self.invalidate(state.token,target,state.version)

    def _run(self):
        pending=deque();state=None;next_token=0;ending=False
        try:
            while True:
                if self.abort_requested.is_set():return
                check_lease(self.lease_path)
                if self.error is not None:raise self.error
                while True:
                    try:message=self.queue.get_nowait()
                    except Empty:break
                    if message is None:ending=True
                    else:pending.append(message)
                    self.queue.task_done()
                # Honor producer stream order, but never wait on an unavailable
                # real event while there is legal speculative work to do.
                while (pending and not self.abort_requested.is_set()
                       and (pending[0].ready is None or pending[0].ready.query())):
                    message=pending.popleft()
                    with self.queue_lock:self.pending_count-=1
                    if message.kind=='begin':
                        if state is not None or message.step!=next_token:
                            raise ValueError('Real token begin is out of order')
                        state=self.state_class(message.step,next_token)
                    elif state is None or message.step!=state.token:
                        raise ValueError('Real message crossed a token boundary')
                    elif message.kind=='real':
                        self._reveal(state,message)
                    else:
                        required={(kind,l) for kind,start,end in (('a',1,27),('m',0,26))
                                  for l in range(start,end)}
                        if not required.issubset(state.real):
                            raise ValueError('Real token completed without every history branch')
                        self._apply_deadlines(state)
                        self.commit(state.token,dict(state.real),message.ready)
                        self.release(state)
                        next_token+=1;self.commits+=1;state=None
                if self.abort_requested.is_set():return
                if state is not None:
                    self._apply_deadlines(state)
                    job=state.next_job()
                    if job is not None:
                        trigger=self.trigger_ns.get((job.token,job.target))
                        # Recheck before submission; a deadline racing a kernel
                        # already submitted is counted as late on delivery.
                        # The small host-side admission and deadline update are
                        # serialized; no GPU completion wait is under this lock.
                        with self.lock:
                            if self.abort_requested.is_set():return
                            deadline=(job.token,job.target) in self.deadlines and not isinstance(job,RebuildJob)
                            launch_ns=time.perf_counter_ns()
                            handle=None if deadline else self.launch(job)
                        if deadline:
                            state.inflight=None;state.close_gate(job.target);continue
                        result=self.await_result(handle)
                        if self.abort_requested.is_set():
                            # The existing GPU/D2H task has finished. Discard its
                            # result without starting later predictions or
                            # pretending the interrupted token was committed.
                            self.acknowledge(job,result)
                            return
                        ready_ns=time.perf_counter_ns()
                        # Real updates published while the GPU job ran take
                        # priority at this boundary, before its result can be
                        # made visible to the cache manager.
                        while True:
                            try:arrived=self.queue.get_nowait()
                            except Empty:break
                            if arrived is None:ending=True
                            else:pending.append(arrived)
                            self.queue.task_done()
                        while (pending and pending[0].kind=='real' and
                               pending[0].step==state.token and pending[0].ready.query()):
                            actual=pending.popleft()
                            with self.queue_lock:self.pending_count-=1
                            self._reveal(state,actual)
                        self._apply_deadlines(state)
                        accepted=state.finish(job,**result)
                        if isinstance(job,RebuildJob):self.rebuilds+=1
                        else:
                            self.jobs+=1
                            self.deliver(job,result,accepted=accepted,launch_ns=launch_ns,
                                         ready_ns=ready_ns,trigger_ns=trigger)
                            if accepted and job.target<state.final_layer:
                                key=(job.token,job.target+1)
                                self.trigger_ns[key]=max(self.trigger_ns.get(key,0),ready_ns)
                        self.acknowledge(job,result)
                        if not accepted:self.stale+=1
                        del result,job,handle
                        continue
                if ending and not pending and self.queue.empty():
                    if state is not None:raise RuntimeError('Actor closed before real-token commit')
                    if self.pending_count:raise RuntimeError('Actor message accounting did not drain')
                    self.shutdown()
                    return
                try:message=self.queue.get(timeout=.001)
                except Empty:continue
                if message is None:ending=True
                else:pending.append(message)
                self.queue.task_done()
        except BaseException as error:
            with self.lock:
                if self.error is None:self.error=error

    def abort(self, *, timeout=15.0):
        """Stop at a task boundary and join; an aborted actor is never reused.

        The caller retains request storage and stream ownership until this
        returns, then drains the existing CUDA streams before cache teardown.
        This does not fabricate token commits or successful shutdown evidence.
        """
        if threading.current_thread() is self.worker:
            raise RuntimeError('Prediction worker cannot join itself')
        with self.queue_lock:
            with self.lock:
                self.closed=True
                self.abort_requested.set()
        self.worker.join(timeout)
        if self.worker.is_alive():raise TimeoutError('Aborted rolling actor did not drain')

    def finish(self, *, timeout=None):
        with self.queue_lock:
            if self.closed:raise RuntimeError('Rolling actor was already closed')
            self.closed=True
            try:self.queue.put_nowait(None)
            except Full as error:raise RuntimeError('No room to terminate rolling actor') from error
        self.worker.join(timeout)
        if self.worker.is_alive():raise TimeoutError('Rolling actor did not drain')
        if self.error is not None:raise RuntimeError('Rolling actor failed') from self.error
        return {'committed_tokens':self.commits,'prediction_jobs':self.jobs,'residual_rebuilds':self.rebuilds,
                'stale_jobs':self.stale,
                'max_pending_messages':self.max_pending}
