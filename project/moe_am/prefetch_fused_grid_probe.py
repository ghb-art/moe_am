"""Nonblocking ranked-prefix readiness for K3/K4/K6; diagnostic only."""
from contextlib import contextmanager
import threading
import time

from . import top4_readiness_probe as previous

CHECKPOINTS=previous.CHECKPOINTS


class PrefixReadinessRecorder(previous.Top4ReadinessRecorder):
    def __init__(self,request_id,*,k,targets=tuple(range(2,27))):
        if type(k) is not int or k not in (3,4,6):raise ValueError('Expected prefix3/4/6')
        super().__init__(request_id,targets=targets);self.k=k

    def checkpoint(self,name,step,layer,cache,*,actual_ids=None):
        if (threading.get_ident()!=self.owner or cache is not self.cache
                or name not in CHECKPOINTS or layer not in self.targets or self.finished):
            raise RuntimeError('Invalid prefix readiness checkpoint')
        arbiter=cache.coordinator
        with arbiter.condition:
            with cache._metadata_lock:
                with self.lock:
                    marker=name,step,layer
                    if marker in self.checkpoints:raise RuntimeError('Repeated readiness checkpoint')
                    started=time.perf_counter_ns();event=arbiter.events.get((step,layer))
                    ranked=None if event is None else tuple(event.get('ranked_prediction_ids',()))
                    if ranked is not None and (len(ranked)!=6 or len(set(ranked))!=6
                            or event.get('prefetch_top_k')!=self.k):
                        raise RuntimeError('Readiness prefix differs from actual policy')
                    items=self.copy_by_target.get((step,layer),())
                    copies=[self._copy_row(item,cache,name,started) for item in items]
                    self.copies.extend(copies)
                    actions={} if event is None else dict(event['actions'])
                    rows=[self._prediction_row(cache,step,layer,rank,
                        None if ranked is None else ranked[rank-1],name,started,copies,actions)
                        for rank in range(1,self.k+1)]
                    self.predictions.extend(rows);finished=time.perf_counter_ns()
                    self.checkpoints[marker]=dict(request_id=self.request_id,checkpoint=name,
                        step=step,layer=layer,k=self.k,started_ns=started,finished_ns=finished,
                        snapshot_duration_ns=finished-started,prediction_present=ranked is not None,
                        all_prefix_ready=all(row['status']=='cached_ready' for row in rows),
                        actual_ids=None if actual_ids is None else list(actual_ids))

    def finish_request(self,request_id,steps):
        result=super().finish_request(request_id,steps)
        result.update(k=self.k,prefix_readiness=True)
        return result


@contextmanager
def installed(ctx,request_id,k):
    base=previous.Top4ReadinessRecorder
    previous.Top4ReadinessRecorder=lambda rid:PrefixReadinessRecorder(rid,k=k)
    try:
        with previous.installed(ctx,request_id) as recorder:yield recorder
    finally:previous.Top4ReadinessRecorder=base
