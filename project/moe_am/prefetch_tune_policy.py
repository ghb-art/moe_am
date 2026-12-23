"""Opt-in ranked copy budget with the existing one/two-inflight scheduler.

Enter inside execution('l1'), before constructing the request arbiter. Forecast
math and full six-ID delivery remain unchanged. Only ranks within the requested
budget are admitted, still in the original expert-ID submission order. Callers
must drain requests before leaving this scope. This file launches no GPU work.
"""
from contextlib import contextmanager


@contextmanager
def installed(k=2,pipeline=False):
    if type(k) is not int or k not in (2,3) or type(pipeline) is not bool:
        raise ValueError('Expected copy budget2 or3 and an explicit pipeline flag')
    from . import cpu_background_runtime as runtime
    from .prefetch_two_copy import installed as two_copy
    metrics={'capacity':2 if pipeline else 1,'observed_max_inflight':0,'requests':0}
    with two_copy(pipeline):
        base=runtime.BackgroundArbiter
        class Arbiter(base):
            def submit(self,metadata,ids):
                if len(ids)!=6 or len(set(ids))!=6:
                    raise ValueError('Expected a complete ranked six-expert forecast')
                # Parent notify happens inside the same RLock. The copy worker
                # cannot observe ranks outside the budget before removal.
                with self.condition:
                    super().submit(metadata,ids)
                    key=metadata['decode_step'],metadata['target_layer']
                    record=self.events[key]
                    record['ranked_prediction_ids']=tuple(ids)
                    record['prefetch_top_k']=k
                    for expert in ids[k:]:
                        self.pending.pop((*key,expert),None)
                        record['actions'][expert]='outside_budget'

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
        runtime.BackgroundArbiter=Arbiter
        try:yield metrics
        finally:runtime.BackgroundArbiter=base
