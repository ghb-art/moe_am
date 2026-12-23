"""Optional ranked prefetch budget over the frozen full-six scheduler.

Only the prefix of the six-ID forecast admitted for copying changes. Forecast
math, native routing, ranked six-ID records, two-copy capacity, demand priority,
resident/in-flight deduplication and deadlines use the existing full policy.
Enter inside the selected execution scope, before constructing any request;
drain requests before leaving. Importing or installing performs no GPU work.
"""
from contextlib import contextmanager


@contextmanager
def installed(k=3):
    if type(k) is not int or k not in (3,4,5,6):
        raise ValueError('Prefetch budget must be one of 3, 4, 5, or 6')
    from . import cpu_background_runtime as runtime
    from .prefetch_full_policy import installed as full_policy

    with full_policy(k=6,pipeline=True,score_order=True) as metrics:
        metrics['prefetch_top_k']=k
        base=runtime.BackgroundArbiter
        class Arbiter(base):
            def submit(self,metadata,ids):
                # Keep the full-policy validation and publication inside this
                # same reentrant condition. The worker can never see a suffix
                # intent before this budget has removed it.
                with self.condition:
                    super().submit(metadata,ids)
                    key=metadata['decode_step'],metadata['target_layer']
                    record=self.events[key]
                    record['prefetch_top_k']=k
                    for expert in record['ranked_prediction_ids'][k:]:
                        self.pending.pop((*key,expert),None)
                        record['actions'][expert]='outside_budget'
        runtime.BackgroundArbiter=Arbiter
        try:yield metrics
        finally:runtime.BackgroundArbiter=base
