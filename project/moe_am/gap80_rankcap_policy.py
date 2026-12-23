"""Prefetch only a score-ranked prefix; all six forecasts still protect slots."""
from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch

from paper80_v2 import batch, resident


@lru_cache(maxsize=1)
def _five_submit():
    # Derive the alternate submission outside request timing. Retain the full
    # rank and the full protected/inspection list. Only the consumer's copy
    # candidates are shortened, atomically before the batch is published.
    return resident._derive(batch._submit, (
        ('prefetch_top_k=6', 'prefetch_top_k=5'),
        ("dict.fromkeys(order, 'late_prediction')", "dict.fromkeys(order[:5], 'late_prediction')"),
        ('self.pending.add(Batch(key, record))',
         'candidate = Batch(key, record)\n'
         '        candidate.experts = order[:5]\n'
         '        self.pending.add(candidate)'),
    ))


@contextmanager
def installed(cap):
    """Enter inside the real per-request batch scheduler and before the actor starts."""
    from . import cpu_background_runtime as runtime
    if type(cap) is not int or cap not in (5, 6):
        raise ValueError('Expected a ranked Top-5 or Top-6 prefix')
    actor = runtime.BackgroundArbiter
    if actor.submit is not batch._submit:
        raise RuntimeError('Expected the active scored batched scheduler')
    if cap == 6:
        yield
    else:
        with patch.object(actor, 'submit', _five_submit()):
            yield
