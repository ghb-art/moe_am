"""Control-scoped batching of the first exact lazy marginal refresh only.

The frozen greedy heap, similarity arithmetic and sequential FP64 reduction
are unchanged. The temporary cache is one FP64[N] vector, never pair scores.
Numeric observation dictionaries deliberately do not retain engine/history
references after choose returns.
"""
from contextlib import contextmanager


@contextmanager
def batched_first_refresh(*, bank_module=None):
    """Yield counters while temporarily wrapping the original selector class."""
    if bank_module is None:
        from . import wildchat_bank as bank_module
    original = bank_module.EightClassSelection
    if getattr(original, '_coarse_first_refresh_batched', False):
        raise RuntimeError('First-refresh batch control cannot be nested')
    observations = []

    class FirstRefreshBatchedSelection(original):
        _coarse_first_refresh_batched = True

        def __init__(self, *args, **kwargs):
            self._first_refresh_cache = None
            self._applied_representatives = 0
            self._coverage_started = False
            super().__init__(*args, **kwargs)
            self._batch_observation = {'batch_calls': 0, 'batched_candidate_evaluations': 0,
                'cached_singleton_calls': 0, 'cache_live_bytes': 0, 'cache_peak_bytes': 0,
                'applied_representatives': 0, 'actual_candidate_evaluations': self.candidate_evaluations}
            observations.append(self._batch_observation)

        def _invalidate_first_refresh(self):
            self._first_refresh_cache = None
            self._batch_observation['cache_live_bytes'] = 0

        def gains(self, candidates):
            if (self._applied_representatives != 1 or self._coverage_started
                    or len(candidates) != 1):
                result = super().gains(candidates)
                self._batch_observation['actual_candidate_evaluations'] = self.candidate_evaluations
                return result
            import numpy as np
            rows = np.asarray(candidates, dtype=np.int64)
            if rows.ndim != 1 or not 0 <= int(rows[0]) < self.n:
                result = super().gains(candidates)
                self._batch_observation['actual_candidate_evaluations'] = self.candidate_evaluations
                return result
            # Every cached singleton read revalidates its lease. Only the
            # inherited gains call increments genuine computed evaluations.
            self.guard()
            if self._first_refresh_cache is None:
                # EightClassSelection already owns exactly np.arange(N) as
                # eligible; borrow it rather than allocate a second ID array.
                values = super().gains(self.eligible)
                self._first_refresh_cache = values
                stats = self._batch_observation
                stats['batch_calls'] += 1
                stats['batched_candidate_evaluations'] += self.n
                stats['cache_live_bytes'] = int(values.nbytes)
                stats['cache_peak_bytes'] = max(stats['cache_peak_bytes'], int(values.nbytes))
            self._batch_observation['cached_singleton_calls'] += 1
            self._batch_observation['actual_candidate_evaluations'] = self.candidate_evaluations
            # A private one-element result cannot mutate the shared cache.
            index = int(rows[0])
            return self._first_refresh_cache[index:index + 1].copy()

        def apply(self, candidate):
            # Clear BEFORE any inherited best mutation, including an apply
            # interrupted by a revoked lease. Resume rebuilds from its prefix.
            self._invalidate_first_refresh()
            result = super().apply(candidate)
            self._applied_representatives += 1
            self._batch_observation['applied_representatives'] = self._applied_representatives
            self._batch_observation['actual_candidate_evaluations'] = self.candidate_evaluations
            return result

        def coverage(self, selected_indices):
            # Coverage is the other existing engine operation that mutates
            # best in-place. Do not treat its state as the first greedy epoch.
            self._invalidate_first_refresh()
            self._coverage_started = True
            return super().coverage(selected_indices)

    bank_module.EightClassSelection = FirstRefreshBatchedSelection
    try:
        yield observations
    finally:
        bank_module.EightClassSelection = original
