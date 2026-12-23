"""Apply a one-expert limit at both levels of the existing prefetch pipeline."""
from contextlib import contextmanager
from unittest.mock import patch

from moe_am import prefetch_full_policy, prefetch_two_copy
from paper80_v2 import batch, resident


@contextmanager
def installed(observed):
    # Keep the measured two-expert scheduler's sources available for readback.
    process = resident._derive(batch._process, (
        ('if len(inflight) == 2:', 'if len(inflight) == 1:'),
    ))
    original = prefetch_full_policy.installed

    @contextmanager
    def policy_scope(*args, **kwargs):
        with original(*args, **kwargs) as metrics:
            # The original finish check reads this capacity after the request.
            metrics['capacity'] = 1
            yield metrics
            if metrics['requests'] != 1:
                raise RuntimeError('Expected one drained request in the policy scope')
            observed.append(metrics['observed_max_inflight'])

    # The cap in prefetch_two_copy is shared by reservation and the actual
    # transport. The batch limit uses the same completion wait as before.
    with patch.object(batch, '_process', process), \
         patch.object(prefetch_two_copy, 'CAPACITY', 1), \
         patch.object(prefetch_full_policy, 'installed', policy_scope):
        yield
