"""One-copy admission for both local and generic paper predictor schedulers."""
from contextlib import contextmanager
import inspect
from textwrap import dedent
from unittest.mock import patch

from . import prefetch_full_policy as full
from . import wildchat_ready_schedule as ready
from paper80_single_inflight import policy as original


def _single_loop(function, condition):
    """Retain the original loop and change only its capacity test."""
    source = dedent(inspect.getsource(function))
    if source.count(condition) != 1:
        raise RuntimeError('The original prediction scheduler capacity test changed')
    changed = source.replace(condition, condition.replace('2', '1'), 1)
    namespace = dict(function.__globals__)
    exec(compile(changed, __file__+'<'+function.__name__+'>', 'exec'), namespace)
    return namespace[function.__name__]


@contextmanager
def installed(observed):
    """Retain physical-copy limits and final validation for every method."""
    generic = _single_loop(ready._run, 'if len(inflight) >= 2:')
    ranked = _single_loop(full._run_score_two, 'if len(inflight)>=2:')
    with patch.object(ready, '_run', generic), \
            patch.object(full, '_run_score_two', ranked), original.installed(observed):
        yield
