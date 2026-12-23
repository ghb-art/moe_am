"""Break completed CPU actor callback cycles inside measured finish().

The worker must have stopped before either reference is cleared. Request
results, errors, pool and lifecycle fields remain available to the existing
input/arena/cache drain checks. No GC policy or live prediction path changes.
"""
from contextlib import contextmanager


def release_joined_references(actor):
    """Return whether a closed, stopped actor's predictor references are gone."""
    if actor.closed is not True or actor.worker.is_alive():return False
    # IncrementalActor.prepare captures its actor and original predictor. The
    # worker has joined, so this callback can no longer be invoked legitimately.
    actor.prepare=None
    actor.predictor=None
    return True


@contextmanager
def installed(enabled=True):
    if not enabled:
        yield;return
    from . import cpu_background_actor as background
    from .cpu_incremental_actor import IncrementalActor
    before=background.BackgroundActor
    if not issubclass(before,IncrementalActor):
        raise RuntimeError('Install cleanup inside the incremental CPU actor scope')
    class JoinedCleanupActor(before):
        def finish(self):
            try:
                return super().finish()
            finally:
                # A super().finish() error is preserved. A surviving worker
                # retains its input callback and predictor for safe termination.
                release_joined_references(self)
    background.BackgroundActor=JoinedCleanupActor
    try:yield
    finally:background.BackgroundActor=before
