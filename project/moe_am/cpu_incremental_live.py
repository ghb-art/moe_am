"""Scoped incremental input transport over the retained one-layer runtime."""
from contextlib import contextmanager
import time

from .cpu_incremental_actor import IncrementalActor
from .gamma_async_lifecycle import StableGpuArena


class IncrementalArena(StableGpuArena):
    """Keep the old allocation; verify only 53 actually written snapshots."""
    def end_request(self, steps, *, actor, consumer_streams):
        self._owner()
        if (self.request_id is None or type(steps) is not int or not 0 <= steps <= self.max_steps
                or actor is None or getattr(actor, 'closed', None) is not True
                or getattr(actor, 'error', None) is not None
                or not callable(getattr(getattr(actor, 'worker', None), 'is_alive', None))
                or actor.worker.is_alive() or not isinstance(consumer_streams, (tuple, list))
                or not consumer_streams or self.counts[:steps] != [53]*steps
                or any(self.counts[steps:])):
            self.poisoned = True
            raise RuntimeError('Cannot release unconsumed/incomplete incremental snapshots')
        for stream in consumer_streams:
            if (getattr(stream, 'device', None) != self.stream.device
                    or not callable(getattr(stream, 'query', None)) or stream.query() is not True):
                self.poisoned = True
                raise RuntimeError('Incremental input consumer stream did not drain')
        self.request_id = self.counts = None


class IncrementalNorm:
    """Take a real residual seed once; all later packets contain only m/a."""
    def _norm(self, source):
        def hook(module, args, kwargs):
            if self.phase != 'decode':
                return None
            target = source+1
            if target in self._seen_first:
                raise RuntimeError('Duplicate incremental one-layer trigger')
            self._seen_first.add(target)
            self.boundaries[self.step, target] = {'first_trigger_cpu_ns':time.perf_counter_ns()}
            z, zb = self._hold(self._hidden_input(args, kwargs)) if target == 2 else (None, 0)
            m, a, nb = self._take(target)
            self._submit('predict', layer=target, m=m, a=a, z=z,
                         snapshot_bytes=nb+zb, branch_bytes=nb)
        return hook


@contextmanager
def installed(*, module=None, directory=None):
    """Nest inside retained execution and outside model build and real requests.

    No new storage or model math is installed. Existing physical input stores
    retain77 vectors/Token; their unused CPU z rows become the reconstruction
    workspace, while actual GPU snapshots/D2H fall to53 vectors/Token.
    """
    from . import cpu_background_actor as background
    from . import gamma_async_lifecycle as lifecycle
    from .cpu_incremental_input import DEFAULT_BUILD, installed as inputs
    previous = background.BackgroundActor, background.PublishObserver, lifecycle.StableGpuArena

    class Observer(IncrementalNorm, background.PublishObserver):
        pass

    background.BackgroundActor = IncrementalActor
    background.PublishObserver = Observer
    lifecycle.StableGpuArena = IncrementalArena
    try:
        with inputs(module=module, directory=DEFAULT_BUILD if directory is None else directory):
            yield
    finally:
        background.BackgroundActor, background.PublishObserver, lifecycle.StableGpuArena = previous
