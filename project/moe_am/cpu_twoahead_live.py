"""Scoped two-layer delivery over the existing true-model CPU integration."""
from contextlib import contextmanager
import time

from .cpu_twoahead_actor import TwoAheadActor, delivered_targets


class TwoAheadSinkRequest:
    """Publish each lazy output with its actual target and CPU-ready boundary."""
    def __init__(self, inner, sink, request_id, *, audit_callback=None):
        self.inner, self.sink, self.request_id = inner, sink, request_id
        self.audit_callback, self.step = audit_callback, None

    def begin_token(self, step):
        self.inner.begin_token(step); self.step = step

    def reveal(self, *args, **kwargs):
        return self.inner.reveal(*args, **kwargs)

    def advance(self, packet_target, z):
        for value in self.inner.advance(packet_target, z):
            target = value['target_layer']
            self.sink({'request_id':self.request_id, 'decode_step':self.step,
                       'target_layer':target, 'source_layer':packet_target-1,
                       'distance':target-(packet_target-1)}, value['ids'])
            # The sink has already stored IDs and admitted/cancelled prefetch.
            # Audit is intentionally separate from this CPU-consumer endpoint.
            ready = time.perf_counter_ns()
            if self.audit_callback is not None:
                self.audit_callback(self.step, target, 'first', value)
            value['cpu_result_ready_ns'] = ready
            yield value

    def finish_token(self):
        result = self.inner.finish_token(); self.step = None
        return result


class TwoAheadNorm:
    """Publish unchanged true packets; mark the actual earlier target boundary."""
    def _norm(self, source):
        def hook(module, args, kwargs):
            if self.phase != 'decode': return None
            nominal = source+1
            if nominal in self._seen_first:
                raise RuntimeError('Duplicate two-layer input trigger')
            self._seen_first.add(nominal)
            trigger = time.perf_counter_ns()
            for target in delivered_targets(nominal):
                key = self.step, target
                if key in self.boundaries:
                    raise RuntimeError('Duplicate actual target boundary')
                self.boundaries[key] = {'first_trigger_cpu_ns':trigger,
                    'source_layer':source, 'distance':target-source}
            z, zb = self._hold(self._hidden_input(args, kwargs))
            m, a, nb = self._take(nominal)
            self._submit('predict', layer=nominal, m=m, a=a, z=z,
                         snapshot_bytes=nb+zb, branch_bytes=nb)
        return hook


@contextmanager
def installed():
    """Enter inside the selected runtime; inherit its lean native Gate hooks.

    The caller installs its new reference lookup in the same owned worker.
    This scope owns no model, CUDA tensor or capacity.
    """
    from . import cpu_background_actor as background
    from . import cpu_prefetch_core as core
    from . import gamma_async_trial as trial
    from .cpu_twoahead_core import TwoAheadCpuHistory
    previous = background.BackgroundActor, background.PublishObserver, trial.CpuSinkRequest, core.CpuHistory

    class Observer(TwoAheadNorm, background.PublishObserver):
        pass

    background.BackgroundActor = TwoAheadActor
    background.PublishObserver = Observer
    trial.CpuSinkRequest = TwoAheadSinkRequest
    core.CpuHistory = TwoAheadCpuHistory
    try:
        yield
    finally:
        background.BackgroundActor, background.PublishObserver, trial.CpuSinkRequest, core.CpuHistory = previous
