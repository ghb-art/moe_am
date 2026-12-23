"""Validate ordered native routing from the existing CPU expert-dispatch IDs."""

from contextlib import contextmanager
import threading
import time
from unittest.mock import patch

from paper80_v2.resident import _derive


class NativeIds:
    """Request-local reader of the ordered list already materialized for dispatch."""

    def __init__(self, torch, model, modules, observer, storage, stream):
        self.torch, self.observer, self.stream = torch, observer, stream
        self.owner = threading.get_ident()
        self.rows = []
        self.active = self.validated = False

    def __enter__(self):
        if self.active or self.validated:
            raise RuntimeError('Native ID reader was reused')
        self.active = True
        return self

    def __exit__(self, *_):
        self.active = False

    def observe(self, layer, tensor, cpu_ids):
        if not self.active or threading.get_ident() != self.owner:
            raise RuntimeError('Native ID dispatch is outside the owning request')
        if self.observer.phase != 'decode':
            return
        step = getattr(self.observer, 'step', None)
        if step is None:
            step = self.observer.calls - 2
        if (not 0 <= step < 64 or not 1 <= layer <= 26 or len(self.rows) != step * 26 + layer - 1
                or tensor.dtype != self.torch.int64 or tensor.device != self.stream.device or len(cpu_ids) != 6):
            raise ValueError('Invalid or out-of-order native decode IDs')
        # Dispatch iterates the same list and sorts a separate array of positions.
        self.rows.append(cpu_ids)

    def validate(self, expected_ids, steps):
        from .five_core_evaluation import _tensor_sha

        if self.active or self.validated or len(self.rows) != steps * 26:
            raise ValueError('Native CPU ID coverage is incomplete')
        actual = self.torch.tensor(self.rows, dtype=self.torch.int64, device='cpu').reshape(steps, 26, 6)
        expected = expected_ids[:steps].detach().reshape(steps, 26, 6).cpu()
        if actual.dtype != expected.dtype or not self.torch.equal(actual, expected):
            raise ValueError('CPU expert dispatch differs from the native Gate reference')
        self.validated = True
        return _tensor_sha(actual)


class RequestDispatch:
    def __init__(self, *, reuse, get_probe):
        self.reuse = reuse
        self.get_probe = get_probe
        self.stamps = {}
        self.capture = None

    def stamp(self, layer, name):
        probe = self.get_probe()
        if probe is not None and probe.step is not None:
            self.stamps.setdefault((probe.step, layer), {})[name] = time.perf_counter_ns()

    def observe(self, layer, ids, cpu_ids):
        if self.capture is None:
            raise RuntimeError('No request-local native ID reader')
        self.capture.observe(layer, ids, cpu_ids)

    @contextmanager
    def install_capture(self):
        from . import gamma_async_trial

        def factory(*args):
            if self.capture is not None:
                raise RuntimeError('Two native CPU ID readers in one request')
            self.capture = NativeIds(*args)
            return self.capture

        with patch.object(gamma_async_trial, 'NativeGateCapture', factory):
            yield
        if self.capture is None or not self.capture.validated:
            raise RuntimeError('CPU ID validation did not run after decode')


@contextmanager
def dispatch(*, reuse=False, get_probe=None):
    """Bind before the runtime captures grouped_forward, then observe after its one D2H."""
    if not reuse and get_probe is None:
        yield None
        return
    from . import cpu_pooled_runner as runner

    scope = RequestDispatch(reuse=reuse, get_probe=get_probe)
    old = "    cpu_ids = ids.detach().reshape(-1).to('cpu').tolist()"
    new = old
    edits = []
    if get_probe is not None:
        new = ("    stamp(layer, 'transfer_start')\n"
               "    native_host_ids = ids.detach().reshape(-1).to('cpu')\n"
               "    stamp(layer, 'transfer_end')\n"
               "    cpu_ids = native_host_ids.tolist()\n"
               "    stamp(layer, 'ids_ready')")
        edits.append(('    if concurrent:\n        cache.begin_demand(keys)\n',
                      "    stamp(layer, 'demand_start')\n"
                      '    if concurrent:\n        cache.begin_demand(keys)\n'
                      "    stamp(layer, 'demand_registered')\n"))
    if reuse:
        new += '\n    observe_native_ids(layer, ids, cpu_ids)'

    def decode(*args, **kwargs):
        # The request installs the shared/native expert handlers after this scope.
        return runner.decode_experts_forward(*args, **kwargs)

    measured = _derive(runner.grouped_forward, ((old, new), *edits), stamp=scope.stamp,
                       observe_native_ids=scope.observe, decode_experts_forward=decode)
    with patch.object(runner, 'grouped_forward', measured):
        yield scope
