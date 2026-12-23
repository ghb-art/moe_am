"""Prepare the complete fine-history row at the last attention output."""

from time import perf_counter_ns

from paper80_v2.resident import _derive

from .coarse1000_layer1_eval import Request26
from .infinity6544_capture import Capture
from .residual_anchor_capture import make_capture
from .residual_anchor_core import DirectRequest
from .residual_group_sweep_core import Request
from .residual_mixed_groups import prefix
from .residual_mixed_groups_live import MixedLiveRequest


_record_for = _derive(Request26.finish_token, (
    ("    result=self.state.commit(record,coordinate)\n"
     "    self.last=self.step;self.step=None;self.current={};self.predicted=set()\n"
     "    return result", "    return record, coordinate"),
))

_reveal_history = _derive(DirectRequest.consume, (
    ("def consume(self, step, anchor, buffer, audit=None):\n"
     "    if anchor is not None:\n        return self.predict(step, anchor, buffer)",
     "def consume(self, step, buffer):"),
    ('tuple(self.anchors) != ANCHORS', 'tuple(self.anchors) != self.plan.anchors'),
    ('source_layer(target, self.earlier)', 'self.plan.source(target)'),
    ('    started = original.perf_counter_ns()\n', ''),
    ("    committed = req.finish_token()\n"
     "    if self.earlier and committed['action'] == 'insert':\n"
     "        self._commit_delta(committed['slot'], phases)\n"
     "    self.commits += 1\n"
     "    self.commit_ns += original.perf_counter_ns() - started\n"
     "    self.z = None\n"
     "    self.anchors.clear()", "    return phases"),
))

_project_delta = _derive(Request._commit_delta, (
    ('def _commit_delta(self, slot, phases):', 'def _commit_delta(self, phases, destination):'),
    ('req.state.fine_delta[target - 2, slot]', 'destination[target - 2]'),
), first_group_prefix=prefix)


class EarlyHistoryRequest(MixedLiveRequest):
    def __init__(self, *args, **kwargs):
        import numpy as np
        from .fine_sim_lru_state import _flags_valid

        super().__init__(*args, **kwargs)
        current = self.request.state.fine_delta
        self.delta = np.empty((current.shape[0], current.shape[2]), dtype=current.dtype)
        self.flags_valid = _flags_valid
        self.prepared = None
        self.prepare_done_ns = [0] * 64
        self.commit_only_ns = 0

    def consume(self, step, anchor, buffer, audit=None):
        if anchor is not None:
            return super().consume(step, anchor, buffer, audit)
        if self.prepared is not None:
            raise ValueError('The previous fine-history row is still staged')
        started = perf_counter_ns()
        phases = _reveal_history(self, step, buffer)
        req = self.request
        record, coordinate = _record_for(req)
        projected = step != 0 and bool(self.flags_valid(record['flags']).all())
        if projected:
            _project_delta(self, phases, self.delta)
        # The single consumer retains the existing request buffers until publication.
        self.prepared = step, req.state.sequence, record, coordinate, projected
        ended = perf_counter_ns()
        self.prepare_done_ns[step] = ended
        self.commit_ns += ended - started

    def commit_prepared(self, step):
        started = perf_counter_ns()
        req = self.request
        if self.prepared is None or self.prepared[:2] != (step, req.state.sequence) or req.step != step:
            raise ValueError('Completed Token does not own the staged fine-history row')
        _, _, record, coordinate, projected = self.prepared
        committed = req.state.commit(record, coordinate)
        if committed['action'] == 'insert':
            if not projected:
                raise ValueError('An inserted fine row must have its projected scores')
            req.state.fine_delta[:, committed['slot']] = self.delta
        req.last, req.step, req.current, req.predicted = step, None, {}, set()
        self.prepared = None
        self.z = None
        self.anchors.clear()
        self.commits += 1
        elapsed = perf_counter_ns() - started
        self.commit_ns += elapsed
        self.commit_only_ns += elapsed


def capture_types(normal, plan):
    """Select a request-local capture implementation while sharing the pinned inputs."""
    original = make_capture(True)
    slots = {anchor: i for i, anchor in enumerate(plan.anchors)}
    stride = len(slots) + 1
    setup = _derive(Capture.__init__, (
        ('Request(predictor, row, transport.publish, smoke)',
         'self.request_type(predictor, row, transport.publish, smoke)'),
        ('64 * 8 + 1', '64 * self.messages_per_token + 1'),
        ("name='infinity-6544-cpu'", "name='local-residual-predictor'"),
    ))

    class BaselineCapture(normal):
        request_type = MixedLiveRequest
        messages_per_token = stride

        def __init__(self, *args, **kwargs):
            setup(self, *args, **kwargs)
            self.layer2_release_ns = [0] * 64

        _enqueue = _derive(original._enqueue, (
            ('    producer.record(self.torch.cuda.current_stream())',
             '    if target == 2:\n'
             '        self.layer2_release_ns[step] = started\n'
             '    producer.record(self.torch.cuda.current_stream())'),
        ))

    class EarlyCapture(BaselineCapture):
        request_type = EarlyHistoryRequest
        messages_per_token = stride + 1

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.forward_submitted_ns = [0] * 64

        def _out(self, field, attention=False):
            capture = super()._out(field, attention)
            if not attention or field != 53:
                return capture

            def after_last_attention(module, args, output):
                capture(module, args, output)
                # Reuse the original field ordering check and whole-row D2H message.
                normal._complete(self, module, args, output)

            return after_last_attention

        def _complete(self, _module, _args, _output):
            if self.observer.phase == 'decode':
                step = self.observer.calls - 2
                finished = self.pool.history_completion[step]
                finished.record(self.torch.cuda.current_stream())
                self.forward_submitted_ns[step] = perf_counter_ns()
                self.messages.put_nowait((step, finished))

        _consume = _derive(original._consume, (
            ('            while (message := self.messages.get()) is not None:\n',
             '            while (message := self.messages.get()) is not None:\n'
             '                if len(message) == 2:\n'
             '                    step, finished = message\n'
             '                    finished.synchronize()\n'
             '                    self.request.commit_prepared(step)\n'
             '                    continue\n'),
            ('ANCHORS.index(target)', 'slots[target]'),
        ), slots=slots)

    return BaselineCapture, EarlyCapture
