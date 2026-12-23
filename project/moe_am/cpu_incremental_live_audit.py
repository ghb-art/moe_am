"""Smoke-only source-residual auditing owned by the evaluator.

The retained history intentionally loads a/m, not router_residual. This
adapter supplies the full current trace to a separate checker without adding
truth to the predictor's history. Prediction, input buffers and timing paths
are unchanged. Install inside incremental_live.installed(), around one live
smoke call; disabled installation does not replace any method or actor.
"""
from contextlib import contextmanager


class _EvaluatorPredictor:
    """Keep old prediction audit, hide only its unavailable truth lookup."""
    audit_callback = None

    def __init__(self, predictor):
        self._predictor = predictor

    def __getattr__(self, name):
        return getattr(self._predictor, name)


class _TruthAudit:
    def __init__(self, record, predictor):
        import torch
        truth = record.get('router_residual')
        if (record.get('id') != getattr(predictor, 'request_id', None)
                or not isinstance(truth, torch.Tensor)
                or truth.device.type != 'cpu' or truth.dtype != torch.bfloat16
                or truth.ndim != 3 or not 1 <= truth.shape[0] <= 64
                or tuple(truth.shape[1:]) != (26, 2048)):
            raise ValueError('Smoke evaluator requires matching native CPU router_residual trace')
        self.truth = truth

    def check(self, packet):
        import torch
        if (self.truth is None or type(packet.step) is not int
                or not 0 <= packet.step < self.truth.shape[0]
                or type(packet.layer) is not int or not 2 <= packet.layer <= 26):
            raise ValueError('Invalid evaluator source-residual coordinate')
        expected = self.truth[packet.step, packet.layer-2]
        value = packet.z
        if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu'
                or value.dtype != torch.bfloat16 or value.numel() != 2048
                or not torch.equal(value.reshape(-1).view(torch.int16),
                                   expected.reshape(-1).view(torch.int16))):
            raise ValueError('Live incremental real residual differs from evaluator native trace')

    def close(self):
        self.truth = None


@contextmanager
def installed(record, *, enabled=True):
    """Route smoke checks to evaluator trace; never enrich predictor history.

    The delegate still calls the original CpuSinkRequest.first, including its
    prediction-state/candidate/Top-6 callback. Only the erroneous lookup from
    a/m-only history is replaced with the independent source-z check below.
    """
    if not enabled:
        yield
        return
    from . import cpu_background_actor as background
    from .cpu_incremental_actor import IncrementalActor
    original = background.BackgroundActor
    if not issubclass(original, IncrementalActor):
        raise RuntimeError('Install evaluator audit inside the incremental actor scope')
    # The request-specific class may outlive this scope through an actor's
    # class reference. Clear this cell on exit rather than capturing the full
    # evaluator record permanently in its constructor closure.
    audit_record = [record]

    class EvaluatorActor(original):
        def __init__(self, predictor, pool, *, lease_path):
            if getattr(predictor, 'audit_callback', None) is None:
                raise ValueError('Evaluator actor requires the original smoke prediction audit')
            checker = _TruthAudit(audit_record[0], predictor)
            # The frozen prepare closure sees audit_callback=None and does
            # not access bank.records. first/reveal/commit remain delegated
            # to the unmodified original predictor, including its audit.
            super().__init__(_EvaluatorPredictor(predictor), pool, lease_path=lease_path)
            self._evaluator_source_audit = checker
            prepare = self.prepare

            def checked(packet):
                prepare(packet)
                if packet.kind == 'predict':
                    checker.check(packet)
                    self.residual_audit_events += 1

            # Construction has not exposed this actor to the model producer;
            # its worker is waiting on an empty queue until __init__ returns.
            self.prepare = checked

        def finish(self):
            try:
                return super().finish()
            finally:
                # Never release evidence while a surviving worker may read it.
                if not self.worker.is_alive():
                    self._evaluator_source_audit.close()

    background.BackgroundActor = EvaluatorActor
    try:
        yield
    finally:
        background.BackgroundActor = original
        audit_record[0] = None
