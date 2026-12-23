"""CPU-only, one-stage local predictor with staged online query keys.

Fate inspires the separation between prediction and expert movement; the
prediction rule here is the experiment's existing paired local retrieval.
"""
from .common import check_lease
from .gamma_async_cpu_index import SharedCpuGammaHistory, SharedCpuGammaRequest


class CpuHistory(SharedCpuGammaHistory):
    def for_request(self, record, *, audit=False):
        return CpuRequest(self, record, audit=audit)


class CpuRequest(SharedCpuGammaRequest):
    def __init__(self, history, record, *, audit=False):
        # The query results are needed for the unpublished online row.
        super().__init__(history, record, audit=True)
        self.return_audit = bool(audit)
        self.closed = False

    @staticmethod
    def _cpu_vector(value):
        import torch
        if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu'
                or value.dtype != torch.bfloat16 or value.numel() != 2048):
            raise ValueError('Prediction inputs must be CPU BF16 vectors')
        return value

    def begin_token(self, step):
        if self.closed: raise RuntimeError('Request already ended')
        return super().begin_token(step)

    def reveal(self, branch, layer, value):
        return super().reveal(branch, layer, self._cpu_vector(value))

    def predict(self, target, residual):
        self._cpu_vector(residual)
        result = super().first(target, residual)
        if self.step >= 1:
            for name, i in (('a', 0), ('old', 1)):
                key, valid, zero = self.online[target][name]
                key[self.step] = result['query_keys'][i]
                valid[self.step] = result['query_valid'][i]
                zero[self.step] = result['query_zero'][i]
        if not self.return_audit:
            for name in ('query_keys', 'query_valid', 'query_zero'):
                result.pop(name, None)
        return result

    # Existing event actors use the first/finish_token names.
    first = predict

    def commit_token(self):
        import torch
        check_lease(self.bank.lease_path)
        last = max(self.bank.layers)
        required = {('a', i) for i in range(1, last + 1)} | {
            ('ffn', i) for i in range(last)}
        if (self.step is None or not required.issubset(self.current)
                or self.predicted != set(self.bank.layers)):
            raise ValueError('Cannot commit an incomplete true token')
        step, completed = self.step, self.current
        if step >= 1:
            for layer in self.bank.layers:
                self.online[layer]['value_a'][step] = bool(torch.isfinite(completed['a', layer]).all())
                self.online[layer]['value_m'][step] = bool(torch.isfinite(completed['ffn', layer-1]).all())
        # Matching only examines rows before self.step. Publication occurs here.
        self.completed.append(completed)
        self.version += 1
        self.step, self.current = None, {}

    finish_token = commit_token

    def end_request(self):
        if self.step is not None:
            raise RuntimeError('Cannot end an incomplete token')
        self.closed = True
