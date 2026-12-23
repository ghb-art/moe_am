"""Causal token-weighted DALI residual means, independent of the evaluator."""
from __future__ import annotations


class CausalMeans:
    def __init__(self, offline_sum, offline_count):
        import torch
        if offline_sum.dtype != torch.float64 or offline_sum.ndim != 2 or offline_count <= 0:
            raise ValueError('A nonempty FP64 offline calibration sum is required')
        if not bool(torch.isfinite(offline_sum).all()):
            raise ValueError('Nonfinite offline calibration')
        self.offline_sum = offline_sum.clone()
        self.offline_count = int(offline_count)
        self.online_sum = torch.zeros_like(offline_sum)
        self.online_count = 0
        self.step = None
        self.next_step = 0
        self.seen = set()

    def begin(self, step):
        if self.step is not None or step != self.next_step:
            raise ValueError('A token must be opened in sequence')
        self.step = step
        self.seen = set()

    def predict_inputs(self, layer, source):
        import torch
        if self.step is None or not 1 <= layer <= self.offline_sum.shape[0] or layer in self.seen:
            raise ValueError('Duplicate or invalid prediction')
        if source.dtype != torch.bfloat16 or not bool(torch.isfinite(source).all()):
            raise ValueError('Source gate input must be finite BF16')
        fixed = (self.offline_sum[layer-1] / self.offline_count).to(torch.bfloat16)
        online = ((self.offline_sum[layer-1] + self.online_sum[layer-1]) /
                  (self.offline_count + self.online_count)).to(torch.bfloat16)
        self.seen.add(layer)
        # Deliberately perform one native BF16 add, and never apply another norm.
        outputs = {'zero': source, 'fixed': source + fixed.to(source.device),
                   'online': source + online.to(source.device)}
        if any(not bool(torch.isfinite(x).all()) for x in outputs.values()):
            raise ValueError('Nonfinite proposed gate input')
        return outputs, {'offline_count': self.offline_count, 'online_count': self.online_count,
                         'fixed_residual': fixed, 'online_residual': online}

    def commit(self, real_delta):
        import torch
        if self.step is None or len(self.seen) != self.offline_sum.shape[0]:
            raise ValueError('Only a complete token may enter the online history')
        if real_delta.shape != self.offline_sum.shape or not bool(torch.isfinite(real_delta).all()):
            raise ValueError('Invalid completed-token true differences')
        if self.step >= 1:
            self.online_sum += real_delta.detach().to(device='cpu', dtype=torch.float64)
            self.online_count += 1
        self.next_step += 1
        self.step = None
        self.seen = set()
