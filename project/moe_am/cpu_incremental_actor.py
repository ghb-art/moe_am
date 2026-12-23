"""One-layer CPU prediction with a real, incrementally rebuilt residual.

Only the first source residual of each Token crosses D2H. Later residuals
use new native m/a in the same two BF16 additions as the model. Predictions
never enter this state. The existing FIFO, matcher and error drain are reused.
"""
from .cpu_background_actor import BackgroundActor
from .local_single_packet import PacketActor


class RealResidual:
    def __init__(self):
        self.step = self.current = self.next_target = None
        self.last_step = -1

    @staticmethod
    def _vector(value):
        import torch
        if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu'
                or value.dtype != torch.bfloat16 or value.numel() != 2048
                or not value.is_contiguous() or value.is_neg() or value.is_conj()):
            raise ValueError('Expected one contiguous real CPU BF16[2048] vector')
        return value.detach().view(-1)

    def begin_token(self, step):
        if (self.step is not None or type(step) is not int or step != self.last_step+1):
            raise ValueError('Incremental residual requires consecutive complete Tokens')
        self.step, self.next_target, self.current = step, 2, None

    def accept(self, target, m, a, seed=None, *, out=None):
        import torch
        if self.step is None or type(target) is not int or target != self.next_target or not 2 <= target <= 26:
            raise ValueError('Incremental residual target is missing, duplicated, or out of order')
        m, a = self._vector(m), self._vector(a)
        if target == 2:
            if seed is None:
                raise ValueError('The first prediction of every Token needs real z1')
            # m0/a1 are retrieval keys already incorporated into this native
            # seed. Adding them again would count the real updates twice.
            value = self._vector(seed)
        else:
            if seed is not None or self.current is None:
                raise ValueError('Later predictions accept increments, never another z')
            if out is None:
                value = torch.add(torch.add(self.current, m), a)
            else:
                value = self._vector(out)
                lo, hi = value.data_ptr(), value.data_ptr()+value.numel()*value.element_size()
                for source in (self.current, m, a):
                    start, end = source.data_ptr(), source.data_ptr()+source.numel()*source.element_size()
                    if lo < end and start < hi:
                        raise ValueError('Residual workspace must not overwrite real input vectors')
                torch.add(self.current, m, out=value)
                torch.add(value, a, out=value)
        self.current = value
        self.next_target += 1
        return value

    def finish_token(self):
        if self.step is None or self.next_target != 27:
            raise ValueError('Cannot finish an incomplete incremental Token')
        self.last_step = self.step
        self.step = self.current = self.next_target = None


class IncrementalActor(BackgroundActor):
    """Rebuild before the frozen actor reveals/consumes each causal packet."""
    def _run(self):
        import torch
        # Inference mode is thread-local, including for writes to CPU work
        # rows whose backing store may have been allocated during inference.
        with torch.inference_mode():
            return PacketActor._run(self)

    def __init__(self, predictor, pool, *, lease_path):
        from .local_single_cpu_actor import CachedLease
        self.pool, self.cached_lease, self.residual = pool, CachedLease(lease_path), RealResidual()
        self.residual_audit_events = 0

        def prepare(packet):
            self.cached_lease.check()
            pool.prepare(packet)
            if packet.kind != 'begin':
                self.cached_lease.check()
            if packet.kind == 'begin':
                self.residual.begin_token(packet.step)
            elif packet.kind == 'predict':
                if packet.step != self.residual.step:
                    raise ValueError('Incremental packet crossed a Token boundary')
                storage = getattr(pool, 'storage', None)
                # The old pinned z row is unused by D2H after target2. Reuse
                # exactly this existing capacity for the two CPU additions.
                out = None if storage is None else storage[packet.step, 3*(packet.layer-2)+2]
                z = self.residual.accept(packet.layer, packet.m, packet.a, packet.z, out=out)
                object.__setattr__(packet, 'z', z)
                if getattr(predictor, 'audit_callback', None) is not None:
                    # Smoke-only evaluator inspection. Never used to construct
                    # state, select candidates or route a prediction.
                    import torch
                    inner = predictor.inner
                    truth = inner.bank.records[inner.ref['id']]['router_residual'][packet.step, packet.layer-2]
                    if not torch.equal(z.view(torch.int16).reshape(-1), truth.view(torch.int16).reshape(-1)):
                        raise ValueError('Live incremental real residual differs from the native trace')
                    self.residual_audit_events += 1
            elif packet.kind == 'finish':
                if packet.step != self.residual.step:
                    raise ValueError('Incremental finish crossed a Token boundary')
                self.residual.finish_token()

        PacketActor.__init__(self, predictor, prepare=prepare,
                             max_pending_bytes=64 << 20, max_messages=8192)

    def finish(self):
        rows, stats = super().finish()
        stats['residual_audit_events'] = self.residual_audit_events
        return rows, stats
