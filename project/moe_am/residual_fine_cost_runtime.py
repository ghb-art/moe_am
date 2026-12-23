"""Isolate the fine-history delivery and update in the 6544 predictor."""

from time import perf_counter_ns

from paper80_v2.resident import _derive

from . import residual_group_sweep_ours_runtime as live
from .residual_anchor_core import reconstruct


class FixedHistoryRequest(live.LocalRequest):
    close_after_last_group = False

    def _close_token(self, step):
        req = self.request
        if (req.step != step or tuple(self.anchors) != self.plan.anchors or req.current
                or req.predicted or req.state.sequence or req.state.size):
            raise ValueError('A predictor with fixed history cannot publish or skip a Token')
        req.last, req.step = step, None
        self.commits += 1  # Logical Token completions, with zero fine-history updates.
        self.z = None
        self.anchors.clear()

    def consume(self, step, anchor, buffer, audit=None):
        if anchor is None:
            if self.close_after_last_group:
                raise ValueError('Coarse-only prediction received a history packet')
            if self.smoke:
                phases = tuple(reconstruct(buffer))
                for target, value in self.anchors.items():
                    self._check_z_against(value, phases[self.plan.source(target)])
            self._close_token(step)
            return
        self.predict(step, anchor, buffer)
        if self.close_after_last_group and anchor == self.plan.anchors[-1]:
            self._close_token(step)


fixed_capture = _derive(live.capture_types, (), LocalRequest=FixedHistoryRequest)


class TimedHistoryRequest(live.LocalRequest):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.commit_windows = {}

    def consume(self, step, anchor, buffer, audit=None):
        if anchor is not None:
            return super().consume(step, anchor, buffer, audit)
        started = perf_counter_ns()
        super().consume(step, anchor, buffer, audit)
        self.commit_windows[step] = (started, perf_counter_ns())


timed_capture = _derive(live.capture_types, (), LocalRequest=TimedHistoryRequest)


def capture_variants(plan):
    buffers, original = live.capture_types(plan)
    _, delivery = fixed_capture(plan)
    _, timed = timed_capture(plan)

    class CoarseOnly(delivery):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.request.close_after_last_group = True

        def install(self, stack):
            for layer in self.sources:
                norm = self.model.model.layers[layer].post_attention_layernorm
                stack.callback(norm.register_forward_pre_hook(self._before_norm(layer), with_kwargs=True).remove)

        def finish(self, steps=None):
            super().finish(None)
            if steps is None:
                return
            groups = len(plan.anchors)*steps
            sources = len(plan.inputs)*steps
            req = self.request
            if (req.commits != steps or self.published != sources or self.d2h_bytes != 4096*sources
                    or len(req.anchor_core_ns) != groups or self.fields or req.request.state.sequence):
                raise ValueError('Coarse-only residual delivery is incomplete')
            return dict(input_d2h_bytes=self.d2h_bytes, publish_ns=self.publish_ns, input_wait_ns=self.queue_ns,
                        anchor_queries=groups, anchor_core_ns=sum(req.anchor_core_ns), history_commit_ns=0,
                        bf16_residual_checks=0)

    class TimingProbe(timed):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.first_group_publications = {}
            self.last_group_publications = {}
            self.history_publications = {}

        def _enqueue(self, step, target, value):
            if target == plan.anchors[0]:
                self.first_group_publications[step] = perf_counter_ns()
            if target == plan.anchors[-1]:
                self.last_group_publications[step] = perf_counter_ns()
            if target is None:
                self.history_publications[step] = perf_counter_ns()
            return super()._enqueue(step, target, value)

        def finish(self, steps=None):
            result = super().finish(steps)
            if steps is not None:
                result['history_timeline'] = [dict(
                    step=t, first_group_publication_ns=self.first_group_publications[t],
                    last_group_publication_ns=self.last_group_publications[t],
                    history_publication_ns=self.history_publications[t],
                    update_start_ns=self.request.commit_windows[t][0],
                    update_end_ns=self.request.commit_windows[t][1],
                ) for t in range(steps)]
            return result

    return buffers, {'prediction_only': original, 'delivery_only': delivery, 'coarse_only': CoarseOnly,
                     'overlap': TimingProbe}
