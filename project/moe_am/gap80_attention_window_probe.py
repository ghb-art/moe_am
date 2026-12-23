"""GPU self-attention exit → next self-attention entry with physical expert H2D events."""
from . import gap80_probe

TARGETS = range(2, 27)
MAX_STEPS = 64


def inverse_host_bounds(clock, time_ns):
    """Conservative inverse of the existing adjacent-anchor rate/error model.

    The host sample can straddle either side of an anchor. Keep the union of all
    plausible adjacent segments instead of extrapolating a point from one anchor.
    The interval-wide drift allowance bounds the distance from either end.
    """
    if not clock['valid'] or type(time_ns) is not int:
        return None, None
    anchors = clock['anchors']
    lo = hi = None
    for left, right in zip(anchors, anchors[1:]):
        if time_ns < left['lo_ns'] or time_ns > right['hi_ns']:
            continue
        span = right['gpu_ns'] - left['gpu_ns']
        pad = (span * clock['drift_ppm'] + 999_999) // 1_000_000 + clock['timestamp_padding_ns']
        lower = max(left['gpu_ns'], left['gpu_ns'] + time_ns - left['hi_ns'] - pad,
                    right['gpu_ns'] + time_ns - right['hi_ns'] - pad)
        upper = min(right['gpu_ns'], left['gpu_ns'] + time_ns - left['lo_ns'] + pad,
                    right['gpu_ns'] + time_ns - right['lo_ns'] + pad)
        if lower <= upper:
            lo = lower if lo is None else min(lo, lower)
            hi = upper if hi is None else max(hi, upper)
    return lo, hi


class WindowProbe(gap80_probe.RequestProbe):
    """Record the 25 adjacent-layer windows in each real single-token forward.

    Each mark has exclusive event storage. Event creation and warm recording
    complete before generation. During decode, only enqueue markers on M; read
    timestamps after the existing request drain. "Entry" and "exit" here refer to
    the native attention forward boundary, not timestamps of individual kernels.
    """

    def __init__(self, ctx, request_id):
        super().__init__(ctx, request_id)
        self.pool = {}
        self.seen = set()
        self.owner_stream = ctx.model_stream

    def _mark(self, target, side):
        def mark(*_):
            step = self._step()
            if step is None:
                return
            coordinate = (step, target, side)
            if coordinate in self.seen or not 0 <= step < MAX_STEPS:
                raise RuntimeError('Invalid or duplicate real decode attention marker')
            stream = self.owner_stream
            if self.ctx.torch.cuda.current_stream(stream.device) != stream:
                raise RuntimeError('Native attention changed model stream')
            self.pool[coordinate].record(stream)
            self.seen.add(coordinate)
        return mark

    def _hooks(self, stack):
        # Reuse the transport's canonical H2D start/end events, CPU prediction
        # timestamps, native labels and clock anchors. Both streams share CUDA0.
        super()._hooks(stack)
        cuda = self.ctx.torch.cuda
        stream = self.owner_stream
        for step in range(MAX_STEPS):
            for target in TARGETS:
                for side in ('post', 'pre'):
                    key = (step, target, side)
                    self.pool[key] = cuda.Event(enable_timing=True)
                    self.pool[key].record(stream)
        stream.synchronize()  # only the pre-request event pool initialization
        for target in TARGETS:
            block, attn = self.ctx.modules[target-1][:2]
            next_block, next_attn = self.ctx.modules[target][:2]
            if block.self_attn is not attn or next_block.self_attn is not next_attn:
                raise RuntimeError('Expected the physical DeepSeek text attention modules')
            # Get the source boundary before other downstream output callbacks.
            post = attn.register_forward_hook(self._mark(target, 'post'), prepend=True)
            stack.callback(post.remove)
            pre = next_attn.register_forward_pre_hook(self._mark(target, 'pre'))
            stack.callback(pre.remove)

    def resolve(self, result, native_reference=None):
        if self.anchors is None:
            raise RuntimeError('Read window events only after request and H2D drain')
        first = self.anchors[0]['event']
        trace = super().resolve(result, native_reference)
        steps = trace['decode_steps']
        expected = {(s,l,w) for s in range(steps) for l in TARGETS for w in ('post','pre')}
        if self.seen != expected:
            raise RuntimeError('Incomplete GPU attention coverage for the real decode steps')
        windows = []
        previous_end = None
        for f in sorted(trace['forecasts'], key=lambda x:(x['step'],x['layer'])):
            s,l = f['step'], f['layer']
            start,end = self.pool[s,l,'post'],self.pool[s,l,'pre']
            a,b = gap80_probe._offset(first,start),gap80_probe._offset(first,end)
            direct = gap80_probe._offset(start,end)
            # CUDA reports elapsed time as float32 milliseconds. Difference of
            # two long offsets can differ from the direct short bracket by ulps.
            tolerance = max(gap80_probe.EVENT_RESOLUTION_NS, abs(b) // (1 << 22))
            if a < 0 or b < a or direct <= 0 or abs(b-a-direct)>tolerance:
                raise RuntimeError('GPU attention window has inconsistent timestamps')
            if previous_end is not None and a < previous_end:
                raise RuntimeError('Same-stream attention windows overlap across layers or tokens')
            previous_end = b
            id_lo,id_hi = inverse_host_bounds(trace['clock'], f['ready_ns'])
            windows.append(dict(step=s, layer=l, source_post_gpu_ns=a, target_pre_gpu_ns=b,
                                direct_elapsed_ns=direct, id_ready_gpu_lo_ns=id_lo,
                                id_ready_gpu_hi_ns=id_hi))
        self.pool.clear()
        self.seen.clear()
        trace['attention_windows'] = windows
        trace['attention_window_scope'] = dict(targets=list(TARGETS), source='physical attention forward post hook',
                    target='physical attention forward pre hook', device='same GPU clock as physical H2D events',
                    unique_model_markers_used=2*len(windows), per_layer_synchronizations=0,
                    includes_prefill=False, producer='scheduler-ready CPU ID time bounded in GPU clock')
        return trace


def capture(ctx, request_id):
    return WindowProbe(ctx, request_id).installed()
