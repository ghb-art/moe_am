"""Host/device clock-bound arithmetic for asynchronous deadline observations."""
from __future__ import annotations

import math
import threading
import time


def take_cuda_anchor(torch, stream):
    """One explicitly synchronized anchor, used only outside timed decode."""
    event=torch.cuda.Event(enable_timing=True)
    low=time.perf_counter_ns();event.record(stream);event.synchronize();high=time.perf_counter_ns()
    return {'event':event,'low_ns':low,'high_ns':high}


def clock_origin_bounds(first, last, *, intermediate=(), tolerance_ns=1_000_000,
                        minimum_intermediate=1, max_gap_ns=2_500_000_000):
    """Bound the host-time origin of the initial GPU marker.

    The timebase alignment assumes CUDA events and the host monotonic clock
    progress at the same nominal rate; 1 ms widening absorbs event timestamp
    resolution/jitter. A non-overlapping start/end calibration is invalid.
    """
    if type(tolerance_ns) is not int or tolerance_ns < 0:raise ValueError('Invalid clock tolerance')
    span_ms=float(first['event'].elapsed_time(last['event']))
    if not math.isfinite(span_ms) or span_ms < 0:raise ValueError('CUDA anchor interval invalid')
    span_ns=round(span_ms*1_000_000)
    anchors=[first,*intermediate,last];offsets=[];observed=[]
    for anchor in anchors:
        delta=float(first['event'].elapsed_time(anchor['event']))
        if not math.isfinite(delta) or delta < 0:raise ValueError('CUDA intermediate anchor invalid')
        offset=round(delta*1_000_000)
        if offset>span_ns+2*tolerance_ns:raise ValueError('Intermediate anchor lies after final anchor')
        observed.append(offset);offsets.append((anchor['low_ns']-offset,anchor['high_ns']-offset))
    if observed!=sorted(observed):raise ValueError('Anchor events are out of order')
    lo=max(x[0] for x in offsets)-tolerance_ns
    hi=min(x[1] for x in offsets)+tolerance_ns
    max_gap=max((b-a for a,b in zip(observed,observed[1:])),default=0)
    midpoint=(lo+hi)//2
    max_residual=max((max(0,a-midpoint,midpoint-b) for a,b in offsets),default=0)
    enough=len(intermediate)>=minimum_intermediate and max_gap<=max_gap_ns
    return {'valid':bool(lo<=hi and enough),'origin_low_ns':lo,'origin_high_ns':hi,
            'anchor_span_ns':span_ns,'anchor_count':len(anchors),'max_gap_ns':max_gap,
            'max_anchor_residual_ns':max_residual,'tolerance_ns':tolerance_ns,
            'assumption':'Empirically checked nominal CUDA/host timebase; bounds conditional on between-anchor drift',
            'failure_reason':None if lo<=hi and enough else ('insufficient_clock_sampling' if not enough else 'clock_anchor_inconsistent')}


def deadline_delta(first, marker, calibration, result_ready_ns):
    """Return target-minus-CPU-ready interval; positive means in time."""
    if not calibration.get('valid'):
        return {'classification':'unmeasured','reason':calibration.get('failure_reason','inconsistent_clock_anchors'),
                'delta_low_ns':None,'delta_high_ns':None}
    delta=float(first['event'].elapsed_time(marker))
    if not math.isfinite(delta) or delta < 0:
        return {'classification':'unmeasured','reason':'invalid_gpu_marker',
                'delta_low_ns':None,'delta_high_ns':None}
    event_ns=round(delta*1_000_000)
    lo=calibration['origin_low_ns']+event_ns-result_ready_ns
    hi=calibration['origin_high_ns']+event_ns-result_ready_ns
    outcome='on_time' if lo>0 else 'late' if hi<0 else 'uncertain'
    return {'classification':outcome,'reason':None,'delta_low_ns':lo,'delta_high_ns':hi}


class GPUClockProbe:
    """Poll independent CUDA events in a worker; never synchronize model thread."""
    def __init__(self,torch,device,interval_seconds=1.0):
        if interval_seconds<=0:raise ValueError('Clock interval must be positive')
        self.torch=torch;self.device=device;self.interval=float(interval_seconds)
        self.samples=[];self.error=None;self.stop=threading.Event()
        self.thread=threading.Thread(target=self._run,name='history-clock-probe',daemon=True)
    def _run(self):
        try:
            self.torch.cuda.set_device(self.device);stream=self.torch.cuda.Stream(device=self.device)
            while not self.stop.is_set():
                self.samples.append(take_cuda_anchor(self.torch,stream))
                self.stop.wait(self.interval)
        except BaseException as exc:self.error=exc
    def start(self):self.thread.start()
    def close(self):
        self.stop.set();self.thread.join(timeout=10)
        if self.thread.is_alive():raise RuntimeError('GPU clock observer could not stop')
        return list(self.samples)
