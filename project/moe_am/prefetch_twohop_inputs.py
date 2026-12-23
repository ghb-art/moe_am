"""Source0 direct-input shim for the frozen genuine two-hop predictor.

No new tensor, stream, event or C++ build. The existing direct BorrowedArena
accounts for56 rather than53 native vectors/Token. Three source0 values use
the already allocated FirstInputs pinned rows and completion Events on P.
Enter this scope BEFORE dedicated_input/direct_inputs/twoahead live scopes,
and leave only after their original request drain. Prediction math is untouched.
"""
from contextlib import contextmanager
import time


@contextmanager
def installed(ctx,enabled=True):
    if type(enabled) is not bool:raise ValueError('Expected an explicit source0 input flag')
    metrics=dict(vectors_per_token=56,first_packets=0,first_d2h_bytes=0,first_prepare_wall_ns=0)
    if not enabled:yield metrics;return
    from . import prefetch_direct_inputs as direct
    from . import first_layer_prefetch_runtime as first_runtime
    first=ctx.first_inputs;pool=ctx.background_pool
    if ctx.active or pool.active or first.active or direct.VECTORS_PER_STEP!=53:
        raise RuntimeError('Install source0 input only between drained requests')
    previous=direct.VECTORS_PER_STEP,first_runtime.FirstInputs.prepare,first_runtime.FirstArenaView
    base_view=previous[2]
    class StrictFirstArena(base_view):
        def end_request(self,steps,*,actor,consumer_streams):
            if (first.active or not isinstance(self.original,direct.BorrowedArena)
                    or self.original.copy_stream is not ctx.prediction_stream
                    or pool.stream is not ctx.prediction_stream):
                raise RuntimeError('Source0 input/consumer stream has not drained')
            streams=list(consumer_streams)
            if not any(stream is pool.stream for stream in streams):streams.append(pool.stream)
            # BorrowedArena also checks all live native owners have been released.
            return self.original.end_request(steps,actor=actor,consumer_streams=streams)
    def prepare(first_inputs,packet):
        started=time.perf_counter_ns()
        if (first_inputs is not first or first.pool is not pool or not first.active or not pool.active
                or type(packet.step) is not int or not 0<=packet.step<len(first.packets)
                or packet is not first.packets[packet.step] or packet.step not in first.used
                or packet.generation!=pool.generation):
            raise RuntimeError('Stale source0 direct-input packet')
        if pool.stream is not ctx.prediction_stream or pool.stream is ctx.copy_stream:
            raise RuntimeError('Source0 D2H must use the separate existing P stream')
        arena=getattr(ctx.arena,'original',None)
        if not isinstance(arena,direct.BorrowedArena) or arena.copy_stream is not pool.stream:
            raise RuntimeError('Source0 requires the same active borrowed native arena')
        sources=packet.m,packet.a,packet.z;torch=pool.torch
        if any(not isinstance(x,torch.Tensor) or x.device.type!='cuda' or x.dtype!=torch.bfloat16
                or x.numel()!=2048 or id(x) not in arena._live for x in sources):
            raise ValueError('Source0 expects three owned native CUDA BF16 vectors')
        submitted=time.perf_counter_ns()
        try:
            with torch.cuda.stream(pool.stream):
                pool.stream.wait_event(packet.ready)
                for i,source in enumerate(sources):
                    first.storage[packet.step,i].copy_(source.reshape(-1),non_blocking=True)
                first.copied[packet.step].record(pool.stream)
            waited=time.perf_counter_ns();first.submit_ns+=waited-submitted
            first.copied[packet.step].synchronize()
            first.wait_ns+=time.perf_counter_ns()-waited
        except BaseException as error:
            # Packet fields and the native tuple still retain all three sources.
            try:pool.stream.synchronize()
            except BaseException as cleanup:error.add_note('Source0 D2H drain failed: '+repr(cleanup))
            raise
        arena.release_sources(sources)
        for i,name in enumerate(('m','a','z')):object.__setattr__(packet,name,first.storage[packet.step,i])
        metrics['first_packets']+=1;metrics['first_d2h_bytes']+=12288
        metrics['first_prepare_wall_ns']+=time.perf_counter_ns()-started
    direct.VECTORS_PER_STEP=56
    first_runtime.FirstInputs.prepare=prepare;first_runtime.FirstArenaView=StrictFirstArena
    try:yield metrics
    finally:
        direct.VECTORS_PER_STEP,first_runtime.FirstInputs.prepare,first_runtime.FirstArenaView=previous
