"""Real model hook adapter for the rolling actor; no hooks installed on import."""
import time

from .local_single_async import SingleDecodeObserver


class RollingObserver(SingleDecodeObserver):
    """Publish each real branch as soon as its producer event can be checked.

    The actor owns readiness checks and cannot read a branch before its recorded
    event is complete.  Model hooks enqueue only; they never wait for predictions.
    The provided arena is request-local, immutable until the worker is drained.
    """
    def __init__(self,*args,arena,**kwargs):
        super().__init__(*args,**kwargs)
        self.arena=arena
        self.owner_stream=arena.stream
        if self.targets != tuple(range(2,27)):
            raise ValueError('The rolling observer covers physical targets 2–26')
        if not callable(getattr(self.actor,'offer',None)) or not callable(getattr(self.actor,'close_gate',None)):
            raise TypeError('Rolling actor requires bounded offer and deadline APIs')

    def _copy(self,tensor):
        if self.torch.cuda.current_stream(device=self.owner_stream.device) != self.owner_stream:
            raise RuntimeError('Actual branch was not produced on the model stream')
        value,nbytes=self.arena.snapshot(self.step,tensor)
        return value,self._marker(),nbytes

    def _submit(self,kind,**kw):
        if kind=='begin':
            self.actor.offer('begin',self.step,observed_ns=time.perf_counter_ns())
        elif kind=='reveal':
            branch='m' if kw['branch']=='ffn' else kw['branch']
            self.actor.offer('real',self.step,kind_of_value=branch,layer=kw['layer'],
                value=kw['tensor'],ready=kw['ready'],observed_ns=time.perf_counter_ns())
        elif kind=='predict':
            self.actor.offer('real',self.step,kind_of_value='z',layer=kw['layer']-1,
                value=kw['z'],ready=kw['ready'],observed_ns=time.perf_counter_ns())
        elif kind=='finish':
            self.actor.offer('finish',self.step,ready=kw['ready'],observed_ns=time.perf_counter_ns())
        else:
            raise ValueError('Unknown observer message')

    def _gate_pre(self,layer):
        # The shared earliest Gate prehook closes the actor and cache boundary;
        # this original hook retains only the CUDA timing marker.
        return super()._gate_pre(layer)
