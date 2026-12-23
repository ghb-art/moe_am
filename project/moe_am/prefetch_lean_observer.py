"""Omit unused predictive Gate timing Events; retain causal input Events.

The real deadline is the independent arbiter early hook. NativeGateCapture
still audits native routes identically in all arms. No consumer in the request
runner reads these two per-target GPU timestamps; diagnostic scopes can keep
the original observer instead.
"""
from contextlib import contextmanager


class GateBookkeeping:
    def _gate_pre(self,layer):
        def hook(module,args):
            if self.phase=='decode':
                key=self.step,layer
                if key not in self.boundaries or 'target_gate_entry' in self.boundaries[key]:
                    raise RuntimeError('Native target gate entry boundary is invalid')
                self.boundaries[key]['target_gate_entry']=True
                self._elided_gate_events=getattr(self,'_elided_gate_events',0)+1
        return hook

    def _gate(self,layer):
        def hook(module,args,output):
            if self.phase=='decode':
                key=self.step,layer
                if (key not in self.boundaries or 'target_gate_entry' not in self.boundaries[key]
                        or layer in self._seen_gate):
                    raise RuntimeError('Native target gate boundary is invalid')
                self._seen_gate.add(layer)
                self.boundaries[key]['target_gate_ready']=True
                self._elided_gate_events=getattr(self,'_elided_gate_events',0)+1
        return hook


@contextmanager
def installed(enabled):
    from . import cpu_background_actor as background
    before=background.PublishObserver;metrics={'instances':0,'elided':0}
    if not enabled:
        yield metrics;return
    class Observer(GateBookkeeping,before):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);metrics['instances']+=1
        def __exit__(self,*args):
            try:return super().__exit__(*args)
            finally:metrics['elided']+=getattr(self,'_elided_gate_events',0)
    background.PublishObserver=Observer
    try:yield metrics
    finally:background.PublishObserver=before


@contextmanager
def dedicated_input(ctx,enabled):
    """Reuse the otherwise idle P stream for D2H; experts keep the H2D C stream.

    The old native copier binds its stream at construction. Keep two small
    copier handles, both aliasing the same pinned store, rather than silently
    reusing a C-bound copier after switching to P. No extra stream is created.
    """
    if not enabled:
        yield;return
    pool=ctx.background_pool
    if ctx.active or pool.active or pool.stream is not ctx.copy_stream:
        raise RuntimeError('Switch input stream only between drained requests')
    old_stream=pool.stream;old_copier=getattr(pool,'_incremental_input_copier',None)
    before=pool.__class__.stats
    def stats(value):
        result=before(value)
        if value is pool:result['input_D2H_separate_from_expert_H2D']=True
        return result
    pool.stream=ctx.prediction_stream
    saved=getattr(pool,'_dedicated_input_copier',None)
    if saved is None:
        if hasattr(pool,'_incremental_input_copier'):del pool._incremental_input_copier
    else:pool._incremental_input_copier=saved
    pool.__class__.stats=stats
    try:yield
    finally:
        pool._dedicated_input_copier=getattr(pool,'_incremental_input_copier',None)
        if old_copier is None:
            if hasattr(pool,'_incremental_input_copier'):del pool._incremental_input_copier
        else:pool._incremental_input_copier=old_copier
        pool.stream=old_stream;pool.__class__.stats=before
