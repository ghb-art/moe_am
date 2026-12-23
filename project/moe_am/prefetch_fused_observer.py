"""Fold predicted-target gate bookkeeping/deadlines into common capture hooks.

No GPU marker, native route capture or input dependency is removed from the
common NativeGateCapture. Only the 50 legacy observer callbacks and 25 separate
early callbacks disappear. The underlying actor, branches and math are intact.
"""
from contextlib import contextmanager
from .gamma_async_trial import NativeGateCapture


def register_causal_hooks(observer):
    """SingleDecodeObserver registration, omitting its two target-Gate hooks."""
    maximum=max(observer.targets)
    if any(layer not in observer.modules for layer in range(maximum+1)):
        raise ValueError('Missing physical decoder layer')
    observer.handles=[observer.model.register_forward_pre_hook(observer._pre,with_kwargs=True),
                      observer.model.register_forward_hook(observer._post,with_kwargs=True)]
    for layer in range(maximum+1):
        _,attention,mlp,norm=observer.modules[layer]
        if layer>=1:observer.handles.append(attention.register_forward_hook(observer._branch('a',layer)))
        if layer<maximum:observer.handles.append(mlp.register_forward_hook(observer._branch('ffn',layer)))
        if layer+1 in observer.targets:
            observer.handles.append(norm.register_forward_pre_hook(observer._norm(layer),with_kwargs=True))
    return observer


class FusedNativeGateCapture(NativeGateCapture):
    def __init__(self,*args,sink,**kwargs):
        super().__init__(*args,**kwargs);self._prediction_sink=sink

    def _pre(self,layer):
        common=super()._pre(layer)
        def hook(module,args):
            step=self._step()
            if step is not None and layer in self.observer.targets:
                key=step,layer;boundaries=self.observer.boundaries
                if key not in boundaries or 'target_gate_entry' in boundaries[key]:
                    raise RuntimeError('Native target gate entry boundary is invalid')
                # Same pre-Gate cutoff, before the common capture's native
                # entry marker and before the actual Gate computation begins.
                self._prediction_sink.arbiter.close_early(step,layer)
                boundaries[key]['target_gate_entry']=None
            return common(module,args)
        return hook

    def _post(self,layer):
        common=super()._post(layer)
        def hook(module,args,output):
            step=self._step();key=None
            if step is not None and layer in self.observer.targets:
                key=step,layer;boundaries=self.observer.boundaries
                if (key not in boundaries or 'target_gate_entry' not in boundaries[key]
                        or layer in self.observer._seen_gate):
                    raise RuntimeError('Native target gate boundary is invalid')
            # Original shape/uniqueness checks and native Top6 copy run once.
            result=common(module,args,output)
            if key is not None:
                self.observer._seen_gate.add(layer)
                self.observer.boundaries[key]['target_gate_ready']=None
            return result
        return hook


@contextmanager
def installed():
    from . import cpu_background_actor as background
    from .local_single_async import SingleDecodeObserver
    before=background.PublishObserver
    class FusedObserver(before):
        def __enter__(self):
            # Preserve outer __enter__ wrappers such as boundary_scope, whose
            # required layer hooks must not disappear when Gate hooks fuse.
            old=SingleDecodeObserver.__enter__
            SingleDecodeObserver.__enter__=register_causal_hooks
            try:return super().__enter__()
            finally:SingleDecodeObserver.__enter__=old
    background.PublishObserver=FusedObserver
    try:yield FusedObserver
    finally:background.PublishObserver=before
