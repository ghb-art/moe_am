"""Decode-only shared-MLP stream; native forward and reduction stay intact.

The early MoE entry event is the sole producer dependency. Waiting for the
entire model stream at shared-MLP entry would serialize the branches again.
No weights, history, experts, activation values or model methods are copied.
"""
import threading


class SharedBranchStream:
    def __init__(self, torch, model, modules, model_stream, *, max_steps=64):
        self.torch, self.model, self.modules, self.M = torch, model, modules, model_stream
        self.S = torch.cuda.Stream(device=model_stream.device)
        self.owner = threading.get_ident()
        self.max_steps = max_steps
        self.events = {(t,l): (torch.cuda.Event(), torch.cuda.Event())
                       for t in range(max_steps) for l in range(1,27)}
        # Materialize the same bounded pool outside request timing/warmup.
        for pair in self.events.values():
            for event in pair: event.record(self.S)
        self.S.synchronize()
        self.handles = []
        self.enabled = self.active = self.poisoned = False
        self.pending = {}
        self.completed = set()
        self.calls = self.checks = 0
        self.audit = False
        self.profile = False
        self.annotations = {}

    def _current_is(self, stream):
        return self.torch.cuda.current_stream(device=self.M.device) == stream

    def begin(self, enabled, *, audit=False, profile=False):
        if self.poisoned or self.pending or self.active or threading.get_ident()!=self.owner:
            raise RuntimeError('Shared-stream request is not quiescent')
        self.M.synchronize(); self.S.synchronize()
        if bool(enabled)!=self.enabled:
            self._remove()
            self.enabled = bool(enabled)
            if self.enabled: self._install()
        self.calls = self.checks = 0
        self.completed.clear()
        self.audit, self.profile = audit, profile
        self.active = True

    def _root(self, module, args, kwargs):
        if not self.active or threading.get_ident()!=self.owner:
            raise RuntimeError('Shared stream observed a foreign request')
        self.calls += 1
        if self.calls==1: return  # First forward is prefill, including short input.
        if self.calls-2 >= self.max_steps:
            raise RuntimeError('Shared-stream decode capacity exceeded')
        ids = kwargs.get('input_ids', args[0] if args else None)
        if ids is None or ids.shape[-1]!=1:
            raise RuntimeError('Expected real single-token decode')

    def _moe_pre(self, layer):
        def hook(module, args):
            if self.calls<=1: return
            key = self.calls-2, layer
            if not self._current_is(self.M) or key in self.completed or layer in self.pending:
                raise RuntimeError('Shared-stream layer entered twice or on wrong stream')
            value = args[0]
            if value.device!=self.M.device or value.dtype!=self.torch.bfloat16:
                raise RuntimeError('Expected native CUDA BF16 shared input')
            ready, done = self.events[key]
            ready.record(self.M)
            self.pending[layer] = dict(key=key, value=value, ready=ready, done=done, switched=False)
        return hook

    def _shared_pre(self, layer):
        def hook(module, args):
            if self.calls<=1: return
            state = self.pending[layer]
            if not self._current_is(self.M) or state['switched']:
                raise RuntimeError('Shared MLP entered on wrong stream')
            value = args[0]
            if value.data_ptr()!=state['value'].data_ptr() or value.shape!=state['value'].shape:
                raise RuntimeError('Shared and routed branches must use the same native input')
            value.record_stream(self.S)
            self.S.wait_event(state['ready'])
            self.torch.cuda.set_stream(self.S)
            state['switched'] = True
            if self.profile:
                annotation = self.torch.profiler.record_function('dual_shared_layer_'+str(layer))
                annotation.__enter__(); self.annotations[layer] = annotation
        return hook

    def _shared_post(self, layer):
        def hook(module, args, output):
            if self.calls<=1: return
            state = self.pending.get(layer)
            if state is None:
                self.poisoned = True
                raise RuntimeError('Shared MLP has no producer event')
            try:
                if not state['switched'] or not self._current_is(self.S):
                    raise RuntimeError('Shared MLP did not execute on its own stream')
                state['done'].record(self.S)
            finally:
                # Also runs when native shared forward raises: never leave the
                # model owner on the auxiliary stream while unwinding hooks.
                annotation = self.annotations.pop(layer, None)
                if annotation is not None: annotation.__exit__(None,None,None)
                self.torch.cuda.set_stream(self.M)
            try:
                if output is None:
                    self.poisoned = True
                    return
                if output.device!=self.M.device or output.dtype!=self.torch.bfloat16:
                    raise RuntimeError('Shared output device or precision changed')
                self.M.wait_event(state['done'])
                output.record_stream(self.M)
                if self.audit:
                    # Direct native method call bypasses only these stream
                    # hooks. Smoke-only duplicate math never enters timing.
                    expected = module.forward(state['value'])
                    if not self.torch.equal(output.view(self.torch.int16), expected.view(self.torch.int16)):
                        raise RuntimeError('Shared-stream output differs bitwise from native shared MLP')
                    self.checks += 1
                self.completed.add(state['key'])
            except BaseException:
                self.poisoned = True
                raise
            finally:
                self.pending.pop(layer, None)
        return hook

    def _install(self):
        self.handles.append(self.model.register_forward_pre_hook(self._root, with_kwargs=True))
        for layer in range(1,27):
            moe = self.modules[layer][2]
            self.handles.append(moe.register_forward_pre_hook(self._moe_pre(layer)))
            self.handles.append(moe.shared_experts.register_forward_pre_hook(self._shared_pre(layer)))
            self.handles.append(moe.shared_experts.register_forward_hook(self._shared_post(layer), always_call=True))

    def _remove(self):
        for handle in self.handles: handle.remove()
        self.handles.clear()

    def finish(self, steps):
        if self.pending or self.annotations or self.poisoned:
            raise RuntimeError('Shared-stream layer did not join cleanly')
        # The normal request already synchronized M. Every shared output was
        # joined onto M before the unchanged native final addition.
        self.M.synchronize(); self.S.synchronize()
        if self.enabled and self.completed!={(t,l) for t in range(steps) for l in range(1,27)}:
            raise RuntimeError('Incomplete shared-stream decode coverage')
        self.active = False
        return dict(enabled=self.enabled, shared_stream=int(self.S.cuda_stream),
                    model_stream=int(self.M.cuda_stream), shared_decode_calls=len(self.completed),
                    bitwise_shared_checks=self.checks, persistent_events=2*len(self.events),
                    extra_weight_or_history_bytes=0, native_forward_unchanged=True,
                    final_native_addition_unchanged=True)

    def close(self):
        try:
            self.M.synchronize(); self.S.synchronize()
        finally:
            self.torch.cuda.set_stream(self.M)
            self._remove()
            self.pending.clear(); self.annotations.clear()
            self.active = False
