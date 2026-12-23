"""Short main-thread CPU timing of entry into a DeepSeek single-token forward."""
from contextlib import ExitStack, contextmanager
import threading
import time
from unittest.mock import patch

# Ordered non-overlapping segments. "observer mark" is inserted in the same
# place as the prior GPU timeline probe; a later prepend=True hook can precede it.
EDGES = (
    ('root_call', 'root_mark', 'root_call_to_prior_marker'),
    ('root_mark', 'inner_call', 'prior_marker_to_inner_model'),
    ('inner_call', 'embed_call', 'inner_model_to_embedding'),
    ('embed_call', 'embed_output', 'embedding_entry_to_output'),
    ('embed_output', 'embed_exit', 'embedding_output_hooks'),
    ('embed_exit', 'block_call', 'embedding_exit_to_dense_block'),
    ('block_call', 'attn_call', 'dense_block_to_attention'),
    ('attn_call', 'attn_output', 'dense_attention_entry_to_output'),
    ('attn_output', 'attn_exit', 'dense_attention_output_hooks'),
    ('attn_exit', 'norm_call', 'attention_exit_to_dense_norm'),
    ('norm_call', 'norm_output', 'dense_norm_prehooks_and_forward'),
    ('norm_output', 'norm_exit', 'dense_norm_output_hooks'),
    ('norm_exit', 'ffn_call', 'dense_norm_exit_to_ffn'),
    ('ffn_call', 'ffn_output', 'dense_ffn_entry_to_output'),
    ('ffn_output', 'ffn_exit', 'dense_ffn_output_hooks'),
    ('ffn_exit', 'block_exit', 'dense_residual_and_block_exit'),
)
NESTED = ('dispatch_before', 'dispatch_after', 'dispatch_identity_check',
          'dispatch_context_check', 'observer_pre_lru', 'observer_pre_predict',
          'observer_lease', 'publish_begin_and_enqueue', 'actor_submit_begin',
          'actor_submit_first1', 'rotary_before_dense')


def _clock():
    return time.perf_counter_ns(), time.thread_time_ns()


class HostRecorder:
    def __init__(self):
        self.owner = threading.get_ident()
        self.step = None
        self.calls = 0
        self.marks, self.nested = [], []

    def active(self):
        return self.step is not None and self.owner == threading.get_ident()

    def mark(self, key):
        if self.active():
            marks = self.marks[self.step]
            if key in marks:
                raise RuntimeError(f'Duplicate entry timing boundary {key}')
            marks[key] = _clock()

    def nested_call(self, key, fn, *args, **kwargs):
        if not self.active():
            return fn(*args, **kwargs)
        start = _clock()
        try:
            return fn(*args, **kwargs)
        finally:
            finish = _clock()
            values = self.nested[self.step].setdefault(key, [0, 0])
            for i in (0, 1):
                values[i] += finish[i] - start[i]

    def resolve(self, steps):
        if self.step is not None or self.calls != steps + 1 or len(self.marks) != steps:
            raise RuntimeError('Incomplete host root timeline')
        rows = []
        for step, marks in enumerate(self.marks):
            phases = {}
            for begin, end, name in EDGES:
                values = [marks[end][i] - marks[begin][i] for i in (0, 1)]
                if min(values) < 0:
                    raise RuntimeError(f'Unordered host boundary {name}')
                phases[name] = values
            rows.append(dict(step=step, phases=phases, nested=self.nested[step]))
        return dict(schema='physical_zero_host_v1', clocks=['wall_ns', 'model_thread_cpu_ns'],
                    phase_order=[name for _, _, name in EDGES], nested_fields=list(NESTED), rows=rows)


@contextmanager
def capture(ctx):
    from . import history_live_b, local_single_async
    from .cpu_background_actor import PublishObserver
    from .gamma_13g_dispatch_v2 import LruDispatchHooks
    from .local_single_cpu_packet import CpuPacketCloneObserver
    from .local_single_packet import PacketActor

    rec = HostRecorder()
    model, inner = ctx.model, ctx.model.model
    block, attention, ffn, norm = ctx.modules[0]
    with ExitStack() as stack:
        # Module._call_impl includes local pre/post hooks. Wrapping only these
        # few instances leaves class methods, original forward and hook IDs intact.
        orig_root = model._call_impl
        def root_call(*args, **kwargs):
            if rec.calls:
                rec.step = rec.calls - 1
                rec.marks.append({})
                rec.nested.append({})
                rec.mark('root_call')
            rec.calls += 1
            try:
                return orig_root(*args, **kwargs)
            finally:
                rec.step = None
        stack.enter_context(patch.object(model, '_call_impl', root_call))
        def root_mark(*_):
            rec.mark('root_mark')
        stack.callback(model.register_forward_pre_hook(root_mark, prepend=True, with_kwargs=True).remove)

        def add_module(module, prefix, output=False, exit=False):
            original = module._call_impl
            def call(*args, **kwargs):
                rec.mark(prefix+'_call')
                value = original(*args, **kwargs)
                if exit:
                    rec.mark(prefix+'_exit')
                return value
            stack.enter_context(patch.object(module, '_call_impl', call))
            if output:
                def first_post(*_):
                    rec.mark(prefix+'_output')
                stack.callback(module.register_forward_hook(first_post, prepend=True).remove)
        add_module(inner, 'inner')
        add_module(inner.embed_tokens, 'embed', True, True)
        add_module(block, 'block', exit=True)
        add_module(attention, 'attn', True, True)
        add_module(norm, 'norm', True, True)
        add_module(ffn, 'ffn', True, True)

        def timed(obj, attr, name):
            original = getattr(obj, attr)
            def call(*args, **kwargs):
                return rec.nested_call(name, original, *args, **kwargs)
            stack.enter_context(patch.object(obj, attr, call))

        timed(LruDispatchHooks, '_before', 'dispatch_before')
        timed(LruDispatchHooks, '_after', 'dispatch_after')
        old_init = LruDispatchHooks.__init__
        def init(instance, *args, **kwargs):
            old_init(instance, *args, **kwargs)
            for attr, name in (('check', 'dispatch_identity_check'), ('context_check', 'dispatch_context_check')):
                original = getattr(instance, attr)
                def wrapped(*a, _original=original, _name=name, **kw):
                    return rec.nested_call(_name, _original, *a, **kw)
                setattr(instance, attr, wrapped)
        stack.enter_context(patch.object(LruDispatchHooks, '__init__', init))

        timed(history_live_b.PureDecodeObserver, 'pre', 'observer_pre_lru')
        timed(CpuPacketCloneObserver, '_pre', 'observer_pre_predict')
        timed(history_live_b, 'check_lease', 'observer_lease')
        timed(local_single_async, 'check_lease', 'observer_lease')
        original_publish = PublishObserver._submit
        def publish(observer, kind, **fields):
            if kind == 'begin':
                return rec.nested_call('publish_begin_and_enqueue', original_publish, observer, kind, **fields)
            return original_publish(observer, kind, **fields)
        stack.enter_context(patch.object(PublishObserver, '_submit', publish))
        original_submit = PacketActor.submit
        def submit(actor, packet):
            if packet.kind in ('begin', 'first1'):
                return rec.nested_call('actor_submit_'+packet.kind, original_submit, actor, packet)
            return original_submit(actor, packet)
        stack.enter_context(patch.object(PacketActor, 'submit', submit))

        if getattr(inner, 'rotary_emb', None) is not None:
            timed(inner.rotary_emb, '_call_impl', 'rotary_before_dense')
        yield rec
