"""Optional ready/FIFO expert compute with native-order prefix accumulation.

Disabled by default. Uses the already-built ready-value operator, hoisted
ReadyLeases and six views of the existing snapshot arena. A scratch copy is
needed only when an expert is computed before its native accumulation turn.
No compilation, tensor allocation or GPU work happens at import/installation
when disabled. Enabled scopes must cover SharedDuringCopies.validate().
"""
from contextlib import contextmanager
import threading

from . import prefetch_ready_compute as ready
from . import cpu_native_expert as native


@contextmanager
def installed(ctx,enabled=False,*,module=None,directory=ready.DEFAULT_BUILD,scratch=None):
    metrics=dict(decode_calls=0,reordered_calls=0,expert_value_calls=0,
        native_order_calls=0,native_direct_calls=0,scratch_flush_calls=0,
        scratch_writes_avoided=0,accumulation_native=True,
        compute_order='resident first, then actual H2D submit FIFO',
        accumulation='native ascending ID prefix; buffer only out-of-order values')
    if type(enabled) is not bool:raise ValueError('Expected an explicit ready-prefix flag')
    if not enabled:yield metrics;return
    if ctx.active or getattr(ctx.arena,'request_id',None) is not None:
        raise RuntimeError('Install ready-prefix only between drained requests')
    ready.verify_sources();rows=ready.scratch_rows(ctx,scratch)
    torch=ctx.torch;owner=threading.get_ident()
    value_module=module if module is not None else ready.load(directory)
    from . import shared_during_copy as shared
    from .cpu_pooled_runner import completion,record_compute_completion
    previous=native.decode_experts_forward,shared.PreparedLeases,shared.SharedDuringCopies.validate

    def decode(experts,layer,hidden,ids,weights,cache,cpu_ids,*,completion_factory=record_compute_completion,native_module):
        if threading.get_ident()!=owner:raise RuntimeError('Ready-prefix left the model owner')
        order=ready.compute_order(cache,layer,cpu_ids)
        ascending=tuple(sorted(range(6),key=cpu_ids.__getitem__))
        metrics['decode_calls']+=1
        if order==ascending:
            metrics['native_order_calls']+=1
            return previous[0](experts,layer,hidden,ids,weights,cache,cpu_ids,
                completion_factory=completion_factory,native_module=native_module)
        if (hidden.ndim!=2 or tuple(hidden.shape)!=(1,ctx.spec['hidden_size'])
                or tuple(ids.shape)!=(1,6) or weights.shape!=ids.shape
                or hidden.dtype!=torch.bfloat16 or hidden.device!=ctx.model_stream.device):
            raise RuntimeError('Unexpected ready-prefix native decode geometry')
        metrics['reordered_calls']+=1
        token_index=ids.new_zeros(1);output=torch.zeros_like(hidden)
        buffered=[False]*6;frontier=0
        for position in order:
            lease=cache.acquire((layer,cpu_ids[position]));computed=False
            try:
                gate_up,down=lease.slot
                if position==ascending[frontier]:
                    # This expert is next in the original BF16 reduction.
                    # Use the existing fused value+index_add path directly.
                    native_module.expert(hidden,gate_up,down,
                        weights[:,position:position+1],output,token_index)
                    metrics['native_direct_calls']+=1
                    metrics['scratch_writes_avoided']+=1
                    frontier+=1
                    while frontier<6 and buffered[ascending[frontier]]:
                        saved=ascending[frontier]
                        output.index_add_(0,token_index,rows[saved])
                        buffered[saved]=False;frontier+=1
                        metrics['scratch_flush_calls']+=1
                else:
                    value_module.expert_value(hidden,gate_up,down,
                        weights[:,position:position+1],rows[position])
                    buffered[position]=True
                    metrics['expert_value_calls']+=1
                computed=True
            finally:
                try:cache.release(lease,completion(completion_factory,hidden.device,lease))
                except BaseException:cache.poisoned=True;raise
                if not computed:cache.poisoned=True
        if frontier!=6 or any(buffered):
            cache.poisoned=True
            raise RuntimeError('Ready-prefix did not accumulate every actual expert exactly once')
        return output

    def validate(engine,steps):
        value=previous[2](engine,steps)
        value.update(original_expert_order=False,expert_compute_order=metrics['compute_order'],
            accumulation_native=True,expert_accumulation_order='native ascending expert ID',
            expert_scratch_policy='only computed before native accumulation frontier')
        return value

    native.decode_experts_forward=decode
    shared.PreparedLeases=ready.ReadyLeases;shared.SharedDuringCopies.validate=validate
    try:yield metrics
    finally:
        native.decode_experts_forward,shared.PreparedLeases,shared.SharedDuringCopies.validate=previous
