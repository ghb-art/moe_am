"""One native WildChat capture on an admitted persistent 895-slot model.

This function is deliberately not an admission controller or a standalone
GPU launcher. Its caller owns the 24 GB sampled guard, the layer cache and
shared-copy execution scopes, and must retire the worker on any failure. No
prediction reference is read and no predictor participates in this forward.
"""
from __future__ import annotations

from contextlib import ExitStack


def checked_input(row, tokenizer, vocab_size):
    if not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k]
                                        for k in ('id', 'category', 'document_group', 'prompt')):
        raise ValueError('Frozen request identity or prompt is missing')
    expected = row.get('input_ids')
    if (not isinstance(expected, list) or not 1 <= len(expected) <= 512
            or type(vocab_size) is not int or vocab_size <= 0
            or any(type(v) is not int or not 0 <= v < vocab_size for v in expected)):
        raise ValueError('Frozen prompt Token IDs are invalid')
    actual = tokenizer.encode(row['prompt'], add_special_tokens=True, truncation=False)
    if actual != expected:
        raise ValueError('Re-encoded text differs from the independently frozen input IDs')
    return list(expected)


def validate_counts(observer, generated):
    """A natural first-token EOS is legal and produces zero decode steps."""
    if (not isinstance(generated, list) or not generated
            or any(type(x) is not int or x < 0 for x in generated)):
        raise ValueError('Native generation did not return valid token IDs')
    steps = len(generated) - 1
    if (steps > 64 or observer.input_token_ids != generated[:-1]
            or observer.calls != steps + 1 or len(observer.cache_checks) != steps + 1):
        raise ValueError('Native cache/decode token alignment differs')
    if observer.route_checks != steps * 26:
        raise ValueError('Native Gate-to-expert argument verification is incomplete')
    if observer.branch_checks != steps * 54 or observer.residual_checks != steps * 54:
        raise ValueError('Native attention/FFN and BF16 residual checks are incomplete')
    return steps


def capture(ctx, layout, plan, cap, move, guard, row, *, maximum=65,
            completed_cache_callback=None):
    """Capture one entire real request; return CPU tensors and sealed metadata.

    The callback, when supplied, is called exactly once with ``(request_id,
    snapshot)`` *after* model generation, GPU synchronization, sink draining,
    expert-slot retirement, forward-wrapper removal, and capture validation.
    It receives the actual warm slot snapshot, never an invented state. An
    exception must terminate the worker; it is unsafe to resume this context.
    """
    if type(maximum) is not int or not 2 <= maximum <= 65 or not callable(guard):
        raise ValueError('Capture needs a live guard and 2..65 new-token limit')
    if completed_cache_callback is not None and not callable(completed_cache_callback):
        raise TypeError('Completed-cache callback must be callable')
    if (getattr(ctx, 'active', None) is not False or
            getattr(getattr(ctx, 'expert_slot_engine', None), 'slot_count', None) != 895):
        raise RuntimeError('Capture requires an idle verified 895-slot engine')
    ids = checked_input(row, ctx.tokenizer, ctx.model.config.vocab_size)
    import torch
    from .adapters import input_device, reset_request_state
    from .collector import generation_config
    from .common import check_lease
    from .gamma_13g_dispatch_v2 import LruDispatchHooks
    from .history_live_b import PureDecodeObserver
    from .local_cross_layer_request import _stop_reason
    from .local_prefetch_13g_runtime_v2 import install_persistent_lru
    from .paper1600_capture import observer_class

    guard(); check_lease(ctx.lease_path)
    observer = observer_class()(ctx.model, ctx.spec, ctx.modules, len(ids),
                                lease_path=ctx.lease_path, validate_residual=True, chunk_steps=16)
    phase = PureDecodeObserver(ctx.model, ctx.lease_path)
    state = None
    ctx.claim()
    try:
        ctx.sink.reset(row['id'])
        inputs = torch.tensor([ids], dtype=torch.long, device=input_device(ctx.model))
        reset_request_state(ctx.model)
        torch.manual_seed(17)
        with torch.inference_mode(), ExitStack() as stack:
            stack.enter_context(observer)
            stack.enter_context(phase)
            # Demand has no prediction actor; this matches the established
            # native-demand path without inventing a prediction check.
            stack.enter_context(LruDispatchHooks(ctx.model, ctx.dispatch_proof, phase, 'Pure',
                                                actor_check=lambda *_: None))
            state = stack.enter_context(install_persistent_lru(
                ctx, layout, plan, cap, move, guard, mode='demand', request_id=row['id']))
            output = ctx.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                        generation_config=generation_config(ctx.model, maximum))
            generated = output.sequences[0, len(ids):].detach().cpu().tolist()
            ctx.model_stream.synchronize()
            guard(); check_lease(ctx.lease_path)
            observer.flush()
            steps = validate_counts(observer, generated)
            native, trace, supplement, source_norm = observer.paper_assemble(generated)
            if len(native['decode_steps']) != steps:
                raise ValueError('Captured tensor count differs from native decode count')
            ctx.release()
            ctx.sink.release(expected_predictions=0)
        # Both the cache request and model/forward wrappers have now retired.
        snapshot = ctx.expert_slot_engine.snapshot_metadata()
        if snapshot is None or getattr(ctx.expert_slot_engine, 'poisoned', True):
            raise RuntimeError('Completed real expert-slot state is unavailable or poisoned')
        if ctx.active or state is None or state.get('transfer_records') is None:
            raise RuntimeError('Capture exited without a fully drained request')
        guard(); check_lease(ctx.lease_path)
        if completed_cache_callback is not None:
            completed_cache_callback(row['id'], snapshot)
        return dict(native=native, trace=trace, supplement=supplement, source_norm=source_norm,
                    generated_token_ids=generated,
                    stop_reason=_stop_reason(generated, ctx.model.generation_config.eos_token_id, maximum),
                    decode_steps=steps, route_checks=observer.route_checks,
                    residual_checks=observer.residual_checks, cache_checks=list(observer.cache_checks),
                    request_id=row['id'], completed_cache_snapshot=snapshot,
                    transfer_records=state['transfer_records'])
    except BaseException as error:
        if ctx.active:
            # Context manager failure aborts the cache first. Even if this
            # succeeds, callers must discard the worker after an exception.
            try:
                ctx.release()
            except BaseException as cleanup:
                error.add_note('Request release failed; discard worker: ' + repr(cleanup))
        raise
