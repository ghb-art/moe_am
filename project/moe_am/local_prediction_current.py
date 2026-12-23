"""Current local predictor: one joint forecast for each physical MoE layer1..26.

This is a stable adapter to the tested first-layer implementation. Importing
or describing the method never starts an experiment or allocates tensors.
Historical layers2..26 implementations and sealed results remain unchanged.
"""
from contextlib import contextmanager

METHOD_ID = 'local_1_26'
TARGET_LAYERS = tuple(range(1, 27))
LEGACY_METHOD_ID = 'local_2_26'


def query_sources(target):
    if type(target) is not int or target not in TARGET_LAYERS:
        raise ValueError('Expected a physical routed layer1..26')
    return (('a', 0), ('embedding', 0)) if target == 1 else (
        ('a', target-1), ('ffn', target-2))


def specification():
    return dict(method=METHOD_ID, targets=list(TARGET_LAYERS),
        trigger='source-layer attention residual ready, before source FFN/MoE',
        first_query=['a0', 'current_decode_input_token_embedding'],
        first_values=['dense_m0', 'a1'],
        other_query=['a[l-1]', 'm[l-2]'], other_values=['m[l-1]', 'a[l]'],
        matching='target Gate projection,center,L2; two cosines weighted0.5/0.5; same historical row',
        synthesis='BF16(BF16(real_source_z+predicted_m)+predicted_a)',
        prediction_route='CPU BF16 gamma-only,FP32 Gate/softmax,Top6',
        predictions_per_target=1, maximum_decode_steps=64,
        maximum_predictions_per_request=64*len(TARGET_LAYERS),
        real_forward='native BF16 RMSNorm/Gate/experts,unchanged',
        history='same request/group exclusion;u>=1;completed true online tokens only',
        expert_cache='same256-layer-LRU slots,demand priority,inflight deduplication',
        legacy_ablation=LEGACY_METHOD_ID,
        scope='Current local-prediction method;LRU remains the separate non-predictive baseline')


def prepare_context(ctx):
    """Call once after the existing one-layer CPU model/context builder."""
    from .first_layer_prefetch_core import FirstLayerHistory
    from .first_layer_prefetch_runtime import FirstInputs
    if getattr(ctx, 'active', True):
        raise RuntimeError('Prepare the current predictor between requests')
    history = getattr(ctx, 'cpu_history', None)
    pool = getattr(ctx, 'background_pool', None)
    if history is None or pool is None:
        raise ValueError('Existing CPU local history and background input pool are required')
    if getattr(ctx, 'first_history', None) is None:
        ctx.first_history = FirstLayerHistory(history)
    elif ctx.first_history.base is not history:
        raise ValueError('First-layer index belongs to a different historical bank')
    if getattr(ctx, 'first_inputs', None) is None:
        ctx.first_inputs = FirstInputs(pool)
    elif ctx.first_inputs.pool is not pool:
        raise ValueError('First-layer inputs belong to a different request pool')
    return ctx


@contextmanager
def installed(ctx):
    """Use inside the retained layer_ahead_13g.execution('l1') context.

The real-request caller uses the tested first_layer_prefetch_live.run, with
targets1..26; it must not pass this adapter to a frozen25-target runner.
"""
    from .first_layer_prefetch_runtime import installed as implementation
    prepare_context(ctx)
    with implementation(ctx):
        yield


if __name__ == '__main__':
    import json
    print(json.dumps(specification(), ensure_ascii=False, indent=2))
