"""Model assembly bridge for the paper stream's three measured arms.

All GPU admission, allocator/memory guards and execution scopes belong to the
caller.  This module imports no Torch and creates no resources at import time.
"""
from .paper1600_local import StreamHistory26


class _GateOwner:
    def __init__(self, gate):
        self.gate = gate


def build(job, guard, *, arm, records, metadata, arrays=None, coordinates=None,
          matcher=None, provider=None, scored=None, bindings=None):
    """Assemble one model in the already-admitted persistent 895-slot scope.

    For local, arrays/coordinates are the single verified coarse bank; matcher,
    provider and scored are the validated CPU native modules.  The Fate arm
    borrows the model loader's same CPU Gate weight storage without a history.
    """
    if arm not in ('demand', 'local', 'fate'):
        raise ValueError('Unknown model assembly arm')
    if set(records) != set(metadata) or not records:
        raise ValueError('Request text and token metadata IDs must match')
    if arm == 'local' and (arrays is None or coordinates is None or matcher is None
                           or provider is None or scored is None or bindings is None):
        raise ValueError('Local assembly requires the frozen scored coarse history')
    from . import cpu_background_model
    from .wildchat_system_live import input_scope
    from .paper1600_fate import FateInputPool26, ScoredFateGate
    holder = {}
    def factory(_records, gate, *, lease_path=None):
        holder['gate'] = gate
        if arm == 'local':
            return StreamHistory26(arrays, coordinates, (gate, matcher, provider),
                                   lease=lease_path, scored_module=scored, bindings=bindings)
        if arm == 'fate':
            return _GateOwner(gate)
        raise RuntimeError('Demand arm must not build a CPU prediction history')

    job = dict(job, mode='demand' if arm == 'demand' else 'background')
    with input_scope(records, metadata, factory):
        ctx, layout, plan, cap, move, loaded, prepared, setup = cpu_background_model.build(job, guard)
    if arm == 'fate':
        gate = holder['gate']
        ctx.fate_gate = ScoredFateGate({layer: gate.layers[layer][1] for layer in range(1, 27)})
        ctx.fate_pool = FateInputPool26(ctx.torch, ctx.model_stream, ctx.prediction_stream)
        # Weights remain alive through FateGate; gamma/history is not needed.
        ctx.cpu_history = None
    if ctx.expert_slot_engine.slot_count != 895 or plan.cache_payload_bytes != 15_484_846_080:
        raise RuntimeError('Actual model assembly did not use the requested expert layout')
    setup['source'] = {'dataset': 'independent WildChat1600', 'request_count': len(records)}
    setup['prior'] = {'old_GSM50_raw_loaded': False,
                      'history': ('fixed coarse1000 and LRU64' if arm == 'local'
                                  else 'Fate CPU Gate' if arm == 'fate' else 'none')}
    setup.update(paper_arm=arm, resident_layers=[1], expert_slots=895,
                 expert_payload_bytes=15_484_846_080, dataset='independent WildChat1600')
    return ctx, layout, plan, cap, move, loaded, prepared, setup
