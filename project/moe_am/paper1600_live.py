"""Guarded request adapters for demand, LRU64 local, and Fate CPU cores.

The caller owns admission, model assembly, the 24 GB sampled guard and the
common shared-during-demand / score-ranked scheduling scopes. No resources,
threads, files or CUDA contexts are created when this module is imported.
"""
from contextlib import ExitStack
import inspect
import textwrap

from . import paper1600_fate as fate, paper1600_local as local


def decode_ms(model_done, first_ready):
    return None if first_ready is None else (model_done - first_ready) / 1e6


def prefill_ms(model_done, first_ready, prefill_start):
    return ((model_done if first_ready is None else first_ready) - prefill_start) / 1e6


def prepare_local_runner():
    """Keep the original live runner, including a natural zero-decode EOS."""
    from . import first_layer_prefetch_live as prior
    original = textwrap.dedent(inspect.getsource(prior.run))
    edits = (
        ("'decode_ms':(model_done-start_decode)/1e6", "'decode_ms':_paper_decode_ms(model_done,start_decode)"),
        ("'prefill_ms':(start_decode-observer.prefill_start_ns)/1e6", "'prefill_ms':_paper_prefill_ms(model_done,start_decode,observer.prefill_start_ns)"),
    )
    changed = original
    for before, after in edits:
        if changed.count(before) != 1:
            raise RuntimeError('Local timing source changed')
        changed = changed.replace(before, after, 1)
    restored = changed
    for before, after in reversed(edits):
        restored = restored.replace(after, before, 1)
    if restored != original:
        raise RuntimeError('Unexpected local runner changes')
    namespace = dict(prior.run.__globals__, _paper_decode_ms=decode_ms, _paper_prefill_ms=prefill_ms)
    exec(compile(changed, __file__ + '<zero-decode>', 'exec'), namespace)
    return namespace['run']


def _require_common_scheduler():
    from . import cpu_background_runtime as runtime, wildchat_ready_schedule as schedule
    if runtime.BackgroundArbiter.__dict__.get('_intent_priority') is not schedule._priority:
        raise RuntimeError('Install the common score-ranked scheduling scope before a prediction request')


def run(ctx, layout, plan, cap, move, guard, record, metadata, *, arm,
        maximum=65, reference=None, audit=False):
    """Run one actual request against previously captured native labels.

    Enter the capacity/24 GB guard, selected execution scope, shared-copy
    optimization, and common score-ranked schedule before calling. The caller
    separately reports model setup, stream checkpointing and recovery costs.
    """
    if arm not in ('demand', 'local', 'fate'):
        raise ValueError('Unknown paper comparison arm')
    if arm == 'demand':
        from .cpu_prefetch_live import run as original
        result = original(ctx, layout, plan, cap, move, guard, record, metadata,
                          mode='demand', maximum=maximum, reference=None, audit=audit)
        result['arm'] = arm
        return result
    if reference is None:
        raise ValueError('A same-request prediction reference is required')
    _require_common_scheduler()
    if arm == 'local':
        original = prepare_local_runner()
        history = ctx.cpu_history
        if not isinstance(history, local.StreamHistory26) or history.scored_module is None:
            raise TypeError('Expected scored fixed-coarse/LRU64 history')
        previous = getattr(ctx, 'first_audit_record', None)
        history._audit_record = record if audit else None
        if audit:
            ctx.first_audit_record = record
        try:
            with ExitStack() as stack:
                stack.enter_context(local.installed(ctx))
                stack.enter_context(fate.scored_sink())
                result = original(ctx, layout, plan, cap, move, guard, record, metadata,
                                  mode='background', maximum=maximum, reference=reference, audit=audit)
            fate.verify_prediction_events_26(result['prediction_events'], reference, result['decode_steps'])
            for event in result['prediction_events']:
                expected = reference[event['step'], event['layer']]
                for field in ('candidate_source', 'candidate_publish_seq', 'legal_publish_cutoff', 'score'):
                    if event.get(field) != expected.get(field):
                        raise ValueError('Local matching metadata differs from reference: ' + field)
            history.retire_request(record, result['decode_steps'])
        finally:
            history._audit_record = None
            if previous is None:
                if hasattr(ctx, 'first_audit_record'):
                    del ctx.first_audit_record
            else:
                ctx.first_audit_record = previous
        result['arm'] = arm
        return result
    if not isinstance(ctx.fate_gate, fate.ScoredFateGate) or ctx.fate_gate.top_k != 6:
        raise TypeError('Expected Fate CPU Gate with same-TopK score delivery')
    with fate.installed(ctx):
        result = fate.prepare_runner()(ctx, layout, plan, cap, move, guard, record, metadata,
                                       arm=arm, maximum=maximum, reference=reference, audit=audit)
    result['arm'] = arm
    return result
