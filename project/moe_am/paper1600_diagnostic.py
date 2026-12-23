"""Independent readiness diagnostic for the paper1600 real request path.

Run only inside the same admitted worker and the normal scheduler/cache scopes,
with formal timing disabled. This helper does not start a model, import CUDA or
admit itself. The existing recorder queries already-created events without
blocking, and records an observation interval rather than a fabricated GPU
timestamp. No readiness data is mixed into formal request results.
"""
from contextlib import contextmanager
import threading
import time


@contextmanager
def _demand_readiness(ctx, request_id):
    """Observe plain LRU after CPU IDs arrive and before its first acquire."""
    from . import cpu_pooled_runner
    from .local_prefetch_13g_runtime import _step
    from .top4_readiness_probe import _query
    original = cpu_pooled_runner.decode_experts_forward
    owner = threading.get_ident()
    checks, native = [], []

    def observe(experts, layer, hidden, ids, weights, view, cpu_ids, **kwargs):
        request = ctx.sink._bound()
        if threading.get_ident() != owner or request.request_id != request_id or request.cache is not view.cache:
            raise RuntimeError('Foreign plain-LRU demand batch')
        step = _step(request.observer)
        if step is not None and 2 <= layer <= 26:
            if len(cpu_ids) != 6 or len(set(cpu_ids)) != 6:
                raise ValueError('Expected six distinct native expert IDs')
            started = time.perf_counter_ns()
            cache = view.cache
            cache._check()
            rows = []
            for rank, expert in enumerate(cpu_ids, 1):
                slot = cache._by_key.get((layer, expert))
                complete, error = _query(None if slot is None else slot.transfer)
                status = ('queued_or_missing' if slot is None else 'unknown' if complete is None
                          else 'cached_ready' if complete else 'transfer_inflight')
                rows.append(dict(step=step, layer=layer, rank=rank, expert=expert,
                                 status=status, query_error=error, observed_ns=time.perf_counter_ns()))
            native.extend(rows)
            checks.append(dict(step=step, layer=layer, actual_ids=list(cpu_ids),
                               all_native_six_ready=all(r['status'] == 'cached_ready' for r in rows),
                               started_ns=started, finished_ns=time.perf_counter_ns()))
        return original(experts, layer, hidden, ids, weights, view, cpu_ids, **kwargs)

    class Recorder:
        def finalize(self, result):
            steps = result['decode_steps']
            expected = {(t, layer) for t in range(steps) for layer in range(2, 27)}
            if result['request_id'] != request_id or {(x['step'], x['layer']) for x in checks} != expected or len(checks) != len(expected):
                raise RuntimeError('Incomplete plain-LRU readiness checkpoints')
            if any(row['kind'] == 'prefetch' for row in result['transfers']):
                raise RuntimeError('Plain-LRU unexpectedly submitted prefetch')
            return dict(passed=True, diagnostic_only=True, synchronization_used=False,
                        steps=steps, checkpoints=checks, native=native, predictions=[], copies=[],
                        physical_prefetch_copies=0, actual_selection_used_for_copy_classification=False,
                        observation='CPU native IDs delivered, immediately before demand acquire',
                        model_stream_gate_completion_timestamp_measured=False)

    cpu_pooled_runner.decode_experts_forward = observe
    try:
        yield Recorder()
    finally:
        cpu_pooled_runner.decode_experts_forward = original


@contextmanager
def readiness_request(ctx, request_id, arm):
    """Capture native-ID-ready, before-demand checkpoint for physical layers 2..26.

    Use after installing the actual H2D, cache and scheduling scopes. Call
    ``finish(result)`` before exiting. Demand uses a dedicated plain-LRU probe.
    """
    if arm not in ('demand', 'local', 'fate'):
        raise ValueError('Unknown readiness diagnostic arm')
    if not isinstance(request_id, str) or not request_id:
        raise ValueError('Expected request identity')
    if arm == 'demand':
        installed = _demand_readiness
    else:
        from .wildchat_ready_probe import installed
    with installed(ctx, request_id) as recorder:
        finished = []
        def finish(result):
            if finished:
                raise RuntimeError('Readiness request already finalized')
            output = recorder.finalize(result)
            if output.get('diagnostic_only') is not True or output.get('synchronization_used') is not False:
                raise RuntimeError('Unexpected readiness measurement semantics')
            finished.append(output)
            return output
        yield finish
        if not finished:
            raise RuntimeError('Readiness request was not finalized')


def declared_audit_coverage(metadata):
    """Return exactly the vector coverage currently sealed by the reference.

    State hash and vector file identities still need validation by the caller.
    """
    audit = metadata.get('audit')
    if not isinstance(audit, dict) or type(audit.get('steps')) is not int or not 0 <= audit['steps'] <= 8:
        raise ValueError('Missing preselected short audit material')
    if any(not isinstance(audit.get(k), str) or len(audit[k]) != 64
           for k in ('tensors_sha256', 'state_hashes_sha256')):
        raise ValueError('Unbound short audit material')
    return dict(steps=audit['steps'], target_layers=list(range(1, 27)),
                saved_native_fields=['embedding', 'a', 'ffn', 'router_residual', 'source_norm', 'z0',
                                     'expert_ids', 'router_logits', 'expert_weights'],
                prediction_states='SHA256 only, after full identity verification',
                status='available_for_separate_diagnostic_not_yet_verified')
