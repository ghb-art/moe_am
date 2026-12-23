"""Optional original-D2 single-entry bridge AFTER real multihop installation.

No runner/controller/model/extension is started here. The caller owns the
unchanged actor, sink, source0,56-vector D2H/Event, cache and native routing
scopes. Enter inside multihop(ctx,2), drain one request, then leave this scope
before multihop restores the original base history. Root must bind the supplied
CPU completion evidence to its actual release/source receipts before launch.
"""
from contextlib import contextmanager


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def validate_cpu_evidence(value):
    """Never enable from source preparation or a primitive timing alone."""
    require(isinstance(value, dict) and value.get('passed') is True
        and value.get('cuda_initialized') is False and value.get('requests') == 50
        and value.get('events') == 80000 and value.get('main_events') == 78750
        and value.get('cold_events') == 1250 and value.get('baseline_verified_before_candidate') is True
        and value.get('normal_and_source0_storage_unchanged') is True
        and value.get('true_inputs_unchanged') is True and value.get('sequential_requests') is True,
        'Completed full50 actual original/native rolling-D2 proof is required')
    actual = value.get('actual_calls', {})
    old = actual.get('rolling_python', {}).get('actual_calls', {})
    new = actual.get('rolling_native', {}).get('actual_calls', {})
    require(old.get('route') == 80000 and type(old.get('match')) is int
        and 83200 <= old['match'] <= 163200 and new.get('chain_complete') == 80000
        and new.get('maintain_real') == 3200 and new.get('match') == new.get('route') == 0
        and new.get('internal_match') == old.get('match')
        and new.get('internal_route') == old.get('route'),
        'Actual CPU math/entry counts do not prove the original two-hop path')
    quiet = value.get('benchmark', {})
    quiet_ids = quiet.get('request_ids', ())
    require(quiet.get('passed') is True and quiet.get('rows') == 30 and quiet.get('rounds') == 3
        and len(quiet_ids) == len(set(quiet_ids)) == 5,
        'Completed fixed5x3 CPU quiet stage is required; its timing is not a GPU benefit')


class NativeCallAudit:
    """Smoke only. These counters record the actual bound native entries."""
    def __init__(self, native):
        self.native = native
        self.calls = dict(chain_complete=0, maintain_real=0, publish_completed=0, close_values=0)

    def __getattr__(self, name):
        return getattr(self.native, name)

    def chain_complete(self, *args, **kwargs):
        self.calls['chain_complete'] += 1
        return self.native.chain_complete(*args, **kwargs)

    def maintain_real(self, *args, **kwargs):
        self.calls['maintain_real'] += 1
        return self.native.maintain_real(*args, **kwargs)

    def publish_completed(self, *args, **kwargs):
        self.calls['publish_completed'] += 1
        return self.native.publish_completed(*args, **kwargs)

    def close_values(self, *args, **kwargs):
        self.calls['close_values'] += 1
        return self.native.close_values(*args, **kwargs)


@contextmanager
def installed(ctx, *, module, cpu_evidence, audit=False, enabled=True):
    """Only replace the *already constructed* MultiHopHistory, for one request.

    Old cpu_background_live.for_request does not forward its smoke flag. Thus
    this scope deliberately controls the request's audit bit: true only for
    smoke, false for formal. The original external evaluator/sink still owns
    actual branch/state/native-label checks; no future truth is added here.
    """
    if type(enabled) is not bool or type(audit) is not bool:
        raise ValueError('Expected explicit two-hop bridge/audit flags')
    if not enabled:
        yield None
        return
    validate_cpu_evidence(cpu_evidence)
    from .cpu_twohop_complete import RollingTwoHistory, RollingTwoRequest
    from .prefetch_multihop_core import MultiHopHistory
    original = ctx.cpu_history
    require(isinstance(original, MultiHopHistory) and original.max_lead == 2
        and original.first.base is original.base and ctx.first_history is original.first,
        'Enter after original multihop(ctx,2), never on a base-only or direct history')
    require(not ctx.active and not ctx.background_pool.active and not ctx.first_inputs.active,
            'Install the D2 history bridge only before a drained actual request')
    proof = dict(enabled=True, mechanism='original_two_hop_rolling_one_native_entry',
        prediction_ids=6, prefetch_prefix=4, max_lead=2, requests=0, retired_requests=0,
        request_audit_enabled=audit, actual_native_calls=None, metadata=None, drained=False,
        source0_and_actor_unchanged=True, input_D2H_vectors_per_token=56,
        additional_GPU_history_storage_bytes=0, additional_tensor_payload_bytes=0,
        metadata_sampling='Smoke only; formal has no call proxy or metadata sampler',
        CPU_proof_scope='Actual full50 original/native CPU equivalence and completed quiet stage; release/source binding owned by controller')

    class Request(RollingTwoRequest):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            proof['requests'] += 1
            if audit:
                self.native = NativeCallAudit(self.native)
                self.inner.native = self.first_layer.native = self.native
                proof['metadata'] = dict(before=self.metadata_summary())

        def end_request(self):
            if audit:
                proof['metadata']['before_retirement'] = self.metadata_summary()
            result = super().end_request()
            proof['retired_requests'] += 1
            if audit:
                proof['metadata']['after_retirement'] = self.metadata_summary()
                proof['actual_native_calls'] = dict(self.native.calls)
            return result

    class History(RollingTwoHistory):
        def for_request(self, record, **kwargs):
            return Request(self, record, audit=audit)

    wrapped = History(original, module)
    proof['inventory'] = wrapped.inventory()
    require(wrapped.base is original.base and wrapped.first is original.first,
            'D2 bridge replaced either original shared bank')
    ctx.cpu_history = wrapped
    try:
        yield proof
        actor = ctx.last_gpu_actor
        require(ctx.cpu_history is wrapped and not ctx.active and not ctx.background_pool.active
            and not ctx.first_inputs.active and actor is not None
            and not actor.worker.is_alive() and actor.error is None,
            'D2 actual actor/source0/input lifecycle did not drain')
        require(proof['requests'] == proof['retired_requests'] == 1,
                'D2 bridge must construct and retire exactly one actual request')
        if audit:
            steps = actor.residual.last_step+1
            require(proof['actual_native_calls'] == dict(chain_complete=25*steps, maintain_real=steps,
                publish_completed=steps, close_values=1), 'Smoke did not call every actual D2 chain/maintenance/commit')
            before, after = proof['metadata']['before_retirement'], proof['metadata']['after_retirement']
            require(before['published_tokens'] == steps and before['rolling_total_published_handles'] == 54*steps
                and before['first_bank_online_handles'] == 2*steps
                and before['new_tensor_payload_bytes'] == before['new_gpu_storage_bytes'] == 0
                and not before['new_history_keys_or_values_copied']
                and before['actual_audit_chain_calls'] == before['actual_audit_route_calls'] == 25*steps
                and before['actual_audit_maintenance_calls'] == steps
                and 26*steps <= before['actual_audit_match_calls'] <= 51*steps
                and after['rolling_total_published_handles'] == after['offline_tensor_handles'] == 0,
                'Smoke changed original54 true handles,final-only Gate,causal maintenance or retirement')
        proof['drained'] = True
    finally:
        ctx.cpu_history = original
