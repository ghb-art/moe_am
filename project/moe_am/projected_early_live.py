"""Issue the next projected 6544 group at a real attention output one layer earlier."""
from contextlib import ExitStack
from functools import lru_cache
import inspect
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2 import resident
from . import paired_residual_6544_runtime as projected, warm_block3_policy as block
from .projected_group_early import ANCHORS, bridge, publish_real_anchor_key


TRIGGERS = {anchor if anchor == 2 else anchor - 1: anchor for anchor in ANCHORS}


def consume(actor, packet, started):
    """One actual source packet. The original actor already prepared and revealed it."""
    request = actor.predictor.inner
    physical = 1 if packet.kind == 'first1' else packet.layer
    anchors = getattr(request, 'audit_anchors', None)
    if anchors is not None and physical > 1:
        from .paired_residual_replay import bitwise_equal
        if not bitwise_equal(packet.z.reshape(-1), anchors[packet.step, physical]):
            raise RuntimeError('CPU packet residual differs from the actual GPU norm input')
    anchor = TRIGGERS.get(physical)
    if anchor is not None:
        if (packet.step, anchor) in actor._seen:
            raise ValueError('Duplicate early prediction')
        actor._seen.add((packet.step, anchor))
        session = request.state._block3_session
        value = actor.predictor.first(anchor, packet.z)
        ready = perf_counter_ns()
        actor.results.append(dict(step=packet.step, layer=anchor, stage='first',
            source_layer=physical-1, enqueued_ns=packet.enqueue_ns, worker_started_ns=started,
            cpu_result_ready_ns=ready, queue_wait_ns=started-packet.enqueue_ns,
            ids=value['ids'], candidate=value['candidate'], fallback_reason=value['fallback_reason'],
            candidate_source=value['source'], candidate_publish_seq=value['publish_seq'],
            legal_publish_cutoff=value['legal_publish_cutoff'], score=value['score']))
        # matched() registers the exact row under the request / Token / cutoff.
        if anchor < 26:
            if session._pending is None or session._pending[:4] != (
                    request.id, request.step, anchor, request.state.sequence):
                raise RuntimeError('Early history selection was detached from its real trigger')
            request.previous_winner = (session._pending[4] if value['candidate'] is not None
                                       and not value['projected_fallback'] else None)
            request.previous_scale = value['scale']
        projected.after_anchor(session, request, anchor, value)
    if physical not in request.predicted:
        # Fill the ordinary history cursor on real packets only. An early
        # anchor was scored with a proxy and has no entry in this cursor yet.
        if physical in ANCHORS:
            publish_real_anchor_key(request, physical, packet.z)
        else:
            block.history_keys(request, physical)


@lru_cache(maxsize=1)
def actor_scope():
    from .first_layer_prefetch_runtime import run_packets

    source = inspect.getsource(run_packets)
    start = source.index('                    else:\n                        if (p.step, target) in self._seen:')
    end = source.index('                else:raise ValueError(\'Unknown extended packet\')', start)
    replacement = ('                    else:\n                        consume(self, p, start)\n'
                   '                        self._next_target += 1\n')
    loop = resident._derive(run_packets, ((source[start:end], replacement),), consume=consume)
    with patch.object(resident, '_packet_loop', return_value=loop):
        return resident._first_scope()


def request_class(parent, core, reasons, truth=None):
    class EarlyRequest(parent):
        audit_anchors = truth

        def first(self, target, real_z):
            start = perf_counter_ns()
            physical = 2 if target == 2 else target - 1
            if self.step is None or TRIGGERS.get(physical) != target or len(self.predicted) + 1 != physical:
                raise ValueError('Early prediction arrived at the wrong physical boundary')
            if target == 2:
                self.previous_winner, self.previous_scale = None, 1.
                value = super().first(target, real_z)
                proxy = real_z
            else:
                self.guard()
                if ('a', physical-1) not in self.current or ('m', physical-2) not in self.current:
                    raise ValueError('Physical source branches have not arrived')
                if ('a', target-1) in self.current or ('m', target-2) in self.current:
                    raise ValueError('Early lookup arrived after the ordinary true anchor')
                proxy, reason = bridge(self.state, self.previous_winner, self.previous_scale, physical, real_z)
                reasons[reason] = reasons.get(reason, 0) + 1
                value = self.predictor.predict(target, proxy, None, None, request_id=self.id,
                    group=self.group, step=self.step, cutoff=self.state.sequence)
            value['group_anchor'] = proxy
            core.append(dict(step=self.step, layer=target, core_ns=perf_counter_ns()-start))
            return value
    return EarlyRequest


def verify_short(ctx, record, result, audit, shadow):
    """Replay the same measured prompts, with an independent fine state across requests."""
    import torch
    import numpy as np
    from .projected_group_early import run_request

    steps = result['decode_steps']
    if len(audit.tokens) != steps or len(audit.anchors) != 25 * steps:
        raise RuntimeError('Incomplete native early-group smoke capture')
    e, a, m = (torch.stack([audit.tokens[t][i] for t in range(steps)]) for i in range(3))
    trace = dict(a=a[:,1:27], ffn=m[:,1:26], dense_m0=m[:,0], expert_ids=record['expert_ids'][:steps])
    supplement = dict(embedding=e, attention_a0=a[:,0])
    by_target = {(r['step'], r['target']): r for r in result['gate_events']}
    by_anchor = {(r['step'], r['layer']): r for r in result['prediction_events']}
    seen = set()

    def compare(step, target, ids, ranked):
        k = (step, target)
        if k in seen:
            raise RuntimeError('Duplicate shadow forecast')
        seen.add(k)
        row = by_target.get(k)
        observed = (tuple(row['predicted_ids']), tuple(row['schedule_ids'])) if row else ((), ())
        if observed != (tuple(ids), tuple(ranked)):
            raise RuntimeError(f'Live and replay ID order differ at {k}')

    original_after = projected.after_anchor
    def checked_after(session, req, group, value):
        anchor = by_anchor[req.step, group]
        for live, expected in [('candidate','candidate'),('fallback_reason','fallback_reason'),
                               ('candidate_source','source'),('candidate_publish_seq','publish_seq'),
                               ('score','score'),('legal_publish_cutoff','legal_publish_cutoff')]:
            if anchor[live] != value[expected]:
                raise RuntimeError(f'Live anchor {req.step}/{group} differs in {live}')
        compare(req.step, group, value['ids'], value['schedule_ids'])
        publish = session.publish
        def checked_publish(event):
            compare(req.step, event['target'], event['predicted_ids'], event['ranked_ids'])
            publish(event)
        with patch.object(session, 'publish', checked_publish):
            original_after(session, req, group, value)

    row = dict(id=record['id'], document_group=ctx.cpu_history._request.group,
               category=ctx.cpu_history._request.category, n_decode=steps)
    with torch.inference_mode(), patch.object(projected, 'after_anchor', checked_after):
        _, reasons = run_request(shadow, row, trace, supplement, True, ctx.cpu_history._request.guard)
    state = ctx.cpu_history.state
    if (len(seen) != 25 * steps or len(by_anchor) != 7 * steps
            or dict(reasons) != result['_bridge_reasons']
            or state.coordinates != shadow.state.coordinates or state.lru_slots != shadow.state.lru_slots
            or state.sequence != shadow.state.sequence):
        raise RuntimeError('Live and replay early-group coverage or fine LRU differs')
    slots = list(state.lru_slots)
    for name in ('keys_a','keys_m','values_a','values_m','flags'):
        current, reference = state.fine[name], shadow.state.fine[name]
        if name.startswith('keys') or name == 'flags':
            current, reference = current[:,slots], reference[:,slots]
        else:
            current, reference = current[slots], reference[slots]
        if not np.array_equal(current, reference):
            raise RuntimeError(f'Live and replay committed fine {name} differ')
    if not np.array_equal(state.fine_delta[:,slots], shadow.state.fine_delta[:,slots]):
        raise RuntimeError('Live and replay fine projected history differs')
    return dict(request_id=row['id'], steps=steps, true_residuals=len(audit.anchors),
                anchors=len(by_anchor), target_forecasts=len(seen), bridge_counts=dict(reasons),
                committed_sequence=state.sequence, verified_fine_slots=len(slots))


def execute_request(ctx, arm, args, *, early, maximum, active, policy, deferred, native, record,
                    counts, demand, rows_api, submit_scope, local_request):
    """Run with individual input packets in both the early and matched transport control."""
    from . import paper1600_local as local

    if arm != 'local' or ctx.cpu_history.predictor.variant.basis != 'residual':
        raise ValueError('Expected the projected CPU predictor with a residual query')
    core, reasons = [], {}
    with ExitStack() as stack:
        stack.enter_context(active['native_id_scope'].install_capture())
        stack.enter_context(submit_scope(policy))
        session = stack.enter_context(projected.predictor_session(ctx, policy, projected=True))
        audit = None
        if early:
            if active.get('early_equivalence') or active.get('trace'):
                from .paired_residual_live_runtime import collect_smoke
                audit = stack.enter_context(collect_smoke(ctx))
            stack.enter_context(patch.object(local, '_adapt_first_layer_scope', actor_scope))
            stack.enter_context(patch.object(local, 'Request26', request_class(local.Request26, core, reasons,
                                                None if audit is None else audit.anchors)))
            publish = session.publish

            def deliver(event):
                # horizon is the policy's position within 6544. Preserve this
                # position while recording the actual earlier physical source.
                anchor = event['target'] - event['horizon'] + 1
                event['source_layer'] = anchor - (1 if anchor == 2 else 2)
                event['physical_lead'] = event['target'] - event['source_layer']
                publish(event)

            session.publish = deliver
        result = local_request(*args, maximum, policy.runner)
        result['_early'] = projected.inspect_forecasts(record['expert_ids'], result, session.events, counts)
    if early:
        if len(core) != 7 * result['decode_steps'] or sum(reasons.values()) != 6 * result['decode_steps']:
            raise RuntimeError('Missing early group forecast or bridge')
        result['_early_core_timing'] = core
        result['_bridge_reasons'] = reasons
        if audit is not None:
            state = ctx.cpu_history.state
            if active.get('_early_audit_state') is not state:
                active['_early_shadow'] = ctx.cpu_history.new_predictor()
                active['_early_audit_state'] = state
            result['_early_equivalence'] = verify_short(ctx, record, result, audit, active['_early_shadow'])
    return result
