"""CPU-only per-request scoring from actual native decode observations.

Callers hold the future native observations. The local predictor receives only
the causal reveals enforced by Request26; Fate sees one already-completed
source Norm at a time. This module never loads a model or starts a worker.
"""
from __future__ import annotations

import hashlib


def _state_sha(value):
    import torch
    if not isinstance(value, torch.Tensor) or value.device.type != 'cpu' or value.dtype != torch.bfloat16:
        raise ValueError('An audit state must be actual CPU BF16')
    return hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def evaluate(row, trace, supplement, source_norm, history, fate_gate, *, audit_steps=0, guard=lambda: None):
    """Score and commit one fully observed request in a single fixed stream.

    ``source_norm[t,l-1]`` must come from the real source post-attention Norm,
    not from a guessed state. The caller must validate its native capture.
    Returns events and optional <=8-step state hashes; it does not persist any
    truth vectors or claim a GPU/native route audit.
    """
    import torch
    from .coarse1000_layer1_eval import replay_request, score_event
    from .paper1600_fate import FateRequest26

    rid = row.get('id')
    if (not isinstance(rid, str) or not rid or rid in history.completed_requests
            or rid in history.coarse_ids or not isinstance(row.get('document_group'), str)):
        raise ValueError('Evaluation request identity is duplicated or belongs to the coarse bank')
    count = int(trace['a'].shape[0]); hidden = history.state.hidden
    if (not isinstance(source_norm, torch.Tensor) or source_norm.device.type != 'cpu'
            or source_norm.dtype != torch.bfloat16 or tuple(source_norm.shape) != (count, 26, hidden)):
        raise ValueError('Native source Norm geometry or dtype differs')
    if type(audit_steps) is not int or not 0 <= audit_steps <= min(count, 8):
        raise ValueError('Audit subset must contain at most eight actual decode steps')

    class AuditPredictor:
        def __init__(self, base): self.base, self.hashes = base, []
        def predict(self, target, *args, **kwargs):
            value = self.base.predict(target, *args, **kwargs)
            step = kwargs['step']
            if step < audit_steps:
                self.hashes.append(dict(step=step, layer=target, state_sha256=_state_sha(value['state'])))
            return value

    guarded = AuditPredictor(history.predictor)
    local = replay_request(history.state, guarded, row, trace, supplement, guard=guard)
    fate_events, fate_hashes = [], []
    fate = FateRequest26(fate_gate)
    truth = trace['expert_ids']
    with torch.inference_mode():
        for step in range(count):
            guard(); fate.begin_token(step)
            for target in range(1, 27):
                # Only the source vector is passed to Fate. The actual target
                # label is read after the predictor returned its CPU IDs.
                value = fate.first(target, source_norm[step, target - 1])
                ids = list(value['ids'])
                actual = truth[step, target - 1].tolist()
                metrics = score_event(ids, actual)
                fate_events.append(dict(request_id=rid, category=row['category'], decode_step=step,
                    target_layer=target, predicted_experts=ids, native_selected_experts=actual,
                    candidate=None, candidate_source=None, candidate_publish_seq=None,
                    legal_publish_cutoff=None, score=None, fallback_reason=value.get('fallback_reason'),
                    scope='first_decode' if step == 0 else 'main', **metrics))
                if step < audit_steps:
                    fate_hashes.append(dict(step=step, layer=target, state_sha256=_state_sha(value['state'])))
            fate.finish_token()
    fate.end_request()
    if len(local['events']) != count * 26 or len(fate_events) != count * 26:
        raise RuntimeError('Request is missing prediction events')
    if len(guarded.hashes) != audit_steps * 26 or len(fate_hashes) != audit_steps * 26:
        raise RuntimeError('Audit-state coverage differs from its preselected scope')
    history.completed_requests[rid] = count
    return {'request_id': rid, 'decode_steps': count, 'local': local['events'],
            'fate': fate_events, 'audit_state_hashes': {'local': guarded.hashes, 'fate': fate_hashes}}
