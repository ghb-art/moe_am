"""Native a0 producer loop for a separately guarded dual-process owner.

No persistent a0 traces, model loading, platform calls or completion markers
are performed here. The future launcher must verify GPU admission, resource
limits, source identity, consumer nonce, both owners and final release.
"""
from __future__ import annotations
import hashlib


def ordered_rows(validation, *, mode, smoke_ids=None):
    from moe_am.coarse1000_layer1_eval_worker import order_validation
    order=order_validation(validation['traces'],seed=17)
    if mode=='full':return order
    if mode!='smoke' or not isinstance(smoke_ids,(tuple,list)) or len(smoke_ids)!=2 or len(set(smoke_ids))!=2:
        raise ValueError('Expected explicit smoke IDs or full validation')
    by_id={row['id']:row for row in order}
    if not all(x in by_id for x in smoke_ids):raise ValueError('Smoke request outside validation')
    return [by_id[x] for x in smoke_ids]


def run_rows(rows, *, model, gate, sock, secret, identity, lease, guard, memory):
    """Replay true input IDs and wait for sealed CPU ACK for each request."""
    import torch
    from moe_am import coarse1000_layer1_worker as old
    from moe_am.coarse1000_layer1_supplement import replay_request
    from moe_am.coarse1000_layer1_eval_worker import transient_send,_token_hash
    if (not all(callable(x) for x in (guard,memory)) or not isinstance(secret,str) or len(secret)<32
            or not isinstance(identity,str) or len(identity)!=64):
        raise ValueError('Authenticated IPC and explicit guards required')
    completed=[]
    for row in rows:
        guard();memory();trace,metadata=old.source_request(row,'validation',guard)
        out=replay_request(model,trace,metadata,gate,source_schema='wildchat_validation',lease=lease)
        a0_sha=hashlib.sha256(out['attention_a0'].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        token_sha=_token_hash(trace['input_token_ids'])
        transient_send(sock,row,trace,out,identity=identity,secret=secret,guard=guard)
        completed.append({'request_id':row['id'],'source_trace_sha256':row['trace_sha256'],
                          'transient_a0_sha256':a0_sha,'input_token_sha256':token_sha,
                          'n_decode':row['n_decode']})
        del trace,metadata,out
    return completed
