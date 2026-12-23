"""Causal primitives for predicting a target router d physical layers ahead.

The model owns all current-token future outputs.  A predictor receives only
the source residual and two source queries, plus completed-history snapshots.
"""
from __future__ import annotations


def span(source, target):
    """Native residual updates after source attention up to target Gate."""
    if type(source) is not int or type(target) is not int or not 1<=source<target<=26:
        raise ValueError('Expected 1 <= source < target <= 26')
    updates=[('ffn',source)]
    for layer in range(source+1,target+1):
        updates.append(('a',layer))
        if layer<target:updates.append(('ffn',layer))
    return tuple(updates)


def apply_span(z, updates, source, target):
    """Apply each historical BF16 contribution, in native residual order."""
    import torch
    plan=span(source,target)
    if z.dtype!=torch.bfloat16 or z.ndim!=1:raise ValueError('Native BF16 state required')
    if len(updates)!=len(plan):raise ValueError('Missing intermediate branch')
    current=z
    for (actual,value),expected in zip(updates,plan):
        if tuple(actual)!=expected:raise ValueError('Residual branch order changed')
        if (not isinstance(value,torch.Tensor) or value.shape!=z.shape or value.dtype!=torch.bfloat16
                or value.device!=z.device):raise ValueError('Invalid residual update')
        if not bool(torch.isfinite(value).all()):return z,'nonfinite_history'
        current=current+value
        if not bool(torch.isfinite(current).all()):return z,'nonfinite_composed_state'
    return current,None


def eligible(candidate_id,candidate_group,u,current_id,current_group,t):
    if type(u) is not int or type(t) is not int or u<1 or t<0:return False
    if candidate_id==current_id:return u<t
    return candidate_group!=current_group


class TokenLedger:
    """Fixed snapshots and one prediction per target; history publishes atomically."""
    def __init__(self,targets):
        self.targets=frozenset(targets)
        if not self.targets:raise ValueError('Missing targets')
        self.next_step=0;self.step=None;self.sealed=set();self.completed=[]
        self._identity=object()

    def begin(self,step):
        if self.step is not None or step!=self.next_step:raise ValueError('Unexpected token start')
        self.step=step;self.sealed=set()

    def snapshot(self,source,target):
        if self.step is None or target not in self.targets or target in self.sealed:
            raise ValueError('Invalid or duplicate target prediction')
        span(source,target)
        return {'ledger_identity':self._identity,'decode_step':self.step,'source':source,'target':target,
                'online_max_step':self.step-1,'completed_count':len(self.completed)}

    def seal(self,target):
        if self.step is None or target not in self.targets or target in self.sealed:
            raise ValueError('Invalid prediction seal')
        self.sealed.add(target)

    def commit(self,completed):
        if self.step is None or self.sealed!=self.targets:raise ValueError('Cannot publish incomplete token')
        self.completed.append(completed);self.next_step+=1;self.step=None;self.sealed=set()

    def get_online(self,u,snapshot):
        # A queued job may execute after later token commits.  The captured
        # cutoff and committed-count, rather than the live step, determine
        # what it may see; the ledger identity prevents cross-request reuse.
        if (snapshot.get('ledger_identity') is not self._identity
                or not 1<=u<=snapshot['online_max_step']
                or u>=snapshot['completed_count'] or u>=len(self.completed)):
            raise ValueError('Future or unpublished online candidate')
        return self.completed[u]
