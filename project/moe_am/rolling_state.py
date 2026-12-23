"""Request-local rolling prediction state; no model or CUDA access.

The worker owns this object.  Tensor values are opaque immutable references;
the caller must hold their storage until the corresponding GPU and consumer
operations have finished.  Only readiness-confirmed real values enter `real`.
"""
from dataclasses import dataclass


def value_identity(value):
    """Scratch values use stable coordinates; real values stay in `real`."""
    return getattr(value, 'prediction_identity', id(value))


@dataclass(frozen=True)
class MatchJob:
    token: int
    target: int
    version: int
    cutoff: int
    z: object
    query_a: object
    query_m: object
    true_a: object | None
    true_m: object | None
    cached_pair: object | None


@dataclass(frozen=True)
class Prediction:
    token: int
    target: int
    version: int
    state: object
    attention: object
    moe: object
    pair: object
    ids: tuple
    query_identity: tuple


class RollingState:
    """Causal state and at most one externally executing job per token.

    An anchor at physical layer j is the *actual* residual just after a[j].
    The next target is j+1; m[j] and a[j+1] need not yet be available.  A
    future branch must never be published before its CUDA event is ready.
    """
    def __init__(self, token, cutoff, *, final_layer=26):
        if type(token) is not int or not 0 <= token < 64 or cutoff != token:
            raise ValueError('The online cutoff must equal the completed token count')
        if type(final_layer) is not int or not 2 <= final_layer <= 26:
            raise ValueError('Invalid final layer')
        self.token, self.cutoff, self.final_layer = token, cutoff, final_layer
        self.real, self.anchor, self.predictions, self.cache = {}, {}, {}, {}
        self.closed, self.version = set(), 0
        self.inflight = None

    def reveal(self, kind, layer, value, ready):
        if kind not in ('a', 'm', 'z') or type(layer) is not int or not 0 <= layer <= 26:
            raise ValueError('Invalid real branch coordinate')
        if value is None or ready is None or not ready.query():
            raise ValueError('Real branch must have a completed producer event')
        key = (kind, layer)
        if key in self.real:
            raise ValueError('A real branch cannot be published twice')
        if kind == 'z':
            if ('a', layer) not in self.real or (layer > 0 and ('m', layer-1) not in self.real):
                raise ValueError('A residual anchor requires its actual preceding branches')
        self.real[key] = value
        if kind == 'z':
            self.anchor[layer] = value
        affected = max(2, layer if kind == 'a' else layer + 1)
        for target in tuple(self.predictions):
            if target >= affected:
                self.cache[target] = self.predictions.pop(target)
        self.version += 1

    def close_gate(self, layer):
        if type(layer) is not int or not 2 <= layer <= self.final_layer or layer in self.closed:
            raise ValueError('Invalid or duplicate native gate deadline')
        self.closed.add(layer)

    def _query(self, target):
        j = target - 1
        # Prefer actual branch references; a predicted value is only legal when
        # the preceding prediction has produced it for this same token.
        previous = self.predictions.get(j)
        a = self.real.get(('a', j), previous.attention if previous else None)
        m = self.real.get(('m', j-1), previous.moe if previous else None)
        if j in self.anchor:
            z = self.anchor[j]
        else:
            z = previous.state if previous else None
        return z, a, m

    def next_job(self):
        if self.inflight is not None:
            raise RuntimeError('A prediction is still in flight')
        for target in range(2, self.final_layer + 1):
            if target in self.closed:
                continue
            z, a, m = self._query(target)
            if z is None or a is None or m is None:
                continue
            old = self.predictions.get(target) or self.cache.get(target)
            identity = (value_identity(a), value_identity(m), self.cutoff)
            true_a = self.real.get(('a', target))
            true_m = self.real.get(('m', target-1))
            # An unchanged query can reuse the two matched branch values, but
            # state must still be re-composed if z or real branch inputs changed.
            signature = (value_identity(z), identity, value_identity(true_a), value_identity(true_m))
            if (target in self.predictions and old is not None
                    and getattr(old.pair, 'signature', None) == signature):
                continue
            cached = old.pair if old is not None and old.query_identity == identity else None
            job = MatchJob(self.token, target, self.version, self.cutoff, z, a, m,
                           true_a, true_m, cached)
            self.inflight = (job, signature)
            return job
        return None

    def finish(self, job, *, state, attention, moe, pair, ids):
        if self.inflight is None or self.inflight[0] is not job:
            raise ValueError('Completion does not match the current GPU job')
        _, signature = self.inflight
        self.inflight = None
        if job.version != self.version or job.target in self.closed:
            return False
        ids = tuple(ids)
        if len(ids) != 6 or len(set(ids)) != 6 or any(type(x) is not int or not 0 <= x < 64 for x in ids):
            raise ValueError('Invalid Top-6 output')
        # Pair wrappers must expose the composed signature and retain values.
        if getattr(pair, 'signature', None) != signature:
            raise ValueError('The composed state and its input signature differ')
        self.predictions[job.target] = Prediction(self.token, job.target, job.version,
            state, attention, moe, pair, ids,
            (value_identity(job.query_a), value_identity(job.query_m), job.cutoff))
        self.cache.pop(job.target, None)
        return True
