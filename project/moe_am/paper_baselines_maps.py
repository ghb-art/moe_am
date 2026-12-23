"""Causal, bounded Expert Map and EAM baselines for a single decode stream.

FineMoE (§4.1–4.4, §6.7) uses per-iteration embeddings and full router
probabilities, an embedding or a probability-prefix cosine query, and
similarity-based replacement at 1,000 rows. The pinned author demo uses
the same store, with a different model and prefetch distance.

MoE-Infinity (§4.5, Appendix B.1) compares a partial iteration EAM with
flattened completed-request EAMs and replaces the nearest existing EAM
when full. The public tracer revision c87fa0a2 keeps request-cumulative
queries, averages per-layer cosines, and replaces by historical access.
Here the paper formulation is used, with configurable match count and
capacity. These CPU adapters only consume decode observations.
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

import numpy as np
import torch


METHODS = ('finemoe', 'moe_infinity')
SNAPSHOT_VERSION = 1


def _array(value, *, dtype=None):
    if isinstance(value, torch.Tensor):
        if value.device.type != 'cpu':
            raise ValueError('Map prediction inputs must already be on CPU')
        value = value.detach()
        if dtype == np.float32:
            value = value.float()
        value = value.numpy()
    return np.asarray(value, dtype=dtype)


def _cosine(dots, norms, norm):
    result = np.zeros_like(dots)
    np.divide(dots, norms * norm, out=result, where=(norms > 0) & (norm > 0))
    return np.clip(result, -1, 1)


def candidate_ids(scores, *, similarity=None, minimum=6):
    """Use fixed top-k, or FineMoE's similarity-dependent cumulative mass."""
    if scores is None:
        return ()
    row = _array(scores, dtype=np.float32)
    if row.ndim != 1 or not 1 <= minimum <= row.size:
        raise ValueError('Invalid candidate selection dimensions')
    if not np.isfinite(row).all() or (row < 0).any() or row.sum() <= 0:
        raise ValueError('Candidate scores must be finite, nonnegative and nonempty')
    rank = np.argsort(-row, kind='stable')
    if similarity is None:
        return tuple(int(i) for i in rank[:minimum])
    if not np.isfinite(similarity):
        raise ValueError('Expert map similarity must be finite')
    threshold = min(1., max(0., 1. - float(similarity)))
    mass = row[rank].cumsum(dtype=np.float64).astype(row.dtype)
    count = min(row.size, max(minimum, int((mass < threshold).sum()) + 1))
    return tuple(int(i) for i in rank[:count])


class OnlineExpertMaps:
    def __init__(self, method, *, capacity=1000, layers=26, experts=64,
                 hidden_size=2048, prefetch_distance=1, match_count=1):
        if (method not in METHODS or min(capacity, layers, experts, hidden_size) < 1
                or not 1 <= prefetch_distance <= layers or not 1 <= match_count <= capacity):
            raise ValueError('Invalid expert map configuration')
        self.method = method
        self.capacity, self.layers, self.experts = capacity, layers, experts
        self.hidden_size, self.distance, self.match_count = hidden_size, prefetch_distance, match_count
        self.fine = method == 'finemoe'
        self.maps = np.empty((layers, capacity, experts), dtype=np.float32)
        self.norms = np.empty((layers, capacity), dtype=np.float32)
        self.embeddings = np.empty((capacity, hidden_size), dtype=np.float32) if self.fine else None
        self.embedding_norms = np.empty(capacity, dtype=np.float32) if self.fine else None
        self._token = np.empty((layers, experts), dtype=np.float32)
        self._request = np.empty((layers, experts), dtype=np.float32) if not self.fine else None
        self._dots = np.empty(capacity, dtype=np.float32)
        self._temp = np.empty(capacity, dtype=np.float32)
        self.size = 0
        self._active = False
        self._observed = None
        self._embedding = None
        self.last_similarity = None

    def begin_request(self):
        if self._active:
            raise RuntimeError('Another request is already active')
        self._active = True
        if not self.fine:
            self._request.fill(0)

    def begin_token(self, embedding=None):
        if not self._active or self._observed is not None:
            raise RuntimeError('An active request with no unfinished token is required')
        if self.fine:
            if embedding is None:
                raise ValueError('FineMoE requires the consumed token embedding')
            value = _array(embedding, dtype=np.float32).reshape(-1)
            if value.shape != (self.hidden_size,) or not np.isfinite(value).all():
                raise ValueError('Invalid consumed token embedding')
            self._embedding = value.copy()
        self._observed = 0
        self._used = 0
        self._squared = 0.
        self._dots[:self.size].fill(0)
        self.last_similarity = None

    def observe_route(self, layer, probabilities=None, ids=None):
        if self._observed is None or layer != self._observed + 1 or layer > self.layers:
            raise RuntimeError('Native gate observations must be contiguous and arrive once')
        row = self._token[layer - 1]
        if self.fine:
            if probabilities is None:
                raise ValueError('FineMoE requires the full native router distribution')
            value = _array(probabilities, dtype=np.float32).reshape(-1)
            if (value.shape != (self.experts,) or not np.isfinite(value).all()
                    or (value < 0).any() or not np.isclose(value.sum(), 1., rtol=0, atol=1e-5)):
                raise ValueError('Expected a normalized probability for every expert')
            row[:] = value
        else:
            experts = _array(ids).reshape(-1)
            if (experts.size == 0 or not np.issubdtype(experts.dtype, np.integer)
                    or (experts < 0).any() or (experts >= self.experts).any()
                    or np.unique(experts).size != experts.size):
                raise ValueError('Expected unique native expert IDs')
            row.fill(0)
            row[experts] = 1.
        self._observed = layer

    def _prefix_cosine(self, prefix, *, full_history_norm):
        # Bank mutation occurs after the token, so prefix dots can be carried
        # to the next layer without changing the history being matched.
        if prefix < self._used:
            self._used = 0
            self._squared = 0.
            self._dots[:self.size].fill(0)
        while self._used < prefix:
            layer = self._used
            row = self._token[layer]
            np.matmul(self.maps[layer, :self.size], row, out=self._temp[:self.size])
            self._dots[:self.size] += self._temp[:self.size]
            self._squared += float(row @ row)
            self._used += 1
        index = -1 if full_history_norm else prefix - 1
        return _cosine(self._dots[:self.size], self.norms[index, :self.size], self._squared ** .5)

    def predict_scores(self, target):
        """Return the CPU FP32 score vector, or None when history is empty."""
        if (self._observed is None or not 1 <= target <= self.layers
                or self._observed >= target):
            raise RuntimeError('A prediction must precede its native gate')
        self.last_similarity = None
        if not self.size:
            return None
        if self.fine:
            prefix = max(0, target - self.distance)
            if self._observed < prefix:
                raise RuntimeError('The required native probability prefix is incomplete')
            if prefix:
                similarity = self._prefix_cosine(prefix, full_history_norm=False)
            else:
                norm = float(np.linalg.norm(self._embedding))
                similarity = _cosine(self.embeddings[:self.size] @ self._embedding,
                                     self.embedding_norms[:self.size], norm)
            index = int(similarity.argmax())
            self.last_similarity = float(similarity[index])
            return torch.from_numpy(self.maps[target - 1, index].copy())

        rows = self.maps[target - 1, :self.size]
        if not self._observed:
            # A useful first-layer prediction in the adapted harness before
            # any MoE gate is available is the completed-request marginal.
            counts = rows.sum(axis=0, dtype=np.float32)
        else:
            similarity = self._prefix_cosine(self._observed, full_history_norm=True)
            if self.match_count == 1:
                counts = rows[int(similarity.argmax())]
            else:
                indices = np.argsort(-similarity, kind='stable')[:self.match_count]
                counts = rows[indices].sum(axis=0, dtype=np.float32)
        total = counts.sum(dtype=np.float32)
        return torch.from_numpy(counts / total) if total > 0 else None

    def _store(self, matrix, embedding=None):
        if self.size < self.capacity:
            index = self.size
            self.size += 1
        else:
            dots = np.einsum('lce,le->c', self.maps, matrix, optimize=False)
            score = _cosine(dots, self.norms[-1], float(np.linalg.norm(matrix)))
            if self.fine:
                semantic = _cosine(self.embeddings @ embedding, self.embedding_norms,
                                   float(np.linalg.norm(embedding)))
                weight = self.distance / self.layers
                score = weight * semantic + (1. - weight) * score
            index = int(score.argmax())
        self.maps[:, index] = matrix
        layer_squares = np.einsum('le,le->l', matrix, matrix, optimize=False)
        self.norms[:, index] = np.sqrt(np.cumsum(layer_squares, dtype=np.float32))
        if self.fine:
            self.embeddings[index] = embedding
            self.embedding_norms[index] = np.linalg.norm(embedding)

    def finish_token(self):
        if self._observed != self.layers:
            raise RuntimeError('Cannot publish a partially observed token')
        if self.fine:
            self._store(self._token, self._embedding)
        else:
            self._request += self._token
        self._observed = self._embedding = None

    def finish_request(self):
        if not self._active or self._observed is not None:
            raise RuntimeError('Cannot finish an inactive request or one with an unfinished token')
        if not self.fine and self._request.any():
            self._store(self._request)
        self._active = False

    def abort_request(self):
        self._active = False
        self._observed = self._embedding = None

    def snapshot(self, path):
        """Persist the active rows at a whole-request checkpoint boundary."""
        if self._active:
            raise RuntimeError('Checkpoint requires a completed request boundary')
        path = Path(path)
        entries = dict(version=SNAPSHOT_VERSION, method=self.method, capacity=self.capacity,
                       layers=self.layers, experts=self.experts, hidden_size=self.hidden_size,
                       prefetch_distance=self.distance, match_count=self.match_count,
                       maps=self.maps[:, :self.size])
        if self.fine:
            entries['embeddings'] = self.embeddings[:self.size]
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False) as stream:
            temp = Path(stream.name)
            try:
                np.savez(stream, **entries)
                stream.flush()
                os.fsync(stream.fileno())
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)


def load_predictor(method, path=None, **settings):
    """Start an empty online store or restore a sealed snapshot."""
    if path is None:
        return OnlineExpertMaps(method, **settings)
    with np.load(path, allow_pickle=False) as saved:
        if saved['version'].item() != SNAPSHOT_VERSION or saved['method'].item() != method:
            raise ValueError('Snapshot schema or expert map method differs')
        config = {key: int(saved[key].item()) for key in (
            'capacity', 'layers', 'experts', 'hidden_size', 'prefetch_distance', 'match_count')}
        if any(key not in config or config[key] != value for key, value in settings.items()):
            raise ValueError('Expert map snapshot configuration differs')
        predictor = OnlineExpertMaps(method, **config)
        maps = saved['maps']
        if (maps.dtype != np.float32 or maps.ndim != 3 or maps.shape[0] != predictor.layers
                or maps.shape[1] > predictor.capacity or maps.shape[2] != predictor.experts
                or not np.isfinite(maps).all() or (maps < 0).any()):
            raise ValueError('Invalid checkpoint maps')
        embeddings = saved['embeddings'] if predictor.fine else None
        if predictor.fine and (
            embeddings.dtype != np.float32
            or embeddings.shape != (maps.shape[1], predictor.hidden_size)
            or not np.isfinite(embeddings).all()
            or not np.allclose(maps.sum(axis=-1), 1., rtol=0, atol=1e-5)
        ):
            raise ValueError('Invalid FineMoE checkpoint store')
        if not predictor.fine and (not np.equal(maps, np.floor(maps)).all() or (maps.sum(axis=-1) <= 0).any()):
            raise ValueError('Invalid MoE-Infinity checkpoint counts')
        for i in range(maps.shape[1]):
            predictor._store(maps[:, i], embeddings[i] if predictor.fine else None)
    return predictor
