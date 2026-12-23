"""Device-resident, *single-trigger* local cross-layer retrieval primitive.

This module does not hook a model, own a CUDA stream, or make predictions
available to a CPU consumer.  The caller must establish stream dependencies,
retain tensor lifetimes and explicitly wait before consuming a device result.
Projection/normalisation and score reduction can differ numerically from the
NumPy reference; candidate, state and Top-K equivalence must be audited on the
actual deployment before describing this as a drop-in replacement.

Each row is one previously completed decode token u >= 1, sorted by (id,u).
The keys are projected, centred and normalised by the caller using the target
gate.  Values are the original BF16 residual contributions.  No target-layer
future state of the current token is accepted by this API.
"""
from __future__ import annotations

from dataclasses import dataclass


def normalize_projected(projected):
    """Centre expert scores and return (normalised, valid, zero).

    All operations run on the input device.  Numerical agreement with the
    reference's FP32 NumPy reduction is an empirical question, not a contract.
    Invalid rows are zeroed to keep subsequent matrix products finite.
    """
    import torch
    if projected.ndim != 2 or projected.dtype != torch.float32 or not projected.shape[1]:
        raise ValueError('Projected scores must be a two-dimensional FP32 matrix')
    finite = torch.isfinite(projected).all(dim=1)
    centered = projected - projected.mean(dim=1, keepdim=True)
    norm = torch.linalg.vector_norm(centered, dim=1)
    finite = finite & torch.isfinite(norm)
    zero = finite & (norm == 0)
    valid = finite & ~zero
    divisor = torch.where(valid, norm, torch.ones_like(norm))
    result = torch.where(valid[:, None], centered / divisor[:, None], torch.zeros_like(centered))
    return result, valid, zero


@dataclass(frozen=True)
class LayerRows:
    """Common immutable offline rows for a physical target layer."""
    attention_key: object
    old_moe_key: object
    attention_value: object
    moe_value: object
    attention_valid: object
    old_moe_valid: object
    attention_value_valid: object
    moe_value_valid: object


@dataclass(frozen=True)
class DeviceResult:
    """Device scalars remain asynchronous until the caller waits/reads them.

    ``area``: -1 fallback, 0 offline, 1 online; ``index`` addresses that
    area's rows.  ``reason``: 0 success, 1 zero query, 2 nonfinite query,
    3 no history, 4 no valid candidate, 5 nonfinite composed state.
    """
    state: object
    area: object
    index: object
    reason: object
    score: object
    valid_candidates: object
    raw_candidates: int
    query_keys: object
    query_valid: object
    query_zero: object


def _check_layer(rows, n, device, expert_count, hidden):
    import torch
    for name in ('attention_key', 'old_moe_key'):
        x = getattr(rows, name)
        if x.shape != (n, expert_count) or x.dtype != torch.float32 or x.device != device:
            raise ValueError(f'Invalid {name} matrix')
    for name in ('attention_value', 'moe_value'):
        x = getattr(rows, name)
        if x.shape != (n, hidden) or x.dtype != torch.bfloat16 or x.device != device:
            raise ValueError(f'Invalid {name} matrix')
    for name in ('attention_valid', 'old_moe_valid', 'attention_value_valid', 'moe_value_valid'):
        x = getattr(rows, name)
        if x.shape != (n,) or x.dtype != torch.bool or x.device != device:
            raise ValueError(f'Invalid {name} mask')


class DeviceLocalIndex:
    """A single shared immutable index; exclusion is per request, not a copy.

    ``coordinates`` and ``groups`` describe every offline row.  Caller is
    responsible for trustworthy validity masks and immutable key/value rows.
    Construct only when GPU resource policy permits the extra resident bytes.
    """
    def __init__(self, coordinates, groups, layers, *, top_k=6):
        import torch
        coords = tuple((str(r), int(u)) for r, u in coordinates)
        if len(coords) != len(groups) or coords != tuple(sorted(coords)) or len(set(coords)) != len(coords):
            raise ValueError('Offline coordinates must be unique and sorted')
        if any(u < 1 for _, u in coords) or any(not isinstance(g, str) or not g for g in groups):
            raise ValueError('Offline rows require u >= 1 and a document group')
        if not layers or any(type(k) is not int or k < 2 for k in layers):
            raise ValueError('Target layers must be physical integer layers >= 2')
        first = next(iter(layers.values()))
        if first.attention_key.ndim != 2 or first.attention_value.ndim != 2:
            raise ValueError('Invalid initial layer geometry')
        self.coordinates, self.groups = coords, tuple(groups)
        self.layers = dict(layers)
        self.device = first.attention_key.device
        self.expert_count = first.attention_key.shape[1]
        self.hidden = first.attention_value.shape[1]
        if not 0 < top_k <= self.expert_count or self.hidden < 1:
            raise ValueError('Invalid model dimensions')
        self.top_k = top_k
        for rows in self.layers.values():
            _check_layer(rows, len(coords), self.device, self.expert_count, self.hidden)

    def for_request(self, request_id, document_group, *, capacity=64):
        return DeviceLocalRequest(self, request_id, document_group, capacity=capacity)

    def storage_bytes(self):
        """Count unique backing storage, excluding model and allocator overhead."""
        seen, total = set(), 0
        for rows in self.layers.values():
            for x in vars(rows).values():
                s = x.untyped_storage()
                key = (str(x.device), s.data_ptr(), s.nbytes())
                if key not in seen:
                    seen.add(key); total += s.nbytes()
        return total


class DeviceLocalRequest:
    def __init__(self, index, request_id, document_group, *, capacity):
        import torch
        if not isinstance(request_id, str) or not request_id or not isinstance(document_group, str) or not document_group:
            raise ValueError('Request ID and document group must be nonempty')
        if type(capacity) is not int or capacity < 1:
            raise ValueError('Capacity must be positive')
        self.index, self.request_id, self.document_group = index, request_id, document_group
        self.capacity, self.completed = capacity, 0
        self._active_step = None
        self._predicted_layers = set()
        self._query_cache = {}
        allowed = [rid != request_id and group != document_group
                   for (rid, _), group in zip(index.coordinates, index.groups)]
        self.allowed_count = sum(allowed)
        self.allowed = torch.tensor(allowed, dtype=torch.bool, device=index.device)
        all_coordinates = list(index.coordinates) + [(request_id, u) for u in range(capacity)]
        # Offline IDs equal to the current request are forbidden, so duplicate
        # ranks for those ineligible coordinates cannot affect a selection.
        rank = {coord: i for i, coord in enumerate(sorted(set(all_coordinates)))}
        self.offline_rank = torch.tensor([rank[x] for x in index.coordinates], dtype=torch.int64, device=index.device)
        self.online_rank = torch.tensor([rank[(request_id, u)] for u in range(capacity)], dtype=torch.int64, device=index.device)
        self.online = {}
        for layer in index.layers:
            key_shape = (capacity, index.expert_count)
            value_shape = (capacity, index.hidden)
            mask = lambda: torch.zeros(capacity, dtype=torch.bool, device=index.device)
            self.online[layer] = LayerRows(
                torch.zeros(key_shape, dtype=torch.float32, device=index.device),
                torch.zeros(key_shape, dtype=torch.float32, device=index.device),
                torch.zeros(value_shape, dtype=torch.bfloat16, device=index.device),
                torch.zeros(value_shape, dtype=torch.bfloat16, device=index.device),
                mask(), mask(), mask(), mask())

    def begin_token(self, step):
        if self._active_step is not None or type(step) is not int or step != self.completed or step >= self.capacity:
            raise ValueError('Expected one consecutive, capacity-bounded token')
        self._active_step = step
        self._predicted_layers.clear()
        self._query_cache.clear()

    def first(self, layer, z, projected_query):
        """Predict once from z and the two already-revealed projected keys.

        ``projected_query`` must contain attention[layer-1], then dense/FFN/MoE
        [layer-2].  The caller obtains these from actual preceding operations.
        Return does not synchronize the device or deliver CPU-readable IDs.
        """
        import torch
        idx = self.index
        if self._active_step is None or layer not in idx.layers:
            raise ValueError('Invalid prediction event')
        if layer in self._predicted_layers:
            raise ValueError('Each target layer may be predicted only once per token')
        if z.shape != (idx.hidden,) or z.dtype != torch.bfloat16 or z.device != idx.device:
            raise ValueError('z must be an original device BF16 residual')
        if projected_query.shape != (2, idx.expert_count) or projected_query.device != idx.device:
            raise ValueError('Expected two projected query rows on the index device')
        self._predicted_layers.add(layer)
        q, q_valid, q_zero = normalize_projected(projected_query)
        # These are precisely the a[l-1], m[l-2] keys needed when this
        # completed token becomes a historical row. The cache is private to
        # this token and is never part of the currently visible candidate set.
        self._query_cache[layer] = (q, q_valid, q_zero)
        offline, online = idx.layers[layer], self.online[layer]
        neg_inf = torch.tensor(float('-inf'), dtype=torch.float32, device=idx.device)
        max_rank = torch.iinfo(torch.int64).max

        def select(rows, eligible, ranks):
            # torch.argmax returns the first index for equal scores; within an
            # area all coordinates are in lexicographic order.
            scores = .5 * ((rows.attention_key @ q[0]) + (rows.old_moe_key @ q[1]))
            valid = (eligible & rows.attention_valid & rows.old_moe_valid &
                     rows.attention_value_valid & rows.moe_value_valid)
            scores = torch.where(valid & torch.isfinite(scores) & q_valid.all(), scores, neg_inf)
            # Do not index with a 0-D device tensor: PyTorch may convert it
            # into a host scalar for basic indexing and synchronize CUDA.
            # Reduction and index_select keep selection entirely on-device.
            best, pos = torch.max(scores, dim=0)
            best_rank = ranks.index_select(0, pos.reshape(1)).reshape(())
            return best, pos, best_rank, valid.sum()

        active = torch.arange(self.capacity, device=idx.device)
        online_eligible = (active >= 1) & (active < self.completed)
        son, ion, ron, non = select(online, online_eligible, self.online_rank)
        if idx.coordinates:
            soff, ioff, roff, noff = select(offline, self.allowed, self.offline_rank)
            take_off = (soff > son) | ((soff == son) & (roff < ron))
            score = torch.where(take_off, soff, son)
            candidate_index = torch.where(take_off, ioff, ion)
            rank = torch.where(take_off, roff, ron)
            off_index, on_index = ioff.reshape(1), ion.reshape(1)
            a = torch.where(take_off,
                            offline.attention_value.index_select(0, off_index).squeeze(0),
                            online.attention_value.index_select(0, on_index).squeeze(0))
            m = torch.where(take_off,
                            offline.moe_value.index_select(0, off_index).squeeze(0),
                            online.moe_value.index_select(0, on_index).squeeze(0))
            count = noff + non
        else:
            take_off = torch.zeros((), dtype=torch.bool, device=idx.device)
            score, candidate_index, rank, count = son, ion, ron, non
            on_index = ion.reshape(1)
            a = online.attention_value.index_select(0, on_index).squeeze(0)
            m = online.moe_value.index_select(0, on_index).squeeze(0)
        del rank, max_rank
        raw = self.allowed_count + max(0, self.completed - 1)
        # q_a takes precedence over q_m, matching the reference.
        reason = torch.where(~q_valid[0], torch.where(q_zero[0], 1, 2),
                 torch.where(~q_valid[1], torch.where(q_zero[1], 1, 2),
                 torch.where(~torch.isfinite(score), 3 if raw == 0 else 4, 0)))
        proposal = (z + m) + a
        proposal_finite = torch.isfinite(proposal).all()
        reason = torch.where((reason == 0) & ~proposal_finite, 5, reason)
        state = torch.where(reason == 0, proposal, z)
        area = torch.where(reason == 0, torch.where(take_off, 0, 1), -1)
        candidate_index = torch.where(reason == 0, candidate_index, -1)
        return DeviceResult(state, area, candidate_index, reason, score, count, raw,
                            q, q_valid, q_zero)

    def commit_values(self, values_by_layer):
        """Commit real (a[l], m[l-1]) using this token's cached query keys.

        The keys came from the single prediction, *not* the reference's later
        five-row online projection. Their floating-point differences and the
        resulting candidate/Top-K changes must be measured separately.
        The caller must guarantee both values are real and revealed before
        publishing, and must wait on producer stream events before calling.
        No key projection or CPU synchronization occurs in this method.
        """
        import torch
        if (self._active_step is None or set(values_by_layer) != set(self.index.layers)
                or set(self._query_cache) != set(self.index.layers)):
            raise ValueError('Commit requires one prediction and both true values at every target layer')
        prepared = {}
        for layer, values in values_by_layer.items():
            if not isinstance(values, (tuple, list)) or len(values) != 2:
                raise ValueError('Expected the true attention and MoE value pair')
            a, m = values
            for x in (a, m):
                if x.shape != (self.index.hidden,) or x.dtype != torch.bfloat16 or x.device != self.index.device:
                    raise ValueError('True values must be device BF16 vectors')
            q, valid, _ = self._query_cache[layer]
            prepared[layer] = LayerRows(q[0:1], q[1:2], a.unsqueeze(0), m.unsqueeze(0),
                                        valid[0:1], valid[1:2],
                                        torch.isfinite(a).all().reshape(1),
                                        torch.isfinite(m).all().reshape(1))
        self.commit(prepared)

    def commit(self, rows_by_layer):
        """Publish a token only after all its real branch outputs are known.

        Each one-row LayerRows is already on the index device; the caller must
        enqueue this copy after its producer stream dependencies. Publication
        takes effect for the *next* token only. Step 0 is stored but excluded.
        """
        if self._active_step is None or set(rows_by_layer) != set(self.index.layers):
            raise ValueError('Commit requires every target layer once')
        for layer, row in rows_by_layer.items():
            _check_layer(row, 1, self.index.device, self.index.expert_count, self.index.hidden)
        u = self._active_step
        for layer, row in rows_by_layer.items():
            target = self.online[layer]
            for name in vars(row):
                getattr(target, name)[u].copy_(getattr(row, name)[0])
        self.completed += 1
        self._active_step = None
        self._query_cache.clear()

    def storage_bytes(self):
        seen, total = set(), 0
        for x in (self.allowed, self.offline_rank, self.online_rank):
            s = x.untyped_storage(); key = (str(x.device), s.data_ptr(), s.nbytes())
            if key not in seen:
                seen.add(key); total += s.nbytes()
        for rows in self.online.values():
            for x in vars(rows).values():
                s = x.untyped_storage(); key = (str(x.device), s.data_ptr(), s.nbytes())
                if key not in seen:
                    seen.add(key); total += s.nbytes()
        return total
