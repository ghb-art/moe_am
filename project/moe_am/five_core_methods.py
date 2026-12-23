"""Causal, training-free DeepSeek fixed-Top-K prediction-core adapters.

The caller owns model loading, native forward, leases and timing.  A request
receives only explicit branch/router reveals.  New histories are CPU FP32 raw
maps/counts (and raw embeddings); there are no normalized-map copies, prefix
norm tables, ANN indexes, GPU histories or result queues.  Local delegates to
the frozen SharedLocalIndex/LocalRequest without changing its arithmetic.
"""
from __future__ import annotations

import copy
import math
import time

from .common import check_lease
from . import history_evaluation as old

METHODS = ('direct', 'fate_gpu', 'fate_cpu', 'finemoe', 'moe_infinity',
           'local_first', 'direct_dual', 'local_dual')
DUAL_METHODS = ('direct_dual', 'local_dual')
LOCAL_METHODS = ('local_first', 'local_dual')
EPS = 1e-8


class CausalContractError(ValueError):
    """An event tried to consume an unavailable or mismatched value."""


def _cpu_fp32(value):
    import numpy as np
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().to(device='cpu', dtype=torch.float32).numpy()
    return np.asarray(value, dtype=np.float32)


def _ids_list(value, k, experts):
    import torch
    value = torch.as_tensor(value).detach().reshape(-1).to(device='cpu', dtype=torch.int64)
    if (value.numel() != k or value.unique().numel() != k
            or bool(((value < 0) | (value >= experts)).any())):
        raise ValueError('Prediction must deliver unique, in-range CPU Top-K IDs')
    return value.tolist()


def _tensor_identity(value):
    return (str(value.device), value.data_ptr(), value.numel(), str(value.dtype))


def _score_cosine(matrix, query, eps=EPS):
    """Whole-vector FP32 cosine; leading row axis, no normalization cache."""
    import numpy as np
    x = np.asarray(matrix, dtype=np.float32)
    q = np.asarray(query, dtype=np.float32)
    if x.ndim != q.ndim + 1 or x.shape[1:] != q.shape:
        raise ValueError('Cosine rows and query have different shapes')
    axes = tuple(range(1, x.ndim))
    if x.ndim not in (2, 3):
        raise ValueError('Cosine accepts embedding rows or layer/expert maps')
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        q2 = np.sum(q*q, dtype=np.float32)
        qnorm = np.sqrt(q2)
        valid_query = bool(np.isfinite(q).all() and np.isfinite(qnorm) and qnorm > 0)
        # einsum accepts a strided prefix view, avoiding a full-prefix copy
        # or the history-sized temporary produced by x*x.
        dot_rule, norm_rule = (('ne,e->n', 'ne,ne->n') if x.ndim == 2 else
                               ('nle,le->n', 'nle,nle->n'))
        dots = np.einsum(dot_rule, x, q, dtype=np.float32, optimize=False)
        lengths = np.sqrt(np.einsum(norm_rule, x, x, dtype=np.float32, optimize=False))
        valid = np.isfinite(x).all(axis=axes) & np.isfinite(lengths) & (lengths > 0)
        scores = dots / np.maximum(lengths*qnorm, np.float32(eps))
        valid &= np.isfinite(scores)
    if not valid_query:
        scores.fill(-np.inf)
        valid[:] = False
    return scores, valid, valid_query


def _select_scores(scores, k, experts):
    """Native greedy selection applied to probabilities/counts, not a Gate."""
    import torch
    values = torch.as_tensor(scores, dtype=torch.float32, device='cpu').reshape(-1)
    if values.numel() != experts or not bool(torch.isfinite(values).all()):
        raise ValueError('Selection requires one finite all-expert score row')
    return _ids_list(torch.topk(values, k=k, sorted=False).indices, k, experts)


class FiveCoreHistory:
    """One method's immutable shared representation, not 50 copied libraries.

    FineMoE owns raw CPU FP32 [iteration, MoE layer, expert] probabilities and
    [iteration, hidden] input embeddings. Infinity owns raw FP32 per-request
    counts. Local borrows/reuses its original index. Fate-CPU owns only CPU
    FP32 copies of target native Gate modules, a required method representation.
    No new representation is put on GPU. Input records remain caller-owned.
    """
    def __init__(self, records, gate, method, *, local_index=None,
                 layers=tuple(range(2, 27)), capacity=64, lease_path=None,
                 trigger='E0', expert_count=64, top_k=6,
                 physical_layers=27, hidden_size=2048):
        import numpy as np
        import torch
        if method not in METHODS:
            raise ValueError('Unknown fixed prediction core: '+str(method))
        if trigger not in ('E0', 'E1', 'E2'):
            raise ValueError('Unknown prediction boundary')
        if trigger == 'E1' and method not in ('fate_gpu', 'fate_cpu'):
            raise ValueError('Only Fate has an E1 adaptation')
        if trigger == 'E2' and method not in ('finemoe', 'moe_infinity'):
            raise ValueError('Only FineMoE/Infinity have an E2 adaptation')
        if (type(capacity) is not int or capacity < 1 or type(physical_layers) is not int
                or physical_layers < 3 or not 1 <= top_k <= expert_count):
            raise ValueError('Invalid fixed dimensions/capacity')
        self.method, self.trigger, self.gate = method, trigger, gate
        self.layers = tuple(layers)
        if (not self.layers or len(set(self.layers)) != len(self.layers)
                or any(type(l) is not int or not 2 <= l < physical_layers for l in self.layers)):
            raise ValueError('Targets must be unique physical MoE layers >=2')
        self.capacity, self.lease_path = capacity, lease_path
        self.expert_count, self.top_k = expert_count, top_k
        self.physical_layers, self.moe_layers, self.hidden_size = physical_layers, physical_layers-1, hidden_size
        source = sorted(records, key=lambda r: str(r['id']))
        if len({str(r['id']) for r in source}) != len(source):
            raise ValueError('History requests must have unique IDs')
        if len({str(r.get('dataset', '')) for r in source}) > 1:
            raise ValueError('A history must belong to one dataset')
        if any(not isinstance(r.get('document_group'), str) or not r['document_group'] for r in source):
            raise ValueError('History document group missing')
        self.metadata = [{'id': str(r['id']), 'document_group': r['document_group']} for r in source]
        self.coordinates, self.groups = [], []
        self.local_index = None
        self.maps = self.embeddings = self.counts = None
        self.cpu_gates = {}
        # Reject unsupported native variants rather than substituting a generic
        # softmax/topk for a grouped/sigmoid router.
        for layer in self.layers:
            if hasattr(gate, 'layers'):
                router = gate.layers[layer][1]
                if getattr(router, 'topk_method', 'greedy') != 'greedy':
                    raise ValueError('This adapter requires the pinned greedy native selector')
                if getattr(router, 'scoring_func', 'softmax') != 'softmax':
                    raise ValueError('This adapter requires the pinned native softmax router')
        if method in LOCAL_METHODS:
            if local_index is None:
                from .local_cross_layer_index import SharedLocalIndex
                local_index = SharedLocalIndex(source, gate, layers=self.layers,
                                              expert_count=expert_count, top_k=top_k,
                                              lease_path=lease_path)
            if (tuple(local_index.layers) != self.layers or local_index.gate is not gate
                    or local_index.expert_count != expert_count or local_index.top_k != top_k):
                raise ValueError('Frozen local index identity differs')
            self.local_index = local_index
        elif method == 'finemoe':
            count = sum(int(r['probabilities'].shape[0]) for r in source)
            self.maps = np.empty((count, self.moe_layers, expert_count), dtype=np.float32)
            self.embeddings = np.empty((count, hidden_size), dtype=np.float32)
            offset = 0
            for r in source:
                check_lease(lease_path)
                p, e = r['probabilities'], r['embeddings']
                n = int(p.shape[0])
                if tuple(p.shape) != (n, self.moe_layers, expert_count) or tuple(e.shape) != (n, hidden_size):
                    raise ValueError('Full probabilities/raw embedding shapes differ')
                if isinstance(p, torch.Tensor) and (p.device.type != 'cpu' or p.dtype != torch.float32):
                    raise ValueError('Saved probabilities must be original CPU FP32')
                self.maps[offset:offset+n] = _cpu_fp32(p)
                self.embeddings[offset:offset+n] = _cpu_fp32(e)
                self.coordinates.extend((str(r['id']), u) for u in range(n))
                self.groups.extend([r['document_group']]*n)
                offset += n
        elif method == 'moe_infinity':
            self.counts = np.zeros((len(source), self.moe_layers, expert_count), dtype=np.float32)
            for i, r in enumerate(source):
                check_lease(lease_path)
                ids = r['expert_ids']
                if isinstance(ids, torch.Tensor):
                    ids = ids.detach().cpu().numpy()
                ids = np.asarray(ids)
                if ids.ndim != 3 or ids.shape[1:] != (self.moe_layers, top_k):
                    raise ValueError('Real request expert IDs shape differs')
                if (not np.issubdtype(ids.dtype, np.integer) or (ids < 0).any()
                        or (ids >= expert_count).any()
                        or (top_k > 1 and (np.diff(np.sort(ids, axis=-1), axis=-1) == 0).any())):
                    raise ValueError('Invalid real expert selections')
                for layer in range(self.moe_layers):
                    np.add.at(self.counts[i, layer], ids[:, layer].reshape(-1), 1)
            self.coordinates = [(r['id'], None) for r in self.metadata]
            self.groups = [r['document_group'] for r in self.metadata]
        elif method == 'fate_cpu':
            if not hasattr(gate, 'layers'):
                raise ValueError('CPU Fate requires actual native per-layer Gate modules')
            for layer in self.layers:
                # These are required CPU Gate weights, not an optional speed
                # cache or second GPU weight residency. FP32 is native math.
                router = gate.layers[layer][1]
                # A normal deepcopy of a CUDA module briefly clones all GPU
                # parameters. Replace leaves in deepcopy's memo first, so the
                # only new parameter storage is the required CPU representation.
                memo = {id(p): torch.nn.Parameter(p.detach().to(device='cpu', dtype=torch.float32),
                                                  requires_grad=False)
                        for p in router.parameters()}
                memo.update({id(b): b.detach().to(device='cpu', dtype=(torch.float32 if b.is_floating_point()
                                                                       else b.dtype))
                             for b in router.buffers()})
                self.cpu_gates[layer] = copy.deepcopy(router, memo).eval()
        self.groups = np.asarray(self.groups, dtype=object)

    def for_request(self, record, *, audit=False):
        return FiveCoreRequest(self, record, audit=audit)

    def memory_manifest(self):
        """Exact required shared storage; model/common raw inputs are external."""
        import numpy as np
        seen, total, items = set(), 0, []
        for name in ('maps', 'embeddings', 'counts'):
            value = getattr(self, name)
            if isinstance(value, np.ndarray):
                key = ('np', value.__array_interface__['data'][0])
                if key not in seen:
                    seen.add(key); total += value.nbytes
                    items.append({'name': name, 'bytes': int(value.nbytes), 'device': 'cpu'})
        for layer, module in self.cpu_gates.items():
            for name, tensor in module.named_parameters():
                storage = tensor.untyped_storage(); key = ('torch', storage.data_ptr())
                if key not in seen:
                    seen.add(key); total += storage.nbytes()
                    items.append({'name': f'cpu_gate.{layer}.{name}', 'bytes': storage.nbytes(), 'device': 'cpu'})
        return {'method': self.method, 'owned_cpu_bytes': int(total), 'owned_gpu_bytes': 0,
                'items': items, 'local_index_borrowed': self.local_index is not None,
                'record_unit': ('decode_iteration' if self.method == 'finemoe' else
                                'completed_request' if self.method == 'moe_infinity' else
                                'local_decode_iteration' if self.method in LOCAL_METHODS else 'none'),
                'source_requests': len(self.metadata), 'records': len(self.coordinates),
                'prefix_norm_cache': False, 'normalized_map_copy': False,
                'online_policy': ('completed_tokens_u_ge_0' if self.method == 'finemoe' else
                                  'completed_tokens_u_ge_1' if self.method in LOCAL_METHODS else 'none')}


class FiveCoreRequest:
    def __init__(self, history, record, *, audit=False):
        import numpy as np
        self.bank, self.method, self.trigger = history, history.method, history.trigger
        self.ref = {'id': str(record['id']), 'document_group': record['document_group']}
        if not self.ref['id'] or not self.ref['document_group']:
            raise ValueError('Request identity/group missing')
        self.capacity, self.audit, self.profile = history.capacity, bool(audit), False
        self.step, self.completed_count = None, 0
        self.branch_events, self.route_events, self.events = {}, set(), {}
        self.embedding_seen = False
        self.local = (history.local_index.for_request(self.ref, capacity=self.capacity, audit=audit)
                      if history.local_index is not None else None)
        self.allowed = np.asarray([rid != self.ref['id'] and group != self.ref['document_group']
                                   for (rid, _), group in zip(history.coordinates, history.groups)], dtype=bool)
        if self.method == 'finemoe':
            self.online_maps = np.empty((self.capacity, history.moe_layers, history.expert_count), dtype=np.float32)
            self.online_embeddings = np.empty((self.capacity, history.hidden_size), dtype=np.float32)
        else:
            self.online_maps = self.online_embeddings = None
        if self.method == 'moe_infinity':
            self.ieam = np.zeros((history.moe_layers, history.expert_count), dtype=np.float32)
            self.ream = np.zeros_like(self.ieam)
        else:
            self.ieam = self.ream = None

    def begin_token(self, step):
        check_lease(self.bank.lease_path)
        if self.step is not None or type(step) is not int or step != self.completed_count:
            raise CausalContractError('Tokens must start once in consecutive completed order')
        if step >= self.capacity:
            raise CausalContractError('Online history capacity exceeded')
        self.step, self.branch_events, self.route_events, self.events = step, {}, set(), {}
        self.embedding_seen = False
        if self.ieam is not None:
            self.ieam.fill(0)
        if self.local is not None:
            self.local.profile = self.profile
            self.local.begin_token(step)

    def reveal(self, branch, layer, value):
        branch = 'ffn' if branch in ('m', 'ffn') else branch
        key = (branch, layer)
        if (self.step is None or branch not in ('a', 'ffn') or type(layer) is not int
                or not 0 <= layer < self.bank.physical_layers or key in self.branch_events):
            raise CausalContractError('Invalid/duplicate branch reveal')
        self.branch_events[key] = _tensor_identity(value)
        if self.local is not None and ((branch == 'a' and layer >= 1)
                                        or (branch == 'ffn' and layer < max(self.bank.layers))):
            self.local.reveal(branch, layer, value)

    def observe_embedding(self, value):
        if self.step is None or self.embedding_seen:
            raise CausalContractError('Input embedding must be revealed once per active token')
        if value.numel() != self.bank.hidden_size:
            raise ValueError('Input embedding dimension differs')
        if self.method == 'finemoe':
            # The source remains GPU when that is its real model residence;
            # this necessary transfer is performed here and timed by caller.
            self.online_embeddings[self.step] = _cpu_fp32(value).reshape(-1)
        self.embedding_seen = True

    def observe_gate(self, layer, logits=None, weights=None, ids=None, *, probabilities=None):
        import numpy as np
        import torch
        if (self.step is None or type(layer) is not int or not 1 <= layer < self.bank.physical_layers
                or layer in self.route_events):
            raise CausalContractError('Invalid/duplicate native Gate observation')
        # FineMoE/Infinity need only native Gate hooks, not diagnostic a/m
        # hooks. When branch boundaries are supplied (replay audit), validate
        # them too; their absence is not a license to access current raw data.
        if ('ffn', layer) in self.branch_events:
            raise CausalContractError('Gate must occur before its MoE output')
        if layer > 1 and layer-1 not in self.route_events:
            raise CausalContractError('Native Gate observations must follow physical layer order')
        if self.method == 'finemoe':
            if probabilities is None:
                if logits is None:
                    raise ValueError('FineMoE requires actual full logits/probabilities')
                probabilities = torch.softmax(logits.detach(), dim=-1, dtype=torch.float32)
            p = _cpu_fp32(probabilities).reshape(-1)
            if p.size != self.bank.expert_count:
                raise ValueError('FineMoE requires all native expert probabilities')
            self.online_maps[self.step, layer-1] = p
        elif self.method == 'moe_infinity':
            if ids is None:
                raise ValueError('Infinity requires the native selected experts')
            actual = _ids_list(ids, self.bank.top_k, self.bank.expert_count)
            self.ieam[layer-1, actual] += np.float32(1)
        self.route_events.add(layer)

    def observe_route(self, layer, probabilities, ids):
        return self.observe_gate(layer, ids=ids, probabilities=probabilities)

    def _require_first(self, layer, source_norm):
        if self.step is None or layer not in self.bank.layers or layer in self.events:
            raise CausalContractError('Invalid/duplicate first prediction')
        if self.local is not None and (('a', layer-1) not in self.branch_events or ('ffn', layer-2) not in self.branch_events):
            raise CausalContractError('First prediction needs completed source attention and prior FFN')
        if ('ffn', layer-1) in self.branch_events or ('a', layer) in self.branch_events:
            raise CausalContractError('First prediction received a future unknown branch')
        if self.trigger in ('E0', 'E1'):
            if layer-1 in self.route_events:
                raise CausalContractError('E0/E1 cannot access the source Gate decision')
        elif layer-1 not in self.route_events:
            raise CausalContractError('E2 needs the genuine source Gate observation')
        needed = range(1, layer-1 if self.trigger != 'E2' else layer)
        if self.method in ('finemoe', 'moe_infinity') and any(l not in self.route_events for l in needed):
            raise CausalContractError('A required completed route prefix has not been revealed')
        if self.trigger == 'E1' and source_norm is None:
            raise CausalContractError('E1 requires the genuine source normalization output')
        if self.trigger != 'E1' and source_norm is not None:
            raise CausalContractError('An E0/E2 event cannot receive E1 input for free')

    def _base_result(self, layer, z, *, stage='first', reason=None):
        ids = old._native_ids(self.bank.gate, layer, z, 'native', self.bank.top_k, self.bank.expert_count)
        return {'ids': ids, 'candidate': None, 'fallback_reason': reason,
                'raw_candidates': 0, 'valid_candidates': 0, 'mode': 'direct',
                'trigger': 'E3' if stage == 'corrected' else self.trigger,
                'state': z, 'selected_m': None, 'selected_a': None,
                'score': None, 'audit': None, 'profile': None}

    def _fate(self, layer, z, source_norm):
        import torch
        if source_norm is None:
            norm = self.bank.gate.layers[layer-1][0]
            source_norm = norm(z.detach().reshape(1, 1, -1).to(self.bank.gate.device))
        if source_norm.numel() != self.bank.hidden_size:
            raise ValueError('Fate source normalized input shape differs')
        if not old._finite(source_norm):
            return self._base_result(layer, z, reason='nonfinite_source_norm')
        if self.method == 'fate_cpu':
            source_norm = source_norm.detach().to(device='cpu', dtype=torch.float32)
            router = self.bank.cpu_gates[layer]
        else:
            source_norm = source_norm.detach().to(self.bank.gate.device)
            router = self.bank.gate.layers[layer][1]
        # Intentionally no target RMSNorm. Native Gate math/selection is kept.
        details = router(source_norm.reshape(1, 1, -1))
        if not isinstance(details, tuple) or len(details) != 3:
            raise ValueError('Native Gate-only output contract changed')
        ids = _ids_list(details[2], self.bank.top_k, self.bank.expert_count)
        return {'ids': ids, 'candidate': None, 'fallback_reason': None,
                'raw_candidates': 0, 'valid_candidates': 0,
                'mode': self.method, 'trigger': self.trigger, 'state': None,
                'score': None, 'audit': None, 'profile': None}

    def _choose(self, parts):
        """Top-1 across immutable base plus committed online prefix, no sort."""
        import numpy as np
        best, raw, valid_total, audit = None, 0, 0, {}
        for area, coordinates, matrix, query, mask, identity_mask in parts:
            scores, valid, query_valid = _score_cosine(matrix, query)
            valid &= mask
            raw += int(identity_mask.sum())
            valid_total += int(valid.sum())
            scores[~valid] = -np.inf
            if scores.size and bool(np.isfinite(scores).any()):
                index = int(np.argmax(scores))
                coordinate = coordinates[index]
                key = (-float(scores[index]), coordinate[0], -1 if coordinate[1] is None else coordinate[1])
                if best is None or key < best[0]:
                    best = key, area, index, coordinate, float(scores[index])
            if self.audit:
                audit[area] = {'row_coordinates': list(coordinates), 'valid_mask': valid.copy(),
                               'scores': scores.copy(), 'query_valid': query_valid}
        return best, raw, valid_total, audit if self.audit else None

    def _finemoe(self, layer, z):
        import numpy as np
        prefix = layer-2 if self.trigger == 'E0' else layer-1
        n = self.completed_count
        if prefix:
            query = self.online_maps[self.step, :prefix]
            offline = self.bank.maps[:, :prefix]
            online = self.online_maps[:n, :prefix]
            mode = 'probability_prefix'
        else:
            if not self.embedding_seen:
                raise CausalContractError('Semantic fallback needs the consumed input embedding')
            query = self.online_embeddings[self.step]
            offline, online = self.bank.embeddings, self.online_embeddings[:n]
            mode = 'embedding'
        # A candidate's target probability is its returned value and must be
        # valid before selection. Zero-valued individual experts remain legal.
        def value_valid(values):
            return (np.isfinite(values).all(axis=1) & (values >= 0).all(axis=1)
                    & np.isfinite(values.sum(axis=1)) & (values.sum(axis=1) > 0))
        value_mask = value_valid(self.bank.maps[:, layer-1])
        online_value_mask = value_valid(self.online_maps[:n, layer-1])
        mask = self.allowed & value_mask
        online_mask = online_value_mask
        if prefix:
            # Native probability prefixes are finite/nonnegative probability
            # rows; an invalid component cannot be silently removed.
            mask &= ((self.bank.maps[:, :prefix] >= 0).all(axis=(1, 2))
                     & (self.bank.maps[:, :prefix].sum(axis=2) > 0).all(axis=1))
            online_mask = online_mask & ((self.online_maps[:n, :prefix] >= 0).all(axis=(1, 2))
                                        & (self.online_maps[:n, :prefix].sum(axis=2) > 0).all(axis=1))
        choice, raw, count, audit = self._choose([
            ('offline', self.bank.coordinates, offline, query, mask, self.allowed),
            ('online', [(self.ref['id'], u) for u in range(n)], online, query, online_mask, np.ones(n, bool))])
        reason = None
        if not np.isfinite(query).all(): reason = 'nonfinite_query'
        elif prefix and ((query < 0).any() or (query.sum(axis=1) <= 0).any()): reason = 'invalid_probability_query'
        elif float(np.linalg.norm(query.reshape(-1))) == 0: reason = 'zero_query'
        elif choice is None: reason = 'no_history' if not raw else 'no_valid_candidate'
        if reason:
            result = self._base_result(layer, z, reason=reason)
        else:
            _, area, index, (rid, step), score = choice
            p = self.bank.maps[index, layer-1] if area == 'offline' else self.online_maps[index, layer-1]
            result = {'ids': _select_scores(p, self.bank.top_k, self.bank.expert_count),
                      'candidate': {'request_id': rid, 'decode_step': step},
                      'fallback_reason': None, 'state': None, 'score': score, 'profile': None}
        result.update(raw_candidates=raw, valid_candidates=count, mode=mode,
                      trigger=self.trigger, prefix_layers=prefix, audit=audit,
                      invalid_values=int((self.allowed & ~value_mask).sum())+int((~online_value_mask).sum()))
        return result

    def _infinity(self, layer, z):
        import numpy as np
        row = self.bank.counts[:, layer-1]
        mask = self.allowed & np.isfinite(row).all(axis=1) & (row.sum(axis=1) > 0)
        if not np.isfinite(self.ieam).all():
            return self._base_result(layer, z, reason='nonfinite_query')
        if float(np.linalg.norm(self.ieam.reshape(-1))) == 0:
            counts = row[mask].sum(axis=0, dtype=np.float32)
            mass = counts.sum(dtype=np.float32)
            if not np.isfinite(mass) or mass <= 0:
                result = self._base_result(layer, z, reason='no_frequency_history')
            else:
                result = {'ids': _select_scores(counts/mass, self.bank.top_k, self.bank.expert_count),
                          'candidate': None, 'fallback_reason': 'zero_ieam_frequency',
                          'state': None, 'score': None, 'profile': None}
            result.update(raw_candidates=int(self.allowed.sum()), valid_candidates=int(mask.sum()),
                          mode='historical_frequency', trigger=self.trigger, audit=None)
            return result
        choice, raw, count, audit = self._choose([
            ('offline', self.bank.coordinates, self.bank.counts, self.ieam, mask, self.allowed)])
        if choice is None:
            result = self._base_result(layer, z, reason='no_history' if not raw else 'no_valid_candidate')
        else:
            _, _, index, (rid, _), score = choice
            value = row[index]
            result = {'ids': _select_scores(value/value.sum(dtype=np.float32), self.bank.top_k,
                                            self.bank.expert_count),
                      'candidate': {'request_id': rid, 'decode_step': None},
                      'fallback_reason': None, 'state': None, 'score': score, 'profile': None}
        result.update(raw_candidates=raw, valid_candidates=count, mode='flattened_ieam',
                      trigger=self.trigger, audit=audit)
        return result

    def first(self, layer, z, *, source_norm=None):
        self._require_first(layer, source_norm)
        if self.local is not None:
            result = self.local.first(layer, z)
            result.update(mode='local', trigger='E0')
            if self.method == 'local_first':
                # Preparation/cache writes already happened; only the lifetime
                # of an intentionally unused correction snapshot ends here.
                self.local.discard(layer)
        elif self.method in ('direct', 'direct_dual'):
            result = self._base_result(layer, z)
        elif self.method in ('fate_gpu', 'fate_cpu'):
            result = self._fate(layer, z, source_norm)
        elif self.method == 'finemoe':
            result = self._finemoe(layer, z)
        else:
            result = self._infinity(layer, z)
        self.events[layer] = {'stage': 'first', 'z_identity': _tensor_identity(z)}
        return result

    def correct(self, layer, z, true_m):
        if self.method not in DUAL_METHODS or self.step is None or layer not in self.events:
            raise CausalContractError('Only a first-stage dual event can be corrected')
        event = self.events[layer]
        if event['stage'] != 'first' or event['z_identity'] != _tensor_identity(z):
            raise CausalContractError('Correction must replace the original first state once')
        if (self.local is not None and self.branch_events.get(('ffn', layer-1)) != _tensor_identity(true_m)):
            raise CausalContractError('Correction needs the explicitly revealed genuine source MoE')
        if self.local is not None:
            result = self.local.correct(layer, z, true_m)
            result.update(mode='local', trigger='E3')
        else:
            result = self._base_result(layer, z+true_m, stage='corrected')
        event['stage'] = 'corrected'
        return result

    def finish_token(self):
        check_lease(self.bank.lease_path)
        if self.step is None:
            raise CausalContractError('No active token to commit')
        if self.local is not None:
            required = {('a', l) for l in range(1, max(self.bank.layers)+1)} | {
                ('ffn', l) for l in range(max(self.bank.layers))}
            if not required.issubset(self.branch_events):
                raise CausalContractError('Cannot publish an incomplete local token')
        if (self.method in ('finemoe', 'moe_infinity')
                and self.route_events != set(range(1, self.bank.physical_layers))):
            raise CausalContractError('Cannot publish an incomplete probability/routing map')
        wanted = 'corrected' if self.method in DUAL_METHODS else 'first'
        if set(self.events) != set(self.bank.layers) or any(e['stage'] != wanted for e in self.events.values()):
            raise CausalContractError('All target predictions must finish before commit')
        if self.method == 'finemoe' and not self.embedding_seen:
            raise CausalContractError('Incomplete input embedding/map cannot become history')
        if self.local is not None:
            self.local.finish_token()
        if self.ieam is not None:
            self.ream += self.ieam
        self.completed_count += 1
        self.step, self.branch_events, self.route_events, self.events = None, {}, set(), {}

    commit_token = finish_token

