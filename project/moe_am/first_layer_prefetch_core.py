"""CPU a0/embedding joint retrieval; shares the existing fifty-request history."""
import numpy as np
from .common import check_lease


def area(part, allowed):
    return (part['a'][0], part['old'][0], part['a'][1], part['old'][1],
            part['value_a'], part['value_m'], allowed)


def online():
    result = {n: (np.empty((64, 64), np.float32), np.zeros(64, bool), np.zeros(64, bool))
              for n in ('a', 'old')}
    result.update(value_a=np.zeros(64, bool), value_m=np.zeros(64, bool))
    return result


class FirstLayerHistory:
    def __init__(self, history):
        import torch
        from safetensors.torch import load_file
        from safetensors import safe_open
        from .history_evaluation import _normalized_projected
        self.base = history
        ordered = sorted(history.records.values(), key=lambda r: r['id'])
        for r in ordered:
            check_lease(history.lease_path)
            if 'embeddings' not in r:
                r['embeddings'] = load_file(r['sidecar_file'])['embeddings']
            e = r['embeddings']
            if e.dtype != torch.bfloat16 or e.shape != r['a'][:, 0].shape:
                raise ValueError('Invalid native embedding sidecar')
            # Native BF16 chronology: z0=e+a0, z1=(z0+m0)+a1.
            z0 = e + r['a'][:, 0]
            if 'router_residual' in r:
                real_z1 = r['router_residual'][:, 0]
            else:
                with safe_open(r['trace_file'], framework='pt', device='cpu') as fp:
                    real_z1 = fp.get_tensor('router_residual')[:, 0]
            if not torch.equal(((z0+r['ffn'][:, 0])+r['a'][:, 1]).view(torch.int16),
                               real_z1.view(torch.int16)):
                raise ValueError('Native dense0 residual reconstruction differs')
        offsets, n = [], 0
        self.keys = {}
        for r in ordered:
            offsets.extend(range(n+1, n+len(r['a'])));n += len(r['a'])
        for name, chunks in [('a', [r['a'][:, 0] for r in ordered]),
                             ('old', [r['embeddings'] for r in ordered])]:
            values, valid, zero = _normalized_projected(history.gate, 1, torch.cat(chunks), 64)
            self.keys[name] = (np.ascontiguousarray(values[offsets]),
                               np.asarray(valid[offsets], bool), np.asarray(zero[offsets], bool))
        for name, branch, layer in [('value_a', 'a', 1), ('value_m', 'ffn', 0)]:
            self.keys[name] = np.asarray([v for r in ordered for v in
                torch.isfinite(r[branch][1:, layer]).all(-1).tolist()], bool)
        expected = [(r['id'], u) for r in ordered for u in range(1, len(r['a']))]
        if expected != history.coordinates:
            raise ValueError('First-layer and original histories use different row identities')

    def for_request(self, record):
        return FirstLayerRequest(self, record)

    def storage_bytes(self):
        return sum(x.nbytes for v in self.keys.values()
                   for x in (v if isinstance(v, tuple) else (v,)))


class FirstLayerRequest:
    def __init__(self, history, record):
        self.history = history
        self.ref = dict(id=record['id'], document_group=record['document_group'])
        base = history.base
        self.allowed = np.asarray([rid != record['id'] and group != record['document_group']
            for (rid, _), group in zip(base.coordinates, base.groups)], bool)
        self.online = online();self.completed = [];self.current = {};self.step = None
        self.predicted = False
        self.native = base.native_module.Matcher(*base.numpy_blas)
        self.native.add_layer(1, *base.gate.layers[1], area(history.keys, self.allowed),
                              area(self.online, self.online['value_a']))

    def begin_token(self, step):
        if self.step is not None or step != len(self.completed) or not 0 <= step < 64:
            raise ValueError('Invalid first-layer token epoch')
        self.step, self.current, self.predicted = step, {}, False

    def reveal(self, name, value):
        import torch
        if self.step is None or name in self.current or value.device.type != 'cpu' or value.dtype != torch.bfloat16 or value.numel() != 2048:
            raise ValueError('Expected a new causal native CPU BF16 vector')
        self.current[name] = value.detach().reshape(-1)

    def first(self, z, *, reference=False):
        import torch
        from .history_evaluation import _normalized_projected
        if self.predicted or not {'a0', 'e'} <= self.current.keys():
            raise ValueError('First-layer prediction requires real a0 and e exactly once')
        matched = self.native.match(1, self.current['a0'], self.current['e'], self.step)
        reason = next(('zero_query' if matched.zero[i] else 'nonfinite_query'
                       for i in (0, 1) if not matched.valid[i]), None)
        best = None
        if reason is None:
            for name, winner in zip(('offline', 'online'), matched.winners):
                if winner.index < 0:continue
                coordinate = (self.history.base.coordinates[winner.index] if name == 'offline'
                              else (self.ref['id'], winner.index))
                row = float(winner.score), coordinate, name
                if best is None or row[0] > best[0] or (row[0] == best[0] and row[1] < best[1]):best = row
        raw = int(self.allowed.sum()) + max(0, self.step-1)
        if reason is None and best is None:reason = 'no_history' if not raw else 'no_valid_candidate'
        m = a = z;candidate = None
        if best is not None:
            rid, u = best[1]
            if best[2] == 'offline':
                r = self.history.base.records[rid];m, a = r['ffn'][u, 0], r['a'][u, 1]
            else:m, a = self.completed[u]['m0'], self.completed[u]['a1']
            candidate = dict(request_id=rid, decode_step=u)
        state, ids, finite = self.native.route(1, z, m, a, best is not None)
        if not finite:reason, candidate, best = 'nonfinite_composed_state', None, None
        if reference:
            # Independent Python/NumPy search and gamma-only routing; no labels.
            q, valid, zero = _normalized_projected(self.history.base.gate, 1,
                torch.stack([self.current['a0'], self.current['e']]), 64)
            if not np.array_equal(q, matched.keys.numpy()):
                raise ValueError('C++ first-layer query differs from independent normalization')
            scalar_best = None
            for name, part, n in [('offline', self.history.keys, len(self.allowed)),
                                  ('online', self.online, self.step)]:
                mask = part['a'][1][:n] & part['old'][1][:n] & part['value_a'][:n] & part['value_m'][:n]
                if name == 'offline':mask &= self.allowed
                elif n:mask[0] = False
                if not all(valid) or not mask.any():continue
                scores = np.float32(.5)*(part['a'][0][:n]@q[0] + part['old'][0][:n]@q[1])
                scores[~mask] = -np.inf;idx = int(np.argmax(scores))
                coord = self.history.base.coordinates[idx] if name == 'offline' else (self.ref['id'], idx)
                row = float(scores[idx]), coord, name
                if scalar_best is None or row[0] > scalar_best[0] or (row[0] == scalar_best[0] and coord < scalar_best[1]):scalar_best = row
            if (None if best is None else best[1:]) != (None if scalar_best is None else scalar_best[1:]):
                raise ValueError('First-layer winner differs from independent exhaustive reference')
            expected = z if best is None else (z+m)+a
            if not torch.equal(expected.view(torch.int16), state.view(torch.int16)):
                raise ValueError('First-layer BF16 prediction state differs')
            wanted = self.history.base.gate.route(1, expected, 'native').tolist()
            if set(wanted) != set(ids.tolist()):raise ValueError('First-layer native CPU Gate differs')
        if self.step >= 1:
            for name, i in [('a', 0), ('old', 1)]:
                self.online[name][0][self.step] = matched.keys.numpy()[i]
                self.online[name][1][self.step] = matched.valid[i]
                self.online[name][2][self.step] = matched.zero[i]
        self.predicted = True
        return dict(ids=ids.tolist(), state=state, candidate=candidate, fallback_reason=reason,
                    score=None if best is None else best[0], valid_candidates=matched.valid_candidates,
                    raw_candidates=raw, trigger='dense0_norm_pre', mode='a0_embedding_joint')

    def finish_token(self):
        import torch
        if not self.predicted or set(self.current) != {'e', 'a0', 'm0', 'a1'}:
            raise ValueError('Incomplete first-layer true token')
        if self.step >= 1:
            self.online['value_m'][self.step] = bool(torch.isfinite(self.current['m0']).all())
            self.online['value_a'][self.step] = bool(torch.isfinite(self.current['a1']).all())
        self.completed.append(self.current);self.step, self.current = None, {}


class CombinedRequest:
    """Delegate layers2..26 unchanged; first-layer values never enter their keys."""
    def __init__(self, original, first):self.original, self.first_layer = original, first
    @property
    def bank(self):return self.original.bank
    @property
    def ref(self):return self.original.ref
    def begin_token(self, step):self.original.begin_token(step);self.first_layer.begin_token(step)
    def reveal(self, branch, layer, value):
        if (branch, layer) in (('e', 0), ('a', 0)):
            self.first_layer.reveal('e' if branch == 'e' else 'a0', value);return
        self.original.reveal(branch, layer, value)
        if branch in ('m', 'ffn') and layer == 0:self.first_layer.reveal('m0', value)
        if branch == 'a' and layer == 1:self.first_layer.reveal('a1', value)
    def first(self, layer, z):return self.first_layer.first(z) if layer == 1 else self.original.first(layer, z)
    def finish_token(self):self.first_layer.finish_token();return self.original.finish_token()
    def end_request(self):return self.original.end_request()


class CombinedHistory:
    def __init__(self, original, first):self.original, self.first = original, first
    def for_request(self, record, **kwargs):
        return CombinedRequest(self.original.for_request(record, **kwargs), self.first.for_request(record))
