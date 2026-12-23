"""Compact fine history for the residual predictor that matches at group heads."""

from copy import copy

import numpy as np
import torch

from paper80_v2.matcher import _REQUIRED, _TARGET_SET

from .coarse1000_layer1_eval import INTERNAL_VALUES
from .deepseek_grouped_13g import rebind
from .fine_sim_lru_state import _flags_valid, _key_valid, _raw_finite
from .history_bitwidth_codec import row_states
from .paired_residual_replay import WeightedHistory
from .paired_residual_speed_core import History
from .residual_anchor_core import reconstruct
from .residual_history_projection_reuse_runtime import ProjectionReuseRequest


class GroupHeadHistory(WeightedHistory):
    """Preserve the existing LRU and causal matcher with one key per head."""

    def __init__(self, reference, heads):
        heads = tuple(heads)
        key_rows = np.asarray(heads) - 1
        array = reference.coarse['keys_a'][key_rows]
        if not np.array_equal(array, reference.coarse['keys_m'][key_rows]):
            raise ValueError('The group-head lookup requires a single residual key')
        bank = dict(reference.coarse, keys_a=array, keys_m=array,
                    flags=reference.coarse['flags'][key_rows])
        super().__init__(bank, reference.coarse_coordinates, policy='lru',
                         capacity=reference.capacity, target_layers=heads,
                         value_layers=INTERNAL_VALUES)
        self.head_index = {head: i for i, head in enumerate(heads)}
        self.key_rows = key_rows
        # These attributes are used by the shared LRU commit. Both names refer
        # to the same storage. The actual scorer reads just keys_a.
        self.fine['keys_m'] = self.fine['keys_a']
        self.dots = reference.dots
        self.coarse_delta = reference.coarse_delta
        self.fine_delta = np.empty_like(reference.fine_delta)
        self.selected = None

    @property
    def fine_key_bytes(self):
        return self.fine['keys_a'].nbytes

    def memory_bytes(self):
        usage = super().memory_bytes()
        usage['borrowed_coarse_payload_bytes'] -= self.coarse['keys_m'].nbytes
        usage['fine_preallocated_payload_bytes'] -= self.fine_key_bytes
        usage['fine_occupied_payload_bytes'] -= self.size * self.fine['keys_a'][:, 0].nbytes
        return usage

    def match(self, li, qa, qm, **query):
        self.selected = super().match(self.head_index[li + 1], qa, qm, **query)
        return self.selected

    def _score_layer(self, source, layer, qa, qm):
        bank = self.coarse if source == 'coarse' else self.fine
        scores = self._work[source]['score']
        self.dots.single(bank['keys_a'][layer], qa, self.experts, scores)
        return scores

    def _record(self, record):
        # Head flags are derived from the live, compact record. The inbound
        # values for every target are still checked, including non-heads.
        key = record['keys_a']
        mirror = record['keys_m']
        if ((mirror is not key and (mirror.dtype != key.dtype or not np.array_equal(mirror, key)))
                or key.dtype != np.float32
                or key.shape != (self.layers, self.experts)
                or any(record[name].shape != (self.vlayers, self.hidden)
                       or record[name].dtype != np.uint16 for name in ('a', 'm'))
                or record['flags'].shape != (self.layers,) or record['flags'].dtype != np.uint8):
            raise ValueError('Invalid compact fine-history payload')
        if not _flags_valid(record['flags']).all():
            return None, 'invalid_flags'
        if not _key_valid(key).all():
            return None, 'invalid_keys'
        if not (_raw_finite(record['a'][1:27]).all() and _raw_finite(record['m'][:26]).all()):
            return None, 'nonfinite_value'
        return record, None

    contribution = History.contribution


def compact_predictor(reference, plan):
    predictor = copy(reference)
    predictor.plan = plan
    predictor.state = GroupHeadHistory(reference.state, plan.anchors)
    return predictor


def _reveal_history(self, step, buffer):
    req = self.request
    if req.step != step or tuple(self.anchors) != self.plan.anchors:
        raise ValueError('History preparation reached an incomplete Token')
    phases = tuple(reconstruct(buffer))
    if self.smoke:
        for target, residual in self.anchors.items():
            self._check_z_against(residual, phases[self.plan.source(target)])
    req.reveal('e', 0, buffer[0])
    req.reveal('a', 0, buffer[1])
    req.predicted.add(1)
    for layer in range(1, 27):
        req.reveal('m', layer - 1, buffer[layer * 2])
        req.reveal('a', layer, buffer[layer * 2 + 1])
        if layer < 26:
            req.predicted.add(layer + 1)
    return phases


def _record_for(req):
    req.guard()
    if req.step is None or req.predicted != _TARGET_SET or not _REQUIRED.issubset(req.current):
        raise ValueError('Commit requires every true branch and every prediction')
    a, m = req.a.view(torch.uint16).numpy(), req.m.view(torch.uint16).numpy()
    heads = req.state.key_rows
    flags = row_states(req.valid[:, 0], req.zero[:, 0], req.valid[:, 1], req.zero[:, 1],
                       _raw_finite(a[1:27])[heads], _raw_finite(m[:26])[heads])
    record = dict(a=a, m=m, keys_a=req.ka, keys_m=req.km, flags=flags)
    coordinate = dict(request_id=req.id, document_group=req.group,
                      category=req.category, decode_step=req.step)
    return record, coordinate


class GroupHeadRequest(ProjectionReuseRequest):
    def __init__(self, predictor, row, publish, audit=False):
        super().__init__(predictor, row, publish, audit)
        req = self.request
        if req.state.target_layers != tuple(self.plan.anchors):
            raise ValueError('Fine-history keys do not match the request grouping')
        req.ka = np.empty((req.state.layers, req.state.experts), np.float32)
        req.km = req.ka
        req.valid = np.zeros((req.state.layers, 2), bool)
        req.zero = np.zeros_like(req.valid)

    def evaluate(self, target):
        req = self.request
        if req.predicted or req.current:
            raise ValueError('The predictor may only see the current group residual')
        value = req.predictor.predict(target, self.z, None, None, request_id=req.id,
                                      group=req.group, step=req.step, cutoff=req.state.sequence)
        if target in self.plan.earlier and value['projected_fallback']:
            raise ValueError('An early forecast cannot fall back to a later-phase residual increment')
        index = req.state.head_index[target]
        req.ka[index] = value['query_keys'][0].numpy()
        req.valid[index] = value['query_valid']
        req.zero[index] = value['query_zero']
        return value

    # Stage at the last attention, and retain the existing complete-forward
    # event as the publication boundary. Only preparation uses compact keys.
    consume = rebind(ProjectionReuseRequest.consume, _reveal_history=_reveal_history,
                     _record_for=_record_for)
