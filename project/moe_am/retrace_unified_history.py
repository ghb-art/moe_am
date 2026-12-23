"""Tensor payloads and a shared exact Top-1 and LRU for live ReTrace."""

from collections import OrderedDict
from copy import copy, deepcopy
from math import isfinite

import numpy as np
import torch

from paper80_v2.resident import _derive

from .fine_sim_lru_state import FineState, coordinate_key
from .grouped_fine_history import GroupHeadHistory
from .qwen36_group_live import GROUPED
from .qwen36_grouped_cpu import FINE


class RecentRows(OrderedDict):
    def reserve(self, capacity):
        if len(self) == capacity:
            return self.popitem(last=False)
        return None, len(self)

    def touch(self, key):
        self.move_to_end(key)


def nearest(matrix, key, legal, coordinate=None):
    if not matrix.shape[0]:
        return None
    scores = torch.mv(matrix, key)
    scores.masked_fill_(~(legal & scores.isfinite()), -torch.inf)
    score, row = scores.max(dim=0)
    score = float(score)
    if not isfinite(score):
        return None
    if coordinate is not None:
        ties = (scores == score).nonzero(as_tuple=True)[0].tolist()
        if len(ties) > 1:
            return min(ties, key=coordinate), score
    return int(row), score


def tensor_view(array):
    # FineState marks its coarse NumPy views read-only. The original backing
    # allocations are owned by the loader and are only read by tensor search.
    view = array.view()
    view.setflags(write=True)
    return torch.from_numpy(view)


class DeepHistory(GroupHeadHistory):
    def __init__(self, reference, heads):
        super().__init__(reference, heads)
        for bank in (self.coarse, self.fine):
            bank.update({name: tensor_view(value) for name, value in bank.items() if name != 'keys_m'})
            bank['keys_m'] = bank['keys_a']
        self.coarse_delta = tensor_view(self.coarse_delta)
        self.fine_delta = torch.empty((26, self.capacity, self.experts), dtype=torch.float32)
        self._lru = RecentRows()
        self._work = {}
        self.dots = None

    _match_tensor = _derive(FineState.match, (
        ("_flags_valid(self.fine['flags'][li])", "_flags_valid(self.fine['flags'][li].numpy())"),
        ('self._best(source, self._score_layer(source, li, qa, qm), legal)',
         'self._nearest(source, li, torch.from_numpy(qa), legal)'),
    ), torch=torch)

    def match(self, li, qa, qm, **query):
        result = self._match_tensor(self.head_index[li + 1], qa, qm, **query)
        if result['source'] == 'fine':
            self._lru.touch(result['row'])
        self.selected = result
        return result

    def _nearest(self, source, layer, key, legal):
        coarse = source == 'coarse'
        bank = self.coarse if coarse else self.fine
        order = None if coarse else lambda row: coordinate_key(self.coordinates[row])
        value = nearest(bank['keys_a'][layer], key, torch.from_numpy(legal), order)
        if value is None:
            return None
        row, score = value
        return dict(source=source, row=row, score=score,
                    coordinate=deepcopy(self._row_coordinate(source, row)),
                    publish_seq=0 if coarse else int(self._published[row]),
                    generation=0 if coarse else int(self._generation[row]))

    _commit_tensor = _derive(FineState.commit, (
        ('slot, _ = self._lru.popitem(last=False)', '_, slot = self._lru.reserve(self.capacity)'),
        ('slot = int(np.flatnonzero(~self._active)[0])', '_, slot = self._lru.reserve(self.capacity)'),
        ('self.fine[target_name][slot] = value[source_name]',
         'self.fine[target_name][slot].copy_(torch.from_numpy(value[source_name]))'),
        ("for name in ('keys_a', 'keys_m'):\n"
         '                self.fine[name][:, slot] = value[name]',
         "self.fine['keys_a'][:, slot].copy_(torch.from_numpy(value['keys_a']))"),
        ("self.fine['flags'][:, slot] = value['flags']",
         "self.fine['flags'][:, slot].copy_(torch.from_numpy(value['flags']))"),
        ('self._lru[slot] = None', 'self._lru[slot] = slot'),
    ), torch=torch)

    def commit(self, record, coordinate, **kwargs):
        self._clear_fine_identity()
        return self._commit_tensor(record, coordinate, **kwargs)

    def contribution(self, target, match):
        bank = self.coarse_delta if match['source'] == 'coarse' else self.fine_delta
        return bank[target - 1, match['row']]

    def values(self, matched, target):
        return tuple(value.numpy() for value in super().values(matched, target))


def deep_predictor(reference, heads):
    predictor = copy(reference)
    predictor.rules = None
    predictor.state = DeepHistory(reference.state, heads)
    return predictor


class QwenHistory(GROUPED.history):
    def __init__(self, *args):
        super().__init__(*args)
        self.clock = RecentRows()
        self.coordinates = [None] * FINE
        self.coarse_legal = torch.ones(len(self.coarse_ids), dtype=torch.bool)

    def match(self, group_no, key, rid, group, step):
        index, best = nearest(self.coarse_keys[group_no], key, self.coarse_legal)
        coord, delta = self.coarse_ids[index], self.coarse_delta[index]
        occupied = len(self.clock)
        if occupied:
            legal = torch.tensor([candidate[1] < step if candidate[0] == rid
                                  else self.group[candidate] != group
                                  for candidate in self.coordinates[:occupied]], dtype=torch.bool)
            result = nearest(self.keys[group_no, :occupied], key, legal, self.coordinates.__getitem__)
            if result is not None:
                index, score = result
                candidate = self.coordinates[index]
                if score > best or (score == best and candidate < coord):
                    self.clock.touch(candidate)
                    return candidate, self.delta[index]
        return coord, delta

    commit = _derive(GROUPED.history.commit, (
        ('    if len(self.clock) == FINE:\n'
         '        old, slot = self.clock.popitem(last=False)\n'
         '        del self.group[old]\n'
         '    else:\n'
         '        slot = len(self.clock)',
         '    old, slot = self.clock.reserve(FINE)\n'
         '    if old is not None:\n'
         '        del self.group[old]'),
        ('    self.clock[coordinate] = slot',
         '    self.coordinates[slot] = coordinate\n    self.clock[coordinate] = slot'),
    ))
