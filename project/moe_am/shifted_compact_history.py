"""Compact online records for the fixed shifted eight-group predictor."""

from contextlib import contextmanager
from copy import copy, deepcopy
from unittest.mock import patch

import numpy as np

from paper80_v2.resident import _derive

from . import deepseek_shifted_groups as shifted
from .fine_sim_lru_state import coordinate_key
from .grouped_fine_history import GroupHeadHistory
from .residual_history_early import fine_digest


LEGACY = 'full_branch'
COMPACT = 'first_layer_fallback'
ATTENTION = slice(1, 2)
FFN = slice(0, 1)


def _first_layer_values(area):
    return area['values_a'][:, ATTENTION], area['values_m'][:, FFN]


class CompactHistory(GroupHeadHistory):
    """Retain the exact group keys, layer deltas and the supported fallback."""

    _restore_record = _derive(GroupHeadHistory._record, (
        ('(self.vlayers, self.hidden)', '(1, self.hidden)'),
        ("record['a'][1:27]", "record['a']"),
        ("record['m'][:26]", "record['m']"),
    ))

    def __init__(self, reference):
        super().__init__(reference, shifted.PLAN.anchors)
        for name, value in zip(('values_a', 'values_m'), _first_layer_values(self.coarse), strict=True):
            retained = value.copy(order='C')
            retained.flags.writeable = False
            self.coarse[name] = retained
            self.fine[name] = np.empty((self.capacity, 1, self.hidden), dtype=np.uint16)
        self.fine_delta = np.empty((26, self.capacity, self.experts), dtype=np.float32)
        self.bindings['history_format'] = COMPACT

    def _record(self, record):
        value, reason = super()._record(record)
        if value is not None:
            # Full inputs are still validated before the retained pair is copied.
            value = dict(value, a=value['a'][ATTENTION], m=value['m'][FFN])
        return value, reason

    def restore(self, snapshot, loader):
        # The existing checkpoint validates the payload SHA, slot and LRU metadata.
        with patch.object(self, '_record', self._restore_record):
            return super().restore(snapshot, loader)

    def contribution(self, target, match):
        import torch

        bank = self.coarse_delta if match['source'] == 'coarse' else self.fine_delta
        return torch.from_numpy(bank[target - 1, match['row']])

    def values(self, matched, target):
        if target != 1:
            # These seven group heads already reject the later-phase fallback.
            raise ValueError('An early forecast cannot fall back to a later-phase residual increment')
        if matched is None or matched['coordinate'] is None:
            raise ValueError('No valid paired output for this target/reference')
        source, row = matched['source'], int(matched['row'])
        area = self.coarse if source == 'coarse' else self.fine
        if source == 'fine' and (not self._active[row]
                or self._generation[row] != matched['generation']
                or coordinate_key(self.coordinates[row]) != coordinate_key(matched['coordinate'])):
            raise RuntimeError('Fine slot was replaced before its prediction values were consumed')
        return area['values_m'][row, 0], area['values_a'][row, 0]


@contextmanager
def load_banks(source, storage=None):
    if storage is None:
        from .shifted_compact_13g import selected_format
        storage = selected_format()
    if storage == LEGACY:
        with source as banks:
            yield banks
        return
    if storage != COMPACT:
        raise ValueError('Unknown shifted history layout')
    from .paired_residual_speed_core import installed

    with source as banks:
        predictor = copy(banks['shifted'])
        predictor.state = CompactHistory(predictor.state)
    # The frozen loader holds the full branch arrays until its context exits.
    del banks
    with installed():
        yield {'shifted': predictor}


def fresh_predictor(reference):
    if not isinstance(reference.state, CompactHistory):
        return shifted.predictor_for(reference)
    predictor = copy(reference)
    template = reference.state
    shared = (template.coarse, template.coarse_coordinates, template.coarse_delta, template.dots)
    predictor.state = deepcopy(template, {id(obj): obj for obj in shared})
    return predictor


def retained_digest(state):
    if isinstance(state, CompactHistory):
        return fine_digest(state)
    a, m = _first_layer_values(state.fine)
    view = copy(state)
    view.fine = dict(state.fine, values_a=a, values_m=m)
    return fine_digest(view)


def payload_sizes(state):
    def bank_bytes(bank, delta):
        # GroupHeadHistory aliases keys_a and keys_m to one buffer.
        return sum(bank[k].nbytes for k in ('keys_a', 'values_a', 'values_m', 'flags')) + delta.nbytes

    return dict(coarse_bytes=bank_bytes(state.coarse, state.coarse_delta),
                fine_allocated_bytes=bank_bytes(state.fine, state.fine_delta))
