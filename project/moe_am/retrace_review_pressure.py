"""Causal, ID-only estimate of the demand LRU's decode workload."""

from collections import OrderedDict, deque
from math import ceil


LAYER_SLOTS = (17,) * 12 + (16,) * 14
TOP_K = 6
MAX_COPIES = len(LAYER_SLOTS) * TOP_K
WINDOW = 4


class ShadowLRU:
    def __init__(self, snapshot, capacities=LAYER_SLOTS):
        self.capacities = tuple(capacities)
        self.layers = []
        if len(snapshot) != sum(capacities):
            raise ValueError('Unexpected prefill snapshot size')
        offset = 0
        for capacity in capacities:
            experts = [e for e in snapshot[offset:offset + capacity] if e != -1]
            if len(set(experts)) != len(experts) or any(not 0 <= e < 64 for e in experts):
                raise ValueError('Invalid resident expert IDs')
            self.layers.append(OrderedDict.fromkeys(experts))
            offset += capacity
        self.next_layer = 1
        self.misses = 0

    def readback(self, layer, ids):
        if layer != self.next_layer:
            raise ValueError('Shadow LRU requires one readback per physical layer')
        current = set(ids)
        if len(ids) != TOP_K or len(current) != TOP_K or any(not 0 <= e < 64 for e in current):
            raise ValueError('Shadow LRU requires six distinct native IDs')
        slot = self.layers[layer - 1]
        for expert in sorted(ids):
            if expert in slot:
                slot.move_to_end(expert)
                continue
            if len(slot) == self.capacities[layer - 1]:
                victim = next(e for e in slot if e not in current)
                del slot[victim]
            slot[expert] = None
            self.misses += 1
        self.next_layer += 1

    def finish_token(self):
        if self.next_layer != len(self.layers) + 1:
            raise ValueError('Incomplete shadow Token')
        misses = self.misses
        self.misses, self.next_layer = 0, 1
        return misses


class PressureGate:
    def __init__(self, low, high, *, window=WINDOW):
        if not 0 <= low < high <= MAX_COPIES or window < 1:
            raise ValueError('Invalid pressure hysteresis')
        self.low, self.high = low, high
        self.recent = deque(maxlen=window)
        self.enabled = True
        self.streak = 0

    def finish_token(self, misses):
        if not 0 <= misses <= MAX_COPIES:
            raise ValueError('Invalid per-Token pressure')
        self.recent.append(misses)
        if len(self.recent) < self.recent.maxlen:
            return
        mean = sum(self.recent) / self.recent.maxlen
        crossing = mean <= self.low if self.enabled else mean >= self.high
        self.streak = self.streak + 1 if crossing else 0
        if self.streak >= 2:
            self.enabled = not self.enabled
            self.streak = 0


def calibrate(sequences, *, window=WINDOW):
    """Freeze thresholds from separately observed demand-only Token windows."""
    windows = sorted(sum(seq[i-window:i]) / window
                     for seq in sequences for i in range(window, len(seq)))
    if not windows:
        raise ValueError('Calibration requires completed pressure windows')

    def quantile(fraction):
        return windows[ceil(fraction * len(windows)) - 1]

    low = min(MAX_COPIES - 1, quantile(.15))
    high = min(MAX_COPIES, max(low + 1, quantile(.30)))
    return dict(low=low, high=high, window=window, samples=len(windows),
                quantiles=[.15, .30], consecutive=2)
