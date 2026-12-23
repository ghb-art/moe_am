"""Bounded lifetime tracking for per-token/per-layer rolling buffers."""
from dataclasses import dataclass, field


@dataclass
class Slot:
    generation: int = -1
    phase: str = 'free'
    dependencies: set = field(default_factory=set)
    obsolete: bool = False


class VersionSlots:
    """Two caller-owned buffers per coordinate, never overwritten while live.

    GPU completion, CPU/D2H consumption, and dependent later predictions are
    independent obligations. The owner supplies allocation and records events;
    this class deliberately does not infer completion from submitted kernels.
    """
    def __init__(self, *, max_tokens=64, first_layer=2, last_layer=26):
        if not (type(max_tokens) is int and 1 <= max_tokens <= 64 and
                2 <= first_layer <= last_layer <= 26):
            raise ValueError('Invalid slot geometry')
        self.max_tokens, self.first_layer, self.last_layer = max_tokens, first_layer, last_layer
        self.slots = {(t,l): [Slot(), Slot()] for t in range(max_tokens)
                      for l in range(first_layer, last_layer+1)}

    def _slot(self, key, index, generation):
        if key not in self.slots or index not in (0,1): raise ValueError('Unknown slot')
        slot = self.slots[key][index]
        if slot.phase == 'free' or slot.generation != generation:
            raise ValueError('Stale or unallocated slot generation')
        return slot

    def reserve(self, token, target, generation):
        key = (token,target)
        if key not in self.slots or type(generation) is not int or generation < 0:
            raise ValueError('Invalid prediction slot')
        if any(s.phase != 'free' and s.generation == generation for s in self.slots[key]):
            raise ValueError('Duplicate version')
        for index, slot in enumerate(self.slots[key]):
            if slot.phase == 'free':
                slot.generation = generation; slot.phase = 'submitted'
                slot.dependencies = {'gpu', 'd2h', 'consumer'}; slot.obsolete = False
                return index
        raise RuntimeError('Both buffers are live; stop rather than overwrite')

    def retain(self, token, target, index, generation, dependency):
        slot = self._slot((token,target),index,generation)
        if not isinstance(dependency,str) or not dependency or dependency in slot.dependencies:
            raise ValueError('Invalid or duplicate buffer dependency')
        slot.dependencies.add(dependency)

    def complete(self, token, target, index, generation, dependency):
        slot = self._slot((token,target),index,generation)
        if dependency not in slot.dependencies: raise ValueError('Unknown completion')
        if dependency == 'd2h' and 'gpu' in slot.dependencies:
            raise RuntimeError('D2H completion requires the GPU result')
        if dependency == 'consumer' and ({'gpu', 'd2h'} & slot.dependencies):
            raise RuntimeError('Consumer completion requires delivered IDs')
        slot.dependencies.remove(dependency)
        if dependency == 'gpu': slot.phase = 'ready'

    def invalidate(self, token, target, index, generation):
        self._slot((token,target),index,generation).obsolete = True

    def release(self, token, target, index, generation):
        slot = self._slot((token,target),index,generation)
        if slot.dependencies: raise RuntimeError('Slot still has live consumers')
        slot.phase = 'free'; slot.obsolete = False

    def assert_empty(self):
        if any(s.phase != 'free' for values in self.slots.values() for s in values):
            raise RuntimeError('Request still owns live prediction buffers')
