"""Demand-only global upstream LRU using the project's real CUDA weight slots."""
from contextlib import contextmanager
import ctypes as ct
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
from weakref import finalize

BUILD = Path('/opt/moe/data/execution/deepseek_official_infinity_lru80_v1')
LIB = BUILD/'libofficial_lru.so'


@lru_cache(maxsize=1)
def native():
    lib = ct.CDLL(str(LIB))
    for name, args, result in (
        ('new_lru', [ct.c_int], ct.c_void_p),
        ('drop_lru', [ct.c_void_p], None),
        ('touch_lru', [ct.c_void_p, ct.c_int, ct.c_int], None),
        ('victim_lru', [ct.c_void_p, ct.c_int, ct.POINTER(ct.c_int), ct.c_int], ct.c_int),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    return lib


class GlobalOfficialLRU:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._lib = native()
        self._lru = self._lib.new_lru(len(self._slots))
        if not self._lru:
            raise RuntimeError('Upstream lru was unavailable')
        self._dispose = finalize(self, self._lib.drop_lru, self._lru)
        self._untouched = iter(self._slots)
        self.stats.update(official_victims=0, official_admits=0, official_touches=0)

    def layer_capacity(self, layer):
        if layer not in range(1, 27):
            raise ValueError('Invalid routed layer')
        return len(self._slots)

    def _touch(self, slot):
        super()._touch(slot)
        layer, expert = slot.key
        current = layer * 64 + expert
        previous = getattr(slot, '_infinity_old_key', -1)
        self._lib.touch_lru(self._lru, previous, current)
        self.stats['official_touches'] += 1
        if previous != current:
            slot._infinity_old_key = current
            self.stats['official_admits'] += 1

    def _layer_best_victims(self, layer, protected, busy):
        # Untouched physical slots are cold and carry no outstanding leases.
        empty = next(self._untouched, None)
        if empty is not None:
            if empty.key is not None or empty.pins or id(empty) in busy or not self._ready_slot(empty):
                raise RuntimeError('Untouched slot found live')
            return empty, empty
        self.stats['official_victims'] += 1
        excluded = []
        fallback = None
        while True:
            denied = (ct.c_int * len(excluded))(*excluded) if excluded else None
            # lru ignores the incoming identity when choosing its oldest eligible resident.
            number = self._lib.victim_lru(self._lru, layer * 64, denied, len(excluded))
            if number < 0:
                return None, fallback
            slot = self._by_key[divmod(number, 64)]
            if not slot.pins and id(slot) not in busy and slot.key not in protected:
                if fallback is None:
                    fallback = slot
                if self._ready_slot(slot):
                    return slot, fallback
            excluded.append(number)

    def close(self):
        result = super().close()
        self._dispose()
        return result

    def abort(self):
        result = super().abort()
        self._dispose()
        return result


@contextmanager
def installed():
    from . import paired67_cache, layer_lru_13g_cache as layer
    with paired67_cache.installed():
        previous = layer.cache_class

        def factory(base, policy='layer'):
            return type('UpstreamGlobalLRU', (GlobalOfficialLRU, previous(base, policy)), {})
        with patch.object(layer, 'cache_class', factory):
            yield
