"""Bounded exact-lazy gain lookahead without changing the frozen heap loop.

Only a pinned, trusted local choose function is compiled, with exactly one
callsite replaced. Gains still use the original FP64 arithmetic/reduction.
There are at most 64 scalar gains per engine/generation, no pair-score cache.
"""
from contextlib import contextmanager
import hashlib
import heapq
import inspect
from pathlib import Path
from weakref import WeakKeyDictionary


BANK_SHA256 = '0ba7d983b5659af5379858a802a1bd26e0733a7f19418b78b0c2841078a960f8'
CHOOSE_SHA256 = 'b1cafaf277cd64f4fa8abc3fe13581fd329674755683f8286aab10182fcc0ea9'
OLD_CALL = 'gain = float(engine.gains([row])[0])'
NEW_CALL = 'gain = _coarse_exact_gain(engine, row, heap, iteration)'


class _LazyGainBatcher:
    """Cache values never reference the weak engine key or its history."""
    def __init__(self, stats):
        self.cache = WeakKeyDictionary()
        self.stats = stats

    def gain(self, engine, row, heap, iteration):
        self.stats['helper_calls'] += 1
        state = self.cache.get(engine)
        if state is None or state['generation'] != iteration:
            state = {'generation': iteration, 'values': {}}
            self.cache[engine] = state
            self.stats['generation_initializations'] += 1
        values = state['values']
        if row in values:
            engine.guard()
            self.stats['cache_hits'] += 1
            return values.pop(row)
        # Discard unused lookahead before a new batch, even in the same epoch.
        # This keeps storage bounded independently of the candidate population.
        values.clear()
        engine.guard()
        capacity = min(64, int(engine.cblock))
        if capacity < 1:
            raise ValueError('Exact gain batch needs a positive original candidate block')
        stale = (entry for entry in heap if entry[2] != iteration and entry[1] != row)
        following = heapq.nsmallest(capacity - 1, stale)
        batch = [row] + [entry[1] for entry in following]
        gains = engine.gains(batch)
        self.stats['batch_calls'] += 1
        self.stats['computed_candidates'] += len(batch)
        self.stats['largest_batch'] = max(self.stats['largest_batch'], len(batch))
        # The original engine increments its actual evaluation counter. Cached
        # reads do not call gains and therefore do not increment it again.
        for candidate, value in zip(batch[1:], gains[1:]):
            values[candidate] = float(value)
        self.stats['peak_cached_values_per_engine'] = max(
            self.stats['peak_cached_values_per_engine'], len(values))
        return float(gains[0])


def _trusted_source(original):
    expected = Path(__file__).with_name('wildchat_bank.py').resolve()
    actual = Path(inspect.getsourcefile(original) or '').resolve()
    if actual != expected or hashlib.sha256(expected.read_bytes()).hexdigest() != BANK_SHA256:
        raise RuntimeError('Exact-lazy adapter requires the pinned local frozen bank source')
    source = inspect.getsource(original).rstrip() + '\n'
    if hashlib.sha256(source.encode()).hexdigest() != CHOOSE_SHA256 or source.count(OLD_CALL) != 1:
        raise RuntimeError('Pinned choose source or unique gain callsite differs')
    return source


@contextmanager
def batched_lazy_refresh(*, bank_module=None):
    """Yield plain provenance/counters; restore choose and clear globals always."""
    if bank_module is None:
        from . import wildchat_bank as bank_module
    original = bank_module.choose
    if (getattr(original, '_coarse_lazy_batch', False)
            or getattr(bank_module.EightClassSelection, '_coarse_first_refresh_batched', False)):
        raise RuntimeError('Exact-lazy batch controls cannot be nested or combined')
    source = _trusted_source(original)
    generated = source.replace(OLD_CALL, NEW_CALL, 1)
    stats = {'schema': 'coarse-exact-lazy-gain-batch-v1',
        'original_bank_sha256': BANK_SHA256, 'original_choose_sha256': CHOOSE_SHA256,
        'generated_source_sha256': hashlib.sha256(generated.encode()).hexdigest(),
        'generated_source': generated, 'callsite_replacements': 1,
        'helper_calls': 0, 'batch_calls': 0, 'computed_candidates': 0,
        'cache_hits': 0, 'generation_initializations': 0, 'largest_batch': 0,
        'peak_cached_values_per_engine': 0,
        'scope': 'Original exact lazy heap and FP64 reduction; bounded stale-row lookahead only'}
    batcher = _LazyGainBatcher(stats)
    namespace = original.__globals__.copy()
    namespace['_coarse_exact_gain'] = batcher.gain
    try:
        exec(compile(generated, str(Path(__file__).resolve()) + '::<pinned-choose>', 'exec'), namespace)
        replacement = namespace['choose']
        replacement._coarse_lazy_batch = True
        bank_module.choose = replacement
        yield stats
    finally:
        bank_module.choose = original
        batcher.cache.clear()
        # The generated function otherwise forms a function/globals cycle.
        # Clearing also releases copied references to the original module data.
        namespace.clear()
