"""Operational namespace repair for the sealed diagnostic scope derivative.

Only the derived generator's globals are restored. No frozen file, scientific
calculation, capture window, GC policy or failure evidence is rewritten.
"""
import inspect
import sys

from . import prefetch_postcopy_profile as original_profile
from . import prefetch_postcopy_profile_v2 as scientific_profile

V1_SHA256 = '8e3a9f1af0009767998400b6cab3020a9c7ea98414f4eb674b2caf80a3b8817e'
V2_SHA256 = 'a4697a9f2f13efd02b7965aa4a6219a0b79196d227d6b599eb6ae03675e27398'
SEALED_FACTORY = scientific_profile.scope_factory


def fixed_scope_factory():
    """Restore the module environment on the actual unwrapped generator."""
    from .common import sha_file
    if (sha_file(original_profile.__file__) != V1_SHA256
            or sha_file(scientific_profile.__file__) != V2_SHA256):
        raise RuntimeError('Frozen diagnostic source changed before namespace repair')
    scope = SEALED_FACTORY()
    generator = inspect.unwrap(scope)
    if not inspect.isgeneratorfunction(generator):
        raise RuntimeError('Expected the derived contextmanager generator')
    environment = generator.__globals__
    environment.update(vars(original_profile))
    environment['GCCollector'] = scientific_profile.GCCollector
    if (environment['__package__'] != 'moe_am'
            or environment['WindowCounter'] is not original_profile.WindowCounter
            or environment['patched'] is not original_profile.patched
            or environment['GCCollector'] is not scientific_profile.GCCollector):
        raise RuntimeError('Derived scope did not restore the actual original helper environment')
    return scope


def worker_main():
    """Called by the sole controller's named-module CPU/GPU worker command."""
    from . import postcopy_profile_bench_v2 as science
    if '--worker' not in sys.argv[1:]:
        raise RuntimeError('Namespace helper is for the explicitly launched scientific worker only')
    before = scientific_profile.scope_factory
    if before is not SEALED_FACTORY:
        raise RuntimeError('Unexpected concurrent diagnostic scope replacement')
    scientific_profile.scope_factory = fixed_scope_factory
    try:
        return science.main()
    finally:
        scientific_profile.scope_factory = before
