"""Narrow setup-key serialization adapter; no scientific source is changed.

Only non-boolean integral dictionary keys become decimal strings.  Values and
container kinds remain available to the original collector serializer, which
continues to reject tensors and unknown objects rather than dumping weights.
Importing this module does not import Torch or initialize a runtime.
"""
from contextlib import contextmanager
from numbers import Integral


def canonicalize_setup_keys(value):
    """Copy containers recursively, preserving values and rejecting key loss."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if isinstance(key, str):
                canonical = key
            elif isinstance(key, Integral) and not isinstance(key, bool):
                canonical = str(int(key))
            else:
                raise TypeError('Unsupported setup dictionary key type: '+type(key).__name__)
            if canonical in result:
                raise ValueError('Setup dictionary key collision after canonicalization: '+repr(canonical))
            result[canonical] = canonicalize_setup_keys(item)
        return result
    if isinstance(value, list):
        return [canonicalize_setup_keys(item) for item in value]
    if isinstance(value, tuple):
        return tuple(canonicalize_setup_keys(item) for item in value)
    if isinstance(value, set):
        return {canonicalize_setup_keys(item) for item in value}
    if isinstance(value, frozenset):
        return frozenset(canonicalize_setup_keys(item) for item in value)
    return value


@contextmanager
def installed():
    """Wrap only the original metadata serializer, restoring it on every exit."""
    from . import collector
    original = collector.json_native_info

    def json_native_info(value):
        return original(canonicalize_setup_keys(value))

    collector.json_native_info = json_native_info
    try:
        yield
    finally:
        collector.json_native_info = original
