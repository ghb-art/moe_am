"""Explicit model-adapter registry with unambiguous, fail-closed matching.

Adapters must verify the model's actual classes and audited implementation
identity in ``probe``. A similar model name, tensor shape or ``experts``
attribute is never a fallback selection rule. Importing the registry imports
no model library, creates no device context and registers no implicit adapter.
"""
from __future__ import annotations

from .architecture_contracts import ArchitectureDescriptor, ModelIdentity


class UnsupportedArchitecture(ValueError):
    pass


class AmbiguousArchitecture(ValueError):
    pass


class AdapterRegistry:
    def __init__(self):
        self._adapters = {}

    @property
    def names(self):
        return tuple(self._adapters)

    def register(self, name, adapter):
        if not isinstance(name, str) or not name or name in self._adapters:
            raise ValueError('Adapter names must be nonempty and unique')
        if not callable(getattr(adapter, 'probe', None)) or not callable(getattr(adapter, 'describe', None)):
            raise TypeError('An architecture adapter must provide probe and describe')
        self._adapters[name] = adapter
        return adapter

    def pick(self, model, identity):
        if not isinstance(identity, ModelIdentity):
            raise TypeError('An explicit audited ModelIdentity is required')
        matches = []
        for name, adapter in self._adapters.items():
            matched = adapter.probe(model, identity)
            if type(matched) is not bool:
                raise TypeError('Adapter probe must return an explicit bool: ' + name)
            if matched:
                matches.append((name, adapter))
        if not matches:
            raise UnsupportedArchitecture('No audited adapter matches this actual model implementation')
        if len(matches) != 1:
            raise AmbiguousArchitecture('Multiple adapters match: ' + ', '.join(name for name, _ in matches))
        return matches[0][1]

    def describe(self, model, identity):
        adapter = self.pick(model, identity)
        descriptor = adapter.describe(model, identity=identity)
        if not isinstance(descriptor, ArchitectureDescriptor) or descriptor.identity != identity:
            raise ValueError('Selected adapter descriptor differs from the supplied model identity')
        return descriptor
