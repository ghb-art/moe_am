"""Scoped removal of unused per-target Gate timing from the CPU observer.

All real input snapshots, producer events, CPU prediction delivery, native Gate
ID capture and common native-entry markers remain owned by their existing code.
Only the observer's redundant GPU timing pair is replaced with a checked
boundary sentinel. None means that this observer did not measure a GPU time;
it is never a fabricated CUDA event or CPU/GPU timestamp.

Import and installation are Torch/CUDA-lazy. Use as an independent measured arm
and restore the frozen observer binding after the worker scope exits.
"""
from contextlib import contextmanager


@contextmanager
def installed():
    from . import cpu_background_actor as background
    original = background.PublishObserver

    class LeanPublishObserver(original):
        def _gate_pre(self, layer):
            def hook(module, args):
                if self.phase == 'decode':
                    key = self.step, layer
                    if key not in self.boundaries or 'target_gate_entry' in self.boundaries[key]:
                        raise RuntimeError('Native target gate entry boundary is invalid')
                    self.boundaries[key]['target_gate_entry'] = None
                return None
            return hook

        def _gate(self, layer):
            def hook(module, args, output):
                if self.phase == 'decode':
                    key = self.step, layer
                    if (key not in self.boundaries or 'target_gate_entry' not in self.boundaries[key]
                            or layer in self._seen_gate):
                        raise RuntimeError('Native target gate boundary is invalid')
                    self._seen_gate.add(layer)
                    self.boundaries[key]['target_gate_ready'] = None
                return None
            return hook

    background.PublishObserver = LeanPublishObserver
    try:
        yield LeanPublishObserver
    finally:
        background.PublishObserver = original
