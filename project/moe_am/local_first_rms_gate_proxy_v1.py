"""Opt-in prediction-only GateBank wrapper; the backbone is never patched.

Supply this wrapper to the LocalFirst predictor/index, while giving the real
decoder its own original modules.  ``project`` remains the original matching
projection.  The wrapper holds references only and creates no persistent tensor
or weight copy.  The caller must measure temporary peaks and keep the same
device, precision, consumer and resource guard across the A/B runs.

Before any real-model use, verify the original prediction bank against the
backbone (e.g. the existing ``verify_gatebank_against_native``), then verify
actual native branches, routing, generated IDs and stop reason.  Different
Python module identities alone do not prove parameter equality or different
storage.  The wrapper has not itself passed a real model/GPU integration test.

The variant is a Python-side choice: an already captured CUDA Graph has fixed
operations and cannot be switched from A to B by replacing this wrapper.  Use
a common non-Graph execution path, or capture a separate graph under identical
conditions and include capture time and graph storage/peak in the comparison.
Do not claim the existing captured A graph is an implementation of B.

Existing benchmark seal/reference callbacks may require every predicted ID to
match the historical A event; those callbacks would incorrectly reject valid
B differences.  A new separately identified timing runner is needed: check A
against the sealed A reference, score B against actual native expert IDs, and
validate generated Token IDs and stop reason for both.  Do not claim that the
old benchmark can be run unchanged for B.
"""
from .local_first_rms_ab_v1 import route_one


class PredictionGateBank:
    """A/B switch over a separate, existing native-class prediction bank.

    ``native_details`` retains the native (logits, weights, ids) tuple format;
    in gamma_only mode its values are prediction values, not native truth.
    Do not use this object to read or validate true backbone routing.
    """
    __slots__ = ('_bank', '_variant')

    def __init__(self, bank, variant, *, model):
        if variant not in ('native', 'gamma_only'):
            raise ValueError('Expected native or gamma_only prediction route')
        if model is None or getattr(model, 'training', None) is not False:
            raise ValueError('Supply the separate real model in eval mode')
        if not callable(getattr(bank, 'project', None)) or not callable(getattr(bank, 'route', None)):
            raise TypeError('Expected the existing native GateBank')
        if not callable(getattr(bank, 'native_details', None)) or not hasattr(bank, 'device'):
            raise TypeError('Expected existing native GateBank details/device')
        backbone = getattr(getattr(model, 'model', None), 'layers', None)
        if backbone is None or len(backbone) != 27:
            raise ValueError('Expected the fixed 27-layer text backbone')
        layers = getattr(bank, 'layers', None)
        if not isinstance(layers, dict) or not set(range(2, 27)).issubset(layers):
            raise ValueError('Prediction bank must cover every target layer')
        for layer in range(2, 27):
            pair = layers[layer]
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise TypeError('Prediction layer must hold an existing norm/gate pair')
            norm, gate = pair
            original = backbone[layer]
            if (norm is getattr(original, 'post_attention_layernorm', None)
                    or gate is getattr(getattr(original, 'mlp', None), 'gate', None)):
                raise ValueError('Prediction bank must use separate modules from real backbone')
            if getattr(norm, 'training', None) is not False or getattr(gate, 'training', None) is not False:
                raise ValueError('Prediction modules must be in eval mode')
        self._bank = bank
        self._variant = variant

    @property
    def variant(self):
        return self._variant

    @property
    def layers(self):
        return self._bank.layers

    @property
    def device(self):
        return self._bank.device

    def project(self, layer, vector):
        """Unmodified FP32 matching projection; no router ablation here."""
        return self._bank.project(layer, vector)

    def native_details(self, layer, z):
        if self._variant == 'native':
            return self._bank.native_details(layer, z)
        return route_one(self._bank, layer, z, 'gamma_only')

    def route(self, layer, z, mode):
        if mode != 'native':
            raise ValueError('LocalFirst must request the frozen native-mode interface')
        if self._variant == 'native':
            return self._bank.route(layer, z, mode)
        return self.native_details(layer, z)[2].detach().reshape(-1).cpu()
