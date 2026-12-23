"""Serial decode adapter for fixed simple methods, borrowing one A request view.

The caller constructs ``SharedLocalIndex.for_request`` once and passes that
same view here. Its full offline region, online capacity and source bank remain
resident. This adapter does not search them or build/project additional keys.
Only the existing ``current``, ``completed`` and ``events`` containers are used
for decode state. Events retain storage fingerprints and stage metadata, never
prediction tensors. Real branch views remain borrowed until a token completes;
the original A-sized raw CPU history is then committed exactly once.

For ``previous_ids`` only, six CPU-ready native IDs occupy an int64 view of
six slots in the request-private existing ``online[layer]['old'][0]`` row.
Those query keys are unused by this method. The shared bank is never written.
This module owns no model hooks, streams, threads, model loading or GPU launch.
"""
from __future__ import annotations

from . import history_evaluation as old
from . import simple_early_methods as methods
from .common import check_lease


LAYERS = tuple(range(2, 27))
_RAW_KEYS = frozenset({('a', layer) for layer in range(1, 27)} |
                      {('ffn', layer) for layer in range(26)})


def _storage(value):
    """Cheap exact vector identity; no copy, GPU wait or value comparison."""
    try:
        if not value.is_contiguous():
            raise methods.CausalContractError('A borrowed prediction vector must be contiguous')
        return (value.data_ptr(), value.numel(), str(value.device), str(value.dtype))
    except AttributeError as exc:
        raise methods.CausalContractError('A real tensor storage is required') from exc


class SimpleRequest:
    """The begin/reveal/first/correct/finish API of the serial A observer.

    Each wrapper consumes a *fresh* existing view. No second ``for_request`` is
    called. A new request must receive its own fresh view, just as in A. Returned
    prediction tensors are not retained here: the caller must release results
    after its CPU-ID consumer and any required correctness checks complete.
    """

    def __init__(self, existing_view, method):
        if method not in methods.METHODS:
            raise ValueError('Unknown fixed simple method: '+str(method))
        if (tuple(existing_view.bank.layers) != LAYERS or existing_view.bank.expert_count != 64
                or existing_view.bank.top_k != 6 or existing_view.capacity != 64):
            raise ValueError('Expected the original 25-layer, Top-6, 64-row A request view')
        if existing_view.step is not None or existing_view.current or existing_view.completed or existing_view.events:
            raise ValueError('SimpleRequest requires a fresh, unconsumed A request view')
        self.view = existing_view
        self.method = method

    def __getattr__(self, name):
        # Introspection and observer access preserve the original request's
        # objects, rather than allocating duplicate state or history regions.
        return getattr(self.view, name)

    @property
    def needs_native_ids(self):
        return self.method == 'previous_ids'

    def begin_token(self, step):
        return self.view.begin_token(step)

    def reveal(self, branch, layer, value):
        canonical = 'ffn' if branch == 'm' else branch
        if (canonical, layer) not in _RAW_KEYS:
            raise methods.CausalContractError('Unexpected raw branch reveal')
        return self.view.reveal(canonical, layer, value)

    def _require(self, layer, required):
        if (self.view.step is None or type(layer) is not int or layer not in LAYERS
                or self.view.step != len(self.view.completed)):
            raise methods.CausalContractError('Prediction requires an active complete-history token boundary')
        if any(key not in self.view.current for key in required):
            raise methods.CausalContractError('Required current branch has not been revealed')

    def _ids_row(self, layer, step):
        import numpy as np
        matrix = self.view.online[layer]['old'][0]
        if (matrix.dtype != np.float32 or matrix.shape != (self.view.capacity, 64)
                or not matrix.flags.c_contiguous):
            raise methods.CausalContractError('The original private FP32 online storage changed')
        # This creates only a NumPy view header; it owns no additional storage.
        return matrix.view(np.int64)[step, :6]

    def capture_native_ids(self, layer, ids):
        """Capture this token's *real* target Gate IDs after both predictions.

        A CUDA input performs its necessary detach/CPU delivery synchronously
        here. The real-model hook calling this method includes that cost. This
        hook must never be installed on the separate prediction GateBank.
        """
        if self.method != 'previous_ids':
            raise methods.CausalContractError('Native-ID capture is exclusive to previous_ids')
        self._require(layer, ())
        event = self.view.events.get(layer)
        if event is None or event['stage'] != 'corrected' or event.get('native_ids_captured'):
            raise methods.CausalContractError('Native IDs require one completed pair of stage triggers')
        import numpy as np
        if hasattr(ids, 'detach'):
            value = ids.detach().reshape(-1).cpu().numpy()
        else:
            value = np.asarray(ids)
        if (value.size != 6 or value.dtype.kind not in ('i', 'u')
                or np.any(value < 0) or np.any(value >= 64) or len(set(value.reshape(-1).tolist())) != 6):
            raise methods.CausalContractError('Native IDs must be six unique CPU-delivered experts')
        self._ids_row(layer, self.view.step)[:] = value.reshape(-1)
        event['native_ids_captured'] = True

    def _branch(self, key, *, previous=False):
        step = self.view.step-1 if previous else self.view.step
        source = self.view.completed[step] if previous else self.view.current
        if key not in source:
            raise methods.CausalContractError('Required raw history branch is missing')
        return methods.BranchValue(self.view.ref['id'], step, key[1],
                                   'm' if key[0] == 'ffn' else 'a', source[key])

    def _event(self, layer, z, *, corrected=False):
        # Construct only fields required by this method/stage. In particular,
        # corrected formulas cannot accidentally access their old m inputs.
        previous = None
        current_a = current_m = None
        if self.method in ('local_copy', 'delta_full'):
            if self.method == 'local_copy' or self.view.step:
                current_a = self._branch(('a', layer-1))
                if not corrected:
                    current_m = self._branch(('ffn', layer-2))
        needs_previous = self.method in ('previous_branches', 'delta_full') or (
            self.method == 'previous_ids' and not corrected)
        if needs_previous and self.view.step:
            fields = {}
            if self.method == 'previous_ids':
                fields['expert_ids'] = tuple(int(x) for x in self._ids_row(layer, self.view.step-1))
            else:
                fields['a_target_layer'] = self._branch(('a', layer), previous=True)
                if not corrected:
                    fields['m_previous_layer'] = self._branch(('ffn', layer-1), previous=True)
                if self.method == 'delta_full':
                    fields['a_previous_layer'] = self._branch(('a', layer-1), previous=True)
                    if not corrected:
                        fields['m_two_layers_back'] = self._branch(('ffn', layer-2), previous=True)
            previous = methods.PreviousToken(self.view.ref['id'], self.view.step-1, layer, True, **fields)
        return methods.RevealedEvent(self.view.ref['id'], self.view.step, layer, z,
                                     current_a=current_a, current_m=current_m, previous=previous)

    def _deliver(self, layer, prediction):
        if prediction.invalid_source:
            raise methods.CausalContractError('invalid_source: the known native baseline is nonfinite')
        ids = (list(prediction.direct_ids) if prediction.direct_ids is not None else
               old._native_ids(self.view.bank.gate, layer, prediction.state, 'native', 6, 64))
        # _native_ids and direct CPU tuples both terminate at CPU-ready IDs.
        # No Prediction/state/estimate is stored on this request object.
        return {'ids': ids, 'state': prediction.state, 'fallback_reason': prediction.fallback_reason,
                'invalid_source': False, 'estimated_m': prediction.estimated_m,
                'estimated_a': prediction.estimated_a, 'metadata': prediction.metadata}

    def first(self, layer, z):
        self._require(layer, (('a', layer-1), ('ffn', layer-2)))
        if layer in self.view.events:
            raise methods.CausalContractError('First prediction already triggered')
        if ('ffn', layer-1) in self.view.current or ('a', layer) in self.view.current:
            raise methods.CausalContractError('First trigger occurred after an unknown branch was revealed')
        event = self._event(layer, z)
        fingerprint = _storage(z)
        result = self._deliver(layer, methods.predict(self.method, event))
        self.view.events[layer] = {'version': self.view.version, 'n': self.view.step,
                                   'z_storage': fingerprint, 'stage': 'first'}
        return result

    def correct(self, layer, z, true_m):
        self._require(layer, (('a', layer-1), ('ffn', layer-1)))
        event = self.view.events.get(layer)
        if event is None or event['stage'] != 'first':
            raise methods.CausalContractError('Correction requires exactly one first-stage event')
        if (event['version'] != self.view.version or event['n'] != self.view.step
                or event['z_storage'] != _storage(z)):
            raise methods.CausalContractError('Correction must preserve the first event and known z storage')
        if ('a', layer) in self.view.current:
            raise methods.CausalContractError('Correction must precede target attention')
        if _storage(true_m) != _storage(self.view.current[('ffn', layer-1)]):
            raise methods.CausalContractError('Correction must use the revealed true MoE storage')
        revealed = self._event(layer, z, corrected=True)
        real_m = self._branch(('ffn', layer-1))
        result = self._deliver(layer, methods.predict_corrected(self.method, revealed, real_m))
        event['stage'] = 'corrected'
        return result

    def finish_token(self):
        check_lease(self.view.bank.lease_path)
        if self.view.step is None or self.view.step != len(self.view.completed):
            raise methods.CausalContractError('No active token can be committed')
        if not _RAW_KEYS.issubset(self.view.current):
            raise methods.CausalContractError('Cannot publish incomplete raw token branches')
        if (set(self.view.events) != set(LAYERS)
                or any(event['stage'] != 'corrected' or event['version'] != self.view.version
                       or event['n'] != self.view.step for event in self.view.events.values())):
            raise methods.CausalContractError('Every target needs exactly one first and corrected prediction')
        if self.method == 'previous_ids' and any(not event.get('native_ids_captured')
                                                 for event in self.view.events.values()):
            raise methods.CausalContractError('Native target IDs are incomplete')
        if self.view.step >= self.view.capacity:
            raise methods.CausalContractError('Online history capacity exceeded')
        # Exactly the A raw-history shape and one detach/CPU copy per branch.
        # Keep all raw history. Online query-key projection is unnecessary for
        # these methods, so no shared/private query key is otherwise written.
        completed = {key: value.detach().to('cpu', copy=True)
                     for key, value in self.view.current.items()}
        self.view.completed.append(completed)
        self.view.version += 1
        self.view.step = None
        self.view.current = {}
        self.view.events = {}
