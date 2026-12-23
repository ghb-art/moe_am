"""Install the capacity screen's exact coarse rows and retrieval weight in a live WildChat worker."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch


def score_components(state, source, layer, qa, qm, wa, wm):
    """Same two FP32 SGEMVs and weighted component sum as the capacity study."""
    import numpy as np

    area = state.coarse if source == 'coarse' else state.fine
    work = state._work[source]
    np.dot(area['keys_a'][layer], qa, out=work['a'])
    np.dot(area['keys_m'][layer], qm, out=work['m'])
    np.multiply(wa, work['a'], out=work['score'])
    np.multiply(wm, work['m'], out=work['m'])
    np.add(work['score'], work['m'], out=work['score'])
    return work['score']


@contextmanager
def installed(bank_root, coarse, fine, attention_percent, guard):
    import numpy as np
    from . import capacity_grid_bank, history_bank_capacity, paper1600_model
    from .coarse1000_layer1_eval import INTERNAL_VALUES, TARGETS
    from .common import read_json
    from .fine_replacement_policy import ReplacementFineState
    from .paper1600_local import ScoredPredictor26
    from .prefetch_net_match import OptimizedFineState

    if coarse not in (128,256,384,512,640,768,896,1000,1024) or fine not in (16,32,64,96,128):
        raise ValueError('Unsupported locked bank size')
    root = Path(bank_root)
    locked = read_json(root/'weight_choice.json')
    if attention_percent != locked['attention_percent'] or attention_percent != 40:
        raise ValueError('Live retrieval must use the frozen 40:60 experiment')
    ranked = read_json(history_bank_capacity.previous.SELECTION)['representatives']
    wa, wm = np.float32(attention_percent/100), np.float32((100-attention_percent)/100)
    parent = paper1600_model.StreamHistory26

    class WeightedState(ReplacementFineState, OptimizedFineState):
        def _score_layer(self, source, layer, qa, qm):
            return score_components(self,source,layer,qa,qm,wa,wm)

    class LockedHistory(parent):
        def __init__(self, arrays, coordinates, context, *, lease=None, scored_module=None, bindings=None):
            # Only canonical rows of the selected bank enter the actor. The input is the verified parent.
            self.arrays, rows = capacity_grid_bank.prefix_bank(root, arrays, coordinates, ranked, coarse, guard=guard)
            self.coordinates = tuple(rows)
            if len(rows) != coarse or scored_module is None:
                raise ValueError('Incomplete coarse bank or missing scored CPU predictor')
            self.coarse_ids = frozenset(v['request_id'] for v in rows)
            self.context = context
            self.gate, self.module, self.provider = context
            self.lease, self.scored_module = lease, scored_module
            self.bindings = dict(bindings or {}, followup_capacity=[coarse, fine], attention_percent=attention_percent)
            self._request = None
            self.reset_stream()

        def reset_stream(self):
            if self._request is not None and not self._request.closed:
                raise RuntimeError('Cannot reset an active request stream')
            self.state = WeightedState(self.arrays,self.coordinates,capacity=fine,policy='lru',
                                       target_layers=TARGETS,value_layers=INTERNAL_VALUES,bindings=self.bindings)
            self.predictor = ScoredPredictor26(self.state,self.gate,self.module,self.provider,self.scored_module)
            self._request = None
            self.completed_requests = {}

    with patch.object(paper1600_model, 'StreamHistory26', LockedHistory):
        yield
