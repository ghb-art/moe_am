"""Native LocalFirst observer with a fixed target-layer prediction mask.

All arms reveal/commit the same native a[1..26] and m[0..25] required by
Local history, and target-layer native Gate IDs for physical layers 2--26.
Only configured targets invoke prediction.
Gate frequency updates stay delayed until the whole token has completed,
including for disabled target layers. The zero-target arm retains full
history maintenance and is not a minimum-overhead demand-only baseline.
"""
from .deepseek_13gb_local_prefetch import LocalFirstPrefetch


class SelectedLayerLocalFirst(LocalFirstPrefetch):
    def __init__(self,predictor,cache,*,layers,observe=lambda:None,check_prediction=None):
        values=tuple(layers)
        if (len(set(values))!=len(values) or any(type(x) is not int or not 2<=x<=26 for x in values)):
            raise ValueError('Invalid selected target layers')
        if predictor is None:raise ValueError('All arms commit complete LocalRequest history')
        super().__init__(predictor,cache,limit=1,observe=observe,check_prediction=check_prediction)
        self.selected=frozenset(values);self.triggered=set();self.completed_native=None

    def begin_decode(self,step):
        super().begin_decode(step);self.triggered=set();self.completed_native=None

    def first(self,target,z):
        if self.step is None:return None
        self._owner()
        if target not in self.counts or target in self.triggered:raise ValueError('Duplicate or invalid target trigger')
        result=super().first(target,z) if target in self.selected else None
        self.triggered.add(target)
        return result

    def native_gate(self,layer,ids):
        if self.step is None or layer not in self.counts:return
        self._owner()
        if layer in self.pending or layer not in self.triggered:raise ValueError('Duplicate Gate or missing E0')
        ids=self._ids(ids)
        if layer in self.selected:
            if layer not in self.events:raise ValueError('Selected native Gate ran before prediction')
            self.events[layer]['native_ids']=ids
            self.events[layer]['predicted_overlap']=len(set(ids)&set(self.events[layer]['predicted_ids']))
        self.pending[layer]=ids

    def finish_decode(self):
        self._owner();expected=set(self.counts)
        if (self.step is None or self.triggered!=expected or set(self.pending)!=expected
                or set(self.events)!=self.selected):
            raise RuntimeError('Incomplete native Gates, target triggers or selected predictions')
        self.predictor.finish_token()
        self.completed_native={layer:list(ids) for layer,ids in self.pending.items()}
        for layer,experts in self.pending.items():
            for expert in experts:self.counts[layer][expert]+=1
        result=[self.events[layer] for layer in sorted(self.events)]
        self.step=None;self.pending={};self.events={};self.triggered=set();self.next_step+=1
        return result
