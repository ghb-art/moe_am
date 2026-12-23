"""Independent Graph stage experiment: same stream, one existing Triton kernel.

No changes to the frozen Graph, routing, causal schedule, or original slots.
The two modes share the same arena and differ only at the original stage point.
"""
from __future__ import annotations
from .local_single_graph import SingleLayerGraph


class FusedStageGraph(SingleLayerGraph):
    def stage(self):
        def run():
            from .local_single_fused_stage import stage_into_existing_slot
            self.schedule.stage();u=self.schedule.step
            a=self.current[('a',self.layer)];m=self.current[('ffn',self.layer-1)]
            q=self.out['query_keys'];valid=self.out['query_valid'];torch=self.torch
            if (type(u) is not int or not 0<=u<self.schedule.capacity or
                    q.shape!=(2,self.index.expert_count) or q.dtype!=torch.float32 or
                    valid.shape!=(2,) or valid.dtype!=torch.bool or
                    a.shape!=(self.index.hidden,) or m.shape!=(self.index.hidden,) or
                    a.dtype!=torch.bfloat16 or m.dtype!=torch.bfloat16 or
                    any(x.device!=self.index.device for x in (q,valid,a,m))):
                raise ValueError('Fused stage requires the original device slot and native shapes')
            with torch.cuda.stream(self.stream):
                stage_into_existing_slot(self.online,u,q,valid,a,m)
        return self._checked(run)


class SwitchFusedStageGraph(FusedStageGraph):
    mode='original'
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.stage_counts={'original':0,'fused':0}
    def stage(self):
        if self.mode=='original':result=SingleLayerGraph.stage(self)
        elif self.mode=='fused':result=super().stage()
        else:raise RuntimeError('Unknown graph stage mode')
        self.stage_counts[self.mode]+=1
        return result
