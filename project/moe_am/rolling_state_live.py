"""Rolling scheduler with cached residual rebuilds behind a closed Gate."""
from dataclasses import dataclass

from .rolling_state import MatchJob,Prediction,RollingState as BaseRollingState,value_identity


@dataclass(frozen=True)
class RebuildJob(MatchJob):
    """Recompose from an existing pair; never launch a new Gate prediction."""


class RollingState(BaseRollingState):
    def next_job(self):
        if self.inflight is not None:raise RuntimeError('A prediction is still in flight')
        for target in range(2,self.final_layer+1):
            z,a,m=self._query(target)
            if z is None or a is None or m is None:continue
            old=self.predictions.get(target) or self.cache.get(target)
            identity=(value_identity(a),value_identity(m),self.cutoff)
            true_a=self.real.get(('a',target));true_m=self.real.get(('m',target-1))
            signature=(value_identity(z),identity,value_identity(true_a),value_identity(true_m))
            if (target in self.predictions and old is not None and
                    getattr(old.pair,'signature',None)==signature):continue
            cached=old.pair if old is not None and old.query_identity==identity else None
            if target in self.closed:
                if target in self.anchor:continue  # Actual residual already supersedes this rebuild.
                # Only rebuild using an already matched, usable pair. No new
                # search/Gate invocation is permitted after native Gate entry.
                if cached is None or getattr(cached,'reason',None)==5:continue
                cls=RebuildJob
            else:cls=MatchJob
            job=cls(self.token,target,self.version,self.cutoff,z,a,m,true_a,true_m,cached)
            self.inflight=(job,signature);return job
        return None

    def finish(self,job,*,state,attention,moe,pair,ids):
        if not isinstance(job,RebuildJob):
            return super().finish(job,state=state,attention=attention,moe=moe,pair=pair,ids=ids)
        if self.inflight is None or self.inflight[0] is not job:
            raise ValueError('Completion does not match the current rebuild')
        _,signature=self.inflight;self.inflight=None
        if job.version!=self.version:return False
        if tuple(ids) or getattr(pair,'signature',None)!=signature:
            raise ValueError('Rebuild must not produce an expert prediction')
        self.predictions[job.target]=Prediction(self.token,job.target,job.version,
            state,attention,moe,pair,(),
            (value_identity(job.query_a),value_identity(job.query_m),job.cutoff))
        self.cache.pop(job.target,None)
        return True


class SingleStageState(BaseRollingState):
    """Audit mode: one true-anchor E0 query, no updates or lookahead."""
    def reveal(self,kind,layer,value,ready):
        if (kind not in ('a','m','z') or type(layer) is not int or not 0<=layer<=26
                or value is None or ready is None or not ready.query() or (kind,layer) in self.real):
            raise ValueError('Invalid actual branch')
        if kind=='z' and (('a',layer) not in self.real or (layer>0 and ('m',layer-1) not in self.real)):
            raise ValueError('Actual anchor requires both preceding branches')
        self.real[(kind,layer)]=value
        if kind=='z':self.anchor[layer]=value
        self.version+=1

    def next_job(self):
        if self.inflight is not None:raise RuntimeError('A prediction is still in flight')
        if not self.anchor:return None
        source=max(self.anchor);target=source+1
        if target<2 or target>self.final_layer or target in self.closed or target in self.predictions:
            return None
        a=self.real.get(('a',source));m=self.real.get(('m',source-1));z=self.anchor[source]
        if a is None or m is None:return None
        job=MatchJob(self.token,target,self.version,self.cutoff,z,a,m,None,None,None)
        self.inflight=(job,(value_identity(z),(value_identity(a),value_identity(m),self.cutoff),
                            value_identity(None),value_identity(None)))
        return job
