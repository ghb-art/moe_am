"""Same-owner LocalFirst observer with optional last-ranked miss admission."""
import time
from .deepseek_13gb_local_prefetch import LocalFirstPrefetch


def rank6_decision(ids,counts,resident,target,*,skip_rank6):
    if (not isinstance(ids,(tuple,list)) or len(ids)!=6 or len(set(ids))!=6
            or any(type(x) is not int or not 0<=x<64 for x in ids)
            or not isinstance(counts,(tuple,list)) or len(counts)!=64
            or any(type(x) is not int or x<0 for x in counts)
            or type(target) is not int or not 2<=target<=26 or type(skip_rank6) is not bool):
        raise ValueError('Invalid predicted experts, committed frequencies or admission policy')
    ranked=sorted(ids,key=lambda expert:(-counts[expert],expert))
    candidate=next((expert for expert in ranked if (target,expert) not in resident),None)
    selected_rank=None if candidate is None else ranked.index(candidate)+1
    skipped=bool(skip_rank6 and selected_rank==6)
    return ranked,candidate,selected_rank,skipped


class Rank6LocalFirst(LocalFirstPrefetch):
    """Original first trigger plus an explicit admission bit, no model changes."""
    def __init__(self,predictor,cache,*,skip_rank6,observe=lambda:None,check_prediction=None):
        if type(skip_rank6) is not bool:raise ValueError('Admission policy must be boolean')
        super().__init__(predictor,cache,limit=1,observe=observe,check_prediction=check_prediction)
        self.skip_rank6=skip_rank6

    def first(self,target,z):
        if self.step is None:return None
        self._owner()
        if target not in self.counts or target in self.events:raise ValueError('Unexpected or duplicate prediction layer')
        start=time.perf_counter_ns()
        result=self.predictor.first(target,z)
        if self.check_prediction is not None:self.check_prediction(self.step,target,'first',result)
        self.predictor.discard(target)
        ids=self._ids(result['ids']);predicted_ns=time.perf_counter_ns()
        ranked,candidate,selected_rank,skipped=rank6_decision(ids,self.counts[target],self.cache._by_key,target,
                                                               skip_rank6=self.skip_rank6)
        already=[x for x in ranked if (target,x) in self.cache._by_key]
        choices=[] if candidate is None or skipped else [candidate]
        actions=[]
        for expert in choices:
            self._owner();started=self.cache.prefetch((target,expert))
            actions.append({'expert':expert,'started':bool(started),
                            'status':'started_not_proven_complete' if started else 'skipped'})
        event={'step':self.step,'layer':target,'predicted_ids':ids,'candidate':result.get('candidate'),
            'fallback_reason':result.get('fallback_reason'),
            'prediction_origin':'direct_fallback' if result.get('fallback_reason') else 'local_history',
            'ranked_by_past_frequency':ranked,'chosen_nonresident':choices,
            'already_present_or_inflight':already,
            'pre_filter_missing_expert':candidate,'selected_rank':selected_rank,'rank6_skipped':skipped,
            'actions':actions,'prediction_cpu_ready_ns':predicted_ns-start,
            'prefetch_submission_ns':time.perf_counter_ns()-predicted_ns}
        self.events[target]=event
        return event
