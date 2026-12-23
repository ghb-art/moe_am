"""Two real-layer lookahead including source0, without intermediate Gate calls."""
from .cpu_twoahead_core import TwoAheadCpuRequest


def first_hop(request,z):
    """Native first-layer matching, BF16 composition; no layer1 Top6 needed."""
    if request.predicted or not {'a0','e'}<=request.current.keys():
        raise ValueError('Source0 needs real a0/e once')
    import torch
    match=request.native.match(1,request.current['a0'],request.current['e'],request.step)
    reason=next(('zero_query' if match.zero[i] else 'nonfinite_query'
                 for i in (0,1) if not match.valid[i]),None)
    best=None
    if reason is None:
        for name,winner in zip(('offline','online'),match.winners):
            if winner.index<0:continue
            coord=(request.history.base.coordinates[winner.index] if name=='offline'
                   else (request.ref['id'],winner.index))
            row=float(winner.score),coord,name
            if best is None or row[0]>best[0] or (row[0]==best[0] and row[1]<best[1]):best=row
    raw=int(request.allowed.sum())+max(0,request.step-1)
    if reason is None and best is None:reason='no_history' if not raw else 'no_valid_candidate'
    m=a=None;candidate=None;state=z
    if best is not None:
        rid,u=best[1];candidate=dict(request_id=rid,decode_step=u)
        if best[2]=='offline':
            r=request.history.base.records[rid];m,a=r['ffn'][u,0],r['a'][u,1]
        else:m,a=request.completed[u]['m0'],request.completed[u]['a1']
        state=(z+m)+a
        if not bool(torch.isfinite(state).all()):
            state=z;reason='nonfinite_composed_state';candidate=None;best=None;m=a=None
    if request.step>=1:
        for name,i in (('a',0),('old',1)):
            request.online[name][0][request.step]=match.keys.numpy()[i]
            request.online[name][1][request.step]=match.valid[i]
            request.online[name][2][request.step]=match.zero[i]
    request.predicted=True
    return dict(state=state,candidate=candidate,fallback_reason=reason,raw_candidates=raw,
        valid_candidates=match.valid_candidates,score=None if best is None else best[0]),m,a


class ResidentHistory:
    def __init__(self,base,first):self.base,self.first=base,first
    def for_request(self,record,**kwargs):return ResidentRequest(self,record,**kwargs)


class ResidentRequest:
    def __init__(self,history,record,*,audit=False):
        self.inner=TwoAheadCpuRequest(history.base,record,audit=audit)
        self.first_layer=history.first.for_request(record)
        self.next_packet=None;self.audit=audit
    @property
    def bank(self):return self.inner.bank
    @property
    def ref(self):return self.inner.ref
    def begin_token(self,step):
        self.inner.begin_token(step);self.first_layer.begin_token(step);self.next_packet=1
    def reveal(self,branch,layer,value):
        if (branch,layer) in (('e',0),('a',0)):
            self.first_layer.reveal('e' if branch=='e' else 'a0',value);return
        self.inner.reveal(branch,layer,value)
        if branch in ('m','ffn') and layer==0:self.first_layer.reveal('m0',value)
        if branch=='a' and layer==1:self.first_layer.reveal('a1',value)
    def advance(self,packet,z):
        if packet!=self.next_packet or not 1<=packet<=26:raise ValueError('Missing causal source packet')
        self.next_packet+=1
        if packet==1:
            middle,m,a=first_hop(self.first_layer,z)
        else:
            if packet==26:
                matched=self.inner.native.match(packet,self.inner.current['a',25],self.inner.current['ffn',24],self.inner.step)
                self.inner._publish_real_keys(packet,matched);return None
            middle,m,a=self.inner.match_pair(packet,z,self.inner.current['a',packet-1],
                self.inner.current['ffn',packet-2],route=False,publish_real=True)
        target=packet+1
        if m is None or a is None:
            state,ids,_=self.inner.native.route(target,middle['state'],middle['state'],middle['state'],False)
            result=dict(state=state,ids=ids.tolist(),candidate=None,
                fallback_reason='first_hop_'+str(middle['fallback_reason']),
                raw_candidates=middle['raw_candidates'],valid_candidates=0,score=None)
        else:
            result,_,_=self.inner.match_pair(target,middle['state'],a,m,route=True)
        result.update(target_layer=target,source_layer=packet-1,distance=2,
            intermediate_candidate=middle['candidate'],intermediate_fallback_reason=middle['fallback_reason'])
        if self.audit:result['intermediate_state']=middle['state']
        return result
    def maintain(self,packet):
        """Accuracy-only: publish true query keys without forecasting another layer."""
        if packet!=self.next_packet or not 2<=packet<=26:raise ValueError('Out-of-order real maintenance')
        self.next_packet+=1
        matched=self.inner.native.match(packet,self.inner.current['a',packet-1],
            self.inner.current['ffn',packet-2],self.inner.step)
        self.inner._publish_real_keys(packet,matched)
    def finish_token(self):
        if self.next_packet!=27:raise ValueError('Incomplete real history')
        self.first_layer.finish_token();self.inner.commit_token();self.next_packet=None
    def end_request(self):return self.inner.end_request()
