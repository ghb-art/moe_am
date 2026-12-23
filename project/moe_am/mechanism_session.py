"""Causal per-request backend for replaceable continuous-output mechanisms.

This is new implementation and is not yet a validated experimental result.
The evaluator is responsible for revealing real value pairs only after all
target predictions for a Token have been sealed.
"""
from .mechanism_core import Publication,finite_pair_or_zero,state_for_query
from .mechanism_gpu import project_query
from .mechanism_strategies import predict as dispatch
from .mechanism_tables import CausalTables
from .mechanism_windows_gpu import WindowIndex

LAYERS=tuple(range(2,27))


class Session:
    def __init__(self,method,record,index,gate,features,anchors,anchor_coordinates,records):
        import torch
        self.torch=torch;self.method=method;self.record={'id':record['id'],'document_group':record['document_group']};self.index=index;self.gate=gate
        self.features=features;self.anchors=None if anchors is None else anchors.to(index.device);self.anchor_coordinates=anchor_coordinates
        self.rid=record['id'];self.group=record['document_group'];self.device=index.device
        # The current request's unrevealed trace is not held by the predictor.
        self.other={r['id']:r for r in records if r['id']!=self.rid and r['document_group']!=self.group}
        self.inner=index.for_request(self.rid,self.group,capacity=64) if method!='B0' else None
        self.window_index=WindowIndex(index.coordinates,index.device) if method in ('M2H2','M2H4') else None
        self.publication=Publication(LAYERS);self.step=None;self.query={};self.states={}
        self.online_values={};self.state_history={l:[] for l in LAYERS};self.tables={}
        if method in ('B1','M3','M4'):self._build_tables()

    def _loader(self,layer):
        def load(coord):
            rid,u=coord
            if rid==self.rid:return self.online_values[layer,u]
            r=self.other[rid]
            return r['ffn'][u,layer-1],r['a'][u,layer]
        return load

    def _state_at(self,layer,rid,step):
        if step<0:return None
        if step==0:
            i=self.features.coordinates.first_position[rid]
            value=self.features.first_states[layer][i]
        else:
            i=self.features.coordinates.endpoint_position.get((rid,step))
            if i is None:return None
            value=self.features.states[layer][i]
        return value if value>=0 else None

    def _build_tables(self):
        for layer in LAYERS:
            table=CausalTables(self._loader(layer),self.rid,self.group,mechanism=self.method)
            row=self.index.layers[layer]
            valid=(self.inner.allowed&row.attention_valid&row.old_moe_valid&row.attention_value_valid&row.moe_value_valid).cpu().tolist()
            for i,okay in enumerate(valid):
                if not okay:continue
                rid,u=self.index.coordinates[i];group=self.index.groups[i]
                if self.method=='B1':states=()
                elif self.method=='M3':states=(self.features.states[layer][i],)
                else:states=tuple(self._state_at(layer,rid,s) for s in range(max(0,u-3),u+1))
                table.add_offline((rid,u),group,states)
            self.tables[layer]=table

    def begin(self,step):
        self.publication.begin(step);self.step=step;self.query={};self.states={}

    def first(self,layer,z,a,m,*,diagnostic_permutation=None):
        if self.step is None or layer not in LAYERS:raise ValueError('Invalid prediction event')
        t=self.torch;z=z.reshape(-1);a=a.reshape(-1);m=m.reshape(-1)
        if any(x.device!=self.device or x.dtype!=t.bfloat16 for x in (z,a,m)):
            raise ValueError('Expected native device BF16 inputs')
        if self.method!='B0':
            norm,gate=self.gate.layers[layer]
            q,v,_=project_query(a,m,norm.weight,gate.weight)
            self.query[layer]=(q,v)
        event=_Event(self,layer,z,a,m)
        pair,meta=dispatch(self.method,event,diagnostic_permutation=diagnostic_permutation)
        mv,av=(x.to(device=self.device,dtype=t.bfloat16).reshape(-1) for x in pair)
        state,bad=finite_pair_or_zero(mv,av,z)
        if bad:
            mv=t.zeros_like(z);av=t.zeros_like(z)
            meta={**meta,'fallback':'nonfinite_state_B0'}
        ids=self.gate.native_details(layer,state)[2].detach().reshape(-1).cpu().tolist()
        if len(ids)!=6 or len(set(ids))!=6:raise ValueError('Expected CPU-ready unique Top6')
        self.publication.mark(layer)
        return {'ids':ids,'state':state,'m':mv,'a':av,'metadata':meta}

    def commit(self,real_pairs):
        """real_pairs[layer] is (GPU m, GPU a, CPU m, CPU a) after Token completion."""
        import torch
        from .local_single_fused_stage import stage_into_existing_slot
        if set(real_pairs)!=set(LAYERS):raise ValueError('Incomplete true branch publication')
        step=self.step
        # Seal all predictions before making this Token visible as history.
        self.publication.commit(step)
        if self.method!='B0':
            for layer in LAYERS:
                mg,ag,mc,ac=real_pairs[layer];q,v=self.query[layer]
                for x in (mg,ag):
                    if x.device!=self.device or x.dtype!=torch.bfloat16:raise ValueError('Invalid GPU value')
                for x in (mc,ac):
                    if x.device.type!='cpu' or x.dtype!=torch.bfloat16:raise ValueError('Invalid CPU value')
                stage_into_existing_slot(self.inner.online[layer],step,q,v,ag.reshape(-1),mg.reshape(-1))
                self.online_values[layer,step]=(mc,ac)
                state=self.states.get(layer)
                self.state_history[layer].append(state)
                if layer in self.tables:
                    good=bool(v.all()) and bool(torch.isfinite(mc).all()) and bool(torch.isfinite(ac).all())
                    self.tables[layer].commit((self.rid,step),self.group,self.state_history[layer],publication=self.publication,eligible=good)
            self.inner.completed+=1
        self.step=None;self.query={};self.states={}


class _Event:
    def __init__(self,session,layer,z,a,m):
        self.s=session;self.layer=layer;self.z=z;self.a=a;self.m=m

    def zero_pair(self):
        x=self.s.torch.zeros_like(self.z);return x,x

    def mean(self):return self.s.tables[self.layer].baseline.lookup(('*',))

    def state(self):
        s=self.s
        if self.layer not in s.states:
            q,_=s.query[self.layer];result=state_for_query(q,s.anchors[self.layer-2],s.anchor_coordinates[str(self.layer)])
            s.states[self.layer]=None if result is None else result[0]
        return tuple(s.state_history[self.layer]+[s.states[self.layer]])

    def conditional(self,method,state):
        table=self.s.tables[self.layer]
        if not state:return None,{'support':0}
        if method=='M3':return table.conditioned.lookup(state[-1:])
        return table.conditioned.longest(state)

    def value(self,coord):
        area,idx=coord
        row=self.s.index.layers[self.layer] if area=='offline' else self.s.inner.online[self.layer]
        return row.moe_value[idx],row.attention_value[idx]

    def window(self,size,*,permutation):
        s=self.s;t=s.torch
        if s.step<size-1:return None,{'reason':'short_current_window','valid_candidates':0}
        current=s.query[self.layer][0];online=s.inner.online[self.layer]
        q=[current]
        for age in range(1,size):
            q.append(t.stack((online.attention_key[s.step-age],online.old_moe_key[s.step-age])))
        result=s.window_index.select(t.stack(q),s.index.layers[self.layer],online,
            s.features.first[self.layer],s.features.first_valid[self.layer],s.inner.allowed,
            s.inner.offline_rank,s.inner.online_rank,s.inner.completed,permutation=permutation)
        coord=None if result['candidate'] is None else (result['area'],result['index'])
        return coord,result

    def m1(self):
        from .local_single_final_kernel import project_match_compose
        s=self.s;inner=s.inner;row=s.index.layers[self.layer];online=inner.online[self.layer]
        norm,gate=s.gate.layers[self.layer]
        _,out=project_match_compose(row,online,inner.allowed,inner.offline_rank,inner.online_rank,
            inner.completed,inner.allowed_count,self.a,self.m,norm.weight,gate.weight,self.z,backend='triton')
        area,index,reason=(int(x.item()) for x in (out.area,out.index,out.reason))
        if reason:return None,{'reason':reason}
        coord=('offline' if area==0 else 'online',index)
        return self.value(coord),{'candidate':coord,'valid_candidates':int(out.valid_candidates.item())}
