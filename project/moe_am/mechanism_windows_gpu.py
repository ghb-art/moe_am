"""Exact full-scan short-window matching over the existing key arrays.

Only compact coordinate maps are persistent. Query windows and gathered
per-age working tensors are temporary and must be included in peak accounting.
"""
from .mechanism_core import indexed_window_best
from .mechanism_window_index import WindowCoordinates


class WindowIndex:
    def __init__(self,coordinates,device):
        import torch
        self.coordinates=WindowCoordinates(coordinates);self.device=device
        self.maps={}
        for age in range(4):
            plan=self.coordinates.plan(age)
            row=[p[1] if p and p[0]=='endpoint' else 0 for p in plan]
            first=[p[1] if p and p[0]=='first' else 0 for p in plan]
            is_first=[bool(p and p[0]=='first') for p in plan]
            valid=[p is not None for p in plan]
            self.maps[age]=(torch.tensor(row,device=device,dtype=torch.long),
                torch.tensor(first,device=device,dtype=torch.long),
                torch.tensor(is_first,device=device,dtype=torch.bool),
                torch.tensor(valid,device=device,dtype=torch.bool))

    def select(self,query,offline,online,first_keys,first_valid,allowed,offrank,onrank,completed,*,permutation=None):
        import torch
        n=len(self.coordinates.coordinates);capacity=online.attention_key.shape[0]
        length=query.shape[0]
        if length not in (1,2,4) or not 0<=completed<=capacity:raise ValueError('Window geometry')
        if first_keys.shape!=(len(self.coordinates.request_ids),2,offline.attention_key.shape[1]):
            raise ValueError('Decode-zero keys differ from coordinate index')
        online_steps=torch.arange(capacity,device=self.device)
        offvalid=(allowed & offline.attention_valid & offline.old_moe_valid & offline.attention_value_valid & offline.moe_value_valid)
        onvalid=((online_steps>=1)&(online_steps<completed)&online.attention_valid & online.old_moe_valid
                 & online.attention_value_valid & online.moe_value_valid)
        ranks=torch.cat((offrank,onrank));endpoint_valid=torch.cat((offvalid,onvalid))

        def gather(age):
            row,first,is_first,available=self.maps[age]
            a=offline.attention_key.index_select(0,row);m=offline.old_moe_key.index_select(0,row)
            k=torch.stack((a,m),dim=1)
            firstk=first_keys.index_select(0,first)
            k=torch.where(is_first[:,None,None],firstk,k)
            v=(offline.attention_valid & offline.old_moe_valid).index_select(0,row)
            v=torch.where(is_first,first_valid.index_select(0,first),v)&available
            previous=online_steps-age;safe=previous.clamp(min=0,max=capacity-1)
            onkeys=torch.stack((online.attention_key.index_select(0,safe),online.old_moe_key.index_select(0,safe)),dim=1)
            onkeyvalid=((previous>=0)&(previous<completed)&online.attention_valid.index_select(0,safe)
                        &online.old_moe_valid.index_select(0,safe))
            return torch.cat((k,onkeys),dim=0),torch.cat((v,onkeyvalid))
        result=indexed_window_best(query,ranks,endpoint_valid,gather,length,prefix_permutation=permutation)
        if result['candidate'] is not None:
            i=result['candidate'];result['area']='offline' if i<n else 'online';result['index']=i if i<n else i-n
        return result
