"""Shared fixed-history metadata for window and state mechanisms."""
from .common import check_lease
from .mechanism_window_index import WindowCoordinates


class FeatureBank:
    """Build compact decode-zero keys and state IDs, never copy windows.

    The supplied index is the original M1 GPU index. Its existing keys and
    values remain authoritative; this object verifies rather than replaces
    them. Anchor coordinates must already be sorted for deterministic ties.
    """
    def __init__(self,records,index,gate,anchors,*,need_first,need_states,lease):
        import torch
        from .history_evaluation import _normalized_projected
        records=sorted(records,key=lambda x:x['id'])
        self.coordinates=WindowCoordinates(index.coordinates)
        if tuple(r['id'] for r in records)!=self.coordinates.request_ids:
            raise ValueError('Record and coordinate request order differs')
        self.first={};self.first_valid={};self.states={};self.first_states={}
        self.need_first=need_first;self.need_states=need_states
        if need_states and (anchors.shape!=(25,32,2,index.expert_count) or not bool(torch.isfinite(anchors).all())):
            raise ValueError('Reference state geometry invalid')
        with torch.inference_mode():
            for l in range(2,27):
                check_lease(lease);rows=index.layers[l]
                if need_first:
                    arrays=[];masks=[];offsets=[];first=[];offset=0
                    for record in records:
                        n=len(record['a']);offsets.extend(range(offset+1,offset+n));first.append(offset);offset+=n
                    for branch,source,existing in (('a',l-1,rows.attention_key),('ffn',l-2,rows.old_moe_key)):
                        x=torch.cat([r[branch][:,source] for r in records],dim=0)
                        values,valid,_=_normalized_projected(gate,l,x,index.expert_count)
                        # Full historical geometry stays exactly the M1 one.
                        if not torch.equal(torch.as_tensor(values[offsets],device=index.device),existing):
                            raise ValueError('Offline M1 key reconstruction changed at layer '+str(l))
                        arrays.append(torch.as_tensor(values[first],device=index.device))
                        masks.append(torch.as_tensor(valid[first],device=index.device))
                    self.first[l]=torch.stack(arrays,dim=1).contiguous()
                    self.first_valid[l]=masks[0]&masks[1]
                if need_states:
                    anchor=anchors[l-2].to(index.device)
                    scores=.5*((rows.attention_key@anchor[:,0,:].T)+(rows.old_moe_key@anchor[:,1,:].T))
                    valid=rows.attention_valid&rows.old_moe_valid&torch.isfinite(scores).all(dim=1)
                    states=torch.argmax(scores,dim=1).to(torch.int16)
                    self.states[l]=torch.where(valid,states,-1).cpu().tolist()
                    if need_first:
                        q=self.first[l]
                        scores0=.5*((q[:,0,:]@anchor[:,0,:].T)+(q[:,1,:]@anchor[:,1,:].T))
                        valid0=self.first_valid[l]&torch.isfinite(scores0).all(dim=1)
                        s0=torch.argmax(scores0,dim=1).to(torch.int16)
                        self.first_states[l]=torch.where(valid0,s0,-1).cpu().tolist()
