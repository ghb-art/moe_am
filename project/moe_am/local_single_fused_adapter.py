"""One-shot native-Gate adapter for experimental fused local retrieval.

Offline device storage and per-request online history are shared with
DeviceHistory. No future tensor is read and no target is predicted twice.
This is not a claim of bitwise agreement with the CPU or Torch device backend.
"""
from __future__ import annotations

from .local_single_adapter import DeviceHistory, DeviceRequest
from .local_single_fused import match_raw


class FusedHistory(DeviceHistory):
    def __init__(self, *args, backend='triton', **kwargs):
        if backend not in ('triton', 'torch', 'auto'):
            raise ValueError('Unknown fused backend')
        self.backend = backend
        super().__init__(*args, **kwargs)

    def for_request(self, record, *, audit=False):
        return FusedRequest(self, record, audit=audit)

    def memory_manifest(self):
        result = super().memory_manifest()
        result['fused_backend_requested'] = self.backend
        result['compiler_cache_and_workspace_excluded'] = True
        return result


class FusedRequest(DeviceRequest):
    def first_device(self, layer, z):
        """Submit matching and native routing; return device-resident result.

        Caller owns stream/event dependencies and must retain all input/output
        tensors until operations complete. This does not deliver CPU IDs.
        """
        import torch
        inner, history = self.inner, self.bank
        required = (('a',layer-1),('ffn',layer-2))
        if (self.step is None or layer not in history.layers or any(k not in self.current for k in required)
                or inner._active_step != self.step or layer in inner._predicted_layers):
            raise ValueError('Expected one causal first prediction after required real branches')
        z = z.detach().reshape(-1)
        if z.shape != (history.index.hidden,) or z.dtype != torch.bfloat16 or z.device != history.index.device:
            raise ValueError('Prediction residual must be the original device BF16 vector')
        norm, gate = history.gate.layers[layer]
        projection, matched = match_raw(history.index.layers[layer], inner.online[layer],
            inner.allowed, inner.offline_rank, inner.online_rank, inner.completed,
            inner.allowed_count, self.current[required[0]], self.current[required[1]],
            norm.weight, gate.weight, backend=history.backend)
        if history.backend == 'triton' and (projection.backend != 'triton' or matched.backend != 'triton'):
            raise RuntimeError('Explicit Triton request unexpectedly fell back')
        inner._predicted_layers.add(layer)
        inner._query_cache[layer] = (matched.query_keys,matched.query_valid,matched.query_zero)

        # Match indices stay on device.  Safe dummy row zero is selected when
        # there is no candidate; the actual fallback state is still z.
        offline, online = history.index.layers[layer], inner.online[layer]
        on_pos = torch.where(matched.area == 1, matched.index, 0).reshape(1)
        on_a = online.attention_value.index_select(0,on_pos).squeeze(0)
        on_m = online.moe_value.index_select(0,on_pos).squeeze(0)
        if history.index.coordinates:
            off_pos = torch.where(matched.area == 0, matched.index, 0).reshape(1)
            off_a = offline.attention_value.index_select(0,off_pos).squeeze(0)
            off_m = offline.moe_value.index_select(0,off_pos).squeeze(0)
            a = torch.where(matched.area == 0,off_a,on_a)
            m = torch.where(matched.area == 0,off_m,on_m)
        else:
            a,m = on_a,on_m
        proposal = (z+m)+a
        reason = torch.where((matched.reason == 0) & ~torch.isfinite(proposal).all(),5,matched.reason)
        state = torch.where(reason == 0,proposal,z)
        area = torch.where(reason == 0,matched.area,-1)
        index = torch.where(reason == 0,matched.index,-1)
        ids_device = history.gate.native_details(layer,state)[2].detach().reshape(-1)
        return {'ids_device':ids_device,'state':state,'area':area,'index':index,
                'reason':reason,'match':matched,'projection':projection,
                'raw_candidates':inner.allowed_count+max(0,inner.completed-1)}

    def first(self, layer, z, **kwargs):
        if kwargs:
            raise ValueError('Only the E0 query is accepted')
        value = self.first_device(layer,z)
        # Consumer contract: ID is not ready until the CPU has received it.
        ids = value['ids_device'].cpu().tolist()
        result = {'ids':ids,'state':value['state'],'candidate':None,'fallback_reason':None,
                  'raw_candidates':value['raw_candidates'],'valid_candidates':None,
                  'score':None,'profile':None,'mode':'local_fused','trigger':'E0',
                  'projection_backend':value['projection'].backend,
                  'match_backend':value['match'].backend}
        if self.audit:
            # Diagnostic reference only: ordinary timing/consumers never copy
            # or format this tensor, and it remains on the model device.
            result['projected_query'] = value['projection'].scores
            result['match_temporary_bytes'] = value['match'].temporary_bytes
            result['projection_temporary_bytes'] = value['projection'].temporary_bytes
            area,index,reason,count=(int(x.item()) for x in
                (value['area'],value['index'],value['reason'],value['match'].valid_candidates))
            reasons={0:None,1:'zero_query',2:'nonfinite_query',3:'no_history',
                     4:'no_valid_candidate',5:'nonfinite_composed_state'}
            if area == 0:
                rid,u = self.bank.index.coordinates[index]
                result['candidate']={'request_id':rid,'decode_step':u}
            elif area == 1:
                result['candidate']={'request_id':self.inner.request_id,'decode_step':index}
            result['fallback_reason']=reasons[reason]
            result['valid_candidates']=count
            result['score']=float(value['match'].score.item()) if reason == 0 else None
        return result
