"""Official HQQ, actual packed INT4/INT2 CPU masters and GPU residents."""
from pathlib import Path
import sys

VENDOR=Path('/opt/moe/project/vendor/fate_paper_hqq')


def quantizer():
    for p in (VENDOR/'hqq-0.2.8.post1',VENDOR/'dependencies'):
        if str(p) not in sys.path:sys.path.insert(0,str(p))
    from hqq.core.quantize import Quantizer
    return Quantizer


def pack_matrix(weight,bits,*,device='cuda:0'):
    import torch
    Q=quantizer()
    with torch.inference_mode():
        q,meta=Q.quantize(weight.to(device),nbits=bits,group_size=64 if bits==4 else 32,
            optimize=True,axis=0,compute_dtype=torch.bfloat16,device=device)
        # Standard HQQ placement casts floating quantization metadata to compute dtype.
        scale=meta['scale'].to(torch.bfloat16).contiguous();zero=meta['zero'].to(torch.bfloat16).contiguous()
        values=(q.contiguous().view(torch.uint8).reshape(-1),scale.view(torch.uint8).reshape(-1),zero.view(torch.uint8).reshape(-1))
        sizes=[v.numel() for v in values]
        packed=torch.cat(values).cpu()
        spec=dict(shape=list(weight.shape),qshape=list(q.shape),sshape=list(scale.shape),sizes=sizes,bits=bits,
                  group_size=meta['group_size'],axis=0)
        return packed,spec


def unpack_matrix(payload,spec):
    import torch
    a,b,c=spec['sizes'];q=payload[:a].reshape(spec['qshape'])
    scale=payload[a:a+b].view(torch.bfloat16).reshape(spec['sshape'])
    zero=payload[a+b:a+b+c].view(torch.bfloat16).reshape(spec['sshape'])
    meta=dict(nbits=spec['bits'],group_size=spec['group_size'],shape=spec['shape'],axis=0,
        packing='4bit_u8' if spec['bits']==4 else '2bit_u8',view_as_float=False,compute_dtype=torch.bfloat16,
        scale=scale,zero=zero)
    return quantizer().dequantize(q,meta)


class Masters:
    """One packed CPU INT2 and INT4 master; no quantized files or BF16 duplicates."""
    def __init__(self):self.layers={};self.specs={};self.matrix_errors=[]

    def build(self,model,layout,guard,emit):
        import torch,time,hashlib
        started=time.perf_counter();self.hashes={}
        for l in range(1,27):
            guard();parts=layout['experts'][l]
            for bits in (4,2):
                store=None
                for e in range(64):
                    gu,d=parts['gate_up_proj'][e],parts['down_proj'][e]
                    matrices=(*gu.chunk(2,dim=0),d);packed=[];specs=[]
                    for j,w in enumerate(matrices):
                        raw,spec=pack_matrix(w,bits);packed.append(raw);specs.append(spec)
                        if e==0:
                            reconstructed=unpack_matrix(raw,spec).float();base=w.float()
                            self.matrix_errors.append(dict(layer=l,bits=bits,part=j,
                                relative_l2=float((reconstructed-base).norm()/base.norm()),finite=bool(torch.isfinite(reconstructed).all())))
                    raw=torch.cat(packed)
                    if store is None:
                        store=torch.empty((64,raw.numel()),dtype=torch.uint8,pin_memory=True)
                        self.specs[bits]=specs
                    store[e].copy_(raw)
                self.layers[l,bits]=store
                self.hashes[f'{l}:{bits}']=hashlib.sha256(memoryview(store.numpy())).hexdigest()
            emit(dict(stage='quantize',layer=l,layers=26,wall_s=time.perf_counter()-started))
        self.bytes=sum(x.numel() for x in self.layers.values())
        self.per_expert={b:self.layers[1,b].shape[1] for b in (2,4)}
        return dict(seconds=time.perf_counter()-started,pinned_bytes=self.bytes,hashes=self.hashes,
                    per_expert_bytes=self.per_expert,errors=self.matrix_errors)

    def decode(self,payload,bits):
        offset=0;out=[]
        for spec in self.specs[bits]:
            size=sum(spec['sizes']);out.append(unpack_matrix(payload[offset:offset+size],spec));offset+=size
        return out

    def source(self,key):
        l,encoded=key;bits=2 if encoded>=64 else 4;e=encoded%64
        return self.layers[l,bits][e]
