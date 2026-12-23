"""Bind the two checkpoints to GGML CPU weights and DALI's fused Marlin GPU pools."""
from ctypes import CDLL, c_int64, c_void_p
from pathlib import Path
from types import SimpleNamespace
from .common import sha_file
from .wc_dali_build import GGML_SHA

# GGML type, block length, encoded bytes. q4_K_M selects a type per matrix.
TRAITS = {'q4_K': (12,256,144), 'q6_K': (14,256,210), 'q5_0': (6,32,22), 'q8_0': (8,32,34)}
GEOMETRY = {
    'deepseek': (26,64,1408,6,4),
    'qwen': (40,256,512,8,8),
}


def kinds(family, physical_layer):
    if family=='qwen' and 0 <= physical_layer < 40:
        return ('q8_0',)*3
    if family!='deepseek' or not 1 <= physical_layer <= 26:
        raise ValueError('Unexpected DALI layer')
    # llama_tensor_get_type: 1408 columns are not divisible by 256. The
    # Q4_K_M down projection therefore falls back from Q6_K or Q4_K.
    more = more_bits(physical_layer)
    return 'q4_K','q4_K','q8_0' if more else 'q5_0'


def more_bits(i, n=27):
    return i < n//8 or i >= 7*n//8 or (i-n//8)%3 == 2


def backbone_kind(name, shape):
    if len(shape) == 1 or name.endswith('.ffn_gate_inp.weight'):
        return None
    if len(shape) != 2 or shape[1] % 32:
        raise ValueError(f'Unexpected GGML backbone matrix {name} {shape}')
    high = name == 'output.weight' or ('.ffn_down' in name and more_bits(int(name.split('.')[1])))
    if shape[1] % 256:
        return 'q8_0' if high else 'q5_0'
    return 'q6_K' if high else 'q4_K'


def deepseek_backbone(model_path, codec, guard):
    from ktransformers.util.custom_gguf import translate_name_to_gguf
    from safetensors import safe_open
    import torch
    from .common import read_json

    files = read_json(model_path/'model.safetensors.index.json')['weight_map']
    keys = {translate_name_to_gguf(k): k for k in files if '.mlp.experts.' not in k}
    if len(keys) != 299:
        raise ValueError('DeepSeek non-routed checkpoint geometry changed')
    seen = {}

    def read(loader, name, device='cpu', target_dtype=None):
        # The old GGUF provides the loader's tensor names/shapes only. Always
        # quantize from the source checkpoint to avoid chaining quantizers.
        guard()
        key = keys[name]
        with safe_open(str(model_path/files[key]), framework='pt', device='cpu') as f:
            value = f.get_tensor(key)
            if list(value.shape) != list(loader.tensor_info[name]['shape'][::-1]):
                raise ValueError('DeepSeek weight shape changed: ' + name)
            kind = backbone_kind(name, value.shape)
            seen[name] = kind or 'unquantized'
            dtype = target_dtype or torch.get_default_dtype()
            if kind is None:
                return value.to(device=device, dtype=dtype)
            out = torch.empty_like(value, device=device, dtype=dtype)
            for start in range(0, len(value), 2048):
                chunk = value[start:start+2048]
                out[start:start+2048].copy_(codec.decode(codec.encode(chunk, kind), kind).view_as(chunk))
            return out

    return read, seen


def expert_bytes(family):
    _,_,inter,_,bits=GEOMETRY[family]
    elements=3*inter*2048
    return elements*bits//8 + (elements//64)*2


def slots(family, available):
    """Target the paper's 50% residency within the actual remaining card budget."""
    layers,n,*_=GEOMETRY[family]
    count=min(n//2, available//(layers*expert_bytes(family)))
    if count<1:
        raise MemoryError('Insufficient GPU headroom for one slot per layer')
    return count


class Codec:
    def __init__(self, lib=Path('/dali/llama-shared/libllama.so')):
        if sha_file(lib)!=GGML_SHA:
            raise ValueError('GGML library differs from the approved build')
        self.lib=CDLL(str(lib))
        # ggml uses a 65536-entry FP16 decode table even for integer blocks.
        self.lib.llama_backend_init.argtypes=[]
        self.lib.llama_backend_init.restype=None
        self.lib.llama_backend_init()
        for kind in TRAITS:
            for prefix, suffix in (('quantize_row_', '_reference'),('dequantize_row_', '')):
                fn=getattr(self.lib,prefix+kind+suffix)
                fn.argtypes=[c_void_p,c_void_p,c_int64]
                fn.restype=None

    def encode(self, x, kind):
        import torch
        _,block,size=TRAITS[kind]
        if x.ndim!=2 or not x.numel() or x.shape[1]%block:
            raise ValueError('Unaligned GGML projection')
        source=x.detach().to(device='cpu',dtype=torch.float32).contiguous()
        raw=torch.empty(source.numel()//block*size,device='cpu',dtype=torch.uint8)
        getattr(self.lib,'quantize_row_'+kind+'_reference')(source.data_ptr(),raw.data_ptr(),source.numel())
        return raw

    def decode(self, raw, kind):
        import torch
        _,block,size=TRAITS[kind]
        if (raw.device.type!='cpu' or not raw.is_contiguous() or raw.dtype!=torch.uint8
                or raw.ndim!=1 or not raw.numel() or raw.numel()%size):
            raise ValueError('Invalid GGML byte range')
        x=torch.empty(raw.numel()//size*block,dtype=torch.float32,device='cpu')
        getattr(self.lib,'dequantize_row_'+kind)(raw.data_ptr(),x.data_ptr(),x.numel())
        return x


class LayerWeights:
    """One layer at a time. CPUInfer and Marlin repacking consume the same GGML bytes."""
    def __init__(self, codec, family, physical_layer, projections, guard):
        import torch
        _,n,inter,_,_=GEOMETRY[family]
        self.key=f'blk.{physical_layer}'
        self.codec=codec
        self.kinds=kinds(family,physical_layer)
        self.names=[self.key+'.ffn_'+p+'_exps.weight' for p in ('gate','up','down')]
        self.tensor_info={name:dict(ggml_type=TRAITS[t][0]) for name,t in zip(self.names,self.kinds)}
        self.data=[]
        for kind in self.kinds:
            _,block,size=TRAITS[kind]
            self.data.append(torch.empty((n,2048*inter//block*size),device='cpu',dtype=torch.uint8))
        for i in range(n):
            if i%4==0:
                guard()
            for target,x,kind,shape in zip(self.data, projections(i), self.kinds,
                    ((inter,2048),(inter,2048),(2048,inter)), strict=True):
                if tuple(x.shape)!=shape:
                    raise ValueError('DALI expert projection shape mismatch')
                target[i].copy_(codec.encode(x,kind))

    def load_expert_tensor(self,name,data,expert_id,elements_per_expert,device,target_dtype):
        idx=self.names.index(name)
        if data is not self.data[idx]:
            raise ValueError('DALI projection misbinding')
        x=self.codec.decode(data[expert_id],self.kinds[idx])
        if x.numel()!=elements_per_expert:
            raise ValueError('GGML expert size mismatch')
        return x.to(dtype=target_dtype,device=device)

    def cpu(self, release, k, inter):
        config=release.MOEConfig(len(self.data[0]), k, 2048, inter, 64, 4, 1024,
                                 *(w.data_ptr() for w in self.data),*(TRAITS[t][0] for t in self.kinds),30)
        return release.MOE(config)


def deepseek_layers(model_path):
    """Open original BF16 weights by expert without materializing another copy of the model."""
    from contextlib import ExitStack
    from safetensors import safe_open
    from .common import read_json
    index=read_json(model_path/'model.safetensors.index.json')['weight_map']
    with ExitStack() as stack:
        files={file:stack.enter_context(safe_open(str(model_path/file),framework='pt',device='cpu'))
               for file in set(index.values())}
        for physical in range(1,27):
            def get(i, layer=physical):
                keys=[f'model.layers.{layer}.mlp.experts.{i}.{p}_proj.weight' for p in ('gate','up','down')]
                return tuple(files[index[key]].get_tensor(key) for key in keys)
            yield physical,get


def qwen_layers(modules):
    for layer,(_,_,block,_) in modules.items():
        def get(i, owner=block):
            gate,up=owner.experts.gate_up_proj[i].detach().chunk(2,dim=0)
            return gate,up,owner.experts.down_proj[i].detach()
        yield layer,get
        del block.experts


def banks(torch, modules, release, guard):
    # The model hook uses identity only. Keep the checkpoint in its file mapping
    # until each layer has been encoded, avoiding a second 60 GiB BF16 copy.
    return tuple(SimpleNamespace(block=block) for _,_,block,_ in modules.values())
