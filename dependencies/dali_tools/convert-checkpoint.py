"""Use the author's GGUF tensor mapping and bundled ggml Q4_0 quantizer."""
import ctypes
import os
from pathlib import Path
import sys

work = Path("/prep")
llama = work / "source/third_party/llama.cpp"
sys.path.insert(0, str(llama / "gguf-py"))

import gguf
from gguf.lazy import LazyNumpyTensor
import numpy as np

lib = ctypes.CDLL(str(work / "llama-shared/libllama.so"))
q4_0 = lib.quantize_row_q4_0_reference
q4_0.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
q4_0.restype = None
qtype = gguf.GGMLQuantizationType.Q4_0

def output_shape(shape):
    return gguf.quant_shape_to_byte_shape(shape, qtype)

def quantize_array(tensor):
    values = np.ascontiguousarray(tensor, dtype=np.float32)
    result = np.empty(output_shape(values.shape), dtype=np.uint8)
    q4_0(values.ctypes.data, result.ctypes.data, values.size)
    return result

quantize_lazy = LazyNumpyTensor._wrap_fn(quantize_array, meta_noop=(np.uint8, output_shape))

def quantize(tensor):
    if isinstance(tensor, LazyNumpyTensor):
        return quantize_lazy(tensor)
    return quantize_array(tensor)

gguf.quantize_q4_0 = quantize
converter = llama / "convert-hf-to-gguf.py"
code = converter.read_text()
marker = "                    elif self.ftype == gguf.LlamaFileType.MOSTLY_Q8_0 and gguf.can_quantize_to_q8_0(data):"
assert code.count(marker) == 1
code = code.replace(marker, """                    elif self.ftype == gguf.LlamaFileType.MOSTLY_Q4_0 and new_name.endswith('_exps.weight') and data.shape[-1] % 32 == 0:
                        data = gguf.quantize_q4_0(data)
                        data_qtype = gguf.GGMLQuantizationType.Q4_0

""" + marker)
code = code.replace('"bf16", "q8_0", "auto"', '"bf16", "q4_0", "q8_0", "auto"')
code = code.replace('"q8_0": gguf.LlamaFileType.MOSTLY_Q8_0,',
                    '"q4_0": gguf.LlamaFileType.MOSTLY_Q4_0,\n        "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0,')
sys.argv[0] = str(converter)
exec(compile(code, str(converter), "exec"), {"__name__": "__main__", "__file__": str(converter)})
