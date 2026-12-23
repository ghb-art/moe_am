from pathlib import Path
import numpy as np
import torch
import cpuinfer_ext
from cpuinfer_ext.moe import MOE, MOEConfig
from ktransformers.util.custom_gguf import GGUFLoader

root = Path("/dali/model")
snapshot = next(root.glob("*.gguf"))
loader = GGUFLoader(str(snapshot))
mats = [f"blk.1.ffn_{matrix}_exps.weight" for matrix in ("gate", "up", "down")]
weights = [loader.get_mmap_tensor(name) for name in mats]
types = [loader.tensor_info[name]["ggml_type"] for name in mats]
shapes = [loader.tensor_info[name]["shape"] for name in mats]
assert types == [2, 2, 2] and shapes == [[2048, 1408, 64], [2048, 1408, 64], [1408, 2048, 64]], (shapes, types)
assert all(matrix.size == 103809024 for matrix in weights), [array.size for array in weights]
assert all(np.any(matrix[:32]) for matrix in weights)
cpu = cpuinfer_ext.CPUInfer(2)
bank = MOE(MOEConfig(64, 6, 2048, 1408, 64, 4, 1024, *[matrix.ctypes.data for matrix in weights], *types, 30))
for weights_buffer in weights:
    blocks = weights_buffer[:162].reshape(-1, 18)
    print("scales", np.ascontiguousarray(blocks[:, :2]).view(np.float16).flatten(), flush=True)
cpu.submit(bank.warm_up())
cpu.sync()
for size in (1, 2, 32):
    hidden = torch.randn((size, 2048), dtype=torch.bfloat16)
    expert_ids = torch.zeros((size, 1), dtype=torch.int64)
    gates = torch.ones_like(expert_ids, dtype=torch.float32)
    output = torch.empty_like(hidden)
    cpu.submit(bank.forward(size, 1, expert_ids.data_ptr(), gates.data_ptr(), hidden.data_ptr(), output.data_ptr()))
    cpu.sync()
    print("finite", size, output.isfinite().sum().item(), "nonzero", output.count_nonzero().item(), output.flatten()[:10], flush=True)
    print(f"author CPUInfer Q4_0, {size} token(s), output norm {output.float().norm().item():.6f}")
