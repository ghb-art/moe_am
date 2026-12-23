from pathlib import Path
from torch.utils.cpp_extension import load

work = Path("/prep")
source = work / "source"
cuda = source / "ktransformers/ktransformers_ext/cuda"
specs = (
    ("KTransformersOps",
     [cuda / p for p in ("custom_gguf/dequant.cu", "binding.cpp", "gptq_marlin/gptq_marlin.cu")],
     ["-O3", "-DKTRANSFORMERS_USE_CUDA"]),
    ("greedy_cuda",
     [source / "greedy_cuda" / p for p in ("greedy.cpp", "greedy_kernel.cu")],
     ["-O2"]),
)
for name, sources, flags in specs:
    build = work / "kernel" / name
    build.mkdir(parents=True, exist_ok=True)
    load(name=name, sources=[str(p) for p in sources],
         extra_cflags=flags, extra_cuda_cflags=flags, extra_ldflags=["-L/prep/lib"],
         build_directory=str(build), verbose=True)
