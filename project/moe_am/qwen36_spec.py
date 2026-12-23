"""Independent Qwen3.6 reproduction; old scientific sources remain frozen."""
from pathlib import Path

ROOT=Path('/opt/moe/data/results/qwen36_local_prediction_v1')
EXECUTION=Path('/opt/moe/data/execution/qwen36_local_prediction_v1')
MODEL_PATH=Path('/opt/moe/project/models/Qwen3.6-35B-A3B-995ad96e')
REPO='Qwen/Qwen3.6-35B-A3B'
REVISION='995ad96eacd98c81ed38be0c5b274b04031597b0'
LAYERS,HIDDEN,EXPERTS,TOP_K=40,2048,256,8
TARGETS=tuple(range(2,40))
GPU_LIMIT=34<<30
WEIGHT_GPU_LIMIT=30<<30
CPU_WEIGHT_LIMIT=48<<30
SOURCE_MANIFEST=Path('/opt/moe/data/results/deepseek_five_core_comparison_v1/source_manifest.json')


def budget(additional=0):
    import shutil
    from .gamma_gc_budget_guard_v1 import tree_bytes
    from .history_v2_budget import v2_budget
    if tree_bytes(ROOT)+tree_bytes(EXECUTION)+additional>2<<30:raise RuntimeError('Qwen new-result2GiB limit')
    if shutil.disk_usage('/opt/moe/data').free<(20<<30)+additional:raise RuntimeError('20GiB disk reserve')
    v2_budget(additional,limit_bytes=32<<30)
