"""Deferred DeepSeek raw-branch temporal similarity study."""
from pathlib import Path
from .history_v2_budget import v2_budget as _original_global_budget

ROOT=Path('/opt/moe/data/results/deepseek_temporal_similarity_100_v1')
EXECUTION=Path('/opt/moe/data/execution/deepseek_temporal_similarity_100_v1')
MODEL=Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
REVISION='604d5664dddd88a0433dbae533b7fe9472482de0'
SOURCE_MANIFEST=Path('/opt/moe/data/results/deepseek_five_core_comparison_v1/source_manifest.json')
PREDECESSOR=Path('/opt/moe/data/results/qwen36_local_prediction_v1')
LAYERS=tuple(range(1,27))
PANELS=(2,12,25)
LAGS=(1,2,4,8,16,32)
SEED=17


def budget(additional=0):
    import shutil
    from .gamma_gc_budget_guard_v1 import tree_bytes
    if tree_bytes(ROOT)+tree_bytes(EXECUTION)+additional>2<<30:
        raise RuntimeError('DeepSeek temporal new artifacts exceed2GiB')
    if shutil.disk_usage(ROOT).free<(20<<30)+additional:
        raise RuntimeError('Disk20GiB reserve reached')
    used=_original_global_budget(additional,limit_bytes=32<<30)
    if used+tree_bytes(Path('/opt/moe/data/execution'))+additional>32<<30:
        raise RuntimeError('Combined result/execution32GiB limit reached')
