"""Shared limits and immutable identities for the DeepSeek history experiment."""
from __future__ import annotations

from pathlib import Path
import shutil

from .spec import BASE_IMAGE, DATASETS

RESULTS_ROOT = Path('/opt/moe/data/results')
DEFAULT_RUN = RESULTS_ROOT / 'deepseek_history_prediction_v1'
MODEL_PATH = Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
MODEL_REPO = 'deepseek-ai/DeepSeek-V2-Lite'
MODEL_REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
DATASET_ORDER = ('c4', 'gsm8k', 'mbpp')
GLOBAL_LIMIT = 16 << 30
DISK_RESERVE = 20 << 30
REQUEST_COUNT = 32
INPUT_TOKENS = 256
MAX_NEW_TOKENS = 65
SEED = 17
EPSILON = 1e-8


def disk_budget(additional=0, root=RESULTS_ROOT):
    """Count old, new, and staging result files before adding output."""
    if type(additional) is not int or additional < 0:
        raise ValueError('Additional budget must be a nonnegative byte count')
    root = Path(root)
    used = 0
    for path in root.rglob('*'):
        try:
            if path.is_file():
                used += path.stat().st_size
        except FileNotFoundError:
            continue
    if used + additional > GLOBAL_LIMIT:
        raise RuntimeError('Global 16 GiB results budget reached')
    if shutil.disk_usage(root).free < DISK_RESERVE + additional:
        raise RuntimeError('Disk reserve of 20 GiB reached')
    return used
