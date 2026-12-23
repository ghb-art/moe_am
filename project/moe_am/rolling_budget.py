"""Storage limits for the independent rolling-prefetch experiment."""
from pathlib import Path
import shutil

from .gamma_gc_budget_guard_v1 import tree_bytes
from .history_v2_budget import v2_budget

ROOT = Path('/opt/moe/data/results/deepseek_rolling_prefetch_3000_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_rolling_prefetch_3000_v1')
RESULTS_LIMIT = 32 << 30
RUN_LIMIT = 8 << 30
TEMP_LIMIT = 2 << 30
DISK_RESERVE = 20 << 30


def budget(additional=0, *, execution=EXECUTION):
    """Count the current run, global result tree and reserved physical disk."""
    if type(additional) is not int or additional < 0:
        raise ValueError('Invalid additional byte allowance')
    temporary = tree_bytes(EXECUTION/'tmp')
    run = tree_bytes(ROOT) + tree_bytes(execution) - temporary
    if run + additional > RUN_LIMIT:
        raise RuntimeError('Rolling experiment exceeds its 8 GiB output budget')
    if temporary > TEMP_LIMIT:
        raise RuntimeError('Rolling temporary files exceed 2 GiB')
    external = tree_bytes(execution)
    used = v2_budget(additional + external, limit_bytes=RESULTS_LIMIT)
    free = shutil.disk_usage(ROOT.parent).free
    if free < DISK_RESERVE + additional:
        raise RuntimeError('20 GiB disk reserve would be crossed')
    return {'results_bytes': used, 'run_bytes': run, 'temporary_bytes': temporary,
            'execution_bytes': external, 'free_bytes': free, 'total_limit_bytes': RESULTS_LIMIT}
