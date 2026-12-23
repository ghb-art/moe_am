"""Per-run disk guard for the sampled-target 13G comparison worker.

The separate controller reuses the existing platform/GPU-priority lifecycle;
this helper provides the same global and new-run budget checks inside a worker
without mutating the original guard's directory identity.
"""
from pathlib import Path

from .gamma_async_guard import _tree_bytes
from .local_single_pipeline import budget

OUTPUT = Path('/opt/moe/data/results/deepseek_gamma_13g_system_v2')
EXECUTION = Path('/opt/moe/data/execution/deepseek_gamma_13g_system_v2')
RUN_LIMIT = 3 << 30


def run_budget(*, additional=0):
    if type(additional) is not int or additional < 0:
        raise ValueError('Invalid disk allowance')
    if OUTPUT.is_symlink() or EXECUTION.is_symlink():
        raise ValueError('Unsafe experiment directory')
    used_output,used_execution=_tree_bytes(OUTPUT),_tree_bytes(EXECUTION)
    if used_output+used_execution+additional>RUN_LIMIT:
        raise RuntimeError('13G comparison reached its 3 GiB result budget')
    return {**budget(additional,execution=EXECUTION),
            'run_output_bytes':used_output,'run_execution_bytes':used_execution,
            'run_total_bytes':used_output+used_execution,'run_limit_bytes':RUN_LIMIT}
