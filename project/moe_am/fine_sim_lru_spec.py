"""Independent fixed-coarse/SIM-LRU campaign; importing this starts no work."""
from pathlib import Path
import shutil

ROOT = Path('/opt/moe/data/results/deepseek_wildchat_fine_sim_lru_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_wildchat_fine_sim_lru_v1')
OLD_ROOT = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1')
OLD_EXECUTION = Path('/opt/moe/data/execution/deepseek_wildchat_coarse_v1')
MODEL = Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
BANK = OLD_ROOT / 'bank_1024'
LAYERS = tuple(range(2, 27))
VALUE_LAYERS = tuple(range(1, 27))
CATEGORIES = ('knowledge', 'math', 'code', 'writing', 'summary', 'translation', 'planning', 'chat')
CAPACITY = 1024
SEED = 17
SENSITIVITY_SEED = 23
MAX_DECODE = 64
MAX_NEW_TOKENS = 65
MAX_INPUT_TOKENS = 512
GLOBAL_LIMIT = 36 << 30
DISK_RESERVE = 20 << 30
FONT = Path('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')
MODES = ('coarse_only', 'coarse_recent', 'coarse_sim_lru')
TEST_MODULES = ('tests.test_fine_sim_lru_state', 'tests.test_fine_sim_lru_replay',
                'tests.test_fine_sim_lru_data', 'tests.test_fine_sim_lru_entry',
                'tests.test_fine_sim_lru_report')


def budget(additional=0):
    """Retain the existing global36GiB and free20GiB rules, without cleanup."""
    from .gamma_gc_budget_guard_v1 import tree_bytes
    if type(additional) is not int or additional < 0:
        raise ValueError('Additional allowance must be nonnegative integral bytes')
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    # This successor does not reset or enlarge the original coarse allowance.
    old = tree_bytes(OLD_ROOT) + tree_bytes(OLD_EXECUTION)
    if old > 18 << 30:
        raise RuntimeError('Preserved coarse campaign exceeds its existing18GiB allowance')
    total = tree_bytes(ROOT.parent) + tree_bytes(EXECUTION.parent)
    free = shutil.disk_usage(ROOT.parent).free
    if total + additional > GLOBAL_LIMIT:
        raise RuntimeError('Combined results/execution would exceed36GiB')
    if free < DISK_RESERVE + additional:
        raise RuntimeError('Fine-bank task would violate20GiB disk reserve')
    return {'global_bytes': total, 'global_limit_bytes': GLOBAL_LIMIT,
            'disk_free_bytes': free, 'disk_reserve_bytes': DISK_RESERVE,
            'current_successor_bytes': tree_bytes(ROOT) + tree_bytes(EXECUTION),
            'additional_bytes': additional, 'old_coarse_bytes': old}
