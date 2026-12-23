"""Independent, native-BF16 WildChat fixed-bank campaign configuration."""
from pathlib import Path
import shutil

ROOT = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_wildchat_coarse_v1')
MODEL = Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
DATA_REPO = 'yuntian-deng/WildChat-4.8M'
DATA_REVISION = '264a684493dd7740541fa23a5310580a86b6f609'
SEED = 17
CATEGORIES = ('knowledge', 'math', 'code', 'writing', 'summary', 'translation', 'planning', 'chat')
# User-approved after the entire pinned source was scanned: the chat pool
# contains 516 eligible groups. Formal 125-build/10-validation quotas stay fixed.
CANDIDATE_MINIMUMS = {category: 516 if category == 'chat' else 1000
                      for category in CATEGORIES}
CATEGORY_LABELS = dict(zip(CATEGORIES, ('知识问答', '数学与逻辑推理', '编程与调试', '写作与改写',
                                      '摘要与信息抽取', '翻译与语言处理', '分析、规划与建议', '日常对话与开放交流')))
STAGES = (200, 400, 800, 1000)
LAYERS = tuple(range(2, 27))
COARSE_BYTES = 500_000_000
NEW_LIMIT = 18 << 30
GLOBAL_LIMIT = 36 << 30
DISK_RESERVE = 20 << 30
MAX_INPUT_TOKENS = 512
MAX_NEW_TOKENS = 65
MAX_DECODE = 64
REPRESENTATIVES = 1024
FONT = Path('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')
TESTS = ('tests.test_wildchat_data', 'tests.test_wildchat_collect', 'tests.test_wildchat_bank',
         'tests.test_wildchat_pipeline', 'tests.test_wildchat_review')


def budget(additional=0):
    """One allowance shared by all new stages; never follows model symlinks."""
    from .gamma_gc_budget_guard_v1 import tree_bytes
    if type(additional) is not int or additional < 0:
        raise ValueError('Additional storage must be nonnegative integral bytes')
    current = tree_bytes(ROOT) + tree_bytes(EXECUTION)
    if current + additional > NEW_LIMIT:
        raise RuntimeError('WildChat new results/execution exceed18GiB')
    total = tree_bytes(ROOT.parent) + tree_bytes(EXECUTION.parent)
    if total + additional > GLOBAL_LIMIT:
        raise RuntimeError('Combined experiment results/execution exceed36GiB')
    free = shutil.disk_usage(ROOT.parent).free
    if free < DISK_RESERVE + additional:
        raise RuntimeError('WildChat would violate20GiB disk reserve')
    return {'new_bytes':current, 'global_bytes':total, 'disk_free_bytes':free,
            'additional_bytes':additional}
