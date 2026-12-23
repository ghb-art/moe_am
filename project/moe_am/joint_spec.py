"""Frozen identities for the Qwen3 replacement campaign; legacy stays separate."""
from pathlib import Path

from .spec import BASE_IMAGE, DATASETS, MODELS as LEGACY_MODELS

MODELS = {
    'deepseek': dict(LEGACY_MODELS['deepseek']),
    'qwen3': {
        'repo': 'Qwen/Qwen3-30B-A3B',
        'revision': 'ad44e777bcd18fa416d9da3bd8f70d33ebb85d39',
        'path': '/opt/moe/project/models/Qwen3-30B-A3B-dali-20261019',
    },
    'mixtral': dict(LEGACY_MODELS['mixtral']),
}
ACTIVE_MODELS = ('deepseek', 'qwen3')
TOKENIZER_MODELS = ('deepseek', 'qwen3', 'mixtral')
DATASET_ORDER = ('c4', 'gsm8k', 'mbpp')
DEFAULT_RUN = Path('/opt/moe/data/results/run_qwen3_20261029_v2')
PARENT_RUN = Path('/opt/moe/data/results/run_20261028_v1')
RESULTS_ROOT = Path('/opt/moe/data/results')
GLOBAL_RESULT_LIMIT = 12 << 30
ADDITIONAL_ROUTING_LIMIT = 2 << 30

