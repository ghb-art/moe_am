from pathlib import Path

BASE_IMAGE = 'sha256:fcccc358405a9f491d42fdfd9f86f02cacf83e12f535b4f16dab9cd2fbeb72cb'
MODEL_ROOT = Path('/opt/moe/project/models')
MODELS = {
    'deepseek': {'repo': 'deepseek-ai/DeepSeek-V2-Lite', 'revision': '604d5664dddd88a0433dbae533b7fe9472482de0', 'path': str(MODEL_ROOT / 'DeepSeek-V2-Lite-604d5664')},
    'qwen35': {'repo': 'Qwen/Qwen3.5-35B-A3B', 'revision': '59d61f3ce65a6d9863b86d2e96597125219dc754', 'path': str(MODEL_ROOT / 'Qwen3.5-35B-A3B-59d61f3c')},
    'mixtral': {'repo': 'mistralai/Mixtral-8x7B-v0.1', 'revision': 'fc7ac94680e38d7348cfa806e51218e6273104b0', 'path': str(MODEL_ROOT / 'Mixtral-8x7B-v0.1-fc7ac946')},
}
DATASETS = {
    'c4': {'repo': 'allenai/c4', 'revision': '1588ec454efa1a09f29cd18ddd04fe05fc8653a2', 'config': 'en', 'split': 'validation', 'filename': 'c4_en_validation_64.jsonl'},
    'gsm8k': {'repo': 'openai/gsm8k', 'revision': '740312add88f781978c0658806c59bc2815b9866', 'config': 'main', 'split': 'test', 'filename': 'gsm8k_main_test_64.jsonl'},
    'mbpp': {'repo': 'google-research-datasets/mbpp', 'revision': '4bb6404fdc6cacfda99d4ac4205087b89d32030c', 'config': 'full', 'split': 'test', 'filename': 'mbpp_full_test_64.jsonl'},
}
