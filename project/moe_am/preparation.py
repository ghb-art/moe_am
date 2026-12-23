"""Host-only guarded setup: no model construction and no business mutations."""
import json
import signal
from pathlib import Path
from .common import atomic_json, read_json, now
from .guard import Monitor, retry_container, DATA

def main():
    signal.signal(signal.SIGTERM, lambda *unused: (_ for _ in ()).throw(KeyboardInterrupt()))
    with Monitor() as monitor:
        runtime = ['python', '-c',
            'import torch,transformers,accelerate,matplotlib,pyarrow,numpy,safetensors,json;'
            'print(json.dumps({m.__name__:m.__version__ for m in '
            '[torch,transformers,accelerate,matplotlib,pyarrow,numpy,safetensors]}))']
        retry_container(monitor, runtime, label='runtime-verification')
        retry_container(monitor, ['python', '-m', 'unittest', 'discover', '-s', '/opt/moe/project/tests', '-v'], label='all-cpu-tests')
        assets_receipt = DATA / 'execution' / 'tokenizers.complete.json'
        retry_container(monitor, ['python', '-m', 'moe_am.assets', '--kind', 'metadata',
            '--models', 'deepseek,qwen35,mixtral', '--lease-path', str(monitor.path),
            '--receipt', str(assets_receipt)], label='tokenizer-assets', models_writable=True)
        path = DATA / 'prompts' / 'c4_en_validation_64.jsonl'
        attempt = retry_container(monitor, ['python', '-m', 'moe_am.prompts', '--dataset', 'c4',
            '--output', str(path), '--num-requests', '64', '--seed', '42',
            '--max-input-tokens', '512', '--lease-path', str(monitor.path)], label='prepare-c4')
        actual = None
        for line in reversed((attempt/'worker.log').read_text().splitlines()):
            try:value = json.loads(line)
            except ValueError:continue
            if value.get('prepared_jsonl'):actual = value['prepared_jsonl'];break
        if not actual or not Path(actual).is_file():raise RuntimeError('Missing actual prompt path')
        atomic_json(DATA / 'execution' / 'preparation.complete.json',
                    {'passed': True, 'C4_prompts': actual, 'time': now(), 'GPU_used': False})

if __name__ == '__main__': main()
