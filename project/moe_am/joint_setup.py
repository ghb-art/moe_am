"""Governed CPU asset preparation for the Qwen3 replacement campaign."""
import argparse
from pathlib import Path
import signal
from types import SimpleNamespace

from .common import atomic_json, now
from .guard import DATA, retry_container
from .joint_guard import Monitor
from .joint_spec import DEFAULT_RUN, MODELS, TOKENIZER_MODELS
from .pipeline import asset_command, configure_mounts


def command(monitor, keys, kind, receipt, overrides=None):
    argv = asset_command(monitor, keys, overrides or {}, kind, receipt)
    argv[2] = 'moe_am.joint_assets'
    return argv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, default=DEFAULT_RUN)
    a = p.parse_args()
    signal.signal(signal.SIGTERM, lambda *unused: (_ for _ in ()).throw(KeyboardInterrupt()))
    a.output_dir.mkdir(parents=True, exist_ok=True)
    with Monitor() as monitor:
        args = SimpleNamespace(model_path=[k+'='+v['path'] for k,v in MODELS.items()],
            output_dir=a.output_dir, output=None, requests=None, collection_dir=None)
        configure_mounts(monitor, args)
        def phase(value):
            atomic_json(a.output_dir/'setup_status.json', {'phase':value, 'updated_at':now(),
                'registry':'joint-qwen3-v2','lease_path':str(monitor.path)})
        phase('waiting_for_GPU_service_idle_then_metadata')
        retry_container(monitor,command(monitor,list(TOKENIZER_MODELS),'metadata',
            DATA/'execution/joint-tokenizers.complete.json'),label='joint-tokenizer-assets',models_writable=True)
        phase('ensuring_Qwen3_official_BF16_weights')
        retry_container(monitor,command(monitor,['qwen3'],'weights',
            DATA/'execution/qwen3-weights.complete.json'),label='qwen3-native-weights',models_writable=True)
        phase('asset_preparation_complete')


if __name__ == '__main__':
    main()
