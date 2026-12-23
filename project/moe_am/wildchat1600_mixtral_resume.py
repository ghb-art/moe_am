"""Resume the frozen WildChat queue after the DeepSeek Mixtral startup error."""

from argparse import ArgumentParser
from pathlib import Path
import shutil
import subprocess
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import native_author_workload as workload
from . import wildchat1600_oneahead as oneahead
from . import wildchat1600_queue as queue
from . import wildchat1600_resume as resume
from . import wildchat1600_runtime as runtime
from .common import atomic_json, read_json, sha_file


ENTRY = 'moe_am.wildchat1600_mixtral_resume'
UNIT = 'moe-wildchat1600-two-models-v5'
SOURCE = Path(__file__)
TARGET = ('deepseek', 'mixtral')
FAILED = queue.EXECUTION / 'guard/attempts/ecf-w1600-deepseek-mixtral_20261207T025254_97addc87'
RECEIPT = queue.EXECUTION / 'recovery/mixtral-startup.json'
PRECISION = queue.ROOT.with_name('local_cross_layer_noextra_v1') / 'precision_settings.json'

rebind = queue.deep.rebind
launch = rebind(queue.launch, UNIT=UNIT, ENTRY=ENTRY)
deep_engine = _derive(runtime.deep_engine, (
    ('from .mixtral_offloading_smoke import _apply_precision',
     'from .cache_ablation_gpu import _apply_precision'),
))
mixtral_workload = _derive(workload.run, (
    ('print(f\'{config["engine"]} {index + 1}/{len(selected)}\', flush=True)',
     'print(f\'{config["method"]} {index + 1}/{len(selected)}\', flush=True)'),
))


def prepare():
    release, terminal = (read_json(FAILED / name) for name in ('release.json', 'terminal.json'))
    if (not release['released'] or not release['gpu_release']['verified']
            or release['gpu_release']['remaining_owned_gpu'] or terminal['Pid'] != 0
            or terminal['Running'] or terminal['OOMKilled'] or terminal['ExitCode'] != 1):
        raise RuntimeError('The Mixtral failure has no confirmed GPU release')
    seal = read_json(oneahead.ROOT / 'complete.json')
    if not seal['passed'] or seal['requests'] != queue.COUNT:
        raise ValueError('The one-layer retest must be sealed before continuing')
    queue.checked_outputs(oneahead.ROOT, seal['files'])
    queue.budget(16 << 20)
    snapshot = queue.EXECUTION / 'source' / SOURCE.name
    if not snapshot.exists():
        shutil.copyfile(SOURCE, snapshot)
    if sha_file(snapshot) != sha_file(SOURCE):
        raise ValueError('The frozen Mixtral recovery source changed')
    dependencies = (SOURCE, SOURCE.with_name('cache_ablation_gpu.py'), PRECISION)
    recovery = dict(failed_attempt=str(FAILED), release_sha256=sha_file(FAILED / 'release.json'),
                    files={str(path): sha_file(path) for path in dependencies},
                    scope='DeepSeek Mixtral precision import and progress label')
    if RECEIPT.is_file() and read_json(RECEIPT) != recovery:
        raise ValueError('The Mixtral recovery identity changed')
    atomic_json(RECEIPT, recovery)


def run_stage(family, method, cfg):
    entry = ENTRY if (family, method) == TARGET else resume.ENTRY
    rebind(queue.run_stage, ENTRY=entry)(family, method, cfg)


def run():
    queue.require_controller_limits()
    prepare()
    rebind(queue.run, run_stage=run_stage, launch=resume.launch)()


def execute(action, path):
    job = read_json(path)
    if (job['family'], job['method']) != TARGET:
        raise ValueError('The repair is scoped to the DeepSeek Mixtral stage')
    sources = read_json(RECEIPT)['files']
    queue.checked_outputs(Path('/'), {key.lstrip('/'): value for key, value in sources.items()})
    if action == 'worker':
        with patch.object(queue, 'ENTRY', ENTRY):
            resume.worker(path)
    else:
        with patch.object(workload, 'run', mixtral_workload):
            rebind(runtime.engine, deep_engine=deep_engine)(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'worker', 'engine'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action == 'run':
        run()
    else:
        execute(args.action, args.job)


if __name__ == '__main__':
    main()
