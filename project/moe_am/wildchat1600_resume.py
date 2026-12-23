"""Resume the sealed WildChat queue with a loadable FlashInfer cache for DALI."""

from argparse import ArgumentParser
from pathlib import Path
import shutil
import subprocess

from . import wildchat1600_queue as queue, wildchat1600_runtime as runtime
from .common import atomic_json, read_json, sha_file


ENTRY = 'moe_am.wildchat1600_resume'
UNIT = 'moe-wildchat1600-two-models-v3'
SOURCE = Path(__file__)
FAILED = queue.EXECUTION / 'guard/attempts/ecf-w1600-deepseek-dali_20261206T025822_d96f6f97'
RECEIPT = queue.EXECUTION / 'recovery/dali-flashinfer.json'
rebind = queue.deep.rebind


def environment(run):
    env = runtime.environment(run)
    if (run.family, run.method) == ('deepseek', 'dali'):
        env['FLASHINFER_WORKSPACE_BASE'] = str(run.attempt / 'flashinfer-cache')
    return env


def launch():
    return rebind(queue.launch, UNIT=UNIT, ENTRY=ENTRY)()


def run():
    queue.require_controller_limits()
    release = read_json(FAILED / 'release.json')
    terminal = read_json(FAILED / 'terminal.json')
    if (not release['released'] or not release['gpu_release']['verified']
            or terminal['Running'] or terminal['Pid'] != 0 or terminal['OOMKilled']):
        raise RuntimeError('The failed DALI attempt has no confirmed resource release')
    saved = queue.EXECUTION / 'source' / SOURCE.name
    if not saved.exists():
        shutil.copyfile(SOURCE, saved)
    if sha_file(saved) != sha_file(SOURCE):
        raise ValueError('The recovery adapter changed after it was archived')
    atomic_json(RECEIPT, dict(adapter_sha256=sha_file(saved), failed_attempt=str(FAILED),
                failed_release_sha256=sha_file(FAILED / 'release.json'),
                scope='DeepSeek DALI FlashInfer compilation workspace only',
                workspace='private per-attempt directory on /data'))
    run_stage = rebind(queue.run_stage, ENTRY=ENTRY)
    rebind(queue.run, run_stage=run_stage, launch=launch)()


def worker(path):
    if read_json(RECEIPT)['adapter_sha256'] != sha_file(SOURCE):
        raise ValueError('The active recovery adapter differs from its archived source')
    rebind(runtime.worker, environment=environment)(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'worker'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action == 'run':
        run()
    else:
        worker(args.job)


if __name__ == '__main__':
    main()
