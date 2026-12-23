"""Resume the unified Qwen run with direct device-wide NVML sampling."""

from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path
from shutil import copyfile, disk_usage
import subprocess
from time import sleep
import traceback
from unittest.mock import patch

from . import retrace_qwen_bank_recovery as prior, retrace_unified_1600 as unified
from .common import now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .retrace_hyperparams import freeze


ENTRY = 'moe_am.retrace_qwen_nvml_recovery'
UNIT = 'moe-retrace-unified-wildchat1600-20261214-v5'
SOURCE = Path(__file__).resolve()
SNAPSHOT = unified.EXECUTION / 'source' / SOURCE.name
RECEIPT = unified.ROOT / 'recovery/qwen_nvml.json'
FAILED = unified.EXECUTION / 'guard/attempts/ecf-w1600-qwen-ours_20261214T210413_017873a8'
DISK_ERROR = '20 GiB free disk reserve would be violated'
START_ALLOWANCE = 24 << 20
launch = rebind(prior.launch, ENTRY=ENTRY, UNIT=UNIT)
stage = rebind(prior.stage_qwen, ENTRY=ENTRY)
resume = rebind(prior.run, stage_qwen=stage, launch=launch)
execute_prior = rebind(prior.execute, ENTRY=ENTRY)


def nvml_reader(lifetime):
    import pynvml

    pynvml.nvmlInit()
    lifetime.callback(pynvml.nvmlShutdown)
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)

    def snapshot():
        info = pynvml.nvmlDeviceGetMemoryInfo(gpu)
        uuid = pynvml.nvmlDeviceGetUUID(gpu)
        if isinstance(uuid, bytes):
            uuid = uuid.decode('ascii')
        return dict(uuid=uuid, total_bytes=info.total, used_bytes=info.used,
                    free_bytes=info.free, memory_granularity_bytes=1, observed_at=now())

    return snapshot


def record_recovery():
    terminal, released = (read_json(FAILED / file) for file in ('terminal.json', 'release.json'))
    job = read_json(Path(read_json(FAILED / 'launch.json')['argv'][-1]))
    fault_path = unified.EXECUTION / 'workers' / job['attempt_nonce'] / 'memory_fault.json'
    fault = read_json(fault_path)
    if ((job['family'], job['method']) != ('qwen', 'ours') or terminal['Running'] or terminal['Pid']
            or terminal['ExitCode'] != 1 or terminal['OOMKilled'] or not released['released']
            or not released['gpu_release']['verified'] or fault['exit_code'] != 73
            or fault['fault'] != 'GPU memory observer stopped producing fresh samples'):
        raise ValueError('The Qwen sampling failure or release does not match the original attempt')
    if not SNAPSHOT.exists():
        copyfile(SOURCE, SNAPSHOT)
    if sha_file(SNAPSHOT) != sha_file(SOURCE):
        raise ValueError('The Qwen sampling adapter changed')
    freeze(RECEIPT, dict(source_sha256=sha_file(SNAPSHOT), failed_attempt=str(FAILED),
        fault_sha256=sha_file(fault_path), release_sha256=sha_file(FAILED / 'release.json'),
        sample_interval_s=.5, stale_after_s=3., gpu_sample_bytes=24_000_000_000,
        sampler='direct NVML memory info from the existing engine watchdog'))


def run():
    unified.queue.require_controller_limits()
    barrier = unified.EXECUTION / 'gpu_inflight_or_unknown.json'
    reserve = unified.storage.FREE_RESERVE + START_ALLOWANCE
    while True:
        if barrier.exists() or barrier.is_symlink():
            raise RuntimeError('GPU ownership remains unresolved')
        while disk_usage(unified.ROOT.parent).free < reserve:
            print('Qwen is waiting for space above the disk reserve', flush=True)
            sleep(30)
        try:
            unified.budget(START_ALLOWANCE)
            record_recovery()
            resume()
            return
        except Exception as error:
            if (type(error) is RuntimeError and str(error) in (DISK_ERROR, 'Experiment storage budget: ' + DISK_ERROR)
                    and not barrier.exists() and not barrier.is_symlink()):
                traceback.print_exc()
                sleep(30)
                continue
            unified.progress('qwen', 'ours', 'interrupted', error=repr(error))
            raise


def execute(action, job):
    from . import cache_transfer_probe

    expected = read_json(RECEIPT)['source_sha256']
    if sha_file(SOURCE) != expected or sha_file(SNAPSHOT) != expected:
        raise ValueError('The live Qwen sampling adapter differs from the recorded adapter')
    with ExitStack() as lifetime:
        if action == 'engine':
            lifetime.enter_context(patch.object(cache_transfer_probe, 'nvml_snapshot', nvml_reader(lifetime)))
        execute_prior(action, job)


if __name__ == '__main__':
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
