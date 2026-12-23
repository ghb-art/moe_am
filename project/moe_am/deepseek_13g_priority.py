"""Resume the seven outstanding comparisons in the requested GPU order."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path
import shlex
import shutil
from time import sleep

from . import deepseek_shifted_handoff as original
from . import native_baselines_13g as infinity
from . import native_baselines_report as comparison
from . import native_ports_13g as ports
from . import shifted_compact_13g as compact
from .common import atomic_json, read_json, sha_file
from .paper1600_run_control import require_controller_limits
from .paper_wildchat_supervisor import FREE_RESERVE


ENTRY = 'moe_am.deepseek_13g_priority'
UNIT = 'moe-deepseek-13g-priority-20261130-v1'
RESERVED = 128 << 20
DATA = Path('/opt/moe/data')
YALIS_BUILD = Path('/dev/shm/moe_native_yalis_release_13g')
YALIS_INSTALL = infinity.UPSTREAM / 'yalis-native'


def wait_for_disk(budget):
    if shutil.disk_usage(DATA).free < FREE_RESERVE + RESERVED:
        print('Waiting for the 20 GiB disk reserve and 128 MiB write allowance', flush=True)
        while shutil.disk_usage(DATA).free < FREE_RESERVE + RESERVED:
            sleep(30)
    budget(RESERVED)


def run_stage(name, action, budget):
    while True:
        wait_for_disk(budget)
        print(f'Starting {name}', flush=True)
        try:
            action()
            comparison.report()
        except RuntimeError as error:
            if str(error) != '20 GiB free disk reserve would be violated':
                raise
            print(f'{name} stopped at the disk reserve, waiting to resume', flush=True)
        else:
            print(f'Completed {name}', flush=True)
            return


def install_yalis_kernel():
    destination = YALIS_INSTALL / 'kernel.json'
    if not destination.is_file():
        build = read_json(YALIS_BUILD / 'kernel.json')
        if build['backend'] == 'yalis_fused':
            binary = YALIS_BUILD / build['extension']
            if sha_file(binary) != build['sha256']:
                raise ValueError('Verified YALIS extension changed before installation')
            infinity.budget(binary.stat().st_size + (1 << 20))
            shutil.copyfile(binary, YALIS_INSTALL / binary.name)
        atomic_json(destination, build)


def speculating_experts():
    install_yalis_kernel()
    ports.run('speculating_experts')


def run():
    require_controller_limits()
    run_stage('our original method, 1,600 requests', original.run, original.budget)
    run_stage('our compact history, paired 80 requests', compact.run, compact.budget)
    run_stage('MoE-Infinity', infinity.run, infinity.budget)
    for engine in ('finemoe', 'fate', 'dali'):
        run_stage(engine, partial(ports.run, engine), infinity.budget)
    run_stage('Speculating Experts', speculating_experts, infinity.budget)


def launch():
    return [f'--unit={UNIT}' if item.startswith('--unit=') else
            ENTRY if item == original.ENTRY else item for item in original.launch()]


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run'))
    args = parser.parse_args()
    if args.action == 'launch':
        print(shlex.join(launch()))
    else:
        run()
