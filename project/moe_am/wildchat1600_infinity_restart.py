"""Restart only Qwen MoE-Infinity with a separate PyTorch memory budget."""

from argparse import ArgumentParser
import fcntl
from pathlib import Path
import shutil
import subprocess
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import qwen36_baseline_repairs as repairs
from . import qwen36_wildchat_infinity as infinity
from . import wildchat1600_mixtral_resume as previous
from . import wildchat1600_queue as queue
from . import wildchat1600_runtime as runtime
from .common import atomic_json, digest, read_json, sha_file


ENTRY = 'moe_am.wildchat1600_infinity_restart'
UNIT = 'moe-wildchat1600-two-models-v8'
TARGET = ('qwen', 'infinity')
SOURCE = Path(__file__)
ALLOCATOR_BYTES = 7_000_000_000
ALLOCATOR_CONF = 'expandable_segments:True'
OLD_COUNT = 538
OLD_ATTEMPT = queue.EXECUTION / 'guard/attempts/ecf-w1600-qwen-infinity_20261208T154035_bbef6b61'
OLD_WORKER = queue.EXECUTION / 'workers/870054b4ccae4271bcebea1811fedf92'
ARCHIVE = queue.ROOT / 'superseded/qwen_infinity_before_allocator_repair'
RECEIPT = queue.EXECUTION / 'recovery/qwen-infinity-allocator-restart.json'
PLAN = 'queue-qwen-infinity-allocator-restart.json'

rebind = queue.deep.rebind
launch = rebind(queue.launch, UNIT=UNIT, ENTRY=ENTRY)


def configuration(family, method, rows, stream, *, verify_reference=False):
    cfg = queue.configuration(family, method, rows, stream, verify_reference=verify_reference)
    if (family, method) == TARGET:
        cfg.update(allocator_bytes=ALLOCATOR_BYTES, cuda_allocator_conf=ALLOCATOR_CONF,
                   native_expert_cache_limit_bytes=infinity.NATIVE_BUDGET)
        cfg['queue_sources'][SOURCE.name] = sha_file(SOURCE)
    return cfg


def archive_interrupted_stage():
    """Keep the previous experiment and start the repaired measurements at zero."""
    queue.budget(16 << 20)
    release = read_json(OLD_ATTEMPT / 'release.json')
    terminal = read_json(OLD_ATTEMPT / 'terminal.json')
    failure = read_json(OLD_WORKER / 'segment.json')
    if (not release['released'] or not release['gpu_release']['verified']
            or release['gpu_release']['remaining_owned_gpu'] or terminal['Pid'] != 0
            or terminal['Running'] or terminal['OOMKilled'] or terminal['ExitCode'] != 1
            or 'exceeded the GPU sample budget: 24096997376' not in failure['error']):
        raise ValueError('The interrupted Infinity worker did not match the recorded budget failure')

    rows, stream = queue.cohort()
    old_cfg = queue.configuration(*TARGET, rows, stream, verify_reference=True)
    folder = queue.directory(*TARGET)
    with (queue.EXECUTION / 'controller.lock').open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = ARCHIVE if ARCHIVE.exists() else folder
        if (read_json(source / 'config.json') != old_cfg or (source / 'measurement.json').exists()):
            raise ValueError('Expected the unsealed original Infinity configuration')
        receipts = queue.completed_rows(source, rows, digest(old_cfg))
        if len(receipts) != OLD_COUNT or receipts[-1]['attempt'] != OLD_WORKER.name:
            raise ValueError('The interrupted Infinity request prefix changed')
        if not ARCHIVE.exists():
            if (queue.ROOT / 'owners/w1600-qwen-infinity.json').exists():
                raise ValueError('The Infinity stage already has an accepted result')
            ARCHIVE.parent.mkdir(exist_ok=True)
            folder.rename(ARCHIVE)

        snapshot = queue.EXECUTION / 'source' / SOURCE.name
        if not snapshot.exists():
            shutil.copyfile(SOURCE, snapshot)
        if sha_file(snapshot) != sha_file(SOURCE):
            raise ValueError('The allocator restart adapter changed after preparation')
        provenance = dict(old_attempt=str(OLD_ATTEMPT), original_results=str(ARCHIVE),
                          sha256_old_release=sha_file(OLD_ATTEMPT / 'release.json'),
                          sha256_old_config=sha_file(ARCHIVE / 'config.json'),
                          original_receipts={f'{i:04d}.json': sha_file(ARCHIVE / 'requests' / f'{i:04d}.json')
                                             for i in range(OLD_COUNT)},
                          source_sha256=sha_file(SOURCE), allocator_bytes=ALLOCATOR_BYTES,
                          cuda_allocator_conf=ALLOCATOR_CONF, gpu_sample_bytes=old_cfg['gpu_sample_bytes'],
                          native_expert_cache_limit_bytes=infinity.NATIVE_BUDGET, restart_request=1)
        if RECEIPT.exists() and read_json(RECEIPT) != provenance:
            raise ValueError('The allocator restart provenance changed')
        atomic_json(RECEIPT, provenance)


load_infinity = _derive(repairs.load_infinity, (
    ('torch.cuda.set_per_process_memory_fraction(22_000_000_000/total, 0)',
     'torch.cuda.set_per_process_memory_fraction(ALLOCATOR_BYTES/total, 0)'),
), ALLOCATOR_BYTES=ALLOCATOR_BYTES)


def verify_prefix(index, result):
    if index < OLD_COUNT:
        original = read_json(ARCHIVE / 'requests' / f'{index:04d}.json')
        if (digest(result['input_ids']) != original['model_input_sha256']
                or any(result[key] != original[key] for key in (
                    'generated_ids', 'stop_reason', 'native_sha256', 'decode_steps'))):
            raise ValueError(f'The memory repair changed the original generation or route at request {index + 1}')


qwen_engine = _derive(runtime.qwen_engine, (
    ('model, tokenizer, setup, backend = repairs.load_infinity(guard)',
     'model, tokenizer, setup, backend = load_infinity(guard)'),
    ('    atomic_json(run.attempt / \'setup.json\', setup)',
     '    if setup[\'native_expert_cache_limit_bytes\'] != run.cfg[\'native_expert_cache_limit_bytes\']:\n'
     '        raise ValueError(\'The original expert cache capacity changed\')\n'
     '    setup.update(pytorch_allocator_bytes=run.cfg[\'allocator_bytes\'],\n'
     '                 cuda_allocator_conf=run.cfg[\'cuda_allocator_conf\'],\n'
     '                 initial_pytorch_reserved_bytes=torch.cuda.memory_reserved())\n'
     '    atomic_json(run.attempt / \'setup.json\', setup)'),
    ('        run.save(result)', '        verify_prefix(run.index, result)\n        run.save(result)'),
), load_infinity=load_infinity, verify_prefix=verify_prefix)


def run_stage(family, method, cfg):
    if (family, method) == TARGET:
        rebind(queue.run_stage, ENTRY=ENTRY)(family, method, cfg)
    else:
        previous.run_stage(family, method, cfg)


report = _derive(queue.report, (
    ("    atomic_json(output / 'metrics.json', dict(methods=methods, at=now()))",
     "    if 'infinity' in methods['qwen']:\n"
     "        methods['qwen']['infinity'].update(pytorch_allocator_bytes=ALLOCATOR_BYTES,\n"
     "                                           native_expert_cache_limit_bytes=NATIVE_BUDGET)\n"
     "        lines.extend(('Qwen3.6 MoE-Infinity 使用 7 GB PyTorch 分配器限额及可扩展内存段。'\n"
     "                      '整卡采样上限为 24 GB，原生专家缓存容量为 2,400 个专家当量。'\n"
     "                      '本组由第 1 题重新计时，前次中断的 538 题单独归档。', ''))\n"
     "    atomic_json(output / 'metrics.json', dict(methods=methods, at=now()))"),
), ALLOCATOR_BYTES=ALLOCATOR_BYTES, NATIVE_BUDGET=infinity.NATIVE_BUDGET)


def run():
    queue.require_controller_limits()
    archive_interrupted_stage()
    controller = _derive(queue.run, (("path = ROOT / 'queue.json'", 'path = ROOT / PLAN'),),
                         PLAN=PLAN, configuration=configuration, run_stage=run_stage,
                         launch=launch, report=report)
    controller()


def execute(action, path):
    job = read_json(path)
    if (job['family'], job['method']) != TARGET or sha_file(SOURCE) != read_json(RECEIPT)['source_sha256']:
        raise ValueError('The Infinity restart is scoped to the frozen repair and method')
    if action == 'worker':
        with patch.object(queue, 'ENTRY', ENTRY):
            runtime.worker(path)
    else:
        rebind(runtime.engine, qwen_engine=qwen_engine)(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'worker', 'engine', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action == 'run':
        run()
    elif args.action == 'status':
        print(read_json(queue.ROOT / 'status.json'))
    else:
        execute(args.action, args.job)


if __name__ == '__main__':
    main()
