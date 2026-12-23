"""Guarded CPU-only launcher for the single-prediction RMS A/B replay.

This does not request a GPU or run the model. It relies on the shared business
monitor and the isolated Docker lifecycle, and fails closed unless its own
systemd cgroup has I/O limits for both physical disks. The worker's output
path must not already exist: an interrupted attempt is retained for review.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import stat

from .c4_guarded_docker_v1 import run_cpu_container
from .common import atomic_json, now, read_json, sha_file
from .local_single_pipeline import BudgetMonitor, budget
from .spec import BASE_IMAGE

EXECUTION = Path('/opt/moe/data/execution/local_first_rms_ab_v1')
OUTPUT = Path('/opt/moe/data/results/local_first_rms_ab_v1')
PROJECT = Path('/opt/moe/project')
MODULE = 'moe_am.local_first_rms_ab_v1'
WORKER = PROJECT / 'moe_am/local_first_rms_ab_v1.py'
SELF = Path(__file__).resolve()
DISKS = ('/dev/disk/by-label/MOE_DATA', '/dev/disk/by-label/MOE_SYSTEM')
MAX_READ = 128 << 20
MAX_WRITE = 32 << 20
RESULT_ALLOWANCE = 256 << 20
TEST_MODULES = ('tests.test_local_first_rms_ab_v1',
                'tests.test_local_first_rms_ab_cpu_guard_v1')
EXPECTED_TEST_COUNT = 14


def validate_io_max(content, devices):
    """Require finite, positive and no-weaker-than-requested byte limits."""
    if not isinstance(content, str) or len(set(devices)) != len(devices) or not devices:
        raise ValueError('Invalid cgroup I/O input')
    rows = {}
    for line in content.splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] in rows:
            raise ValueError('Duplicate cgroup device line')
        fields = {}
        for item in words[1:]:
            if '=' not in item:
                raise ValueError('Malformed cgroup I/O field')
            key, value = item.split('=', 1)
            if key in fields:
                raise ValueError('Duplicate cgroup I/O field')
            fields[key] = value
        rows[words[0]] = fields
    result = {}
    for dev in devices:
        row = rows.get(dev, {})
        for key, maximum in (('rbps', MAX_READ), ('wbps', MAX_WRITE)):
            raw = row.get(key, '')
            if not raw.isascii() or not raw.isdigit() or not 0 < int(raw) <= maximum:
                raise RuntimeError('Host cgroup I/O limit missing or too weak: '+dev+' '+key)
        result[dev] = {'rbps': int(row['rbps']), 'wbps': int(row['wbps'])}
    return result


def assert_host_io_cap():
    """Read the launcher's own cgroup; never alter cgroup settings."""
    lines = Path('/proc/self/cgroup').read_text().splitlines()
    paths = [line[3:] for line in lines if line.startswith('0::')]
    if len(paths) != 1:
        raise RuntimeError('Cannot identify cgroup-v2 path')
    relative = Path(paths[0].lstrip('/'))
    if '..' in relative.parts:
        raise RuntimeError('Unsafe cgroup path')
    io_file = Path('/sys/fs/cgroup') / relative / 'io.max'
    devs = []
    for name in DISKS:
        info = os.stat(name)
        if not stat.S_ISBLK(info.st_mode):
            raise RuntimeError('Expected a physical block device')
        devs.append(f'{os.major(info.st_rdev)}:{os.minor(info.st_rdev)}')
    return {'path': str(io_file), 'limits': validate_io_max(io_file.read_text(), devs)}


def identities():
    required = [SELF, WORKER, PROJECT/'moe_am/c4_guarded_docker_v1.py',
                PROJECT/'moe_am/local_single_pipeline.py', PROJECT/'moe_am/guard.py',
                PROJECT/'moe_am/joint_guard.py', PROJECT/'moe_am/history_capture_v2.py',
                PROJECT/'moe_am/common.py', PROJECT/'moe_am/bootstrap.py',
                PROJECT/'moe_am/spec.py', PROJECT/'moe_am/five_core_gate_boundary.py',
                PROJECT/'moe_am/five_core_evaluation.py',
                PROJECT/'tests/test_local_first_rms_ab_v1.py',
                PROJECT/'tests/test_local_first_rms_ab_cpu_guard_v1.py']
    if any(p.is_symlink() or not p.is_file() for p in required):
        raise ValueError('Required launcher or worker source is missing')
    return {str(p): sha_file(p) for p in required}


def validate_unittest_log(text):
    """Reject incomplete, skipped or unexpectedly changed test inventories."""
    if not isinstance(text, str):
        raise ValueError('Fixed-image test log must be text')
    lines = text.splitlines()
    ok_lines = [line for line in lines if re.fullmatch(
        r'test_[A-Za-z0-9_]+ \(tests\.[A-Za-z0-9_.]+\) \.\.\. ok', line)]
    summaries = [line for line in lines if re.fullmatch(r'Ran [0-9]+ tests? in [0-9.]+s', line)]
    if (len(ok_lines) != EXPECTED_TEST_COUNT or len(set(ok_lines)) != EXPECTED_TEST_COUNT
            or len(summaries) != 1 or not summaries[0].startswith(f'Ran {EXPECTED_TEST_COUNT} tests ')
            or not lines or lines[-1] != 'OK'
            or any(re.search(r'\b(skip(?:ped)?|expected failures?|unexpected success(?:es)?)\b', line,
                             flags=re.IGNORECASE) for line in lines)):
        raise ValueError('Fixed-image tests incomplete, skipped or inventory differs')
    return {'passed': True, 'test_count': EXPECTED_TEST_COUNT, 'skipped': 0,
            'modules': list(TEST_MODULES)}


def run():
    limits = assert_host_io_cap()
    if EXECUTION.is_symlink() or OUTPUT.is_symlink():
        raise ValueError('Experiment output cannot be a symlink')
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'launcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUTPUT.exists() or (EXECUTION/'accepted.json').exists()
                or (EXECUTION/'launcher_config.json').exists()):
            raise FileExistsError('Prior output retained; inspect rather than overwrite')
        sources = identities()
        budget(RESULT_ALLOWANCE, execution=EXECUTION)
        atomic_json(EXECUTION/'launcher_config.json', {
            'worker_module': MODULE, 'output': str(OUTPUT), 'gpu': False,
            'host_io': limits, 'sources': sources, 'created_at': now(),
            'image_digest': BASE_IMAGE, 'cpus': 2, 'memory_bytes': 4 << 30,
            'cuda_visible_devices': '', 'omp_threads': 2, 'mkl_threads': 2,
            'openblas_threads': 2, 'poll_interval_seconds': 2,
            'recovery': 'No automatic retry; preserve incomplete attempt',
        })
        with BudgetMonitor(directory=EXECUTION/'guard', execution=EXECUTION) as monitor:
            monitor.wait(gpu=False)
            test_attempt = run_cpu_container(monitor, [
                'env', 'CUDA_VISIBLE_DEVICES=', 'python3', '-m', 'unittest', '-v',
                *TEST_MODULES,
            ], label='local-first-rms-ab-cpu-tests')
            if identities() != sources:
                raise ValueError('Launcher or worker source changed during tests')
            test_log = test_attempt/'worker.log'
            test_result = validate_unittest_log(test_log.read_text())
            preflight = dict(test_result, sources=sources, test_attempt=str(test_attempt),
                             test_log_sha256=sha_file(test_log),
                             attempt_complete_sha256=sha_file(test_attempt/'complete.json'),
                             release_sha256=sha_file(test_attempt/'release.json'), time=now())
            atomic_json(EXECUTION/'preflight.json', preflight)
            budget(RESULT_ALLOWANCE, execution=EXECUTION)
            if identities() != sources:
                raise ValueError('Launcher or worker source changed before replay')
            attempt = run_cpu_container(monitor, [
                'env', 'CUDA_VISIBLE_DEVICES=', 'python3', '-m', MODULE,
                '--lease', str(monitor.path), '--output', str(OUTPUT),
            ], label='local-first-rms-ab-cpu')
        if identities() != sources:
            raise ValueError('Launcher or worker source changed during run')
        summary = OUTPUT/'summary.json'
        events = OUTPUT/'events.jsonl.gz'
        if (summary.is_symlink() or events.is_symlink()
                or not summary.is_file() or not events.is_file()):
            raise ValueError('Worker did not publish a complete result')
        result = read_json(summary)
        if (result.get('passed') is not True or result.get('device') != 'cpu'
                or result.get('timing_measured') is not False
                or result.get('events_sha256') != sha_file(events)):
            raise ValueError('Replay summary or event checksum is invalid')
        budget(execution=EXECUTION)
        accepted = {'passed': True, 'gpu': False, 'time': now(),
                    'summary_sha256': sha_file(summary), 'events_sha256': sha_file(events),
                    'sources': sources, 'attempt': str(attempt),
                    'preflight_sha256': sha_file(EXECUTION/'preflight.json'),
                    'attempt_complete_sha256': sha_file(attempt/'complete.json'),
                    'release_sha256': sha_file(attempt/'release.json')}
        atomic_json(EXECUTION/'accepted.json', accepted)
        return accepted


def status():
    receipt = EXECUTION/'accepted.json'
    return {'accepted': read_json(receipt) if receipt.is_file() else None,
            'preflight': read_json(EXECUTION/'preflight.json') if (EXECUTION/'preflight.json').is_file() else None,
            'output_exists': OUTPUT.exists(), 'execution': str(EXECUTION), 'gpu': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'status'))
    args = parser.parse_args()
    print(json.dumps(run() if args.command == 'run' else status(), sort_keys=True))


if __name__ == '__main__':
    main()
