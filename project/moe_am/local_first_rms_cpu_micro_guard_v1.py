"""Business-priority, no-GPU launcher for short CPU RMS timing only."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import re

from .c4_guarded_docker_v1 import run_cpu_container
from .common import atomic_json, now, read_json, sha_file
from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
from .local_single_pipeline import BudgetMonitor, budget
from .spec import BASE_IMAGE

ROOT = Path('/opt/moe/project')
EXECUTION = Path('/opt/moe/data/execution/local_first_rms_cpu_micro_v1')
OUTPUT = Path('/opt/moe/data/results/local_first_rms_cpu_micro_v1')
MODULE = 'moe_am.local_first_rms_cpu_micro_v1'
TEST_MODULES = ('tests.test_local_first_rms_ab_v1',
                'tests.test_local_first_rms_gate_proxy_v1',
                'tests.test_local_first_rms_cpu_micro_v1')
TEST_COUNT = 25


def validate_test_log(text):
    lines = text.splitlines()
    ok = [line for line in lines if re.fullmatch(
        r'test_[A-Za-z0-9_]+ \(tests\.[A-Za-z0-9_.]+\) \.\.\. ok', line)]
    sums = [line for line in lines if re.fullmatch(r'Ran [0-9]+ tests? in [0-9.]+s', line)]
    if (len(ok) != TEST_COUNT or len(set(ok)) != TEST_COUNT or len(sums) != 1
            or not sums[0].startswith(f'Ran {TEST_COUNT} tests ') or not lines or lines[-1] != 'OK'
            or any(re.search(r'\b(skip(?:ped)?|expected failures?|unexpected success(?:es)?)\b', x,
                             flags=re.IGNORECASE) for x in lines)):
        raise ValueError('Fixed-image tests skipped, incomplete or inventory changed')
    return {'test_count': TEST_COUNT, 'skipped': 0, 'modules': list(TEST_MODULES)}


def identities():
    names = ('moe_am/local_first_rms_cpu_micro_v1.py',
             'moe_am/local_first_rms_cpu_micro_guard_v1.py',
             'moe_am/local_first_rms_ab_v1.py', 'moe_am/local_first_rms_gate_proxy_v1.py',
             'moe_am/local_first_rms_ab_cpu_guard_v1.py', 'moe_am/history_capture_v2.py',
             'moe_am/five_core_gate_boundary.py', 'moe_am/five_core_evaluation.py',
             'moe_am/joint_collector.py', 'moe_am/history_v2_budget.py',
             'moe_am/history_prediction.py', 'moe_am/pipeline.py',
             'moe_am/c4_guarded_docker_v1.py', 'moe_am/local_single_pipeline.py',
             'moe_am/guard.py', 'moe_am/joint_guard.py', 'moe_am/bootstrap.py',
             'moe_am/common.py', 'moe_am/spec.py', 'tests/test_local_first_rms_ab_v1.py',
             'tests/test_local_first_rms_gate_proxy_v1.py',
             'tests/test_local_first_rms_cpu_micro_v1.py')
    files = [ROOT/n for n in names]
    if any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError('Missing or unsafe frozen CPU source')
    return {str(p): sha_file(p) for p in files}


def run():
    caps = assert_host_io_cap()
    if OUTPUT.is_symlink() or EXECUTION.is_symlink(): raise ValueError('Unsafe output path')
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'launcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if OUTPUT.exists() or (EXECUTION/'launcher_config.json').exists():
            raise FileExistsError('Prior attempt retained; inspect rather than overwrite')
        sources = identities(); budget(64 << 20, execution=EXECUTION)
        atomic_json(EXECUTION/'launcher_config.json', {'gpu': False, 'image_digest':BASE_IMAGE,
            'cpus':2, 'memory_bytes':4 << 30, 'omp_threads':2, 'mkl_threads':2,
            'openblas_threads':2, 'cuda_visible_devices':'', 'host_io':caps,
            'worker':MODULE, 'output':str(OUTPUT), 'sources':sources, 'created_at':now(),
            'recovery':'No automatic retry; keep incomplete attempt'})
        with BudgetMonitor(directory=EXECUTION/'guard', execution=EXECUTION) as monitor:
            monitor.wait(gpu=False)
            test = run_cpu_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=',
                'python3', '-m', 'unittest', '-v', *TEST_MODULES], label='rms-cpu-micro-tests')
            if sources != identities(): raise ValueError('Source changed during tests')
            log = test/'worker.log'; result = validate_test_log(log.read_text())
            atomic_json(EXECUTION/'preflight.json', dict(result, passed=True, sources=sources,
                attempt=str(test), log_sha256=sha_file(log),
                complete_sha256=sha_file(test/'complete.json'), release_sha256=sha_file(test/'release.json')))
            budget(64 << 20, execution=EXECUTION)
            if sources != identities(): raise ValueError('Source changed before worker')
            attempt = run_cpu_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=',
                'python3', '-m', MODULE, '--lease', str(monitor.path), '--output', str(OUTPUT)],
                label='rms-cpu-micro')
        if sources != identities(): raise ValueError('Source changed during worker')
        summary, events = OUTPUT/'summary.json', OUTPUT/'timing_events.jsonl.gz'
        result = read_json(summary)
        if (result.get('passed') is not True or result.get('gpu_used') is not False
                or result.get('device') != 'cpu' or result.get('events_sha256') != sha_file(events)
                or result.get('events') != 3000):
            raise ValueError('CPU micro result did not validate')
        accepted = {'passed':True, 'gpu':False, 'summary_sha256':sha_file(summary),
            'events_sha256':sha_file(events), 'preflight_sha256':sha_file(EXECUTION/'preflight.json'),
            'complete_sha256':sha_file(attempt/'complete.json'),
            'release_sha256':sha_file(attempt/'release.json'), 'sources':sources, 'time':now()}
        atomic_json(EXECUTION/'accepted.json', accepted)
        return accepted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'status'))
    args = parser.parse_args()
    if args.command == 'run': result = run()
    else: result = {'accepted':read_json(EXECUTION/'accepted.json') if (EXECUTION/'accepted.json').is_file() else None,
                    'output_exists':OUTPUT.exists(), 'gpu':False}
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__': main()
