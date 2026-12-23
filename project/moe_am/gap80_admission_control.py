"""Controlled FineMoE-style prefetch submission comparison on the fixed WildChat 80."""
import argparse
import fcntl
import inspect
import shutil
import subprocess
import sys
from pathlib import Path

from . import cache_followup_queue as queue, gap80_control as original
from .common import atomic_json, digest, now, read_json, sha_file
from .paper_wildchat_supervisor import budget as measure_disk_budget

ROOT = original.ROOT.with_name('deepseek_wildchat_native_admission80_v1')
EXECUTION = original.EXECUTION.with_name(ROOT.name)
PROJECT = original.PROJECT
UNIT = 'moe-wildchat-native-admission80-v1'


def budget(extra=0):
    return measure_disk_budget(extra, root=ROOT, execution=EXECUTION)


def publish(phase, **detail):
    atomic_json(ROOT/'status.json', dict(phase=phase, updated=now(), **detail))


def configuration():
    current = original.configuration()
    verified = read_json(original.ROOT/'config.json')
    if current != verified:
        raise ValueError('Mismatch with original WildChat 80 cohort or method')
    previous = read_json(original.ROOT/'diagnostic/complete.json')
    if previous.get('passed') is not True or previous.get('completed') != 80:
        raise ValueError('Original 80-request reference is incomplete')
    paths = set(current['sources'])
    for pattern in ('moe_am/gap80_*admission*.py', 'moe_am/gap80_*admission*.cpp',
                    'tests/test_gap80_*admission*.py'):
        paths.update(str(p.relative_to(PROJECT)) for p in PROJECT.glob(pattern))
    return dict(current, schema='wildchat-native-admission80-v1',
                kind='unprobed paired formal runs and separate instrumented repeats',
                original_root=str(original.ROOT),
                original_config_sha256=sha_file(original.ROOT/'config.json'),
                original_reference_sha256=sha_file(original.ROOT/'diagnostic/complete.json'),
                variants=['python', 'native'], formal_requests_per_variant=80,
                bootstrap_resamples=2000, bootstrap_seed=17,
                finemoe_reference_commit='80717e96e6f52aaad6032b8844d6973a2daccca6',
                sources={name:sha_file(PROJECT/name) for name in sorted(paths)})


def guarded_stage():
    src = inspect.getsource(queue.stage_attempt)
    entry = "'moe_am.cache_followup_live'"
    if src.count(entry) != 1:
        raise RuntimeError('Cannot identify the single guarded GPU entry')
    env = dict(queue.stage_attempt.__globals__, ROOT=ROOT, EXECUTION=EXECUTION,
               budget=budget, publish=publish)
    exec(compile(src.replace(entry, "'moe_am.gap80_admission_worker'"), __file__, 'exec'), env)
    return env['stage_attempt']


def build():
    subprocess.run([sys.executable, '-B', '-m', 'moe_am.gap80_native_admission', 'build'], check=True)
    suites = sorted((PROJECT/'tests').glob('test_gap80_*admission*.py'))
    for suite in suites:
        subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-s',
                        str(suite.parent), '-p', suite.name, '-v'], check=True)
    binaries = list((EXECUTION/'native').rglob('*.so'))
    if not binaries:
        raise RuntimeError('Missing compiled admission module')
    atomic_json(ROOT/'build/complete.json', dict(passed=True, finished=now(),
                binaries={str(path):sha_file(path) for path in binaries},
                test_modules=[p.name for p in suites]))


def run():
    from .gap80_admission_report import report
    from .paper1600_run_control import require_controller_limits
    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            cfg = configuration()
            frozen = ROOT/'config.json'
            if frozen.exists() and read_json(frozen) != cfg:
                raise ValueError('The saved run belongs to another source revision')
            if not frozen.exists():
                budget(2 << 20)
                atomic_json(frozen, cfg)
                for rel in cfg['sources']:
                    dest = EXECUTION/'source'/rel
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    shutil.copyfile(PROJECT/rel, dest)
            stage = guarded_stage()
            publish('build')
            build_proof = ROOT/'build/complete.json'
            stage('admission80_build', build_proof,
                  ['python3', '-B', '-m', 'moe_am.gap80_admission_control', 'build'])
            publish('compare', pairs=80)
            proof = ROOT/'benchmark/complete.json'
            job = dict(stage='bench80', policy='none', arm='local', round=0,
                       binding=digest(cfg), config_sha256=sha_file(frozen))
            result = stage('admission80_compare', proof, None, gpu=True, job=job)
            if result['completed'] != 160:
                raise ValueError('Expected 160 paired formal runs')
            publish('report')
            report(ROOT)
            output = ROOT/'report/summary.md'
            atomic_json(ROOT/'complete.json', dict(passed=True, pairs=80, worker_sha256=sha_file(proof),
                        build_sha256=sha_file(build_proof), report_sha256=sha_file(output)))
            publish('complete', report=str(output))
        except BaseException as exc:
            publish('interrupted', error=repr(exc))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run','build','status','report'))
    cmd = parser.parse_args().command
    if cmd == 'status':
        status = ROOT/'status.json'
        print(read_json(status) if status.exists() else '未启动')
    elif cmd == 'report':
        from .gap80_admission_report import report
        report(ROOT)
    elif cmd == 'build':
        build()
    else:
        run()
