"""Guarded Top-6 versus Top-5 speculative submission test on the WildChat repeat80."""
import argparse
import fcntl
import inspect
import shutil
import subprocess
import sys

from . import cache_followup_queue as queue, gap80_control as original
from .common import atomic_json, digest, now, read_json, sha_file
from .paper_wildchat_supervisor import budget as measure_disk_budget

ROOT = original.ROOT.with_name('deepseek_wildchat_rankcap80_v1')
EXECUTION = original.EXECUTION.with_name(ROOT.name)
PROJECT = original.PROJECT


def budget(extra=0):
    return measure_disk_budget(extra, root=ROOT, execution=EXECUTION)


def publish(phase, **detail):
    atomic_json(ROOT/'status.json', dict(phase=phase, updated=now(), **detail))


def configuration():
    current = original.configuration()
    if current != read_json(original.ROOT/'config.json'):
        raise ValueError('WildChat reference inputs, model or prediction settings changed')
    proof = original.ROOT/'diagnostic/complete.json'
    if read_json(proof).get('completed') != 80 or not read_json(proof).get('passed'):
        raise ValueError('Incomplete original trace collection')
    paths = set(current['sources'])
    for pattern in ('moe_am/gap80_rankcap*.py','tests/test_gap80_rankcap*.py'):
        paths.update(str(p.relative_to(PROJECT)) for p in PROJECT.glob(pattern))
    paths.update(('moe_am/gap80_admission_worker.py', 'moe_am/gap80_stall_probe.py',
                  'moe_am/gap80_windows.py','moe_am/gap80_admission_report.py'))
    return dict(current, schema='wildchat-rankcap80-v1', variants=['top6','top5'],
                kind='unprobed paired formal run plus eight instrumented paired repeats',
                controls='same original Python scheduler, true/predicted top six, common 895 slots, one transfer credit',
                intervention='eligible score-ranked prefix only, no backfill, FULL protection set',
                original_root=str(original.ROOT), original_config_sha256=sha_file(original.ROOT/'config.json'),
                reference_sha256=sha_file(proof), bootstrap_seed=17, bootstrap_resamples=2000,
                sources={s:sha_file(PROJECT/s) for s in sorted(paths)})


def guarded_stage():
    src = inspect.getsource(queue.stage_attempt)
    entry = "'moe_am.cache_followup_live'"
    if src.count(entry) != 1:
        raise RuntimeError('Expected one guarded worker entry')
    env = dict(queue.stage_attempt.__globals__, ROOT=ROOT, EXECUTION=EXECUTION,
               budget=budget, publish=publish)
    exec(compile(src.replace(entry, "'moe_am.gap80_rankcap_worker'"), __file__, 'exec'), env)
    return env['stage_attempt']


def run():
    from .gap80_rankcap_report import report, original_ranks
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
                raise ValueError('Configuration differs from the existing run')
            if not frozen.exists():
                budget(2 << 20)
                atomic_json(frozen,cfg)
                for rel in cfg['sources']:
                    dest=EXECUTION/'source'/rel
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    shutil.copyfile(PROJECT/rel,dest)
            publish('check')
            subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests',
                            '-p','test_gap80_rankcap*.py','-v'],check=True)
            original_ranks(ROOT,original.ROOT)
            stage = guarded_stage()
            proof = ROOT/'benchmark/complete.json'
            publish('compare', pairs=80)
            job = dict(stage='rankcap80',policy='none',arm='local',round=0,
                       binding=digest(cfg),config_sha256=sha_file(frozen))
            result = stage('rankcap80_compare',proof,None,gpu=True,job=job)
            if result['completed']!=160:
                raise ValueError('Incomplete paired run')
            publish('report')
            report(ROOT)
            output=ROOT/'report/summary.md'
            atomic_json(ROOT/'complete.json',dict(passed=True,pairs=80,worker_sha256=sha_file(proof),
                        report_sha256=sha_file(output)))
            publish('complete',report=str(output))
        except BaseException as exc:
            publish('interrupted',error=repr(exc))
            raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('run','report','status'))
    cmd=p.parse_args().command
    if cmd=='run':
        run()
    elif cmd=='report':
        from .gap80_rankcap_report import report
        report(ROOT)
    else:
        f=ROOT/'status.json'
        print(read_json(f) if f.exists() else '未启动')
