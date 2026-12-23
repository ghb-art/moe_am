"""Measure WildChat Top-5 attention boundaries with warm layered LRU."""
import argparse
import fcntl
import inspect
import shutil
import subprocess
import sys

from . import cache_followup_queue as queue, gap80_control as original, gap80_rankcap_control as reference
from .common import atomic_json, digest, now, read_json, sha_file
from .paper_wildchat_supervisor import budget as disk_budget

ROOT = original.ROOT.with_name('deepseek_wildchat_cached_attention_window_v1')
EXECUTION = original.EXECUTION.with_name(ROOT.name)
PROJECT = original.PROJECT


def budget(extra=0):
    return disk_budget(extra,root=ROOT,execution=EXECUTION)


def publish(phase,**detail):
    atomic_json(ROOT/'status.json',dict(phase=phase,updated=now(),**detail))


def configuration():
    cfg=read_json(original.ROOT/'config.json')
    if cfg!=original.configuration():
        raise ValueError('Original WildChat model, history, inputs or sources changed')
    base=reference.ROOT
    ref_cfg=read_json(base/'config.json')
    if ref_cfg['order_sha256']!=cfg['order_sha256'] or not read_json(base/'complete.json')['passed']:
        raise ValueError('Missing matching Top-5 execution')
    source=set(cfg['sources']) | set(ref_cfg['sources'])
    for name in ('moe_am/gap80_attention_window_probe.py', 'moe_am/gap80_cached_window_control.py',
                 'moe_am/gap80_cached_window_worker.py', 'tests/test_gap80_attention_window*.py'):
        source.update(str(f.relative_to(PROJECT)) for f in PROJECT.glob(name))
    return dict(cfg,schema='wildchat-cached-attention-window-v1',mode='lru',resident_layers=[1],
                warm_across_requests=True,expected_initial_resident_experts=64,reference_root=str(base),
                reference_sha256=sha_file(base/'benchmark/complete.json'),
                original_config_sha256=sha_file(original.ROOT/'config.json'),original_root=str(original.ROOT),
                variant='top5',prefetch_top_k=5,targets=list(range(2,27)),diagnostic_requests=8,
                kind='instrumented adjacent GPU attention windows; not formal end-to-end timing',
                window='same decode: previous self-attention post to next self-attention pre on model stream',
                sources={s:sha_file(PROJECT/s) for s in sorted(source)})


def run():
    from .paper1600_run_control import require_controller_limits
    require_controller_limits()
    ROOT.mkdir(parents=True,exist_ok=True)
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            cfg=configuration()
            frozen=ROOT/'config.json'
            if frozen.exists() and cfg!=read_json(frozen):
                raise ValueError('Frozen configuration changed')
            if not frozen.exists():
                budget(2<<20)
                atomic_json(frozen,cfg)
                for name in cfg['sources']:
                    dest=EXECUTION/'source'/name
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(PROJECT/name,dest)
            publish('tests')
            subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_gap80_*window*.py','-v'],check=True)
            publish('diagnose',variant='top5',requests=8)
            # Keep the existing container admission and release protocol; only replace the worker entry point.
            src=inspect.getsource(queue.stage_attempt)
            name="'moe_am.cache_followup_live'"
            if src.count(name)!=1:
                raise RuntimeError('Cannot locate the guarded worker')
            namespace=dict(queue.stage_attempt.__globals__,ROOT=ROOT,EXECUTION=EXECUTION,publish=publish,budget=budget)
            exec(compile(src.replace(name,"'moe_am.gap80_cached_window_worker'"),__file__,'exec'),namespace)
            proof=ROOT/'diagnostic/complete.json'
            job=dict(stage='cached_attention_window',policy='lru',arm='local',round=0,config_sha256=sha_file(frozen),binding=digest(cfg))
            result=namespace['stage_attempt']('cached_window_top5',proof,None,gpu=True,job=job)
            if result['completed']!=8:
                raise ValueError('Wrong number of diagnostic requests')
            publish('collected',owner=str(ROOT/'owners/cached_window_top5.json'))
        except BaseException as exc:
            publish('interrupted',error=repr(exc))
            raise


def finalize():
    from .gap80_cached_window_report import report
    from .paper1600_run_control import require_controller_limits
    require_controller_limits()
    proof = ROOT/'diagnostic/complete.json'
    owner = read_json(ROOT/'owners/cached_window_top5.json')
    if not read_json(proof)['passed'] or owner['sha256'] != sha_file(proof):
        raise RuntimeError('Missing accepted GPU run')
    queue.checked_outputs(proof.parent, read_json(proof)['files'])
    publish('report')
    report(ROOT, budget=budget)
    atomic_json(ROOT/'complete.json', dict(passed=True, requests=8, worker_sha256=sha_file(proof),
                report_sha256=sha_file(ROOT/'report/summary.md'),
                report_source_sha256=sha_file(PROJECT/'moe_am/gap80_cached_window_report.py')))
    publish('complete', report=str(ROOT/'report/summary.md'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('run','report','status'))
    cmd=p.parse_args().command
    if cmd=='run':
        run()
    elif cmd=='report':
        finalize()
    else:
        f=ROOT/'status.json'
        print(read_json(f) if f.exists() else '未启动')
