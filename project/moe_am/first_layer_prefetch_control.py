"""Operational continuation: preserve CPU science, repair builder metadata.

Also applies the same existing26 MLP boundary hooks to the extension as both
retained controls. No frozen source, prediction mathematics or old result changes.
"""
from contextlib import contextmanager
from pathlib import Path
import argparse,shutil
from .common import atomic_json,read_json,sha_file,digest,now
from . import first_layer_prefetch as main


def config():
    parent=main.freeze()
    cfg=dict(parent_identity=parent['identity'],source_sha256=sha_file(Path(__file__)),
        changes=['Assign builder returned prepared/records/layout metadata to context',
                 'Use identical retained26 MLP boundary hooks for extended arm'],
        CPU_science_reused_unchanged=True,source=__file__)
    cfg['identity']=digest(cfg);path=main.ROOT/'operational_config.json'
    if path.exists():
        if read_json(path)!=cfg:raise ValueError('Operational source changed')
    else:
        atomic_json(path,cfg);p=main.EX/'operational_source'/cfg['identity'];p.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(__file__,p/Path(__file__).name)
    return cfg


@contextmanager
def worker_scope():
    from . import cpu_background_model as model,first_layer_prefetch_live as live
    from .cache_ablation_live import boundary_scope
    before_build,before_run=model.build,live.run
    def build(*args,**kwargs):
        result=before_build(*args,**kwargs);ctx=result[0]
        ctx.layout,ctx.records,ctx.prepared=result[1],result[5],result[6]
        return result
    def run(ctx,*args,**kwargs):
        with boundary_scope(ctx,no_reuse=False) as tracker:
            result=before_run(ctx,*args,**kwargs)
        result['cache_reuse_audit']=tracker.summary(result['decode_steps'])
        result['common_boundary_hooks_per_layer']=1
        return result
    model.build,live.run=build,run
    try:yield
    finally:model.build,live.run=before_build,before_run


@contextmanager
def launcher_scope():
    from . import gamma_async_guard as guard
    before=guard.run_gpu_container
    def run(monitor,argv,**kwargs):
        argv=['moe_am.first_layer_prefetch_control' if x=='moe_am.first_layer_prefetch' else x for x in argv]
        return before(monitor,argv,**kwargs)
    guard.run_gpu_container=run
    try:yield
    finally:guard.run_gpu_container=before


def run():
    cfg=config()
    with launcher_scope():
        for stage in ('prepare','measure','report'):main.launch(stage)
    atomic_json(main.ROOT/'complete.json',dict(passed=True,identity=main.freeze()['identity'],
        operational_identity=cfg['identity'],resources=main.budget(),automatic_resume=False,at=now()))
    atomic_json(main.ROOT/'status.json',dict(phase='complete',automatic_resume=False,at=now()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','measure','status'));p.add_argument('--worker',action='store_true');p.add_argument('--lease-path');a=p.parse_args()
    if a.worker:
        config()
        with worker_scope():main.worker(a.command,a.lease_path)
    elif a.command=='run':run()
    elif a.command=='status':print(read_json(main.ROOT/'status.json'))
    else:
        config()
        with launcher_scope():main.launch(a.command)
