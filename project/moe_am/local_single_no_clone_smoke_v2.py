"""Independent no-clone smoke with post-drain diagnostic lifetime release.

The v1 failure and its outputs remain untouched. This worker reuses its guarded
native-forward checks under a separate result identity; once clone comparison
finishes, the retained observer no longer owns the actor/index or snapshots.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import BusinessBusy,atomic_json,now,read_json

ROOT=Path('/opt/moe/data/results/local_single_no_clone_smoke_v2')
EXTRA=frozenset(('moe_am/local_single_no_clone_smoke_v2.py',
                 'tests/test_local_single_no_clone_smoke_v2.py'))


def _release_after_verify(original):
    """Drop diagnostic strong references only after the actor has drained.

    The reused v1 trial calls this method after its native model/actor/stream
    drain. A failing verification still fails the stage; cleanup must not
    convert a failed check into a success.
    """
    def verify(observer):
        count=len(observer.audit_pairs)
        try:
            result=original(observer)
        finally:
            observer.audit_pairs.clear()
            observer.actor=None
            observer.prediction_stream=None
        result.update({'released_post_drain_actor_reference':True,
                       'released_post_drain_snapshot_pairs':count})
        return result
    return verify


def run(job):
    if (job.get('stage')!='noclone_smoke' or job.get('gpu') is not True
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve() or ROOT.is_symlink()):
        raise ValueError('Expected guarded no-clone V2 smoke in its dedicated directory')
    from . import local_single_no_clone_smoke as previous
    from .local_single_no_clone_v2 import NoCloneObserverV2
    cls=NoCloneObserverV2;name='verify_snapshots_after_drain'
    inherited=name not in cls.__dict__;old=cls.__dict__.get(name,getattr(cls,name))
    old_root,old_required=previous.ROOT,previous.REQUIRED
    try:
        previous.ROOT=ROOT;previous.REQUIRED=frozenset(old_required)|EXTRA
        setattr(cls,name,_release_after_verify(old))
        return previous.run(job)
    finally:
        if inherited:delattr(cls,name)
        else:setattr(cls,name,old)
        previous.ROOT,previous.REQUIRED=old_root,old_required


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',type=Path,required=True)
    args=parser.parse_args();job=read_json(args.job)
    try:
        result=run(job)
        print(json.dumps({'stage':'noclone_smoke','version':2,'passed':result['passed']}),flush=True)
    except BusinessBusy:raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir'])/'noclone_smoke_v2_error.json',{
            'stage':job.get('stage'),'identity':job.get('identity'),
            'error_type':type(exc).__name__,'error':str(exc),'time':now()})
        raise


if __name__=='__main__':main()
