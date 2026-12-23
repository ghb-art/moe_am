"""Read-only dual-intent status and disabled guarded recovery entry point.

The interrupted-mode stop proof source is not yet wired to the running
supervisor. Never authorize automatic recovery based solely on this module.
"""
import argparse
import json
from pathlib import Path

from . import coarse_1000_layer1 as study
from . import coarse1000_layer1_dual_recovery as recovery
from .coarse1000_layer1_recovery_probe import RecoveryProbe,stop_proof_loader,verified_stop_digest
from .coarse1000_layer1_docker_adapter import global_experiment_lock
from .common import read_json,sha_file

RECOVERY_CLI_READY=False


def status():
    path=study.EX/recovery.INFLIGHT_MARKER
    if path.is_symlink():raise RuntimeError('Unsafe in-flight marker')
    if not path.exists():return {'marker_present':False,'production_recovery_enabled':False}
    if not path.is_file():raise RuntimeError('Unknown in-flight marker state')
    data=read_json(path)
    try:stop_sha=verified_stop_digest(data)
    except RuntimeError:stop_sha=None
    return {'marker_present':True,'marker_sha256':sha_file(path),'identity':data.get('identity'),
            'schema':data.get('schema'),'stop_evidence_sha256':stop_sha,'production_recovery_enabled':False}


def run(*,identity,marker_sha256,mode,stop_evidence_sha256=None):
    if RECOVERY_CLI_READY is not True or recovery.RECOVERY_PRODUCTION_READY is not True:
        raise RuntimeError('Guarded dual recovery is not enabled; marker remains unchanged')
    if mode not in ('sealed_success','supervised_interruption'):
        raise ValueError('Invalid recovery mode')
    from .history_prediction import configure
    study.budget(65536)
    config=study.verify_config()
    if config['identity']!=identity:raise RuntimeError('Frozen source identity differs')
    marker_path=study.EX/recovery.INFLIGHT_MARKER
    if marker_path.is_symlink() or not marker_path.is_file() or sha_file(marker_path)!=marker_sha256:
        raise RuntimeError('Original marker is missing or changed')
    marker=read_json(marker_path);owners=marker.get('owners')
    if not isinstance(owners,dict) or set(owners)!={'cpu','gpu'}:
        raise RuntimeError('Dual owner marker missing')
    expected={k:{field:owners[k].get(field) for field in ('name','attempt_tag','container_id')}
              for k in ('cpu','gpu')}
    if mode=='supervised_interruption':
        if verified_stop_digest(marker)!=stop_evidence_sha256:
            raise RuntimeError('Supervisor stop evidence SHA differs')
        stop_loader=stop_proof_loader(marker)
    else:
        if stop_evidence_sha256 is not None:raise ValueError('No stop evidence is allowed for sealed completion')
        stop_loader=None
    with study.guarded() as guard:
        with guard.GammaBudgetMonitor(output=study.ROOT,execution=study.EX,poll=1) as monitor:
            configure(monitor,study.ROOT,study.MODEL)
            monitor.wait(gpu=True)
            allowed=lambda: guard.guard.running_allowed(monitor.state)
            def check():
                if allowed() is not True:raise RuntimeError('Platform admission unknown or revoked')
                study.budget()
            check()
            path=study.EX/'recovery'
            if path.is_symlink():raise RuntimeError('Recovery path unsafe')
            path.mkdir(parents=True,exist_ok=True)
            probe=RecoveryProbe(marker=marker,guard=check,stop_proof_loader=stop_loader)
            return recovery.recover(execution=study.EX,recovery_dir=path,identity=identity,
                expected_owners=expected,expected_marker_sha256=marker_sha256,
                lock=global_experiment_lock(allowed),allowed=allowed,budget=study.budget,
                verify_current=probe,mode=mode,stop_evidence_sha256=stop_evidence_sha256,
                verify_sealed=lambda observed,_marker:observed==config['identity'] and
                    study.verify_config()==config and study.completed('validation_evaluate',config),
                verify_interruption=lambda observed,digest:observed==config['identity'] and
                    study.verify_config()==config and digest==verified_stop_digest(marker))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('status','recover'))
    parser.add_argument('--identity')
    parser.add_argument('--marker-sha256')
    parser.add_argument('--stop-evidence-sha256')
    parser.add_argument('--mode',choices=('sealed_success','supervised_interruption'),default='sealed_success')
    args=parser.parse_args()
    if args.command=='status':
        if args.identity or args.marker_sha256 or args.stop_evidence_sha256:parser.error('status accepts no identity arguments')
        print(json.dumps(status(),sort_keys=True));return
    if not args.identity or not args.marker_sha256:parser.error('recover requires identity and marker SHA')
    print(json.dumps(run(identity=args.identity,marker_sha256=args.marker_sha256,mode=args.mode,
                         stop_evidence_sha256=args.stop_evidence_sha256),sort_keys=True))


if __name__=='__main__':main()
