"""Operational-only recovery for an already sealed WildChat GPU collection.

Scientific files, trajectories, old failed attempts and numerical rules remain
unchanged. A separate CPU verification precedes accepting the completed phase.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

from . import wildchat_coarse as campaign, wildchat_spec as spec
from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file

IDENTITY = 'LOCAL_RECOVERY_DISABLED'
ATTEMPT_NAME = 'LOCAL_RECOVERY_DISABLED'
CID = 'LOCAL_RECOVERY_DISABLED'
CONTAINER_NAME = 'LOCAL_RECOVERY_DISABLED'
ERROR = "RuntimeError('Container root PID is not in its cgroup')"


def directory():
    return spec.EXECUTION/'exit_recovery'


def operation_sources():
    base = Path(__file__).parent
    paths = (Path(__file__), base/'coarse_exit_race.py', base.parent/'tests/test_coarse_exit_race.py',
             directory()/'audit_validation_science.py')
    return {str(p):sha_file(p) for p in paths}


def verify_science():
    config = read_json(spec.ROOT/'run_config.json')
    if config['identity']!=IDENTITY or config['sources']!=campaign.sources():
        raise RuntimeError('Frozen WildChat scientific identity changed')
    campaign.verify_contracts()
    return config


def terminal_snapshot():
    attempt = spec.EXECUTION/'guard/attempts'/ATTEMPT_NAME
    original = read_json(attempt/'complete.json')
    release = read_json(attempt/'release.json')
    status = read_json(directory()/'original/status.json')
    if (original['passed'] is not False or original.get('failure')!='RuntimeError'
            or original.get('exit_code')!=0 or original.get('business_revoked') is not False
            or original.get('container_id')!=CID or status.get('error')!=ERROR):
        raise RuntimeError('Original failure is outside the exact exit-race recovery scope')
    if (release.get('released') is not True or release.get('errors')
            or release.get('container_id')!=CID
            or release.get('gpu_release',{}).get('verified') is not True
            or release['gpu_release'].get('remaining_owned_gpu')!=[]):
        raise RuntimeError('Original resource release is not verified')
    response = subprocess.run(['docker','inspect',CID],capture_output=True,text=True,
                              timeout=2,check=True)
    item = json.loads(response.stdout)[0]
    state = item['State']; labels = item['Config'].get('Labels',{})
    original_terminal = read_json(attempt/'terminal.json')
    if (item['Id']!=CID or item['Name']!='/'+CONTAINER_NAME
            or labels.get('moe-am-c4-aux-attempt')!=release['attempt_tag']
            or labels.get('moe-am-experiment')!='true'
            or state.get('StartedAt')!=original_terminal['StartedAt']
            or state.get('FinishedAt')!=original_terminal['FinishedAt']
            or state.get('Running') is not False or state.get('Pid')!=0
            or state.get('ExitCode')!=0 or state.get('OOMKilled') is not False
            or state.get('Status')!='exited' or state.get('Restarting') is not False):
        raise RuntimeError('Original container terminal identity differs')
    return {'passed':True,'at':now(),'container_id':CID,'name':CONTAINER_NAME,'state':state,
            'labels':labels,'image':item['Image'],'original_attempt':str(attempt),
            'original_complete_sha256':sha_file(attempt/'complete.json'),
            'original_release_sha256':sha_file(attempt/'release.json'),
            'original_error':ERROR}


def verify_worker(lease):
    import torch
    torch.set_num_threads(1)
    check_lease(lease);verify_science()
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromName('tests.test_coarse_exit_race'))
    if not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized():
        raise RuntimeError('Operational CPU contracts failed/skipped or initialized CUDA')
    check_lease(lease)
    independent = directory()/'source/_execution/audit_validation_science.py'
    subprocess.run([sys.executable,str(independent)],check=True)
    audit=read_json(directory()/'validation_science_audit.json')
    if not audit.get('passed'):
        raise RuntimeError('Independent original-trajectory audit did not pass')
    # This verifies all original per-request metadata and tensor-file hashes.
    scientific = campaign.scientific_receipt('collect',kind='validation')
    proof = read_json(scientific)
    manifest = read_json(proof['manifest_path'])
    expected = set()
    with (spec.ROOT/'inputs/validation.jsonl').open(encoding='utf8') as stream:
        expected={json.loads(line)['id'] for line in stream}
    actual = [row['id'] for row in manifest['traces']]
    if len(actual)!=80 or set(actual)!=expected or len(set(actual))!=80:
        raise RuntimeError('Sealed validation does not match the exact held-out 80 requests')
    worker = spec.ROOT/'worker_receipts/collect-validation.json'
    receipt=read_json(worker)
    if not receipt.get('passed') or receipt['sources']!=campaign.sources():
        raise RuntimeError('Original scientific worker receipt differs')
    before = read_json(directory()/'original/worker_receipts/collect-validation.json')
    if before!=receipt:
        raise RuntimeError('Scientific worker receipt changed during recovery')
    check_lease(lease)
    atomic_json(directory()/'cpu_verify.json', {
        'passed':True,'at':now(),'tests':result.testsRun,'cuda_initialized':False,
        'science_identity':IDENTITY,'operational_sources':operation_sources(),
        'independent_audit_sha256':sha_file(directory()/'validation_science_audit.json'),
        'scientific_receipt_sha256':sha_file(scientific),
        'worker_receipt_sha256':sha_file(worker),'verified_requests':80,
        'n_decode_total':proof['n_decode_total'],'all_original_trace_hashes_verified':True})


def verify_cpu():
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    verify_science();folder=directory();folder.mkdir(exist_ok=True)
    sources=operation_sources();revision=digest({'science_identity':IDENTITY,'sources':sources})
    for name,expected in sources.items():
        source=Path(name)
        relative=(source.relative_to('/opt/moe/project') if source.is_relative_to('/opt/moe/project')
                  else Path('_execution')/source.name)
        dest=folder/'source'/relative
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copyfile(name,dest)
        if sha_file(dest)!=expected:raise RuntimeError('Operational snapshot changed')
    atomic_json(folder/'revision.json',{'science_identity':IDENTITY,'revision':revision,'sources':sources})
    atomic_json(folder/'terminal_before_cpu.json',terminal_snapshot())
    with campaign.guarded() as guard:
        parent=cpu_monitor_type(guard.GammaBudgetMonitor)
        with parent(output=spec.ROOT,execution=spec.EXECUTION,poll=1) as monitor:
            configure(monitor,spec.ROOT,spec.MODEL)
            argv=['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
                  'OPENBLAS_NUM_THREADS=1','TMPDIR='+str(spec.EXECUTION/'tmp'),
                  'python3','-m','moe_am.coarse_campaign_resume','verify','--worker',
                  '--lease-path',str(monitor.path)]
            while True:
                try:
                    attempt=run_cpu_container(monitor,argv,label='coarse-exit-recovery-verify')
                    break
                except BusinessBusy:monitor.rearm()
    actual=read_json(folder/'cpu_verify.json')
    if not actual.get('passed') or actual['operational_sources']!=operation_sources():
        raise RuntimeError('Actual operational CPU verification is missing or stale')
    atomic_json(folder/'cpu_verify_release.json',{'passed':True,'at':now(),'attempt':str(attempt),
                'proof_sha256':sha_file(folder/'cpu_verify.json'),'revision':revision})


def reconcile():
    verify_science();folder=directory()
    test=read_json(folder/'cpu_verify.json')
    if not test.get('passed') or test['operational_sources']!=operation_sources():
        raise RuntimeError('Current operational verification required')
    terminal=terminal_snapshot();atomic_json(folder/'terminal_after_cpu.json',terminal)
    scientific=campaign.scientific_receipt('collect',kind='validation')
    worker=spec.ROOT/'worker_receipts/collect-validation.json'
    if sha_file(scientific)!=test['scientific_receipt_sha256'] or sha_file(worker)!=test['worker_receipt_sha256']:
        raise RuntimeError('Sealed scientific receipt changed after verification')
    proof={'passed':True,'at':now(),'science_identity':IDENTITY,'measured_requests':80,
           'n_decode_total':test['n_decode_total'],'no_model_rerun':True,
           'original_failed_attempt_preserved':True,'terminal':terminal,
           'operational_revision':read_json(folder/'revision.json')['revision'],
           'cpu_verify_sha256':sha_file(folder/'cpu_verify.json'),
           'cpu_release_sha256':sha_file(folder/'cpu_verify_release.json')}
    atomic_json(folder/'reconciled_validation.json',proof)
    seal=spec.ROOT/'receipts/collect-validation.json'
    if seal.exists():raise RuntimeError('Validation phase is already sealed')
    atomic_json(seal,{'passed':True,'at':now(),'phase':'collect-validation',
        'sources':campaign.sources(),'attempt':terminal['original_attempt'],
        'worker_receipt_sha256':sha_file(worker),'scientific_receipt_sha256':sha_file(scientific),
        'operational_recovery':str(folder/'reconciled_validation.json'),
        'operational_recovery_sha256':sha_file(folder/'reconciled_validation.json'),
        'warning':'Original outer exit-sampling exception preserved; actual worker exit0 and resource release verified.'})


def main():
    raise RuntimeError("Recovery of an unpublished container is disabled.")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('verify','run','status'))
    parser.add_argument('--worker',action='store_true');parser.add_argument('--lease-path')
    args=parser.parse_args()
    if args.worker:
        if args.command!='verify':raise ValueError('Only verification runs as a CPU worker')
        verify_worker(args.lease_path);return
    if args.command=='status':
        print(json.dumps(campaign.status(),ensure_ascii=False,indent=2));return
    verify_cpu()
    if args.command=='verify':return
    reconcile()
    from .coarse_exit_race import campaign_exit_race_control
    with campaign_exit_race_control():campaign.run()


if __name__=='__main__':main()
