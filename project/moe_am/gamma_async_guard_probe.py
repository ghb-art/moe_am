"""Self-contained GPU preemption probe; never touches business services.

The only simulated demand is a private flag watched by this probe's monitor.
The worker intentionally holds an initialized CUDA context until the guarded
launcher terminates its own uniquely bound container.
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file
from .gamma_async_guard import EXECUTION, OUTPUT, GammaBudgetMonitor, run_budget, run_gpu_container
from .history_prediction import configure
from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
from .local_single_pipeline import MODEL

PROBE = EXECUTION/'private_gpu_probe'
READY = PROBE/'private_busy.json'


class PrivateProbeMonitor(GammaBudgetMonitor):
    def _combine_visibility(self, state, **kwargs):
        result = super()._combine_visibility(state, **kwargs)
        if READY.is_file():
            result['idle'] = False
            result['gpu_service_blockers'] = list(result.get('gpu_service_blockers', []))+['private_probe_signal']
        return result


def worker(lease):
    import torch
    check_lease(lease)
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != 'NVIDIA L20':
        raise RuntimeError('Private probe requires the intended CUDA device')
    value = torch.ones((1024,), device='cuda:0')
    value.add_(1); torch.cuda.synchronize()
    # Leave enough time for the owner sampler to observe the actual CUDA PID.
    time.sleep(2)
    atomic_json(READY, {'private':True,'cuda_initialized':True,'time':now()})
    while True:
        time.sleep(.1)


def run():
    assert_host_io_cap()
    if PROBE.is_symlink() or READY.exists() or (PROBE/'complete.json').exists():
        raise FileExistsError('Prior probe evidence retained')
    PROBE.mkdir(parents=True,exist_ok=True)
    run_budget(additional=8 << 20)
    contract = OUTPUT/'receipts'/'contracts.json'
    if not contract.is_file() or read_json(contract).get('passed') is not True:
        raise ValueError('Fixed-image contracts must pass before the GPU probe')
    sources = [Path(__file__), Path('/opt/moe/project/moe_am/gamma_async_guard.py')]
    source_hashes = {str(p):sha_file(p) for p in sources}
    for source in sources:
        target = PROBE/source.name
        shutil.copy2(source,target)
        if sha_file(target) != source_hashes[str(source)]:
            raise ValueError('Probe source snapshot differs')
    with PrivateProbeMonitor() as monitor:
        configure(monitor, OUTPUT, MODEL)
        try:
            run_gpu_container(monitor, ['python','-m','moe_am.gamma_async_guard_probe',
                              'worker','--lease',str(monitor.path)], label='gamma-private-preemption')
        except BusinessBusy:
            pass
        else:
            raise RuntimeError('Private probe was not preempted')
    attempts = sorted((EXECUTION/'guard'/'attempts').glob('gamma-private-preemption_*'))
    if len(attempts) != 1 or not READY.is_file():
        raise RuntimeError('Private preemption evidence is missing or ambiguous')
    attempt = attempts[0]
    release, done = read_json(attempt/'release.json'), read_json(attempt/'complete.json')
    if (done.get('business_revoked') is not True or release.get('released') is not True
            or release.get('gpu_release',{}).get('verified') is not True
            or not release.get('observed_owned_gpu_processes')
            or (EXECUTION/'gpu_inflight_or_unknown.json').exists()):
        raise RuntimeError('Private GPU preemption or context release was not proven')
    if any(sha_file(p) != wanted for p,wanted in source_hashes.items()):
        raise RuntimeError('Probe source changed while running')
    record = {'passed':True,'private_signal_only':True,'cuda_context_observed':True,
              'owned_container_released':True,'gpu_context_release_verified':True,
              'attempt':str(attempt),'release_sha256':sha_file(attempt/'release.json'),
              'attempt_sha256':sha_file(attempt/'complete.json'),
              'ready_sha256':sha_file(READY),'sources':source_hashes,
              'contracts_sha256':sha_file(contract),'time':now(),
              'limitation':'Polling and driver/daemon failure do not guarantee instantaneous release.'}
    atomic_json(PROBE/'complete.json',record)
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('run','worker'))
    parser.add_argument('--lease')
    args=parser.parse_args()
    if args.command == 'worker':
        if not args.lease: parser.error('worker requires a live lease')
        worker(args.lease)
    else:
        print(run())


if __name__ == '__main__': main()
