"""Guarded tiny CUDA allocator fraction round-trip probe, no model weights."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import re

from .common import atomic_json, check_lease, now, read_json, sha_file
from .local_single_pipeline import REVISION, budget, validate_config, verify
from .deepseek_13gb_native_smoke_v3 import (SampledMemoryGuard, TOTAL_LIMIT_BYTES,
    nvml_compute_processes, validate_tiny_prior)
from .cuda_driver_uuid import verify_current_cuda_uuid

ROOT = Path('/opt/moe/data/results/deepseek_allocator_cap_probe_v2')
STAGE = 'allocator_cap_probe'
ALLOCATOR_LIMIT = 11_000_000_000
HEADROOM = 1 << 20


def cap_roundtrip(total_bytes, limit_bytes):
    """Mirror fixed PyTorch native set/get arithmetic, with exact upper bound."""
    if (type(total_bytes) is not int or type(limit_bytes) is not int
            or not 0 < limit_bytes < total_bytes):
        raise ValueError('Invalid allocator/device byte limits')
    direct_ratio = limit_bytes / total_bytes
    requested = math.nextafter(direct_ratio, 0.0)
    # Pinned PyTorch 2.11 native C++ uses size_t(double_fraction*double_total).
    stored = int(requested * float(total_bytes))
    if not 0 < stored <= limit_bytes:
        raise ValueError('Floating-point setter would exceed requested bytes')
    expected = stored / float(total_bytes)
    exact_reported = Fraction.from_float(expected) * total_bytes
    reported_upper = -(-exact_reported.numerator // exact_reported.denominator)
    return {'device_total_bytes': total_bytes, 'desired_limit_bytes': limit_bytes,
            'direct_ratio_before_nextafter': direct_ratio,
            'request_rule': 'nextafter_toward_zero',
            'requested_fraction': requested, 'predicted_stored_bytes': stored,
            'expected_getter_fraction': expected,
            'ceil_exact_reported_float_times_total_bytes': reported_upper}


def run(job):
    if (job.get('stage') != STAGE or job.get('gpu') is not True or not job.get('lease_path')
            or Path(job.get('output_dir','')).resolve() != ROOT.resolve() or ROOT.is_symlink()
            or job.get('model_revision') != REVISION or not job.get('identity')):
        raise ValueError('Expected the guarded standalone allocator probe')
    record = read_json(job['run_config_path']); verify(record, ROOT)
    if record.get('identity') != job['identity']:
        raise ValueError('Probe identity differs')
    _, execution, _, _ = validate_config(record['config'])
    check_lease(job['lease_path']); budget(4 << 20, execution=execution)
    prior = validate_tiny_prior(record)
    from .cache_transfer_probe import nvml_snapshot, enforce_device_limit
    guard = SampledMemoryGuard(nvml_snapshot, enforce_device_limit, job['lease_path'],
        process_snapshot=nvml_compute_processes, fault_path=ROOT/(STAGE+'_fatal.json')).start()
    try:
        import torch
        if torch.__version__ != '2.11.0+cu130' or torch.version.cuda != '13.0':
            raise ValueError('Pinned runtime differs')
        git_version = torch.version.git_version
        if (not isinstance(git_version, str) or re.fullmatch('[0-9a-f]{40}',git_version) is None
                or git_version != job.get('expected_torch_git')):
            raise ValueError('Torch git commit differs from the fixed-image CPU audit')
        if torch.cuda.get_allocator_backend() != 'native':
            raise ValueError('Only the audited PyTorch native allocator is permitted')
        device = torch.device('cuda:0'); torch.cuda.set_device(device)
        # Obtain the actual current primary context before querying its driver
        # UUID.  The driver device ordinal is never assumed to equal the NVML
        # or visible Torch ordinal.
        torch.cuda.current_stream(device=device); torch.cuda.synchronize(device)
        properties = torch.cuda.get_device_properties(device)
        binding = verify_current_cuda_uuid(torch, guard.latest['uuid'])
        if torch.cuda.memory_allocated(device) or torch.cuda.memory_reserved(device):
            raise ValueError('Probe requires an empty PyTorch GPU allocator')
        trials = []
        partial = ROOT/STAGE/'observations.partial.json'
        for label, desired in (('legacy_exact_11gb', ALLOCATOR_LIMIT),
                               ('headroom_1mib', ALLOCATOR_LIMIT-HEADROOM)):
            guard(); item = cap_roundtrip(int(properties.total_memory), desired)
            item['label'] = label
            if label == 'legacy_exact_11gb':
                from .deepseek_13gb_assembly import MemoryPlan
                legacy = MemoryPlan(fixed_nonrouted_bytes=3_000_000_000, per_expert_bytes=17_301_504,
                    expert_slots=320, pinned_staging_slots=2, external_context_reserve=2_000_000_000,
                    kv_reserve=900_000_000, workspace_reserve=800_000_000,
                    prediction_reserve=300_000_000, allocator_slack=400_000_000)
                item['frozen_v3_requested_fraction'] = legacy.allocator_fraction(int(properties.total_memory))
                if item['frozen_v3_requested_fraction'] != item['requested_fraction']:
                    raise RuntimeError('Legacy probe request differs from the v3 allocator function')
            atomic_json(partial, {'phase':'before_setter', 'binding':binding, 'trials':trials+[item]})
            try:
                torch.cuda.set_per_process_memory_fraction(item['requested_fraction'], device=device)
                observed = float(torch.cuda.get_per_process_memory_fraction(device=device))
            except BaseException as error:
                atomic_json(partial, {'phase':'setter_or_getter_error', 'binding':binding,
                    'error_type':type(error).__name__, 'trials':trials+[item]})
                raise
            if not math.isfinite(observed):
                atomic_json(partial, {'phase':'nonfinite_getter', 'binding':binding,
                    'observed_repr':repr(observed), 'trials':trials+[item]})
                raise RuntimeError('Allocator getter returned a nonfinite value')
            item.update(label=label, observed_getter_fraction=observed,
                        getter_minus_requested=observed-item['requested_fraction'],
                        matches_native_roundtrip=observed == item['expected_getter_fraction'])
            trials.append(item)
            atomic_json(partial, {'phase':'getter_observed', 'binding':binding, 'trials':trials})
            print(json.dumps(item, allow_nan=False), flush=True)
            if not item['matches_native_roundtrip']:
                raise RuntimeError('Allocator getter does not match pinned native arithmetic')
            if label == 'headroom_1mib' and item['ceil_exact_reported_float_times_total_bytes'] > ALLOCATOR_LIMIT:
                raise RuntimeError('Readback-float times total exceeds the 11 GB bound')
        torch.cuda.reset_peak_memory_stats(device)
        tiny = torch.zeros(1 << 20, dtype=torch.uint8, device=device)
        torch.cuda.synchronize(device); guard()
        memory = {'allocated_bytes':int(torch.cuda.memory_allocated(device)),
                  'reserved_bytes':int(torch.cuda.memory_reserved(device)),
                  'max_allocated_bytes':int(torch.cuda.max_memory_allocated(device)),
                  'max_reserved_bytes':int(torch.cuda.max_memory_reserved(device))}
        if memory['max_reserved_bytes'] > ALLOCATOR_LIMIT-HEADROOM:
            raise RuntimeError('Tiny allocation exceeded the conservative allocator cap')
        del tiny
        torch.cuda.synchronize(device); guard()
        memory['post_release_allocated_bytes'] = int(torch.cuda.memory_allocated(device))
        memory['post_release_reserved_bytes'] = int(torch.cuda.memory_reserved(device))
        sampled = guard.stop()
        out = ROOT/STAGE/'summary.json'
        atomic_json(out, {'passed': True, 'identity': job['identity'], 'completed_at': now(),
            'scope': 'CUDA context and one 1 MiB tensor; no model or prediction',
            'allocator_backend': 'native', 'torch_git_commit':git_version, 'cuda_nvml_device_binding':binding,
            'trials': trials, 'memory': memory, 'sampled_memory': sampled,
            'tiny_cuda_prior':prior, 'overall_process_target_bytes':TOTAL_LIMIT_BYTES,
            'note':'Ceiling refers to exact getter-float times device total; it is not a general bound on '
                   'an unknown backend\'s internal byte limit. Native source arithmetic is separately verified. '
                   'NVML device-wide polling cannot prove instantaneous process peak.'})
        check_lease(job['lease_path']); budget(1 << 20, execution=execution)
        atomic_json(ROOT/'receipts'/(STAGE+'.json'), {'passed':True,'stage':STAGE,
            'identity':job['identity'],'completed_at':now(),
            'outputs':{str(out.relative_to(ROOT)):sha_file(out),
                       str(partial.relative_to(ROOT)):sha_file(partial)}})
    finally:
        guard.stop_event.set()
        if guard.thread is not None: guard.thread.join(timeout=10)
        if guard.watchdog is not None: guard.watchdog.join(timeout=10)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--job',required=True)
    run(read_json(parser.parse_args().job))


if __name__=='__main__': main()
