"""Guarded tiny synthetic CUDA correctness check; never an inference benchmark."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from .common import atomic_json, check_lease, now, read_json, sha_file
from .local_single_pipeline import budget, validate_config, verify
from .cache_transfer_probe import nvml_snapshot, enforce_device_limit, ALLOCATOR_LIMIT_BYTES

ROOT = Path('/opt/moe/data/results/expert_cache_cuda_smoke_v1')
STAGE = 'tiny_cuda_expert_smoke'
CONTRACT = Path('/opt/moe/data/execution/expert_cache_contracts_v1/complete.json')
PROJECT = Path('/opt/moe/project')
NATIVE_SHA = '6d0689ec7fe1953718825f6911ae781b107606eb4da46e72d027f43738e3431f'
FROZEN = ('moe_am/expert_cache_runtime.py', 'moe_am/deepseek_expert_cache_adapter.py')


def verify_contract(receipt):
    if receipt.get('passed') is not True or receipt.get('gpu_requested') is not False:
        raise ValueError('Fixed cache CPU contract is not valid')
    hashes = receipt.get('source_sha256', {})
    for path in FROZEN:
        if not hashes.get(path) or sha_file(PROJECT / path) != hashes[path]:
            raise ValueError('Frozen cache source mismatch: ' + path)
    return {name: hashes[name] for name in FROZEN}


def validate_job(job):
    if (job.get('stage') != STAGE or job.get('gpu') is not True or not job.get('lease_path')
        or Path(job.get('output_dir', '')).resolve() != ROOT.resolve() or ROOT.is_symlink()
        or not job.get('identity') or not job.get('run_config_path')):
        raise ValueError('Expected dedicated guarded CUDA smoke job')
    return True


def cases():
    # All IDs below are actual synthetic native routing inputs, never predictions.
    return [dict(name='wrong_prefetch_eviction', slots=1, prefetch=0,
                 rounds=[[[3, 1]], [[1, 3]]]),
            dict(name='native_prefetch_hit_and_miss', slots=2, prefetch=1,
                 rounds=[[[1, 3]], [[1, 3]], [[2, 0]]]),
            dict(name='multi_token_duplicate_routing', slots=1, prefetch=None,
                 rounds=[[[2, 2], [3, 1], [1, 2], [2, 3]]])]


def run(job):
    validate_job(job)
    record = read_json(job['run_config_path'])
    verify(record, ROOT)
    if record.get('identity') != job['identity']:
        raise ValueError('Frozen job identity mismatch')
    _, execution, _, _ = validate_config(record['config'])
    frozen = verify_contract(read_json(CONTRACT))
    check_lease(job['lease_path'])
    budget(4 << 20, execution=execution)
    before = nvml_snapshot(); enforce_device_limit(before, initial=True)
    import torch
    import transformers
    import transformers.models.deepseek_v2.modeling_deepseek_v2 as native
    from .expert_cache_runtime import ExpertSlotCache, TorchBoundedPinnedTransfer
    from .deepseek_expert_cache_adapter import HostPackedExperts, cached_experts_forward, record_compute_completion
    if (torch.__version__ != '2.11.0+cu130' or torch.version.cuda != '13.0'
            or transformers.__version__ != '5.14.1' or sha_file(native.__file__) != NATIVE_SHA):
        raise RuntimeError('Pinned Torch/Transformers/native source mismatch')
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    fraction = ALLOCATOR_LIMIT_BYTES / int(props.total_memory)
    if not 0 < fraction < 1:
        raise RuntimeError('Invalid allocator bound')
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    torch.cuda.reset_peak_memory_stats(0)
    observations = [dict(phase='before_context', **before)]
    def observe(phase):
        check_lease(job['lease_path'])
        value = dict(phase=phase, **nvml_snapshot()); enforce_device_limit(value)
        observations.append(value)
    observe('after_context')
    torch.manual_seed(917)
    cfg = SimpleNamespace(num_experts=4, hidden_size=32, moe_intermediate_size=24,
                          hidden_act='silu', _experts_implementation='eager')
    cpu_model = native.DeepseekV2Experts(cfg).to(device='cpu', dtype=torch.bfloat16).eval()
    with torch.no_grad():
        cpu_model.gate_up_proj.copy_(torch.randn_like(cpu_model.gate_up_proj) * .2)
        cpu_model.down_proj.copy_(torch.randn_like(cpu_model.down_proj) * .2)
    provider = HostPackedExperts({3: (cpu_model.gate_up_proj.detach(), cpu_model.down_proj.detach())})
    ref = native.DeepseekV2Experts(cfg).to(device='cuda:0', dtype=torch.bfloat16).eval()
    with torch.no_grad():
        ref.gate_up_proj.copy_(cpu_model.gate_up_proj)
        ref.down_proj.copy_(cpu_model.down_proj)
    torch.cuda.synchronize()
    observe('after_reference_allocation')
    rows = []
    for case in cases():
        check_lease(job['lease_path'])
        a, b = provider((3, 0))
        slots = [(torch.empty_like(a, device='cuda:0'), torch.empty_like(b, device='cuda:0'))
                 for _ in range(case['slots'])]
        stages = [(torch.empty(tuple(a.shape), dtype=a.dtype, device='cpu', pin_memory=True),
                   torch.empty(tuple(b.shape), dtype=b.dtype, device='cpu', pin_memory=True))]
        if any(x.is_pinned() for x in provider((3, 0))) or not all(x.is_pinned() for x in stages[0]):
            raise RuntimeError('Host source/staging residency unexpected')
        stream = torch.cuda.Stream(device=0)
        stream.wait_stream(torch.cuda.current_stream(0))
        transfer = TorchBoundedPinnedTransfer(provider, stream, stages)
        bytes_per = sum(x.numel() * x.element_size() for x in slots[0])
        cache = ExpertSlotCache(slots, slot_bytes=bytes_per,
                                cache_budget_bytes=len(slots)*bytes_per, transport=transfer)
        events = []
        compute_events = []
        def capture_compute(device):
            event = record_compute_completion(device)
            compute_events.append(event)
            return event
        original_start = transfer._submit
        def capture_start(*args, **kw):
            token = original_start(*args, **kw)
            if token is not None:
                events.append(token.event)
            return token
        transfer._submit = capture_start
        prefetched = None
        if case['prefetch'] is not None:
            prefetched = cache.prefetch((3, case['prefetch']))
            if not prefetched:
                raise RuntimeError('Initial prefetch unexpectedly refused')
        rounds = []
        for idx, raw in enumerate(case['rounds']):
            check_lease(job['lease_path'])
            ids = torch.tensor(raw, device='cuda:0', dtype=torch.int64)
            hidden = torch.randn((len(raw), 32), device='cuda:0', dtype=torch.bfloat16)
            weights = torch.rand(ids.shape, device='cuda:0', dtype=torch.float32)
            with torch.inference_mode():
                expected = ref(hidden, ids, weights)
                actual = cached_experts_forward(ref, 3, hidden, ids, weights, cache, completion_factory=capture_compute)
            torch.cuda.synchronize()
            bitwise = torch.equal(expected.contiguous().view(torch.int16), actual.contiguous().view(torch.int16))
            max_abs = float((expected.float() - actual.float()).abs().max().item())
            rounds.append(dict(round=idx, bitwise=bitwise, max_abs=max_abs, shape=list(actual.shape)))
            if not bitwise:
                raise RuntimeError(f"Native CUDA BF16 bitwise mismatch in {case['name']} round {idx}: {max_abs}")
        cache.close()
        if not cache.closed or not transfer.closed or any(x is not None for x in transfer.pending):
            raise RuntimeError('Cache/transfer drain did not complete')
        if len(events) != transfer.started or len({id(x) for x in events}) != len(events):
            raise RuntimeError('Every transfer must receive a distinct completion event')
        if (not compute_events or len({id(e) for e in compute_events}) != len(compute_events)
                or not all(e.query() for e in events + compute_events)):
            raise RuntimeError('CUDA transfer/compute fence drain did not complete')
        if case['name'] == 'wrong_prefetch_eviction' and (cache.stats['evictions'] < 1 or cache.stats['demand_misses'] < 1):
            raise RuntimeError('Wrong prefetch did not exercise eviction and demand')
        if case['name'] == 'native_prefetch_hit_and_miss' and (cache.stats['demand_hits'] < 1 or cache.stats['demand_misses'] < 1):
            raise RuntimeError('Prefetch hit and demand miss not exercised')
        if transfer.started < 2:
            raise RuntimeError('Bounded staging slot reuse was not exercised')
        rows.append(dict(name=case['name'], slot_count=case['slots'], staging_slots=len(stages),
                         slot_bytes=bytes_per, prefetch_started=prefetched,
                         cache_stats=dict(cache.stats), transfer_started=transfer.started,
                         distinct_transfer_events=len(events), distinct_compute_events=len(compute_events),
                         all_events_completed=True, pinned_staging_reused=True,
                         cache_closed=cache.closed, transfer_closed=transfer.closed, rounds=rounds))
        observe('after_' + case['name'])
    torch.cuda.synchronize(); observe('after_drain')
    output = ROOT / STAGE / 'summary.json'
    payload = dict(schema='tiny-native-cuda-expert-smoke-v1', passed=True, identity=job['identity'],
        completed_at=now(), frozen_source_sha256=frozen, native_source_sha256=NATIVE_SHA,
        torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__,
        device=props.name, allocator_limit_bytes=ALLOCATOR_LIMIT_BYTES, allocator_fraction=fraction,
        device_total_limit_bytes=13_000_000_000, observations=observations,
        torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
        torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(0), cases=rows,
        scope='Synthetic tiny random native experts only; no real checkpoint, full model, speed, predictor, or integration validation.',
        memory_scope='NVML device-wide observations are sampled, not proof of instantaneous hard peak; PyTorch allocator fraction excludes non-PyTorch allocations.')
    atomic_json(output, payload)
    check_lease(job['lease_path']); budget(1 << 20, execution=execution)
    atomic_json(ROOT / 'receipts' / f'{STAGE}.json', dict(passed=True, stage=STAGE,
        identity=job['identity'], completed_at=now(), outputs={str(output.relative_to(ROOT)):sha_file(output)}))
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--job', required=True)
    args = parser.parse_args(); result = run(read_json(args.job))
    print(json.dumps({'stage': STAGE, 'passed': result['passed']}), flush=True)

if __name__ == '__main__':
    main()
