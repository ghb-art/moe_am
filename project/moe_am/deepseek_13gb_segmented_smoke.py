"""One-shot real-model segmented192 correctness diagnostic.

This worker is inert without its guarded job and SHA-bound passed native smoke.
It runs demand-only then LocalFirst with at most one prefetch on one frozen
prompt and three real decode steps. Heavy trace audits make it non-benchmark.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

from .common import atomic_json, check_lease, now, read_json, sha_file
from .local_single_pipeline import REVISION, budget, check_worker_receipt, validate_config, verify
from .deepseek_13gb_native_smoke_v5 import (STAGE as NATIVE_STAGE,
    REQUESTS, REQUEST_ID, TOTAL_LIMIT_BYTES, EXPERT_BYTES, SampledMemoryGuard, TraceVerifier,
    nvml_compute_processes, read_source, validate_cap_probe_prior)
from .cuda_driver_uuid import verify_current_cuda_uuid

ROOT = Path('/opt/moe/data/results/deepseek_13gb_segmented_smoke_v1')
NATIVE_ROOT = Path('/opt/moe/data/results/deepseek_13gb_native_smoke_v5')
STAGE = 'segmented_192_smoke'
POLICIES = (0, 1)
SLOT_COUNT = 320
PROTECTED_LIMIT = 192
LOCAL_ROOT = Path('/opt/moe/data/results/deepseek_13gb_local_prefetch_smoke_v2')
LOCAL_STAGE = 'local_first_prefetch_smoke'
ADAPTER_RECEIPT = Path('/opt/moe/data/execution/deepseek_segmented_adapter_contracts_v1/tests/complete.json')
HISTORY_ROOT = Path('/opt/moe/data/results/deepseek_five_core_comparison_v1')
HISTORY_MANIFEST = HISTORY_ROOT/'source_manifest.json'
OLD_EVALUATION = HISTORY_ROOT/'evaluation/complete.json'
OLD_REQUEST = HISTORY_ROOT/'evaluation/local_first/requests'/hashlib.sha256(REQUEST_ID.encode()).hexdigest()[:24]


def validate_inputs(record):
    """Verify prerequisite stage, 50 source documents and every bound SHA."""
    inputs = record.get('inputs', {})
    native_config_path = NATIVE_ROOT/'run_config.json'
    native = read_json(native_config_path); verify(native, NATIVE_ROOT)
    receipt = check_worker_receipt(NATIVE_ROOT, NATIVE_STAGE, native['identity'])
    native_summary = NATIVE_ROOT/NATIVE_STAGE/'summary.json'
    summary = read_json(native_summary)
    old_files = (OLD_EVALUATION, OLD_REQUEST/'complete.json', OLD_REQUEST/'events.jsonl.gz')
    for path in (native_config_path, receipt, native_summary, HISTORY_MANIFEST, *old_files):
        if path.is_symlink() or inputs.get(str(path)) != sha_file(path):
            raise ValueError('Required prerequisite is not SHA-bound: '+str(path))
    if (summary.get('passed') is not True or summary.get('decode_steps') != 3
            or summary.get('native_reference_tokens_equal') is not True
            or summary.get('request_id') != REQUEST_ID
            or summary.get('cuda_nvml_device_binding', {}).get('matched') is not True):
        raise ValueError('Full native on-demand cache smoke is not verified')
    manifest = read_json(HISTORY_MANIFEST)
    if (manifest.get('passed') is not True or manifest.get('model_revision') != REVISION
            or manifest.get('model_path') != record.get('model_path')
            or manifest.get('request_count') != 50 or len(manifest.get('traces', [])) != 50):
        raise ValueError('Original fixed GSM8K history manifest is incomplete')
    ids = set()
    for item in manifest['traces']:
        if item['id'] in ids or not item.get('document_group'):
            raise ValueError('History request ID/group differs')
        ids.add(item['id'])
        for field, expected in (('metadata_path', 'metadata_sha256'), ('trace_path', 'trace_sha256')):
            path = Path(item[field])
            if path.is_symlink() or sha_file(path) != item[expected] or inputs.get(str(path)) != item[expected]:
                raise ValueError('History source SHA differs: '+str(path))
    if REQUEST_ID not in ids:
        raise ValueError('Frozen request absent from history')
    row, meta, meta_path, trace_path = read_source(REQUEST_ID, max_prompt_tokens=128, decode_steps=3)
    for path in (REQUESTS, meta_path, trace_path):
        if inputs.get(str(path)) != sha_file(path):
            raise ValueError('Request source SHA differs: '+str(path))
    return manifest, row, meta, trace_path


def validate_prerequisites(record):
    """Validate the completed real LocalFirst smoke and CPU-only adapter audit."""
    from .deepseek_segmented_adapter_tests import NAMES, PROJECT
    inputs = record.get('inputs', {})
    config = LOCAL_ROOT/'run_config.json'
    local = read_json(config)
    verify(local, LOCAL_ROOT)
    receipt = check_worker_receipt(LOCAL_ROOT, LOCAL_STAGE, local['identity'])
    summary_path = LOCAL_ROOT/LOCAL_STAGE/'summary.json'
    summary = read_json(summary_path)
    native = read_json(NATIVE_ROOT/NATIVE_STAGE/'summary.json')
    for path in (config, receipt, summary_path, ADAPTER_RECEIPT):
        if path.is_symlink() or not path.is_file() or inputs.get(str(path)) != sha_file(path):
            raise ValueError('Segmented prerequisite is not SHA-bound: '+str(path))
    trials = summary.get('policies')
    counts = {'attention':81, 'ffn':81, 'residual':78, 'router_logits':78,
              'expert_weights':78, 'expert_ids':78}
    if (summary.get('passed') is not True or summary.get('identity') != local['identity']
            or summary.get('cuda_nvml_device_binding', {}).get('matched') is not True
            or not isinstance(trials, list)
            or [t.get('policy') for t in trials] != ['demand_only', 'local_first_1', 'local_first_2', 'local_first_3']
            or any(t.get('old_local_prediction_checks') != 75 for t in trials[1:])
            or any(t.get('native_bitwise_counts') != counts for t in trials)
            or any(t.get('generated_token_ids') != native.get('generated_token_ids') for t in trials)
            or len(native.get('generated_token_ids', [])) != 4):
        raise ValueError('Prior real LocalFirst smoke is incomplete')
    contract = read_json(ADAPTER_RECEIPT)
    if (contract.get('passed') is not True or contract.get('gpu_requested') is not False
            or contract.get('test_count') != 43 or not isinstance(contract.get('source_sha256'), dict)
            or set(contract['source_sha256']) != {str(PROJECT/name) for name in NAMES}):
        raise ValueError('Fixed-image segmented adapter contracts are incomplete')
    for name, expected in contract['source_sha256'].items():
        if sha_file(name) != expected:
            raise ValueError('Segmented adapter contract source changed: '+name)
    log = Path(contract['attempt'])/'worker.log'
    if log.is_symlink() or sha_file(log) != contract.get('worker_log_sha256'):
        raise ValueError('Segmented adapter CPU contract log changed')
    return {'local_identity':local['identity'], 'local_receipt_sha256':sha_file(receipt),
            'local_summary_sha256':sha_file(summary_path), 'adapter_receipt_sha256':sha_file(ADAPTER_RECEIPT)}


def validate_job(job):
    if (job.get('stage') != STAGE or job.get('gpu') is not True or not job.get('lease_path')
            or Path(job.get('output_dir', '')).resolve() != ROOT.resolve()
            or job.get('model_revision') != REVISION or not job.get('identity')):
        raise ValueError('Expected dedicated guarded segmented smoke job')
    return True


def adopt_empty_cache(base, *, observe):
    """Transfer exclusive ownership of already-allocated empty slots/staging."""
    from .expert_cache_runtime import ExpertSlotCache
    from .expert_cache_segmented192 import SegmentedExpertSlotCache
    if type(base) is not ExpertSlotCache or not callable(observe):
        raise ValueError('Expected the newly allocated demand-only base cache')
    base._check(); observe()
    if (len(base._slots) != SLOT_COUNT or base._by_key
            or base.slot_bytes != EXPERT_BYTES or base.payload_bytes != SLOT_COUNT*EXPERT_BYTES
            or base.cache_budget_bytes != SLOT_COUNT*EXPERT_BYTES or
            any(s.key is not None or s.pins or s.transfer is not None or s.fences for s in base._slots)
            or any(base.stats.values()) or getattr(base.transport, 'closed', False)
            or getattr(base.transport, 'poisoned', False)
            or len(getattr(base.transport, 'staging_slots', ())) != 2
            or len(getattr(base.transport, 'pending', ())) != 2
            or getattr(base.transport, 'pinned_payload_bytes', None) != 2*EXPERT_BYTES
            or any(x is not None for x in getattr(base.transport, 'pending', ()))):
        raise ValueError('Only an unused 320-slot/two-stage cache may be adopted')

    class SingletonProtectedSegmentedCache(SegmentedExpertSlotCache):
        def prefetch(self, key, *, protected=()):
            # The present smoke permits at most one selected prediction.
            # Explicitly protect that full singleton batch through admission.
            return super().prefetch(key, protected=tuple(protected)+(key,))

    slots = [slot.value for slot in base._slots]
    cache = SingletonProtectedSegmentedCache(slots, slot_bytes=base.slot_bytes,
        cache_budget_bytes=base.cache_budget_bytes, transport=base.transport,
        protected_limit=PROTECTED_LIMIT)
    if (cache.payload_bytes != base.payload_bytes or cache.transport is not base.transport
            or any(cache._slots[i].value is not slots[i] for i in range(SLOT_COUNT))):
        raise RuntimeError('Segmented adoption changed allocated slot ownership')
    # Retire the old API object without closing its transferred transport.
    base.closed = True
    observe()
    return cache


def run(job):
    validate_job(job)
    record = read_json(job['run_config_path']); verify(record, ROOT)
    if record.get('identity') != job['identity']:
        raise ValueError('Worker identity differs')
    _, execution, _, _ = validate_config(record['config'])
    check_lease(job['lease_path']); budget(16 << 20, execution=execution)
    manifest, row, meta, trace_path = validate_inputs(record)
    prerequisites = validate_prerequisites(record)
    cap_prior = validate_cap_probe_prior(record)
    from .cache_transfer_probe import nvml_snapshot, enforce_device_limit
    from .deepseek_13gb_assembly_v2 import (CachedExpertForwardContext, MemoryPlan, allocate_expert_cache,
        configure_allocator_cap, load_fixed_deepseek_cpu, move_nonrouted_to_cuda)
    from .deepseek_13gb_local_prefetch import LocalFirstPrefetch, verify_gatebank_against_native
    from .deepseek_segmented_cache_adapter import grouped_cached_experts_forward
    guard = SampledMemoryGuard(nvml_snapshot, enforce_device_limit, job['lease_path'],
        process_snapshot=nvml_compute_processes, fault_path=ROOT/(STAGE+'_fatal.json')).start()
    try:
        import torch
        from safetensors import safe_open
        from .history_capture_v2 import GateBank, runtime_precision
        from .five_core_live import _records, _prediction_reference
        from .local_cross_layer_index import SharedLocalIndex
        if torch.__version__ != '2.11.0+cu130' or torch.version.cuda != '13.0':
            raise ValueError('Pinned Torch/CUDA runtime differs')
        plan = MemoryPlan(fixed_nonrouted_bytes=3_000_000_000, per_expert_bytes=EXPERT_BYTES,
            expert_slots=SLOT_COUNT, pinned_staging_slots=2, external_context_reserve=2_000_000_000,
            kv_reserve=900_000_000, workspace_reserve=800_000_000, prediction_reserve=300_000_000,
            allocator_slack=400_000_000, total_gpu_limit=TOTAL_LIMIT_BYTES)
        cap = configure_allocator_cap(torch, 'cuda:0', plan, admitted=True,
                                      expected_torch_git=cap_prior['torch_git_commit'])
        torch.cuda.current_stream(device='cuda:0'); torch.cuda.synchronize('cuda:0')
        binding = verify_current_cuda_uuid(torch, guard.latest['uuid'])
        if cap.physical_bytes != cap_prior['device_total_bytes'] or binding['cuda_uuid'] != cap_prior['cuda_uuid']:
            raise RuntimeError('Current GPU differs from the allocator probe')
        if runtime_precision() != meta['identity']['binding']['precision']:
            raise ValueError('Native trace precision differs')
        torch.manual_seed(17); guard()
        model, tokenizer, layout, proof = load_fixed_deepseek_cpu(job['model_path'], revision=REVISION,
                                                                  plan=plan, allocator_receipt=cap)
        move = move_nonrouted_to_cuda(model, layout, 'cuda:0', plan=plan, allocator_receipt=cap, observe=guard)
        history = _records(manifest, 'local_first', HISTORY_ROOT)
        source = next(x for x in history if x['id'] == REQUEST_ID)
        gatebank = GateBank.from_checkpoint(job['model_path'], device='cuda:0')
        gate_audit = verify_gatebank_against_native(model, gatebank, observe=guard)
        index = SharedLocalIndex(history, gatebank, lease_path=job['lease_path'])
        with safe_open(str(trace_path), framework='pt', device='cpu') as f:
            needed = ('a','ffn','router_residual','router_logits','expert_weights','expert_ids',
                      'decode_steps','input_token_ids','next_token_ids')
            if not set(needed) <= set(f.keys()):
                raise ValueError('Original trace is incomplete')
            reference = {name:f.get_tensor(name)[:3].contiguous() for name in needed}
        if (reference['decode_steps'].tolist() != [0,1,2]
                or reference['input_token_ids'].tolist() != meta['generated_token_ids'][:3]
                or reference['next_token_ids'].tolist() != meta['generated_token_ids'][1:4]):
            raise ValueError('Frozen decode coordinates differ')
        trials = []
        for limit in POLICIES:
            guard(); check_lease(job['lease_path'])
            predictor = index.for_request(source, capacity=64) if limit else None
            comparison = _prediction_reference(HISTORY_ROOT, REQUEST_ID, 'local_first', maximum=3) if limit else None
            base, allocation = allocate_expert_cache(model, layout, 'cuda:0', plan=plan,
                                              allocator_receipt=cap, move_receipt=move, observe=guard)
            cache = adopt_empty_cache(base, observe=guard)
            del base
            if cache._by_key:
                raise RuntimeError('Every diagnostic policy must start with an empty cache')
            observer = LocalFirstPrefetch(predictor, cache, limit=limit, observe=guard,
                                           check_prediction=comparison).attach(model)
            outputs = []; event_rows = []; past = None
            start = time.perf_counter_ns()
            try:
                with torch.inference_mode(), CachedExpertForwardContext(
                        model, cache, layout=layout, runner=grouped_cached_experts_forward):
                    with TraceVerifier(model, reference, decode_steps=3, observe=guard) as verifier:
                        inputs = torch.tensor([row['input_ids']], dtype=torch.long, device='cuda:0')
                        mask = torch.ones_like(inputs)
                        output = model(input_ids=inputs, attention_mask=mask, use_cache=True)
                        past = output.past_key_values
                        first = int(output.logits[:, -1, :].argmax(dim=-1).item())
                        if first != meta['generated_token_ids'][0]: raise ValueError('Prefill token mismatch')
                        outputs.append(first)
                        for step in range(3):
                            guard(); observer.begin_decode(step); verifier.step = step
                            token = torch.tensor([[outputs[-1]]], dtype=torch.long, device='cuda:0')
                            mask = torch.ones((1,len(row['input_ids'])+step+1),dtype=torch.long,device='cuda:0')
                            output = model(input_ids=token, attention_mask=mask, past_key_values=past, use_cache=True)
                            past = output.past_key_values
                            current = int(output.logits[:, -1, :].argmax(dim=-1).item())
                            if current != meta['generated_token_ids'][step+1]:
                                raise ValueError('Real generated token differs')
                            outputs.append(current); event_rows.extend(observer.finish_decode())
                        verifier.step = None; counts = verifier.validate()
                        cache.assert_consistent()
                torch.cuda.synchronize(); guard()
                if comparison is not None and len(comparison.seen) != 75:
                    raise ValueError('Incomplete old LocalFirst event comparison')
                if not limit and (cache.stats['prefetch_started'] or event_rows):
                    raise RuntimeError('Demand-only policy unexpectedly predicted or prefetched')
                if limit:
                    started = sum(a['started'] for event in event_rows for a in event['actions'])
                    if (len(event_rows) != 75 or started != cache.stats['prefetch_started']
                            or cache.stats['prefetch_started'] < 1):
                        raise RuntimeError('LocalFirst did not exercise and account for real prefetch')
                trials.append({'policy': 'segmented_192_demand_only' if not limit else 'segmented_192_local_first_1',
                    'cold_cache': True, 'generated_token_ids': outputs, 'native_bitwise_counts': counts,
                    'old_local_prediction_checks': 0 if comparison is None else len(comparison.seen),
                    'old_local_events_sha256': None if comparison is None else comparison.events_sha256,
                    'diagnostic_wall_ns': time.perf_counter_ns()-start, 'cache_stats': dict(cache.stats),
                    'cache_allocation': allocation, 'segment_consistent': True,
                    'events': event_rows})
            finally:
                observer.detach()
            del cache, predictor, comparison, observer, past, output, inputs, mask, token, verifier
        memory = {'allocated_bytes': int(torch.cuda.memory_allocated(0)),
                  'reserved_bytes': int(torch.cuda.memory_reserved(0)),
                  'max_allocated_bytes': int(torch.cuda.max_memory_allocated(0)),
                  'max_reserved_bytes': int(torch.cuda.max_memory_reserved(0))}
        guard(); sampled = guard.stop()
        summary_path = ROOT/STAGE/'summary.json'
        atomic_json(summary_path, {'passed': True, 'identity': job['identity'], 'completed_at': now(),
            'policies': trials, 'cuda_nvml_device_binding': binding, 'model_proof': proof,
            'gatebank_audit': gate_audit, 'memory': memory, 'sampled_memory': sampled,
            'prerequisites': prerequisites, 'protected_limit': PROTECTED_LIMIT,
            'frequency_scope': 'same request, completed prior decode tokens only; excludes prefill and offline history',
            'prediction_fallbacks': 'Direct fallback remains eligible for prefetch and is tagged separately',
            'timing_scope': 'Heavy per-branch and prediction validation enabled; not a benchmark',
            'memory_scope': '13e9 target; sampled device-wide NVML does not prove instantaneous hard peak'})
        check_lease(job['lease_path']); budget(1 << 20, execution=execution)
        atomic_json(ROOT/'receipts'/(STAGE+'.json'), {'passed': True, 'identity': job['identity'],
            'stage': STAGE, 'completed_at': now(),
            'outputs': {str(summary_path.relative_to(ROOT)): sha_file(summary_path)}})
    finally:
        guard.stop_event.set()
        if guard.thread is not None: guard.thread.join(timeout=10)
        if guard.watchdog is not None: guard.watchdog.join(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--job', required=True)
    args = parser.parse_args(); run(read_json(args.job))


if __name__ == '__main__': main()
