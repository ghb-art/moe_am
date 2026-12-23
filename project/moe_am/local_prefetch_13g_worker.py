"""Guarded real-model worker for pinned 13 GB LRU prefetch comparison."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import time

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .gamma_async_report import REQUEST_IDS
from .local_prefetch_13g_runtime import BridgeSink, install_pinned_lru

ROOT=Path('/opt/moe/data/results/deepseek_local_prefetch_13g_v1')
PRIOR=Path('/opt/moe/data/results/deepseek_gamma_async_system_v1')
SOURCE=Path('/opt/moe/data/results/deepseek_five_core_comparison_v1')
REV='604d5664dddd88a0433dbae533b7fe9472482de0'


def _build(job, guard):
    """Pin CPU masters within the existing audited 13 GB assembly path."""
    from . import deepseek_13gb_assembly_v2 as assembly
    from .gamma_13g_experiment_v2 import _build as old_build
    from .local_prefetch_13g_pinned import pin_routed_parameters
    original = assembly.load_fixed_deepseek_cpu
    pinned_receipts = []
    def load_and_pin(*args, **kwargs):
        model, tokenizer, layout, proof = original(*args, **kwargs)
        receipt = pin_routed_parameters(model, layout, observe=guard)
        pinned_receipts.append(receipt)
        return model, tokenizer, layout, dict(proof, pinned_expert_bytes=receipt['pinned_expert_bytes'])
    assembly.load_fixed_deepseek_cpu = load_and_pin
    try:
        result = old_build(job, guard)
    finally:
        assembly.load_fixed_deepseek_cpu = original
    if len(pinned_receipts) != 1:
        raise RuntimeError('Expected one pinned CPU model assembly')
    ctx = result[0]
    bridge = BridgeSink(ctx.sink)
    ctx.sink = bridge
    ctx.delivery.consumer = bridge
    return result, pinned_receipts[0]


def _prepared(records):
    from .five_core_live import assemble_input
    manifest = read_json(SOURCE/'source_manifest.json')
    if not manifest.get('passed') or manifest.get('request_count') != 50:
        raise ValueError('Missing frozen fifty-request manifest')
    items = {str(x['id']): x for x in manifest['traces']}
    prompts = {str(x['id']): x for x in
               (json.loads(line) for line in Path(manifest['prompt_path']).read_text().splitlines() if line.strip())}
    by_id = {str(row['id']): row for row in records}
    if len(by_id) != 50 or set(by_id) != set(items) or set(by_id) != set(prompts):
        raise ValueError('Original trace, prompt and history identities differ')
    result = {}
    for rid in sorted(by_id):
        metadata = read_json(items[rid]['metadata_path'])
        source = assemble_input(prompts[rid], items[rid], metadata)
        result[rid] = (dict(by_id[rid], **source), metadata)
    return result


def _write_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name('.' + path.name + '.partial')
    with gzip.open(partial, 'wt', encoding='utf-8') as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
    partial.replace(path)


def _trial_path(stage, rid, policy, round_index):
    return ROOT/stage/'requests'/digest([rid, policy, round_index])[:24]


def _resume(path, identity, rid, policy, round_index):
    marker = path/'complete.json'
    if not marker.exists():
        return False
    saved = read_json(marker)
    if (not saved.get('passed') or saved.get('identity') != identity or saved.get('request_id') != rid
            or saved.get('policy') != policy or saved.get('round') != round_index):
        raise ValueError('Saved trial identity differs')
    for name, sha in saved['outputs'].items():
        if Path(name).name != name or sha_file(path/name) != sha:
            raise ValueError('Saved trial output changed: '+name)
    return True


def _schedule(stage, ids):
    if stage == 'smoke':
        return [(rid, policy, 0) for rid in REQUEST_IDS[:2] for policy in ('demand', 'prefetch')]
    if stage == 'count':
        return [(rid, policy, 0) for i, rid in enumerate(sorted(ids))
                for policy in (('demand', 'prefetch') if i % 2 == 0 else ('prefetch', 'demand'))]
    if stage == 'timing':
        rows = []
        for round_index in range(3):
            for i, rid in enumerate(REQUEST_IDS):
                order = ('demand', 'prefetch') if (i + round_index) % 2 == 0 else ('prefetch', 'demand')
                rows.extend((rid, policy, round_index) for policy in order)
        return rows
    raise ValueError('Unknown actual-model stage')


def run(job):
    from .cache_transfer_probe import nvml_snapshot, enforce_device_limit
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples, ProcessSamples
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .five_core_evaluation import load_request_record
    from .gamma_13g_experiment_v2 import _check_memory
    from .gamma_13g_trial_v2 import run_trial
    from .gamma_async_experiment import _full_reference
    from safetensors import safe_open

    if (job.get('stage') not in ('smoke', 'count', 'timing') or job.get('revision') != REV
            or Path(job.get('output_dir', '')).resolve() != ROOT.resolve() or not job.get('lease_path')):
        raise ValueError('Invalid guarded pinned-prefetch worker job')
    check_lease(job['lease_path'])
    stage, identity = job['stage'], job['identity']
    device_samples = DeviceSamples(nvml_snapshot, maximum=500000)
    process_samples = ProcessSamples(maximum=500000)
    guard = SampledMemoryGuard(device_samples, enforce_device_limit, job['lease_path'],
        process_snapshot=process_samples, fault_path=ROOT/(stage+'_memory_fault.json')).start()
    assembly_result = None
    try:
        assembly_result, pinned = _build(job, guard)
        ctx, layout, plan, cap, move, records, _, setup = assembly_result
        prepared = _prepared(records)
        atomic_json(ROOT/stage/'setup.json', {'identity': identity, 'setup': setup,
                    'pinned_master': pinned, 'policies_share_gpu_history': True,
                    'sampled_target_not_hard_limit': True})
        schedule = _schedule(stage, prepared)
        for rid, policy, round_index in schedule:
            check_lease(job['lease_path']); guard()
            path = _trial_path(stage, rid, policy, round_index)
            if _resume(path, identity, rid, policy, round_index):
                continue
            rec, metadata = prepared[rid]
            with safe_open(rec['trace_file'], framework='pt', device='cpu') as f:
                native_reference = f.get_tensor('expert_ids')
            old = _full_reference(PRIOR, rid)['gpu'] if policy == 'prefetch' else None

            def perform(maximum, diagnostic):
                trace = load_request_record(rec) if diagnostic else None
                start_sample = len(device_samples.samples)
                start_process = len(process_samples.samples)
                start_ns = time.monotonic_ns(); guard._sample()
                with install_pinned_lru(ctx, layout, plan, cap, move, guard,
                                        mode=policy, request_id=rid) as cache_state:
                    trial, events = run_trial(ctx, method='B-A' if policy == 'prefetch' else 'Pure',
                        round_index=round_index, record=rec, prompt=rec['prompt'], metadata=metadata,
                        native_reference=native_reference, maximum=maximum,
                        diagnostic_trace=trace, reference_predictions=old)
                arbiter = ctx.sink.arbiter
                if arbiter is None:
                    raise RuntimeError('Request did not bind its cache arbiter')
                prediction_events = ctx.sink.release(expected_predictions=trial['prediction_completed'])
                demand_events = tuple(arbiter.demand_events)
                guard._sample(); end_ns = time.monotonic_ns(); guard()
                ds = [x for x in device_samples.samples[start_sample:] if start_ns <= x['sample_monotonic_ns'] <= end_ns]
                ps = [x for x in process_samples.samples[start_process:] if start_ns <= x['sample_monotonic_ns'] <= end_ns]
                _check_memory(ds, start=start_ns, end=end_ns)
                if not ps or cache_state['calls'] != 1 or not cache_state['cold'] or cache_state['cache_stats'] is None:
                    raise RuntimeError('Unverified request memory/cache lifecycle')
                trial.update({'policy': policy, 'cache_stats': cache_state['cache_stats'],
                    'cache_allocation': cache_state['allocation'], 'pinned_master_bytes': pinned['pinned_expert_bytes'],
                    'sampled_max_device_bytes': max(x['used_bytes'] for x in ds),
                    'sampled_max_process_sum_bytes': max(sum(p['used_bytes'] for p in x['processes']) for x in ps),
                    'sample_count': len(ds), 'sampled_target_not_hard_limit': True})
                return (trial, events, prediction_events, demand_events,
                        cache_state['transfer_records'], arbiter.prefetch_evictions, ds, ps)

            if stage == 'timing':
                perform(9, False)
            trial, events, predictions, demands, transfers, evictions, ds, ps = perform(
                9 if stage == 'smoke' else 65, stage == 'smoke')
            path.mkdir(parents=True, exist_ok=True)
            atomic_json(path/'trial.json', trial)
            _write_lines(path/'predictions.jsonl.gz', predictions)
            _write_lines(path/'prediction_timing.jsonl.gz', events)
            _write_lines(path/'demand.jsonl.gz', demands)
            _write_lines(path/'transfers.jsonl.gz', transfers)
            _write_lines(path/'prefetch_evictions.jsonl.gz', evictions)
            atomic_json(path/'memory_samples.json', {'device_samples': ds, 'process_samples': ps})
            names=('trial.json','predictions.jsonl.gz','prediction_timing.jsonl.gz',
                   'demand.jsonl.gz','transfers.jsonl.gz','prefetch_evictions.jsonl.gz','memory_samples.json')
            atomic_json(path/'complete.json', {'identity': identity, 'passed': True,
                'request_id': rid, 'policy': policy, 'round': round_index,
                'outputs': {name: sha_file(path/name) for name in names}, 'completed_at': now()})
            print(json.dumps({'stage': stage, 'request_id': rid, 'policy': policy,
                              'round': round_index}, ensure_ascii=False), flush=True)
        atomic_json(ROOT/stage/'complete.json', {'identity': identity, 'passed': True,
            'trials': len(schedule), 'sample_count': guard.samples,
            'sampled_max_device_bytes': guard.max_device_used_bytes,
            'sampled_max_process_sum_bytes': guard.max_process_sum_bytes,
            'sampled_target_not_hard_limit': True, 'completed_at': now()})
    finally:
        guard.stop()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True)
    run(read_json(parser.parse_args().job))


if __name__=='__main__':main()
